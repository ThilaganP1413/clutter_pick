"""Execute a planned suction pick with physics in the arm model: swing, approach, suction, lift, hold.
The scene arrives as a copied can state (scenes are generated in the arm-free model). No torch.
UR5e servos lag like a first-order system (tau = kv/kp = 0.2 s), so the arm is allowed to come to rest
after the swing and at contact before the next phase starts."""
import mujoco
import numpy as np


def _interp(W, s):
    """Piecewise-linear joint path through waypoints W at progress s in [0, 1]."""
    x = s * (len(W) - 1)
    i = min(int(x), len(W) - 2)
    f = x - i
    return W[i] * (1 - f) + W[i + 1] * f


class PickExecutor:
    def __init__(self, model, arm, ik, planner, cfg, cans=("can",)):
        """cans: object names, as in PickPlanner. execute(..., target=k) picks cans[k]."""
        self.m, self.arm, self.ik, self.planner = model, arm, ik, planner
        self.d = mujoco.MjData(model)
        self.e, self.dt = cfg["arm"]["exec"], model.opt.timestep
        self.suction = model.actuator("suction").id
        self.tcp = model.site("tcp").id
        self.cans_b = [model.body(c).id for c in cans]
        self.cans_qa = [model.jnt_qposadr[model.joint(f"{c}_free").id] for c in cans]
        self.cans_g = [model.geom(c).id for c in cans]
        self.cup = model.geom("cup").id
        self.on_frame, self._k = None, 0
        self.last_hits = []
        self._target(0)

    def _target(self, k):
        """Select the can being picked: the cup may touch only it, and while carrying, the arm may touch it."""
        self.can_b, self.can_g = self.cans_b[k], self.cans_g[k]
        self.allowed = {frozenset((self.cup, self.can_g))}
        self.allowed_carry = {frozenset((int(g), self.can_g)) for g in self.arm.geoms}

    def _step(self):
        mujoco.mj_step(self.m, self.d)
        self._k += 1
        if self.on_frame is not None and self._k % self.e["frame_every"] == 0:
            self.on_frame(self.d)

    def _follow(self, W, duration, phase, smooth=True, allowed=None):
        allowed = self.allowed if allowed is None else allowed
        n = max(1, int(round(duration / self.dt)))
        for k in range(1, n + 1):
            s = k / n
            if smooth:
                s = s * s * (3 - 2 * s)
            self.d.ctrl[self.arm.act] = _interp(W, s)
            self._step()
            if self._collided(allowed):
                return f"collision_{phase}"
        return None

    def _converge(self, q, phase):
        """Hold target q until the arm has stopped (velocity test, so a deliberate press into a surface
        still counts as converged). Returns (failure reason or None, seconds taken)."""
        e, d = self.e, self.d
        d.ctrl[self.arm.act] = q
        need = int(round(e["converge_window_s"] / self.dt))
        limit = int(round(e["converge_max_s"] / self.dt))
        calm = 0
        for k in range(1, limit + 1):
            self._step()
            if self._collided(self.allowed):
                return f"collision_{phase}", k * self.dt
            calm = calm + 1 if np.abs(d.qvel[self.arm.dadr]).max() < e["converge_vel"] else 0
            if calm >= need:
                return None, k * self.dt
        return f"timeout_{phase}", limit * self.dt

    def _collided(self, allowed):
        """True on an arm-vs-scene contact not in `allowed`; records the pairs in self.last_hits."""
        hits = self.arm.scene_contacts(self.d, allowed)
        if hits:
            name = lambda g: self.m.geom(g).name or self.m.body(self.m.geom_bodyid[g]).name
            self.last_hits = sorted({f"{self.m.body(self.m.geom_bodyid[a]).name}->{name(b)}"
                                     for a, b in ((g1, g2) if g1 in self.arm._set else (g2, g1)
                                                  for g1, g2 in hits)})
        return bool(hits)

    def _line(self, q0, p0, p1, a, x_t, n_wp):
        """Joint waypoints for a straight Cartesian tcp line p0 -> p1 at fixed tool orientation."""
        q = np.asarray(q0, float)
        W = [q]
        for k in range(1, n_wp + 1):
            q, ok, _, _ = self.ik.solve(q, p0 + (p1 - p0) * k / n_wp, a, x_t)
            if not ok:
                return None
            W.append(q)
        return np.array(W)

    def _touching(self):
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if {c.geom1, c.geom2} == {self.cup, self.can_g} and c.dist < 1e-3:
                return True
        return False

    def _can_touches_scene(self):
        """True if the can touches anything other than the arm/tool (bin, table)."""
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.can_g in (c.geom1, c.geom2) and c.dist < 1e-3:
                other = c.geom2 if c.geom1 == self.can_g else c.geom1
                if other not in self.arm._set:
                    return True
        return False

    def _debug(self, p, p_in, a):
        d = self.d
        tcp = d.site_xpos[self.tcp]
        z_tool = d.site_xmat[self.tcp].reshape(3, 3)[:, 2]
        return {
            "tcp_err_mm": round(float(np.linalg.norm(tcp - p_in) * 1e3), 2),
            "tcp_short_of_surface_mm": round(float((p - tcp) @ a * 1e3), 2),
            "tool_z_vs_approach_deg": round(float(np.degrees(np.arccos(np.clip(z_tool @ a, -1, 1)))), 2),
            "track_err_rad": round(float(np.abs(d.ctrl[self.arm.act] - d.qpos[self.arm.qadr]).max()), 4),
            "cup_contacts": [(self.m.geom(c.geom2 if c.geom1 == self.cup else c.geom1).name or "?",
                              round(float(c.dist * 1e3), 2))
                             for c in (d.contact[i] for i in range(d.ncon)) if self.cup in (c.geom1, c.geom2)],
        }

    def execute(self, can_q, p, a, on_frame=None, target=0):
        """can_q: freejoint qpos of every can from the arm-free scene, (7,) or (N, 7); p: contact point;
        a: unit approach (into surface); target: index of the can being picked.
        Returns dict(ok, reason, rise_m, plan_attempts, t_conv_swing, t_conv_contact[, debug])."""
        e, d = self.e, self.d
        self.on_frame, self._k = on_frame, 0
        self.last_hits = []
        self._target(target)
        plan = self.planner.plan(p, a, can_q, target)
        if not plan["ok"]:
            return {"ok": False, "reason": "unreachable_" + plan["reason"], "rise_m": 0.0,
                    "plan_attempts": plan["attempts"]}
        mujoco.mj_resetData(self.m, d)
        self.arm.set_home(d)
        for qa, q7 in zip(self.cans_qa, np.reshape(can_q, (-1, 7))):
            d.qpos[qa:qa + 7] = q7
        d.ctrl[self.suction] = 0.0
        mujoco.mj_forward(self.m, d)
        z0 = d.xipos[self.can_b][2]
        R0 = d.xmat[self.can_b].reshape(3, 3).copy()
        info = {"plan_attempts": plan["attempts"]}

        def out(ok, reason):
            return {"ok": ok, "reason": reason, "rise_m": float(d.xipos[self.can_b][2] - z0),
                    "hits": list(self.last_hits), **info}

        x_t = plan["x_t"]
        p_pre, p_in = p - self.planner.pre * a, p + e["press"] * a
        # 1) swing home -> pre-grasp in joint space, then let the servos catch up
        r = self._follow(np.array([self.arm.home, plan["q_pre"]]), e["swing_s"], "swing")
        if r:
            return out(False, r)
        r, info["t_conv_swing"] = self._converge(plan["q_pre"], "swing")
        if r:
            return out(False, r)
        # 2) straight approach, commanding a small press past the surface, then come to rest
        W = self._line(plan["q_pre"], p_pre, p_in, a, x_t, e["approach_wp"])
        if W is None:
            return out(False, "ik_approach")
        r = self._follow(W, e["approach_s"], "approach")
        if r:
            return out(False, r)
        r, info["t_conv_contact"] = self._converge(W[-1], "contact")
        if r:
            return out(False, r)
        if not self._touching():
            res = out(False, "no_contact")
            res["debug"] = self._debug(p, p_in, a)
            return res
        # 3) suction on, let the seal form
        d.ctrl[self.suction] = 1.0
        r = self._follow(W[-1:].repeat(2, 0), e["settle_s"], "settle", smooth=False)
        if r:
            return out(False, r)
        # 4) lift straight up, keeping the cup orientation
        p_up = p_in + np.array([0.0, 0.0, e["lift"]])
        L = self._line(W[-1], p_in, p_up, a, x_t, e["lift_wp"])
        if L is None:
            return out(False, "ik_lift")
        r = self._follow(L, e["lift_s"], "lift", allowed=self.allowed_carry)
        if r:
            return out(False, r)
        # 5) hold (also lets the lagging servos complete the lift)
        r = self._follow(L[-1:].repeat(2, 0), e["hold_s"], "hold", smooth=False, allowed=self.allowed_carry)
        if r:
            return out(False, r)
        attached, on_scene = self._touching(), self._can_touches_scene()
        held = attached and not on_scene
        rise = float(d.xipos[self.can_b][2] - z0)
        R1 = d.xmat[self.can_b].reshape(3, 3)
        info["held"], info["rise_ok"] = held, rise >= e["success_rise"]
        info["can_rot_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1))))
        ok = held if e["success"] == "held" else info["rise_ok"]
        if ok:
            return out(True, "ok")
        if not attached:
            return out(False, "dropped")
        if on_scene:
            return out(False, "dragging")
        return out(False, "dangling")