"""Execute a planned suction pick with physics in the arm model: swing, approach, suction, lift, hold.
The scene arrives as a copied can state (scenes are generated in the arm-free model). No torch."""
import mujoco
import numpy as np


def _interp(W, s):
    """Piecewise-linear joint path through waypoints W at progress s in [0, 1]."""
    x = s * (len(W) - 1)
    i = min(int(x), len(W) - 2)
    f = x - i
    return W[i] * (1 - f) + W[i + 1] * f


class PickExecutor:
    def __init__(self, model, arm, ik, planner, cfg):
        self.m, self.arm, self.ik, self.planner = model, arm, ik, planner
        self.d = mujoco.MjData(model)
        self.e, self.dt = cfg["arm"]["exec"], model.opt.timestep
        self.suction = model.actuator("suction").id
        self.can_b = model.body("can").id
        self.can_qa = model.jnt_qposadr[model.joint("can_free").id]
        self.cup, self.can_g = model.geom("cup").id, model.geom("can").id
        self.allowed = {frozenset((self.cup, self.can_g))}
        self.on_frame, self._k = None, 0
        self.tcp = model.site("tcp").id

    def _step(self):
        mujoco.mj_step(self.m, self.d)
        self._k += 1
        if self.on_frame is not None and self._k % self.e["frame_every"] == 0:
            self.on_frame(self.d)

    def _follow(self, W, duration, phase, smooth=True):
        """Track joint waypoints with the position servos; stop at the first arm-vs-scene collision."""
        n = max(1, int(round(duration / self.dt)))
        for k in range(1, n + 1):
            s = k / n
            if smooth:
                s = s * s * (3 - 2 * s)                    # smoothstep: zero velocity at both ends
            self.d.ctrl[self.arm.act] = _interp(W, s)
            self._step()
            if self.arm.scene_contacts(self.d, self.allowed):
                return f"collision_{phase}"
        return None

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

    def execute(self, can_q, p, a, on_frame=None):
        """can_q: can freejoint qpos from the arm-free scene; p: contact point; a: unit approach (into surface).
        Returns dict(ok, reason, rise_m, plan_attempts)."""
        e, d = self.e, self.d
        self.on_frame, self._k = on_frame, 0
        plan = self.planner.plan(p, a, can_q)
        if not plan["ok"]:
            return {"ok": False, "reason": "unreachable_" + plan["reason"], "rise_m": 0.0,
                    "plan_attempts": plan["attempts"]}
        mujoco.mj_resetData(self.m, d)
        self.arm.set_home(d)
        d.qpos[self.can_qa:self.can_qa + 7] = can_q
        d.ctrl[self.suction] = 0.0
        mujoco.mj_forward(self.m, d)
        z0 = d.xipos[self.can_b][2]

        def out(ok, reason):
            return {"ok": ok, "reason": reason, "rise_m": float(d.xipos[self.can_b][2] - z0),
                    "plan_attempts": plan["attempts"]}

        x_t = plan["x_t"]
        # 1) swing home -> pre-grasp in joint space
        r = self._follow(np.array([self.arm.home, plan["q_pre"]]), e["swing_s"], "swing")
        if r:
            return out(False, r)
        # 2) straight approach, pressing slightly past the surface
        p_pre, p_in = p - self.planner.pre * a, p + e["press"] * a
        W = self._line(plan["q_pre"], p_pre, p_in, a, x_t, e["approach_wp"])
        if W is None:
            return out(False, "ik_approach")
        r = self._follow(W, e["approach_s"], "approach")
        if r:
            return out(False, r)
        # 3) suction on, let the seal form
        d.ctrl[self.suction] = 1.0
        r = self._follow(W[-1:].repeat(2, 0), e["settle_s"], "settle", smooth=False)
        if r:
            return out(False, r)
        if not self._touching():
            res = out(False, "no_contact")
            tcp = d.site_xpos[self.tcp]
            z_tool = d.site_xmat[self.tcp].reshape(3, 3)[:, 2]
            res["debug"] = {
                "tcp_err_mm": round(float(np.linalg.norm(tcp - p_in) * 1e3), 2),       # vs commanded point
                "tcp_short_of_surface_mm": round(float((p - tcp) @ a * 1e3), 2),         # >0: stopped before p
                "tool_z_vs_approach_deg": round(float(np.degrees(np.arccos(np.clip(z_tool @ a, -1, 1)))), 2),
                "track_err_rad": round(float(np.abs(d.ctrl[self.arm.act] - d.qpos[self.arm.qadr]).max()), 4),
                "cup_contacts": [(self.m.geom(c.geom2 if c.geom1 == self.cup else c.geom1).name or "?",
                                  round(float(c.dist * 1e3), 2),
                                  round(float(c.includemargin * 1e3), 2),       # active below this distance
                                  int(c.efc_address) >= 0)
                                 for c in (d.contact[i] for i in range(d.ncon)) if self.cup in (c.geom1, c.geom2)],
            }
            return res
        # 4) lift straight up, keeping the cup orientation
        p_up = p_in + np.array([0.0, 0.0, e["lift"]])
        L = self._line(W[-1], p_in, p_up, a, x_t, e["lift_wp"])
        if L is None:
            return out(False, "ik_lift")
        r = self._follow(L, e["lift_s"], "lift")
        if r:
            return out(False, r)
        # 5) hold
        r = self._follow(L[-1:].repeat(2, 0), e["hold_s"], "hold", smooth=False)
        if r:
            return out(False, r)
        rise = d.xipos[self.can_b][2] - z0
        return out(rise >= e["success_rise"], "ok" if rise >= e["success_rise"] else "slip")