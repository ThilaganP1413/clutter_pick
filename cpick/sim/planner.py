"""Pick planning over IK seeds (arm branches) x tool spin: the first collision-free
(pre-grasp, contact) pair wins. Kinematic only: no physics is stepped. No torch."""
import mujoco
import numpy as np

STAGES = ("ik_pregrasp", "collision_pregrasp", "ik_contact", "collision_contact")


def branch_seeds(home, rng_seed=0):
    """Sign flips of home cover the main UR branches without hard-coding its IK conventions."""
    h = np.asarray(home, float)
    seeds = {"home": h.copy()}
    e = h.copy(); e[2] = -e[2]; seeds["elbow_flip"] = e
    w = h.copy(); w[4] = -w[4]; seeds["wrist_flip"] = w
    ew = e.copy(); ew[4] = -ew[4]; seeds["elbow_wrist_flip"] = ew
    s = h.copy(); s[0] = h[0] + np.pi; seeds["shoulder_flip"] = s
    seeds["random"] = np.random.default_rng(rng_seed).uniform(-np.pi, np.pi, 6)
    return seeds


class PickPlanner:
    def __init__(self, model, arm, ik, pregrasp, n_spin=6, seeds=None, cans=("can",)):
        """cans: body/geom names of the objects ('can' for M2-M8, can_0..can_{n-1} for clutter)."""
        self.m, self.arm, self.ik = model, arm, ik
        self.pre, self.n_spin = pregrasp, n_spin
        self.seeds = seeds if seeds is not None else branch_seeds(arm.home)
        self.probe = mujoco.MjData(model)
        self.can_qa = [model.jnt_qposadr[model.joint(f"{c}_free").id] for c in cans]
        self.can_g = [model.geom(c).id for c in cans]
        self.cup = model.geom("cup").id

    def _place(self, q, can_q):
        mujoco.mj_resetData(self.m, self.probe)
        self.probe.qpos[self.arm.qadr] = q
        for qa, q7 in zip(self.can_qa, np.reshape(can_q, (-1, 7))):
            self.probe.qpos[qa:qa + 7] = q7
        mujoco.mj_forward(self.m, self.probe)

    def plan(self, p, a, can_q, target=0):
        """p: contact point, a: unit approach direction (into the surface), can_q: freejoint qpos of every can,
        (7,) or (N, 7); target: index of the can being picked (the only object the cup may touch)."""
        allowed = {frozenset((self.cup, self.can_g[target]))}
        e1 = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(a, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        best_stage, best_hits, attempts = -1, [], 0
        for name, q0 in self.seeds.items():
            for k in range(self.n_spin):
                attempts += 1
                phi = 2 * np.pi * k / self.n_spin
                x_t = np.cos(phi) * e1 + np.sin(phi) * e2
                stage, hits = 0, []
                q_pre, ok1, _, _ = self.ik.solve(q0, p - self.pre * a, a, x_t)
                if ok1:
                    self._place(q_pre, can_q)
                    hits = self.arm.scene_contacts(self.probe)
                    stage = 1
                    if not hits:
                        stage = 2
                        q_c, ok2, ep, ea = self.ik.solve(q_pre, p, a, x_t)
                        if ok2:
                            self._place(q_c, can_q)
                            hits = self.arm.scene_contacts(self.probe, allowed)
                            stage = 3
                            if not hits:
                                return {"ok": True, "q_pre": q_pre, "q_contact": q_c, "seed": name, "spin": k,
                                        "x_t": x_t, "attempts": attempts,
                                        "err_mm": ep * 1e3, "err_deg": float(np.degrees(ea))}
                if stage > best_stage:
                    best_stage, best_hits = stage, hits
        return {"ok": False, "reason": STAGES[best_stage], "hits": best_hits, "attempts": attempts}