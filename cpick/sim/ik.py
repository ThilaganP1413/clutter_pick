"""Damped-least-squares IK for the UR5e tool. Always drives cup position (3) + approach axis (2);
optionally also the spin about the approach axis (x_target), which steers where the wrist ends up.
Works on its own MjData, never on the scene's. No torch."""
import mujoco
import numpy as np


class ToolIK:
    def __init__(self, model, arm, damping=0.05, max_iters=300, max_step=0.2,
                 tol_pos=1e-4, tol_ang_deg=0.2, tol_spin_deg=5.0):
        self.m, self.arm = model, arm
        self.d = mujoco.MjData(model)
        self.site = model.site("tcp").id
        self.lo, self.hi = model.jnt_range[arm.jids, 0], model.jnt_range[arm.jids, 1]
        self.lam2, self.iters, self.max_step = damping ** 2, max_iters, max_step
        self.tol_pos, self.tol_ang, self.tol_spin = tol_pos, np.radians(tol_ang_deg), np.radians(tol_spin_deg)
        self.jp, self.jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def solve(self, q0, p_target, a_target, x_target=None):
        """Returns (q, converged, pos_err [m], approach_ang_err [rad]).
        a_target: unit approach direction (tool +z). x_target: unit vector perpendicular to a_target
        giving the desired tool +x (spin); None leaves spin free."""
        q = np.asarray(q0, float).copy()
        if x_target is not None:
            R_t = np.column_stack([x_target, np.cross(a_target, x_target), a_target])
        for _ in range(self.iters):
            self.d.qpos[self.arm.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            p = self.d.site_xpos[self.site]
            R = self.d.site_xmat[self.site].reshape(3, 3)
            z = R[:, 2]
            e_p = p_target - p
            ang = np.arctan2(np.linalg.norm(np.cross(z, a_target)), z @ a_target)
            if x_target is None:
                e_r = np.cross(z, a_target)                   # no drive about the approach axis
                if np.linalg.norm(e_r) < 1e-6 and z @ a_target < 0:
                    e_r = np.cross(z, [1.0, 0.0, 0.0])        # anti-parallel: pick any rotation axis
                done = ang < self.tol_ang
            else:
                e_r = 0.5 * (np.cross(R[:, 0], R_t[:, 0]) + np.cross(R[:, 1], R_t[:, 1]) + np.cross(z, R_t[:, 2]))
                full = np.arccos(np.clip((np.trace(R.T @ R_t) - 1) / 2, -1.0, 1.0))
                done = ang < self.tol_ang and full < self.tol_spin
            if np.linalg.norm(e_p) < self.tol_pos and done:
                return q, True, float(np.linalg.norm(e_p)), float(ang)
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, self.arm.dadr], self.jr[:, self.arm.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam2 * np.eye(6), np.concatenate([e_p, e_r]))
            n = np.linalg.norm(dq)
            if n > self.max_step:
                dq *= self.max_step / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q, False, float(np.linalg.norm(e_p)), float(ang)