"""Single-object drop reset: seeded spawn, settle detection, in-bin check. No torch."""
import time

import mujoco
import numpy as np


def _random_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)                 # uniform over all 3D rotations, (w, x, y, z)


def _yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _quat_to_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


class CanDropper:
    def __init__(self, model, data, cfg, on_reset=None):
        self.m, self.d = model, data
        self.rc, self.b = cfg["reset"], cfg["bin"]
        self.body = model.body("can").id
        j = model.joint("can_free").id
        self.qa, self.va = model.jnt_qposadr[j], model.jnt_dofadr[j]
        self.com_local = model.body_ipos[self.body].copy()   # COM in body frame
        self.on_reset = on_reset

    def _spawn(self, rng):
        xr, yr = self.rc["xy_range"]
        com = np.array([rng.uniform(-xr, xr), rng.uniform(-yr, yr), self.rc["drop_z"]])
        upright = rng.random() < self.rc["p_upright"]
        q = _yaw_quat(rng.uniform(0.0, 2 * np.pi)) if upright else _random_quat(rng)
        mujoco.mj_resetData(self.m, self.d)
        if self.on_reset is not None:
            self.on_reset(self.d)
        self.d.qpos[self.qa:self.qa + 3] = com - _quat_to_mat(q) @ self.com_local
        self.d.qpos[self.qa + 3:self.qa + 7] = q
        mujoco.mj_forward(self.m, self.d)
        return "upright" if upright else "tilted"

    def _settle(self):
        """Settled = pose change below thresholds for `calm_windows` consecutive windows."""
        s, dt = self.rc["settle"], self.m.opt.timestep
        win, limit = int(round(s["window_s"] / dt)), int(round(s["timeout_s"] / dt))
        p_ref = R_ref = None
        calm = 0
        for step in range(1, limit + 1):
            mujoco.mj_step(self.m, self.d)
            if step % win:
                continue
            p = self.d.xipos[self.body].copy()
            R = self.d.xmat[self.body].reshape(3, 3).copy()
            if p_ref is not None:
                dp = np.linalg.norm(p - p_ref)
                da = np.arccos(np.clip((np.trace(R_ref.T @ R) - 1) / 2, -1.0, 1.0))
                calm = calm + 1 if (dp < s["max_disp"] and da < s["max_rot"]) else 0
                if calm >= s["calm_windows"]:
                    return True, step
            p_ref, R_ref = p, R
        return False, limit

    def _in_bin(self):
        ix, iy = self.b["inner_size"]
        p = self.d.xipos[self.body]                         # COM in world
        return abs(p[0]) < ix / 2 and abs(p[1]) < iy / 2 and p[2] < self.b["wall_height"]

    def reset(self, seed):
        """Returns (can qpos[7], info). Same seed -> same draws -> same result."""
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        timeouts = 0
        drawn = []
        for attempt in range(1, self.rc["max_attempts"] + 1):
            drawn.append(self._spawn(rng))
            settled, steps = self._settle()
            timeouts += not settled
            if settled and self._in_bin():
                return self.d.qpos[self.qa:self.qa + 7].copy(), dict(
                    steps=steps, attempts=attempt, timeouts=timeouts, drawn=drawn,
                    wall_s=time.perf_counter() - t0)
        raise RuntimeError(f"seed {seed}: no valid settle in {self.rc['max_attempts']} attempts")

class ClutterDropper:
    """N-can clutter reset: cans are dropped one at a time onto the growing pile (M9+).
    Inactive cans are parked off-camera with contacts and gravity disabled at runtime, so a picked can can
    later be removed without recompiling. The model's contact/gravcomp fields are restored on every reset."""

    def __init__(self, model, data, cfg):
        self.m, self.d = model, data
        self.rc, self.b, cl = cfg["reset"], cfg["bin"], cfg["clutter"]
        self.settle_cfg = {**self.rc["settle"], **cl.get("settle", {})}
        self.n = cl["n_cans"]
        self.xy_range = cl["xy_range"]
        self.clear, self.park_pos, self.park_dx = cl["drop_clear"], np.asarray(cl["park"], float), cl["park_dx"]
        self.bodies = np.array([model.body(f"can_{k}").id for k in range(self.n)])
        self.geoms = np.array([model.geom(f"can_{k}").id for k in range(self.n)])
        jids = [model.joint(f"can_{k}_free").id for k in range(self.n)]
        self.qa, self.va = model.jnt_qposadr[jids].copy(), model.jnt_dofadr[jids].copy()
        self.com_local = model.body_ipos[self.bodies[0]].copy()
        self.rbound = float(model.geom_rbound[self.geoms[0]])            # bounding sphere about geom centre
        self._contype = model.geom_contype[self.geoms].copy()
        self._conaff = model.geom_conaffinity[self.geoms].copy()
        self._grav = model.body_gravcomp[self.bodies].copy()
        self.active = np.zeros(self.n, bool)

    # ---- park / unpark (piece 2 reuses park() to remove a picked can) ----
    def park(self, k):
        a, v = self.qa[k], self.va[k]
        self.d.qpos[a:a + 3] = self.park_pos + np.array([k * self.park_dx, 0.0, 0.0])
        self.d.qpos[a + 3:a + 7] = (1.0, 0.0, 0.0, 0.0)
        self.d.qvel[v:v + 6] = 0.0
        self.m.geom_contype[self.geoms[k]] = 0
        self.m.geom_conaffinity[self.geoms[k]] = 0
        self.m.body_gravcomp[self.bodies[k]] = 1.0
        self.active[k] = False

    def _unpark(self, k):
        self.m.geom_contype[self.geoms[k]] = self._contype[k]
        self.m.geom_conaffinity[self.geoms[k]] = self._conaff[k]
        self.m.body_gravcomp[self.bodies[k]] = self._grav[k]
        self.active[k] = True

    def remove(self, k):
        """Successful pick: take can k out of the scene, then let the remaining cans re-settle (removing a can
        can make the pile slump). Returns (settled, sim steps); settled is True when nothing is left."""
        self.park(k)
        mujoco.mj_forward(self.m, self.d)
        if not self.active.any():
            return True, 0
        return self._settle()

    def can_qpos(self):
        """(N, 7) freejoint qpos of all cans (parked ones included)."""
        return np.stack([self.d.qpos[a:a + 7] for a in self.qa]).copy()

    # ---- drop / settle ----
    def _spawn(self, k, rng):
        xr, yr = self.xy_range
        xy = np.array([rng.uniform(-xr, xr), rng.uniform(-yr, yr)])
        upright = rng.random() < self.rc["p_upright"]
        q = _yaw_quat(rng.uniform(0.0, 2 * np.pi)) if upright else _random_quat(rng)
        z = self.rc["drop_z"]
        for j in np.flatnonzero(self.active):                    # clear nearby cans' bounding spheres
            c = self.d.xipos[self.bodies[j]]
            if np.linalg.norm(c[:2] - xy) < 2 * self.rbound:
                z = max(z, c[2] + 2 * self.rbound + self.clear)
        self._unpark(k)
        com = np.array([xy[0], xy[1], z])
        a = self.qa[k]
        self.d.qpos[a:a + 3] = com - _quat_to_mat(q) @ self.com_local
        self.d.qpos[a + 3:a + 7] = q
        self.d.qvel[self.va[k]:self.va[k] + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)
        return "upright" if upright else "tilted"

    def _settle(self):
        """Settled = every active can's pose change below thresholds for `calm_windows` consecutive windows."""
        s, dt = self.settle_cfg, self.m.opt.timestep
        win, limit = int(round(s["window_s"] / dt)), int(round(s["timeout_s"] / dt))
        bodies = self.bodies[self.active]
        p_ref = R_ref = None
        calm = 0
        for step in range(1, limit + 1):
            mujoco.mj_step(self.m, self.d)
            if step % win:
                continue
            p = self.d.xipos[bodies].copy()
            R = self.d.xmat[bodies].reshape(-1, 3, 3).copy()
            if p_ref is not None:
                dp = np.linalg.norm(p - p_ref, axis=1).max()
                tr = np.einsum("nij,nij->n", R_ref, R)              # trace(R_ref^T R) per can
                da = np.arccos(np.clip((tr - 1) / 2, -1.0, 1.0)).max()
                calm = calm + 1 if (dp < s["max_disp"] and da < s["max_rot"]) else 0
                if calm >= s["calm_windows"]:
                    return True, step
            p_ref, R_ref = p, R
        return False, limit

    def in_bin(self):
        ix, iy = self.b["inner_size"]
        p = self.d.xipos[self.bodies[self.active]]
        return bool(np.all((np.abs(p[:, 0]) < ix / 2) & (np.abs(p[:, 1]) < iy / 2) & (p[:, 2] < self.b["wall_height"])))

    def _drop_all(self, rng, stats):
        """Drop cans 0..N-1 one at a time onto the pile; a failed drop re-draws only that can."""
        mujoco.mj_resetData(self.m, self.d)
        for k in range(self.n):
            self.park(k)
        mujoco.mj_forward(self.m, self.d)
        for k in range(self.n):
            snap = (self.d.qpos.copy(), self.d.qvel.copy(), self.d.qacc_warmstart.copy(), self.d.time)
            for attempt in range(1, self.rc["max_attempts"] + 1):
                kind = self._spawn(k, rng)
                stats["drawn"].append(kind)
                settled, n = self._settle()
                stats["steps"] += n
                stats["timeouts"] += not settled
                if settled and self.in_bin():
                    stats["accepted"].append(kind)
                    stats["attempts"].append(attempt)
                    break
                self.park(k)                                       # undo this drop exactly, then redraw
                self.d.qpos[:], self.d.qvel[:], self.d.qacc_warmstart[:], self.d.time = snap
                mujoco.mj_forward(self.m, self.d)
            else:
                return False
        return True

    def _verify(self):
        """Simulate verify_s; every can must move < verify_drift and stay in the bin. Keeps the advanced state."""
        c0 = self.d.xipos[self.bodies].copy()
        for _ in range(int(round(self.rc["verify_s"] / self.m.opt.timestep))):
            mujoco.mj_step(self.m, self.d)
        drift = float(np.linalg.norm(self.d.xipos[self.bodies] - c0, axis=1).max())
        return drift < self.rc["verify_drift"] and self.in_bin(), drift

    def reset(self, seed):
        """Returns ((N, 7) can qpos, info). Same seed -> same draws -> same result (same machine).
        A scene whose cans drift >= verify_drift over verify_s is re-dropped whole from the same RNG stream,
        so the arm evaluator (~4 s per pick) always starts from a still scene."""
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        stats = dict(steps=0, attempts=[], timeouts=0, drawn=[], accepted=[], verify_rejects=0, drift=None)
        for _ in range(self.rc["max_attempts"]):
            stats["attempts"], stats["accepted"] = [], []          # per-can stats describe the kept scene
            if not self._drop_all(rng, stats):
                continue
            ok, stats["drift"] = self._verify()
            if ok:
                stats["wall_s"] = time.perf_counter() - t0
                return self.can_qpos(), stats
            stats["verify_rejects"] += 1
        raise RuntimeError(f"seed {seed}: no still scene in {self.rc['max_attempts']} attempts")
