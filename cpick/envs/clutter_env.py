"""Multi-step clutter pick env (M9): obs = top-down depth + valid mask, action = one cell of 128x128.
A successful pick removes that can (no place step) and the rest re-settle; a failed pick leaves the scene as is.
Episode ends when the bin is empty (terminated) or after max_steps_factor x N steps (truncated). No torch."""
import gymnasium as gym
import mujoco
import numpy as np

from cpick.seeds import SPLITS
from cpick.sim.camera import Camera
from cpick.sim.geometry import backproject
from cpick.sim.reset import ClutterDropper
from cpick.sim.scene_builder import build_scene_xml
from cpick.sim.suction import SuctionChecker

GRID = 128          # action cell (i, j) -> pixel (2j, 2i), as in CODs


class ClutterPickEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg, split="train"):
        c, cl = cfg["camera"], cfg["clutter"]
        self.n = cl["n_cans"]
        self.max_steps = int(cl.get("max_steps_factor", 2) * self.n)        # CODs: 2x the object count
        self.model = mujoco.MjModel.from_xml_string(build_scene_xml(cfg, n_cans=self.n))
        self.data = mujoco.MjData(self.model)
        self.dropper = ClutterDropper(self.model, self.data, cfg)
        self.checker = SuctionChecker(self.model, cfg)
        self.cam = Camera(self.model, c["name"], c["width"], c["height_px"])
        self.geom_to_can = {int(g): k for k, g in enumerate(self.dropper.geoms)}
        self.seed_range = SPLITS[split]
        self.r_ok, self.r_fail = cfg["rl"]["reward_success"], cfg["rl"]["reward_fail"]
        self.observation_space = gym.spaces.Dict({
            "depth": gym.spaces.Box(0.0, np.inf, (c["height_px"], c["width"]), np.float32),
            "mask": gym.spaces.Box(0, 1, (GRID, GRID), np.uint8)})
        self.action_space = gym.spaces.Discrete(GRID * GRID)

    @property
    def objects(self):
        """Geom ids of the cans still in the scene (parked cans are never valid targets)."""
        return set(self.dropper.geoms[self.dropper.active].tolist())

    def _render(self):
        self.depth = self.cam.depth(self.data).astype(np.float32)
        self.K, T = self.cam.intrinsics(), self.cam.cam_to_world(self.data)
        self.cam_pos = T[:3, 3].copy()
        self.P = backproject(self.depth, self.K, T)
        self.mask = self.checker.valid_mask(self.P)[::2, ::2].astype(np.uint8)   # same rule as check()

    def _obs(self):
        return {"depth": self.depth, "mask": self.mask}

    def reset(self, *, seed=None, options=None):
        """seed: seeds the RNG that draws scene seeds. options={'scene_seed': s}: exact scene."""
        super().reset(seed=seed)
        scene = (options or {}).get("scene_seed")
        if scene is None:
            scene = int(self.np_random.integers(*self.seed_range))
        _, info = self.dropper.reset(scene)
        self.t, self.picked = 0, 0
        self._render()
        return self._obs(), {"scene_seed": scene, "remaining": self.n, "reset_s": info["wall_s"]}

    def step(self, action):
        i, j = divmod(int(action), GRID)
        r = self.checker.check(self.data, self.P, self.depth, 2 * j, 2 * i, self.K, self.cam_pos, self.objects)
        self.t += 1
        info = {"reason": r.reason, "cell": (i, j), "removed": -1, "resettled": True}
        if r.ok:
            k = self.geom_to_can[r.geom]
            info["resettled"], _ = self.dropper.remove(k)
            info["removed"] = k
            self.picked += 1
            self._render()
        remaining = int(self.dropper.active.sum())
        info.update(remaining=remaining, picked=self.picked)
        terminated = remaining == 0
        truncated = not terminated and self.t >= self.max_steps
        return self._obs(), (self.r_ok if r.ok else self.r_fail), terminated, truncated, info

    def close(self):
        self.cam.close()
