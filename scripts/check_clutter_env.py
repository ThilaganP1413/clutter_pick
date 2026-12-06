"""M9 piece 2: multi-step ClutterPickEnv. Oracle-guided and random policies on val seeds.
Gates: oracle clears >= 95% of scenes; every success removes exactly one can; removed cans never appear in
top_cam segmentation; re-settle after removal does not time out."""
import argparse
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20, help="number of val seeds")
    args = p.parse_args()

    from cpick.config import load_config
    cfg = load_config(str(ROOT / "configs" / "scene.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from cpick.envs.clutter_env import GRID, ClutterPickEnv
    from cpick.seeds import split_seeds

    out = ROOT / "outputs" / "m9"
    out.mkdir(parents=True, exist_ok=True)
    env = ClutterPickEnv(cfg, split="val")
    seeds = list(split_seeds("val"))[:args.n]
    rng = np.random.default_rng(0)

    def oracle_action(obs, max_tries=3000):
        """Sample valid cells until the ray check passes; falls back to a random valid cell."""
        cells = np.flatnonzero(obs["mask"])
        for a in rng.permutation(cells)[:max_tries]:
            i, j = divmod(int(a), GRID)
            if env.checker.check(env.data, env.P, env.depth, 2 * j, 2 * i, env.K, env.cam_pos, env.objects).ok:
                return int(a)
        return int(rng.choice(cells))

    def random_action(obs):
        return int(rng.choice(np.flatnonzero(obs["mask"])))

    results, bad = {}, []
    for name, policy in (("oracle", oracle_action), ("random", random_action)):
        cleared, picks, ep_len, reasons, resettle_to = 0, [], [], Counter(), 0
        step_s, n_steps = 0.0, 0
        for e, s in enumerate(seeds):
            obs, info = env.reset(options={"scene_seed": s})
            frames = [obs["depth"]] if (name == "oracle" and e == 0) else None
            done = False
            while not done:
                a = policy(obs)
                before = int(env.dropper.active.sum())
                t0 = time.perf_counter()
                obs, r, term, trunc, info = env.step(a)
                step_s += time.perf_counter() - t0
                n_steps += 1
                reasons[info["reason"]] += 1
                done = term or trunc
                if r > 0:                                         # invariants on every removal
                    resettle_to += not info["resettled"]
                    if info["remaining"] != before - 1:
                        bad.append(f"{name} seed {s}: remaining {before} -> {info['remaining']}")
                    seg = env.cam.segmentation(env.data)
                    parked = env.dropper.geoms[~env.dropper.active]
                    if np.isin(seg, parked).any():
                        bad.append(f"{name} seed {s}: parked can visible in top_cam")
                    if frames is not None:
                        frames.append(obs["depth"])
            cleared += info["remaining"] == 0
            picks.append(info["picked"])
            ep_len.append(env.t)
            if frames is not None:
                fig, ax = plt.subplots(1, len(frames), figsize=(2.6 * len(frames), 2.8))
                for k, (a_, f) in enumerate(zip(np.atleast_1d(ax), frames)):
                    a_.imshow(f, cmap="viridis"); a_.set_title(f"after {k} picks"); a_.axis("off")
                fig.tight_layout(); fig.savefig(out / f"episode_oracle_seed{s}.png", dpi=90); plt.close(fig)
        results[name] = dict(cleared=cleared / len(seeds), picks=np.mean(picks), ep_len=np.mean(ep_len),
                             resettle_to=resettle_to)
        print(f"{name:6s}: cleared {cleared}/{len(seeds)} ({cleared / len(seeds):.0%}), mean picks "
              f"{np.mean(picks):.2f}/{env.n}, mean episode length {np.mean(ep_len):.1f} (cap {env.max_steps}), "
              f"re-settle timeouts {resettle_to}, env.step {n_steps / step_s:.0f} steps/s")
        print(f"        reasons {dict(reasons)}")
    env.close()
    print(f"invariant violations: {len(bad)} {bad[:5]}")
    ok = results["oracle"]["cleared"] >= 0.95 and not bad and results["oracle"]["resettle_to"] == 0
    print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
