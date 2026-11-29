"""Pick robustness to execution error: re-check each method's pick at Gaussian-perturbed pixels (val split)."""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "outputs" / "runs" / "1a_depth_s*"))
    p.add_argument("--sigmas", default="0,1,2,3,4", help="execution error std per axis [mm]")
    p.add_argument("--k", type=int, default=16, help="perturbations per pick")
    args = p.parse_args()

    from cpick.config import load_config
    runs = sorted(Path(r) for r in glob.glob(args.runs))
    cfg = load_config(str(runs[0] / "config.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    from cpick.envs.pick_env import PickEnv
    from cpick.models.picknet import PickNet, masked_dist
    from cpick.policies.baselines import flattest_above_floor
    from cpick.seeds import split_seeds

    dev = cfg["rl"]["device"]
    nets = {}
    for r in runs:
        net = PickNet(pretrained=False).to(dev).eval()
        net.load_state_dict(torch.load(r / "ckpt" / "best.pt", map_location=dev)["net"])
        nets[r.name.split("_2026")[0]] = net
    sigmas = [float(s) for s in args.sigmas.split(",")]
    unit = np.random.default_rng(0).normal(size=(args.k, 2))   # same offsets for every method: paired comparison
    names = list(nets) + ["heuristic"]
    score = {n: np.zeros(len(sigmas)) for n in names}
    floor_z, radius = cfg["bin"]["floor_thickness"], cfg["suction"]["cup_radius"]

    env = PickEnv(cfg, split="train")
    try:
        seeds = list(split_seeds("val"))
        for s in seeds:
            obs, info = env.reset(options={"scene_seed": s})
            depth = torch.as_tensor(obs["depth"], device=dev)[None]
            mask = torch.as_tensor(obs["mask"], device=dev).bool()[None]
            picks = {}
            for n, net in nets.items():
                logits, _ = net(depth)
                picks[n] = divmod(int(masked_dist(logits, mask).logits.argmax(-1)), 128)
            picks["heuristic"] = flattest_above_floor(env.P, env.depth, env.K, obs["mask"].astype(bool),
                                                      floor_z, radius)
            h, w = env.depth.shape
            for n, cell in picks.items():
                if cell is None:
                    continue                                     # no pick = failure at every sigma
                i, j = cell
                u0, v0 = 2 * j, 2 * i
                px_per_mm = env.K[0, 0] / (env.depth[v0, u0] * 1000.0)
                for si, sg in enumerate(sigmas):
                    ok = 0
                    for du, dv in unit * sg * px_per_mm:
                        u, v = int(round(u0 + du)), int(round(v0 + dv))
                        if 0 <= u < w and 0 <= v < h:
                            ok += env.checker.check(env.data, env.P, env.depth, u, v, env.K,
                                                    env.cam_pos, env.objects).ok
                    score[n][si] += ok / args.k
    finally:
        env.close()

    print(f"success under execution error, val ({len(seeds)} scenes, {args.k} perturbations/pick)")
    print("sigma mm   " + "  ".join(f"{sg:>6.1f}" for sg in sigmas))
    for n in names:
        print(f"{n:22s}" + "  ".join(f"{v / len(seeds):6.1%}" for v in score[n]))


if __name__ == "__main__":
    main()