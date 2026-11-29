"""Depth | policy heatmap (masked softmax, argmax marked) | oracle, for a few val scenes."""
import argparse
import glob
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--run", default=str(ROOT / "outputs" / "runs" / "1a_depth_s0_*"))
    args = p.parse_args()

    from cpick.config import load_config
    cfg = load_config(str(ROOT / "configs" / "scene.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from cpick.envs.pick_env import PickEnv
    from cpick.models.picknet import PickNet, masked_dist
    from cpick.seeds import split_seeds

    out = ROOT / "outputs" / "m7" / "heatmaps"
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(sorted(glob.glob(args.run))[0])
    net = PickNet(pretrained=False).to(dev).eval()
    net.load_state_dict(torch.load(run / "ckpt" / "best.pt", map_location=dev)["net"])
    env = PickEnv(cfg, split="train")
    try:
        for s in list(split_seeds("val"))[:args.n]:
            obs, info = env.reset(options={"scene_seed": s})
            mask = obs["mask"].astype(bool)
            with torch.no_grad():
                lg, _ = net(torch.as_tensor(obs["depth"], device=dev)[None])
                d = masked_dist(lg, torch.as_tensor(mask, device=dev)[None])
                prob = d.probs[0].reshape(128, 128).cpu().numpy()
                ai, aj = divmod(int(d.logits.argmax(-1)), 128)
            oracle = np.full((128, 128), np.nan)
            for i, j in zip(*np.nonzero(mask)):
                oracle[i, j] = env.checker.check(env.data, env.P, env.depth, 2 * j, 2 * i, env.K,
                                                 env.cam_pos, env.objects).ok
            fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
            ax[0].imshow(obs["depth"], cmap="viridis"); ax[0].set_title(f"depth ({info['pose']})")
            ax[1].imshow(np.where(mask, prob, np.nan), cmap="magma")
            ax[1].plot(aj, ai, "c+", ms=14, mew=2); ax[1].set_title("policy heatmap (+ = argmax)")
            ax[2].imshow(oracle, cmap="RdYlGn", vmin=0, vmax=1)
            ax[2].plot(aj, ai, "b+", ms=14, mew=2); ax[2].set_title("oracle: green = pickable")
            for a in ax:
                a.set_xticks([]); a.set_yticks([])
            fig.savefig(out / f"heatmap_seed{s}.png", dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"seed {s} ({info['pose']}): argmax cell {(ai, aj)}, oracle ok there: {bool(oracle[ai, aj] == 1)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()