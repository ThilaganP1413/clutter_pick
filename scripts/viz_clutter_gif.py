"""M9: GIFs of a PPO checkpoint clearing 6-can val scenes (policy decisions only, no arm yet).
One frame per pick: debug_cam RGB | top-down depth (what the net sees) | masked-softmax heatmap, chosen cell marked
(green = ok, red = failed + reason). Same eval rule as eval_clutter_baselines.py: argmax, first failure ends the scene.
Saves --ok cleared scenes and up to --fail failed scenes to outputs/m9/gif/."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=100, help="val scenes to search")
    p.add_argument("--ok", type=int, default=3, help="GIFs of cleared scenes")
    p.add_argument("--fail", type=int, default=3, help="GIFs of failed scenes")
    p.add_argument("--frame-ms", type=int, default=1200)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    import torch                                                 # torch + CUDA before MuJoCo/EGL (segfaults otherwise)
    from cpick.models.picknet import PickNet, masked_dist
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = PickNet().to(dev).eval()
    net.load_state_dict(torch.load(args.ckpt, map_location=dev)["net"])

    from cpick.config import load_config
    cfg = load_config(str(ROOT / "configs" / "scene.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    from cpick.envs.clutter_env import GRID, ClutterPickEnv
    from cpick.seeds import split_seeds
    from cpick.sim.camera import Camera

    out = ROOT / "outputs" / "m9" / "gif"
    out.mkdir(parents=True, exist_ok=True)
    env = ClutterPickEnv(cfg, split="val")
    dbg = Camera(env.model, cfg["debug_camera"]["name"], 480, 360)

    def policy(obs):
        with torch.no_grad():
            lg, v = net(torch.as_tensor(obs["depth"], device=dev)[None])
            d = masked_dist(lg, torch.as_tensor(obs["mask"], device=dev).bool()[None])
        a = int(d.logits.argmax(-1))
        return a, d.probs[0].reshape(GRID, GRID).cpu().numpy(), float(torch.sigmoid(v))

    def frame(rec, s, k):
        fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
        ax[0].imshow(rec["rgb"]); ax[0].set_title(f"seed {s}, pick {k + 1}: {rec['left']} cans left")
        ax[1].imshow(rec["depth"], cmap="viridis"); ax[1].set_title("top-down depth (network input)")
        ax[2].imshow(np.where(rec["mask"], rec["prob"], np.nan), cmap="magma")
        i, j = rec["cell"]
        ok = rec["reason"] == "ok"
        for a_, sc in ((ax[1], 2), (ax[2], 1)):                  # depth is 256 px, the grid 128 cells
            a_.plot(j * sc, i * sc, "+", color="lime" if ok else "red", ms=16, mew=2.5)
        ax[2].set_title(("OK" if ok else f"FAIL: {rec['reason']}") + f"   (V = {rec['V']:.2f})",
                        color="green" if ok else "red")
        for a_ in ax:
            a_.set_xticks([]); a_.set_yticks([])
        fig.tight_layout()
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return img

    n_ok, n_fail = 0, 0
    try:
        for s in list(split_seeds("val"))[:args.n]:
            if n_ok >= args.ok and n_fail >= args.fail:
                break
            obs, _ = env.reset(options={"scene_seed": s})
            recs, done = [], False
            while not done:
                a, prob, V = policy(obs)
                rec = {"rgb": dbg.rgb(env.data), "depth": obs["depth"].copy(), "mask": obs["mask"].astype(bool),
                       "prob": prob, "V": V, "left": int(env.dropper.active.sum())}
                obs, r, term, trunc, info = env.step(a)
                rec.update(cell=info["cell"], reason=info["reason"])
                recs.append(rec)
                done = term or trunc or r == 0                   # argmax repeats a failure on an unchanged scene
            cleared = info["remaining"] == 0
            if (cleared and n_ok >= args.ok) or (not cleared and n_fail >= args.fail):
                continue
            frames = [frame(rec, s, k) for k, rec in enumerate(recs)]
            name = f"{'cleared' if cleared else 'fail'}_seed{s}.gif"
            imgs = [Image.fromarray(f) for f in frames]
            imgs[0].save(out / name, save_all=True, append_images=imgs[1:], duration=[args.frame_ms] * (len(imgs) - 1) + [3 * args.frame_ms], loop=0)   # hold the last frame
            n_ok += cleared
            n_fail += not cleared
            print(f"saved {out / name}  ({info['picked']} picks, last reason {recs[-1]['reason']})", flush=True)
    finally:
        dbg.close()
        env.close()


if __name__ == "__main__":
    main()
