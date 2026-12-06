"""M9: PPO with gamma = 0 (contextual bandit) on 6-can clutter. Each pick is one bandit sample: adv = r - V, so
cpick/rl/ppo.py is reused unchanged. The env keeps its scene across picks (cleared cans removed) and starts a new
scene only when the bin is empty or the 2N-step cap is hit, so training sees 6..1-can states.
Val eval is per whole scene with argmax picks; argmax on an unchanged scene repeats a failure, so the first failure
ends the scene (same rule as eval_clutter_baselines.py). Refuses a dirty tree unless --allow-dirty."""
import argparse
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def git_state():
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"commit": run("rev-parse", "--short", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


@torch.no_grad()
def evaluate(net, env, seeds, device):
    """Whole-scene argmax eval: clear rate, mean picks, step success, stuck scenes."""
    from cpick.rl.ppo import act
    cleared, picks, steps, stuck = 0, 0, 0, 0
    for s in seeds:
        obs, _ = env.reset(options={"scene_seed": s})
        done = False
        while not done:
            a, *_ = act(net, obs["depth"], obs["mask"], device, greedy=True)
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            if r == 0 and not done:
                stuck += 1
                break
        cleared += int(env.dropper.active.sum()) == 0
        picks += env.picked
        steps += env.t
    n = len(seeds)
    return {"clear_rate": cleared / n, "mean_picks": picks / n, "step_success": picks / max(steps, 1),
            "stuck": stuck / n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "scene.yaml"))
    p.add_argument("--name", default="m9_clutter_g0")
    p.add_argument("--seed", type=int, default=0, help="training seed (torch + scene-draw RNG)")
    p.add_argument("--steps", type=int, default=None, help="override rl.total_steps (smoke tests)")
    p.add_argument("--eval-every", type=int, default=None, help="override rl.eval_every")
    p.add_argument("--eval-scenes", type=int, default=20, help="val scenes per eval (whole 6-can scenes)")
    p.add_argument("--device", default=None, help="override rl.device (e.g. cpu on thinkpad)")
    p.add_argument("--init", default=None, help="optional checkpoint to start from (e.g. the M7 best.pt)")
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args()

    git = git_state()
    if git["dirty"] and not args.allow_dirty:
        raise SystemExit("working tree is dirty: commit first (or --allow-dirty for local experiments)")

    from cpick.config import load_config
    cfg = load_config(args.config)
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    from torch.utils.tensorboard import SummaryWriter
    from cpick.envs.clutter_env import ClutterPickEnv
    from cpick.models.picknet import PickNet
    from cpick.rl.ppo import Rollout, act, ppo_update
    from cpick.seeds import split_seeds

    rl = cfg["rl"]
    total, dev = args.steps or rl["total_steps"], args.device or rl["device"]
    eval_every = args.eval_every or rl["eval_every"]
    run = ROOT / "outputs" / "runs" / f"{args.name}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    (run / "ckpt").mkdir(parents=True)
    shutil.copy(args.config, run / "config.yaml")
    (run / "meta.json").write_text(json.dumps({"git": git, "seed": args.seed, "total_steps": total, "gamma": 0,
                                               "init": args.init, "eval_scenes": args.eval_scenes}, indent=1))
    print(f"run dir {run}  (device {dev}, git {git})")

    torch.manual_seed(args.seed)
    env = ClutterPickEnv(cfg, split="train")
    eval_env = ClutterPickEnv(cfg, split="val")              # separate env: eval never disturbs the training scene
    val_seeds = list(split_seeds("val"))[:args.eval_scenes]
    net = PickNet().to(dev).eval()                           # BN frozen (see M7 piece 3)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev)["net"])
    opt = torch.optim.Adam(net.parameters(), lr=rl["lr"])
    tb = SummaryWriter(str(run / "tb"))
    obs, info = env.reset(seed=args.seed)
    buf = Rollout(rl["rollout"], *obs["depth"].shape, obs["mask"].shape[0], dev)
    step, next_eval, best, n_upd = 0, 0, (-1.0, -1.0), 0
    scenes_done, scenes_cleared = 0, 0
    try:
        while True:
            if step >= next_eval:
                t_ev = time.perf_counter()
                ev = evaluate(net, eval_env, val_seeds, dev)
                for k, v in ev.items():
                    tb.add_scalar(f"val/{k}", v, step)
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "val": ev},
                           run / "ckpt" / "last.pt")
                tag = ""
                key = (ev["mean_picks"], ev["clear_rate"])        # mean picks is less noisy than clear rate
                if step > 0 and key > best:
                    best = key
                    torch.save({"net": net.state_dict(), "step": step, "val": ev}, run / "ckpt" / "best.pt")
                    tag = "  * best"
                print(f"[eval {step:6d}] cleared {ev['clear_rate']:.0%}  picks {ev['mean_picks']:.2f}/{env.n}  "
                      f"step succ {ev['step_success']:.1%}  stuck {ev['stuck']:.0%}  "
                      f"({time.perf_counter() - t_ev:.1f}s){tag}")
                next_eval += eval_every
            if step >= total:
                break

            buf.reset()
            reasons, left_n, left_w = Counter(), Counter(), Counter()
            t0 = time.perf_counter()
            for _ in range(rl["rollout"]):
                left = int(env.dropper.active.sum())
                a, logp, v, d, m = act(net, obs["depth"], obs["mask"], dev)
                obs, r, term, trunc, si = env.step(a)
                buf.add(d, m, a, logp, v, r)                  # gamma = 0: each pick is its own sample
                reasons[si["reason"]] += 1
                left_n[left] += 1
                left_w[left] += r == rl["reward_success"]
                if term or trunc:
                    scenes_done += 1
                    scenes_cleared += term
                    obs, info = env.reset()
            t1 = time.perf_counter()
            st = ppo_update(net, opt, buf, rl)
            t2 = time.perf_counter()
            step += rl["rollout"]
            n_upd += 1

            tb.add_scalar("train/success", buf.reward.mean().item(), step)
            tb.add_scalar("train/V", buf.value.mean().item(), step)
            if scenes_done:
                tb.add_scalar("train/scene_clear_rate", scenes_cleared / scenes_done, step)
            for n_left in left_n:
                tb.add_scalar(f"train_left/{n_left}", left_w[n_left] / left_n[n_left], step)
            for k, c in reasons.items():
                tb.add_scalar(f"train_reason/{k}", c / rl["rollout"], step)
            for k in ("pg", "vf", "ent", "kl", "stop_kl", "grad_norm", "clipfrac", "minibatches", "first_ratio_dev"):
                if k in st:
                    tb.add_scalar(f"ppo/{k}", st[k], step)
            sps = rl["rollout"] / (t2 - t0)
            tb.add_scalar("time/steps_per_s", sps, step)
            tb.add_scalar("time/rollout_s", t1 - t0, step)
            tb.add_scalar("time/update_s", t2 - t1, step)
            print(f"step {step:6d}  succ {buf.reward.mean().item():5.1%}  ent {st['ent']:.2f}  "
                  f"V {buf.value.mean().item():.3f}  mb {st['minibatches']:2d}  stop_kl {st.get('stop_kl', 0):.3f}  "
                  f"ratio0 {st.get('first_ratio_dev', 0):.1e}  rollout {t1 - t0:.0f}s update {t2 - t1:.0f}s  "
                  f"{sps:5.2f} steps/s", flush=True)
    finally:
        tb.close()
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
