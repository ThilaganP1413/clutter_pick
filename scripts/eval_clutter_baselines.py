"""M9 piece 3a: clutter baselines on whole 6-can scenes (ClutterPickEnv), saved to JSON.
Per scene: cleared (bin empty), picks, steps. Deterministic policies (heuristic) on an unchanged scene repeat the
same failing pick, so one failure means stuck: the episode is stopped there and counted as the cap being hit."""
import argparse
import json
import math
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def git_state():
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"commit": run("rev-parse", "--short", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--n", type=int, default=20, help="number of scenes from the split")
    p.add_argument("--policies", default="heuristic,heuristic_v2,random")
    p.add_argument("--ckpt", default=None, help="PPO checkpoint for the 'ppo' policy (argmax picks)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    net = None
    if "ppo" in args.policies.split(","):                       # torch + CUDA before MuJoCo/EGL (as train_clutter.py);
        import torch                                             # the reverse order segfaults on train4060
        from cpick.models.picknet import PickNet
        from cpick.rl.ppo import act
        net = PickNet().to(args.device).eval()
        net.load_state_dict(torch.load(args.ckpt, map_location=args.device)["net"])

    from cpick.config import load_config
    cfg = load_config(str(ROOT / "configs" / "scene.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    import numpy as np
    from cpick.envs.clutter_env import GRID, ClutterPickEnv
    from cpick.policies.baselines import flattest_above_floor, flattest_above_floor_v2, random_in_mask
    from cpick.seeds import split_seeds

    out = ROOT / "outputs" / "m9"
    out.mkdir(parents=True, exist_ok=True)
    env = ClutterPickEnv(cfg, split=args.split)
    seeds = list(split_seeds(args.split))[:args.n]
    floor_z, radius = cfg["bin"]["floor_thickness"], cfg["suction"]["cup_radius"]

    def heuristic(obs, rng):
        ij = flattest_above_floor(env.P, env.depth, env.K, obs["mask"].astype(bool), floor_z, radius)
        return None if ij is None else ij[0] * GRID + ij[1]

    def heuristic_v2(obs, rng):
        ij = flattest_above_floor_v2(env.P, env.depth, env.K, obs["mask"].astype(bool), floor_z, radius,
                                     max_dev=cfg["suction"]["max_spread"])
        return None if ij is None else ij[0] * GRID + ij[1]

    def random(obs, rng):
        i, j = random_in_mask(obs["mask"].astype(bool), rng)
        return int(i) * GRID + int(j)

    policies = {"heuristic": (heuristic, True), "heuristic_v2": (heuristic_v2, True), "random": (random, False)}
    if net is not None:
        @torch.no_grad()
        def ppo(obs, rng):
            return act(net, obs["depth"], obs["mask"], args.device, greedy=True)[0]
        policies["ppo"] = (ppo, True)
    report = {"split": args.split, "n_scenes": len(seeds), "n_cans": env.n, "git": git_state(), "policies": {}}
    for name in args.policies.split(","):
        policy, deterministic = policies[name]
        rng = np.random.default_rng(0)
        rows, reasons, by_remaining = [], Counter(), Counter()
        t0 = time.perf_counter()
        for s in seeds:
            obs, info = env.reset(options={"scene_seed": s})
            done, stuck, none = False, False, False
            while not done:
                remaining = int(env.dropper.active.sum())
                a = policy(obs, rng)
                if a is None:                                    # heuristic found no candidate: give up
                    none = True
                    break
                obs, r, term, trunc, info = env.step(a)
                reasons[info["reason"]] += 1
                by_remaining[(remaining, bool(r))] += 1
                done = term or trunc
                if deterministic and r == 0 and not done:        # unchanged scene -> same pick forever
                    stuck = True
                    break
            rows.append({"seed": s, "cleared": int(env.dropper.active.sum()) == 0, "picks": env.picked,
                         "steps": env.t, "stuck": stuck, "no_candidate": none})
        k = sum(r["cleared"] for r in rows)
        lo, hi = wilson(k, len(rows))
        steps = sum(r["steps"] for r in rows)
        picks = sum(r["picks"] for r in rows)
        step_rate = {n: by_remaining[(n, True)] / max(by_remaining[(n, True)] + by_remaining[(n, False)], 1)
                     for n in range(env.n, 0, -1)}
        res = {"clear_rate": k / len(rows), "clear_ci95": [lo, hi], "mean_picks": picks / len(rows),
               "pick_success_per_step": picks / max(steps, 1), "stuck_scenes": sum(r["stuck"] for r in rows),
               "no_candidate_scenes": sum(r["no_candidate"] for r in rows), "reasons": dict(reasons),
               "step_success_by_cans_left": step_rate, "wall_s": time.perf_counter() - t0, "scenes": rows}
        if name == "ppo":
            res["ckpt"] = str(Path(args.ckpt).resolve())
        report["policies"][name] = res
        print(f"{name:9s}: cleared {k}/{len(rows)} = {k / len(rows):.1%} [{lo:.1%}, {hi:.1%}], mean picks "
              f"{picks / len(rows):.2f}/{env.n}, success per step {picks / max(steps, 1):.1%}, "
              f"stuck {res['stuck_scenes']}, no candidate {res['no_candidate_scenes']}, {res['wall_s']:.0f}s")
        print(f"           step success by cans left {({n: round(v, 2) for n, v in step_rate.items()})}")
        print(f"           reasons {dict(reasons)}")
    env.close()
    path = out / f"clutter_baselines_{args.split}.json"
    if path.exists():                                            # keep results of policies not re-run
        old = json.loads(path.read_text())
        report["policies"] = {**old.get("policies", {}), **report["policies"]}
    path.write_text(json.dumps(report, indent=1, default=float))
    print(f"saved {path} (git {report['git']})")


if __name__ == "__main__":
    main()
