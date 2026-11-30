"""M8 piece 4: ray check vs arm execution on val scenes. Confusion matrix over reachable picks."""
import argparse
import glob
import json
import math
import os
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100, help="val scenes")
    p.add_argument("--k", type=int, default=3, help="random ray-ok and ray-fail cells per scene")
    p.add_argument("--run", default=str(ROOT / "outputs" / "runs" / "1a_depth_s0_*"))
    args = p.parse_args()

    from cpick.config import load_config
    cfg = load_config(str(ROOT / "configs" / "scene.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    import mujoco
    import numpy as np
    import torch
    from cpick.envs.pick_env import PickEnv
    from cpick.models.picknet import PickNet, masked_dist
    from cpick.policies.baselines import flattest_above_floor
    from cpick.seeds import split_seeds
    from cpick.sim.arm import Arm
    from cpick.sim.executor import PickExecutor
    from cpick.sim.ik import ToolIK
    from cpick.sim.planner import PickPlanner
    from cpick.sim.scene_builder import build_scene_xml

    env = PickEnv(cfg, split="train")
    m = mujoco.MjModel.from_xml_string(build_scene_xml(cfg, with_can=True, with_arm=True))
    arm = Arm(m, cfg)
    ik = ToolIK(m, arm)
    planner = PickPlanner(m, arm, ik, cfg["arm"]["pregrasp"], n_spin=6)
    ex = PickExecutor(m, arm, ik, planner, cfg)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(sorted(glob.glob(args.run))[0])
    net = PickNet(pretrained=False).to(dev).eval()
    net.load_state_dict(torch.load(run / "ckpt" / "best.pt", map_location=dev)["net"])
    floor_z, radius = cfg["bin"]["floor_thickness"], cfg["suction"]["cup_radius"]
    rng = np.random.default_rng(0)
    on_object_fail = ("not_planar", "ring_miss")

    rows = []
    t0 = time.perf_counter()
    for s in list(split_seeds("val"))[:args.n]:
        obs, info = env.reset(options={"scene_seed": s})
        can_q = env.data.qpos[env.dropper.qa:env.dropper.qa + 7].copy()
        check = lambda i, j: env.checker.check(env.data, env.P, env.depth, 2 * j, 2 * i, env.K,
                                               env.cam_pos, env.objects)
        oks, fails = [], []
        for i, j in zip(*np.nonzero(obs["mask"])):
            r = check(i, j)
            if r.ok:
                oks.append((i, j))
            elif r.reason in on_object_fail:
                fails.append((i, j))
        with torch.no_grad():
            lg, _ = net(torch.as_tensor(obs["depth"], device=dev)[None])
            ai = int(masked_dist(lg, torch.as_tensor(obs["mask"], device=dev).bool()[None]).logits.argmax(-1))
        picks = [("policy", divmod(ai, 128))]
        h = flattest_above_floor(env.P, env.depth, env.K, obs["mask"].astype(bool), floor_z, radius)
        if h is not None:
            picks.append(("heuristic", h))
        for name, pool in (("random_ok", oks), ("random_fail", fails)):
            for k in rng.choice(len(pool), size=min(args.k, len(pool)), replace=False) if pool else []:
                picks.append((name, pool[k]))
        for kind, (i, j) in picks:
            r = check(i, j)
            row = {"seed": s, "pose": info["pose"], "kind": kind, "ray_ok": bool(r.ok), "ray_reason": r.reason}
            if r.approach is None:                                 # no normal: nothing to execute
                row.update(exec_ok=False, reason="no_approach", reachable=False)
            else:
                res = ex.execute(can_q, r.point, r.approach)
                row.update(exec_ok=bool(res["ok"]), reason=res["reason"],
                           reachable=not res["reason"].startswith("unreachable"),
                           can_rot_deg=res.get("can_rot_deg"), rise_ok=res.get("rise_ok"),
                           hits=res.get("hits", []))
            rows.append(row)
    env.close()

    reach = [r for r in rows if r["reachable"]]
    tp = sum(r["ray_ok"] and r["exec_ok"] for r in reach)
    fp = sum(r["ray_ok"] and not r["exec_ok"] for r in reach)
    fn = sum((not r["ray_ok"]) and r["exec_ok"] for r in reach)
    tn = sum((not r["ray_ok"]) and (not r["exec_ok"]) for r in reach)
    fmt = lambda k, n: f"{k}/{n} = {k / max(n, 1):.1%} [{wilson(k, n)[0]:.1%}, {wilson(k, n)[1]:.1%}]"
    print(f"{len(rows)} picks over {args.n} scenes in {time.perf_counter() - t0:.0f}s; "
          f"reachable {len(reach)}/{len(rows)}")
    print("confusion over reachable picks (rows: ray check, cols: arm)")
    print(f"               arm OK   arm FAIL\n   ray OK     {tp:7d}  {fp:8d}\n   ray FAIL   {fn:7d}  {tn:8d}")
    print(f"agreement {fmt(tp + tn, len(reach))}")
    print(f"precision P(arm OK | ray OK)   {fmt(tp, tp + fp)}")
    print(f"NPV       P(arm FAIL | ray FAIL) {fmt(tn, tn + fn)}")
    for reason in on_object_fail:
        sub = [r for r in reach if r["ray_reason"] == reason]
        print(f"  ray {reason:10s}: arm OK {sum(r['exec_ok'] for r in sub)}/{len(sub)}")
    print("arm failure reasons when ray OK:", dict(Counter(r["reason"] for r in reach if r["ray_ok"] and not r["exec_ok"])))
    for kind in ("policy", "heuristic", "random_ok", "random_fail"):
        sub = [r for r in rows if r["kind"] == kind]
        if sub:
            rot = [r["can_rot_deg"] for r in sub if r.get("exec_ok") and r.get("can_rot_deg") is not None]
            print(f"  {kind:11s} n={len(sub):3d} ray OK {sum(r['ray_ok'] for r in sub):3d}  "
                  f"reachable {sum(r['reachable'] for r in sub):3d}  arm OK {sum(r['exec_ok'] for r in sub):3d}"
                  + (f"  rot p50 {np.median(rot):.0f} deg" if rot else ""))
    print("collision pairs (ray OK, arm FAIL):",
        Counter(h for r in reach if r["ray_ok"] and not r["exec_ok"] for h in r.get("hits", [])).most_common(8))

    out = ROOT / "outputs" / "m8"
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement_val.json").write_text(json.dumps(
        {"n_scenes": args.n, "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, "rows": rows},
        indent=1, default=float))


if __name__ == "__main__":
    main()