"""M8 piece 2: reachability of oracle-ok picks with multi-seed, multi-spin planning (kinematic only)."""
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    from cpick.config import load_config
    cfg = load_config(str(ROOT / "configs" / "scene.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    import numpy as np
    from cpick.envs.pick_env import PickEnv
    from cpick.policies.baselines import flattest_above_floor
    from cpick.seeds import split_seeds
    from cpick.sim.arm import Arm
    from cpick.sim.camera import Camera
    from cpick.sim.ik import ToolIK
    from cpick.sim.planner import PickPlanner
    from cpick.sim.scene_builder import build_scene_xml
    import glob
    import torch
    from cpick.models.picknet import PickNet, masked_dist
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(sorted(glob.glob(str(ROOT / "outputs" / "runs" / "1a_depth_s0_*")))[0])
    net = PickNet(pretrained=False).to(dev).eval()
    net.load_state_dict(torch.load(run / "ckpt" / "best.pt", map_location=dev)["net"])

    out = ROOT / "outputs" / "m8"
    out.mkdir(parents=True, exist_ok=True)
    env = PickEnv(cfg, split="train")                         # arm-free: scenes + oracle come from here
    m = mujoco.MjModel.from_xml_string(build_scene_xml(cfg, with_can=True, with_arm=True))
    arm = Arm(m, cfg)
    planner = PickPlanner(m, arm, ToolIK(m, arm), cfg["arm"]["pregrasp"], n_spin=6)
    ix, iy = cfg["bin"]["inner_size"]
    floor_z, radius = cfg["bin"]["floor_thickness"], cfg["suction"]["cup_radius"]
    rng = np.random.default_rng(0)
    armset = set(arm.geoms.tolist())

    def describe(hits):
        names = set()
        for g1, g2 in hits:
            a_g, s_g = (g1, g2) if g1 in armset else (g2, g1)
            names.add(f"{m.body(m.geom_bodyid[a_g]).name} -> {m.geom(s_g).name or m.body(m.geom_bodyid[s_g]).name}")
        return sorted(names)

    rows, shots = [], 0
    t0 = time.perf_counter()
    with Camera(m, cfg["debug_camera"]["name"], 640, 480) as dbg:
        for s in split_seeds("val"):
            obs, info = env.reset(options={"scene_seed": s})
            can_q = env.data.qpos[env.dropper.qa:env.dropper.qa + 7].copy()
            ok_cells = [(i, j) for i, j in zip(*np.nonzero(obs["mask"]))
                        if env.checker.check(env.data, env.P, env.depth, 2 * j, 2 * i, env.K,
                                             env.cam_pos, env.objects).ok]
            idx = rng.choice(len(ok_cells), size=min(10, len(ok_cells)), replace=False) if ok_cells else []
            picks = [("random_ok", ok_cells[k]) for k in idx]
            h = flattest_above_floor(env.P, env.depth, env.K, obs["mask"].astype(bool), floor_z, radius)
            if h is not None:
                picks.append(("heuristic", h))
            with torch.no_grad():
                lg, _ = net(torch.as_tensor(obs["depth"], device=dev)[None])
                ai = int(masked_dist(lg, torch.as_tensor(obs["mask"], device=dev).bool()[None]).logits.argmax(-1))
            picks.append(("policy", divmod(ai, 128)))
            for kind, (i, j) in picks:
                r = env.checker.check(env.data, env.P, env.depth, 2 * j, 2 * i, env.K, env.cam_pos, env.objects)
                if not r.ok:
                    continue                                   # heuristic miss: not a reach question
                p, a = r.point, r.approach
                res = planner.plan(p, a, can_q)
                row = {"seed": s, "pose": info["pose"], "kind": kind, "attempts": res["attempts"],
                       "tilt": float(np.degrees(np.arccos(np.clip(-a[2], -1, 1)))),
                       "wall": float(min(ix / 2 - abs(p[0]), iy / 2 - abs(p[1])))}
                if res["ok"]:
                    row.update(reason="ok", ik_seed=res["seed"], spin=res["spin"],
                               err_mm=res["err_mm"], err_deg=res["err_deg"])
                    if shots < 4:
                        planner._place(res["q_contact"], can_q)
                        plt.imsave(out / f"reach_seed{s}_{kind}.png", dbg.rgb(planner.probe))
                        shots += 1
                else:
                    row.update(reason=res["reason"], hit=describe(res["hits"]))
                rows.append(row)
    env.close()
    elapsed = time.perf_counter() - t0

    rate = lambda sub: sum(r["reason"] == "ok" for r in sub) / max(len(sub), 1)
    print(f"picks tested {len(rows)} in {elapsed:.0f}s; reachable {rate(rows):.1%}; "
          f"reasons {dict(Counter(r['reason'] for r in rows))}")
    for kind in ("random_ok", "heuristic", "policy"):
        t = [r["tilt"] for r in rows if r["kind"] == kind]
        if t:
            print(f"  {kind} tilt deg p25/p50/p75: {np.round(np.percentile(t, [25, 50, 75]), 1)}")
    by = defaultdict(list)
    for r in rows:
        by[("tilt", min(int(r["tilt"] // 20), 2))].append(r)
        by[("wall", 0 if r["wall"] < 0.03 else 1 if r["wall"] < 0.06 else 2)].append(r)
    labels = {("tilt", 0): "tilt 0-20", ("tilt", 1): "tilt 20-40", ("tilt", 2): "tilt 40-60",
              ("wall", 0): "wall <30mm", ("wall", 1): "wall 30-60mm", ("wall", 2): "wall >60mm"}
    for k in sorted(by):
        print(f"  {labels[k]:13s} n={len(by[k]):4d} reachable {rate(by[k]):.1%}")
    oks = [r for r in rows if r["reason"] == "ok"]
    if oks:
        print(f"  IK residual at contact: p95 {np.percentile([r['err_mm'] for r in oks], 95):.3f} mm, "
              f"{np.percentile([r['err_deg'] for r in oks], 95):.3f} deg")
        print(f"  winning IK seed: {dict(Counter(r['ik_seed'] for r in oks))}")
        print(f"  attempts to success p50/p90/max: "
              f"{np.percentile([r['attempts'] for r in oks], [50, 90, 100]).astype(int)}")
    print("  remaining collision pairs:", Counter(h for r in rows for h in r.get("hit", [])).most_common(8))


if __name__ == "__main__":
    main()