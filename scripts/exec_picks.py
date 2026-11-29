"""M8 piece 3: execute policy and heuristic picks with the UR5e (physics). Success rate, reasons, GIFs."""
import argparse
import glob
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def save_gif(frames, path, ms):
    from PIL import Image
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0, optimize=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50, help="val scenes")
    p.add_argument("--gifs", type=int, default=3, help="GIFs of successful policy picks")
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
    from cpick.sim.camera import Camera
    from cpick.sim.executor import PickExecutor
    from cpick.sim.ik import ToolIK
    from cpick.sim.planner import PickPlanner
    from cpick.sim.scene_builder import build_scene_xml

    out = ROOT / "outputs" / "m8" / "gif"
    out.mkdir(parents=True, exist_ok=True)
    env = PickEnv(cfg, split="train")                        # arm-free: scenes + ray check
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
    frame_ms = int(round(cfg["arm"]["exec"]["frame_every"] * m.opt.timestep * 1000))

    rows, gifs_ok, gif_fail = [], 0, False
    t0 = time.perf_counter()
    with Camera(m, cfg["debug_camera"]["name"], 480, 360) as dbg:
        for s in list(split_seeds("val"))[:args.n]:
            obs, info = env.reset(options={"scene_seed": s})
            can_q = env.data.qpos[env.dropper.qa:env.dropper.qa + 7].copy()
            with torch.no_grad():
                lg, _ = net(torch.as_tensor(obs["depth"], device=dev)[None])
                ai = int(masked_dist(lg, torch.as_tensor(obs["mask"], device=dev).bool()[None]).logits.argmax(-1))
            picks = [("policy", divmod(ai, 128)),
                     ("heuristic", flattest_above_floor(env.P, env.depth, env.K, obs["mask"].astype(bool),
                                                        floor_z, radius))]
            for kind, cell in picks:
                if cell is None:
                    continue
                i, j = cell
                r = env.checker.check(env.data, env.P, env.depth, 2 * j, 2 * i, env.K, env.cam_pos, env.objects)
                if not r.ok:
                    rows.append({"seed": s, "pose": info["pose"], "kind": kind, "reason": "ray_fail", "ok": False})
                    continue
                frames = []
                record = kind == "policy" and gifs_ok < args.gifs
                res = ex.execute(can_q, r.point, r.approach,
                                 on_frame=(lambda d: frames.append(dbg.rgb(d))) if record else None)
                if record and res["ok"]:
                    save_gif(frames, out / f"pick_{kind}_seed{s}.gif", frame_ms)
                    gifs_ok += 1
                if not res["ok"] and not gif_fail and not res["reason"].startswith("unreachable"):
                    frames = []                              # deterministic: re-run with recording
                    ex.execute(can_q, r.point, r.approach, on_frame=lambda d: frames.append(dbg.rgb(d)))
                    save_gif(frames, out / f"fail_{kind}_seed{s}_{res['reason']}.gif", frame_ms)
                    gif_fail = True
                rows.append({"seed": s, "pose": info["pose"], "kind": kind, **res})
                if "debug" in res:
                    print(f"    seed {s} {kind}: {res['debug']}")
    env.close()

    print(f"{len(rows)} picks in {time.perf_counter() - t0:.0f}s (GIFs in {out})")
    for kind in ("policy", "heuristic"):
        sub = [r for r in rows if r["kind"] == kind]
        tried = [r for r in sub if r["reason"] != "ray_fail"]
        ok = sum(r["ok"] for r in tried)
        print(f"  {kind:9s} ray-ok {len(tried)}/{len(sub)}; executed OK {ok}/{len(tried)} "
              f"({ok / max(len(tried), 1):.1%}); reasons {dict(Counter(r['reason'] for r in tried))}")
        for pose in sorted({r["pose"] for r in tried}):
            pt = [r for r in tried if r["pose"] == pose]
            print(f"      {pose:9s} {sum(r['ok'] for r in pt)}/{len(pt)}")
        ts = [r["t_conv_contact"] for r in tried if "t_conv_contact" in r]
        if ts:
            print(f"      settle at contact p50/max: {np.median(ts):.2f}/{max(ts):.2f} s")
        held = sum(r.get("held", False) for r in tried)
        rise = sum(r.get("rise_ok", False) for r in tried)
        rot = [r["can_rot_deg"] for r in tried if "can_rot_deg" in r]
        print(f"      held {held}/{len(tried)}  rise>=8cm {rise}/{len(tried)}"
              + (f"  can rotation p50/max {np.median(rot):.0f}/{max(rot):.0f} deg" if rot else ""))


if __name__ == "__main__":
    main()