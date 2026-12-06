"""M9: GIFs of the UR5e clearing 6-can scenes with a PPO checkpoint (argmax picks).
Scenes and the ray check live in the arm-free ClutterPickEnv (what the policy was trained and scored on); every pick
the ray check accepts is also executed with physics in an arm model holding the same cans (swing, approach, suction,
lift, hold). The env then removes the can as in training, whatever the arm did, and the arm result is only reported:
arm OK vs ray OK is the "ray-ok != liftable" watch-item. One GIF per scene in outputs/m9/gif_arm/."""
import argparse
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--scenes", type=int, default=3, help="val scenes to record")
    p.add_argument("--first", type=int, default=0, help="index of the first val scene")
    p.add_argument("--size", default="480x360", help="GIF frame size WxH")
    p.add_argument("--stride", type=int, default=2, help="keep every k-th sim frame (frame_every x k sim steps)")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    import torch                                                 # torch + CUDA before MuJoCo/EGL (segfaults otherwise)
    from cpick.models.picknet import PickNet
    from cpick.rl.ppo import act
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = PickNet().to(dev).eval()
    net.load_state_dict(torch.load(args.ckpt, map_location=dev)["net"])

    from cpick.config import load_config
    cfg = load_config(str(ROOT / "configs" / "scene.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw
    from cpick.envs.clutter_env import GRID, ClutterPickEnv
    from cpick.seeds import split_seeds
    from cpick.sim.arm import Arm
    from cpick.sim.camera import Camera
    from cpick.sim.executor import PickExecutor
    from cpick.sim.ik import ToolIK
    from cpick.sim.planner import PickPlanner
    from cpick.sim.reset import ClutterDropper
    from cpick.sim.scene_builder import build_scene_xml

    out = ROOT / "outputs" / "m9" / "gif_arm"
    out.mkdir(parents=True, exist_ok=True)
    env = ClutterPickEnv(cfg, split="val")
    m = mujoco.MjModel.from_xml_string(build_scene_xml(cfg, with_arm=True, n_cans=env.n))
    parker = ClutterDropper(m, mujoco.MjData(m), cfg)            # mirrors which cans are parked (model flags)
    cans = [f"can_{k}" for k in range(env.n)]
    arm = Arm(m, cfg)
    ik = ToolIK(m, arm)
    planner = PickPlanner(m, arm, ik, cfg["arm"]["pregrasp"], n_spin=6, cans=cans)
    ex = PickExecutor(m, arm, ik, planner, cfg, cans=cans)
    W, H = map(int, args.size.split("x"))
    frame_ms = int(round(cfg["arm"]["exec"]["frame_every"] * args.stride * m.opt.timestep * 1000))

    def label(img, text, color):
        im = Image.fromarray(img)
        ImageDraw.Draw(im).rectangle([0, 0, W, 22], fill=(0, 0, 0))
        ImageDraw.Draw(im).text((6, 5), text, fill=color)
        return im

    tally = Counter()
    seeds = list(split_seeds("val"))[args.first:args.first + args.scenes]
    try:
        with Camera(m, cfg["debug_camera"]["name"], W, H) as dbg:
            for s in seeds:
                obs, _ = env.reset(options={"scene_seed": s})
                gif, durations, done, k = [], [], False, 0
                while not done:
                    k += 1
                    left = int(env.dropper.active.sum())
                    for c in range(env.n):                       # arm model: same active / parked cans
                        parker._unpark(c) if env.dropper.active[c] else parker.park(c)
                    a = act(net, obs["depth"], obs["mask"], dev, greedy=True)[0]
                    i, j = divmod(a, GRID)
                    r = env.checker.check(env.data, env.P, env.depth, 2 * j, 2 * i, env.K, env.cam_pos, env.objects)
                    head = f"seed {s}  pick {k}  ({left} cans left)"
                    if r.ok:
                        frames = []
                        res = ex.execute(env.dropper.can_qpos(), r.point, r.approach, target=env.geom_to_can[r.geom],
                                         on_frame=lambda d: frames.append(dbg.rgb(d)))
                        tally["arm_ok" if res["ok"] else f"arm_{res['reason']}"] += 1
                        txt, col = (f"{head}: arm OK", (80, 255, 80)) if res["ok"] else \
                            (f"{head}: ray OK, arm FAIL {res['reason']}", (255, 200, 0))
                        frames = frames[::args.stride] or [dbg.rgb(ex.d)]
                        gif += [label(f, txt, col) for f in frames]
                        durations += [frame_ms] * (len(frames) - 1) + [800]
                    else:                                        # ray check failed: show the arm at home
                        tally[f"ray_{r.reason}"] += 1
                        mujoco.mj_resetData(m, ex.d)
                        arm.set_home(ex.d)
                        for qa, q7 in zip(ex.cans_qa, env.dropper.can_qpos()):
                            ex.d.qpos[qa:qa + 7] = q7
                        mujoco.mj_forward(m, ex.d)
                        gif.append(label(dbg.rgb(ex.d), f"{head}: policy FAIL {r.reason}", (255, 80, 80)))
                        durations.append(2000)
                    obs, rew, term, trunc, info = env.step(a)
                    done = term or trunc or rew == 0             # argmax repeats a failure on an unchanged scene
                durations[-1] = 2500                             # hold the last frame
                tag = "cleared" if info["remaining"] == 0 else "fail"
                path = out / f"{tag}_seed{s}.gif"
                gif[0].save(path, save_all=True, append_images=gif[1:], duration=durations, loop=0, optimize=True)
                print(f"saved {path}  ({info['picked']} picks, {len(gif)} frames, "
                      f"{path.stat().st_size / 1e6:.1f} MB)", flush=True)
    finally:
        env.close()
    print(f"pick outcomes: {dict(tally)}")


if __name__ == "__main__":
    main()
