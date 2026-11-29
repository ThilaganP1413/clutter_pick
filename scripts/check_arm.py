"""M8 piece 1: UR5e loads, stays out of top_cam, and holds still while executing on a copied scene."""
import os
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
    from cpick.seeds import split_seeds
    from cpick.sim.arm import Arm
    from cpick.sim.camera import Camera
    from cpick.sim.reset import CanDropper
    from cpick.sim.scene_builder import build_scene_xml

    out = ROOT / "outputs" / "m8"
    out.mkdir(parents=True, exist_ok=True)
    build = lambda arm: mujoco.MjModel.from_xml_string(build_scene_xml(cfg, with_can=True, with_arm=arm))
    m1, m0 = build(True), build(False)
    d1, d0 = mujoco.MjData(m1), mujoco.MjData(m0)
    arm = Arm(m1, cfg)
    drop0 = CanDropper(m0, d0, cfg)                          # scenes come from the arm-free model only
    can_qa1 = m1.jnt_qposadr[m1.joint("can_free").id]
    can_b1 = m1.body("can").id
    integ = lambda m: mujoco.mjtIntegrator(m.opt.integrator).name
    print(f"[0] nq {m1.nq} (no arm {m0.nq}), nu {m1.nu}, arm geoms {len(arm.geoms)}; "
          f"integrator arm model {integ(m1)}, scene model {integ(m0)}")
    c = cfg["camera"]
    hold = int(round(1.0 / m1.opt.timestep))

    arm_px, arm_drift, can_drift = 0, [], []
    with Camera(m1, c["name"], c["width"], c["height_px"]) as cam1, \
         Camera(m1, cfg["debug_camera"]["name"], 640, 480) as dbg:
        for k, s in enumerate(list(split_seeds("val"))[:20]):
            drop0.reset(s)
            mujoco.mj_resetData(m1, d1)
            arm.set_home(d1)
            d1.qpos[can_qa1:can_qa1 + 7] = d0.qpos[drop0.qa:drop0.qa + 7]
            mujoco.mj_forward(m1, d1)
            arm_px += int(np.isin(cam1.segmentation(d1), arm.geoms).sum())
            if k < 3:
                plt.imsave(out / f"arm_home_seed{s}.png", dbg.rgb(d1))
            c0 = d1.xipos[can_b1].copy()
            for _ in range(hold):
                mujoco.mj_step(m1, d1)
            arm_drift.append(np.abs(d1.qpos[arm.qadr] - arm.home).max())
            can_drift.append(np.linalg.norm(d1.xipos[can_b1] - c0))

    print(f"[1] arm pixels in top_cam segmentation over 20 scenes: {arm_px}")
    print(f"[2] arm drift after 1 s hold: max {max(arm_drift):.2e} rad")
    print(f"[3] can drift after 1 s in the arm model (copied scene): max {max(can_drift) * 1e3:.3f} mm")
    ok = arm_px == 0 and max(arm_drift) < 1e-4 and max(can_drift) < 1e-3
    print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED ")


if __name__ == "__main__":
    main()