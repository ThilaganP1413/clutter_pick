"""Which UR5e joint drifts at home, is it an offset or an oscillation, and does implicitfast change it?"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    from cpick.config import load_config
    cfg = load_config(str(ROOT / "configs" / "scene.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    import mujoco
    import numpy as np
    from cpick.sim.arm import JOINTS, Arm
    from cpick.sim.scene_builder import build_scene_xml

    xml = build_scene_xml(cfg, with_can=True, with_arm=True)
    for integ in ("euler", "implicitfast"):
        m = mujoco.MjModel.from_xml_string(xml)
        if integ == "implicitfast":
            m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        d = mujoco.MjData(m)
        arm = Arm(m, cfg)
        arm.set_home(d)
        mujoco.mj_forward(m, d)
        n = int(round(2.0 / m.opt.timestep))
        err = np.zeros((n, 6))
        vel = np.zeros((n, 6))
        for k in range(n):
            mujoco.mj_step(m, d)
            err[k] = d.qpos[arm.qadr] - arm.home
            vel[k] = d.qvel[arm.dadr]
        last = slice(n // 2, n)                                  # second half: steady state
        print(f"--- {integ}")
        for j, name in enumerate(JOINTS):
            e = err[last, j]
            print(f"  {name:20s} final err {e[-1]:+.2e}  steady mean {e.mean():+.2e}  "
                  f"steady p2p {np.ptp(e):.2e}  max|qvel| {np.abs(vel[last, j]).max():.2e}")


if __name__ == "__main__":
    main()