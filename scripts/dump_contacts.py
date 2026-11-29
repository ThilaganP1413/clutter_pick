"""List every contact at the arm's home pose. Any arm<->arm pair is a self-collision to explain."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    from cpick.config import load_config
    cfg = load_config(str(ROOT / "configs" / "scene.yaml"))
    if cfg["render"]["gl_backend"]:
        os.environ.setdefault("MUJOCO_GL", cfg["render"]["gl_backend"])
    import mujoco
    from cpick.sim.arm import Arm
    from cpick.sim.scene_builder import build_scene_xml

    m = mujoco.MjModel.from_xml_string(build_scene_xml(cfg, with_can=True, with_arm=True))
    d = mujoco.MjData(m)
    arm = Arm(m, cfg)
    arm.set_home(d)
    mujoco.mj_forward(m, d)
    armset = set(arm.geoms.tolist())
    name = lambda g: f"{m.body(m.geom_bodyid[g]).name}/{m.geom(g).name or g}"
    for i in range(d.ncon):
        c = d.contact[i]
        both_arm = c.geom1 in armset and c.geom2 in armset
        tag = "ARM-ARM" if both_arm else "       "
        print(f"{tag} {name(c.geom1):35s} <-> {name(c.geom2):35s} dist {c.dist * 1e3:7.2f} mm")
    print(f"ncon {d.ncon}")


if __name__ == "__main__":
    main()