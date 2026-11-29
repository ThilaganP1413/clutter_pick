"""UR5e handle: joint/actuator indices, home pose, and which geoms belong to the arm. No torch."""
import mujoco
import numpy as np

JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


class Arm:
    def __init__(self, model, cfg):
        jids = [model.joint(n).id for n in JOINTS]
        self.jids = np.array(jids)
        self.qadr = model.jnt_qposadr[jids].copy()
        self.dadr = model.jnt_dofadr[jids].copy()
        joint_act = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)
                     if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
        self.act = np.array([joint_act[j] for j in jids])
        self.home = np.asarray(cfg["arm"]["home_q"], float)
        mount = model.body("ur5e_mount").id
        self.geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == mount)

    def set_home(self, data):
        """Place AND hold: position actuators target the same pose, so the arm stays put while the can settles."""
        data.qpos[self.qadr] = self.home
        data.qvel[self.dadr] = 0.0
        data.ctrl[self.act] = self.home

    def scene_contacts(self, data, allowed=()):
        """Contacts between arm/tool geoms and anything else, minus explicitly allowed geom pairs."""
        arm = set(self.geoms.tolist())
        hits = []
        for i in range(data.ncon):
            g1, g2 = data.contact[i].geom1, data.contact[i].geom2
            if (g1 in arm) != (g2 in arm) and frozenset((g1, g2)) not in allowed:
                hits.append((g1, g2))
        return hits