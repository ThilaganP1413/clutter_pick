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
        self._set = set(self.geoms.tolist())

    def set_home(self, data):
        """Place AND hold: position actuators target the same pose, so the arm stays put."""
        data.qpos[self.qadr] = self.home
        data.qvel[self.dadr] = 0.0
        data.ctrl[self.act] = self.home

    def scene_contacts(self, data, allowed=(), max_dist=0.0):
        """Arm/tool-vs-scene contacts that actually touch (dist <= max_dist), minus allowed geom pairs.
        The cup has a contact margin for adhesion, so near-misses are reported by MuJoCo; ignore them."""
        hits = []
        for i in range(data.ncon):
            c = data.contact[i]
            if c.dist > max_dist:
                continue
            g1, g2 = c.geom1, c.geom2
            if (g1 in self._set) != (g2 in self._set) and frozenset((g1, g2)) not in allowed:
                hits.append((g1, g2))
        return hits