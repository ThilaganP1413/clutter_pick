"""Compose the bin-scene MJCF from a config dict.

Plain XML composition (not MjSpec) on purpose: it is stable across MuJoCo
versions and the generated file can be dumped and inspected.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _v(values):
    return " ".join(f"{float(x):.6g}" for x in values)


def _look_at_xyaxes(pos, target, up=(0.0, 0.0, 1.0)):
    """MuJoCo camera axes: x right, y up, looking along -z."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(-f, x)
    return np.concatenate([x, y])


def _add_ur5e(root, world, cfg):
    """Merge Menagerie's ur5e.xml plus a suction tool. Keeps default/asset/worldbody/actuator; drops its
    compiler, option (integrator) and keyframe so the scene physics stays exactly what M2-M7 validated."""
    a = cfg["arm"]
    root.find("option").set("integrator", "implicitfast")   # arm model only: UR5e servos are tuned for it;
    path = ROOT / a["mjcf"]
    ur = ET.parse(path).getroot()
    meshdir = path.parent / ur.find("compiler").get("meshdir", "")
    idx = list(root).index(world)
    for sec in ("default", "asset"):                       # inserted before <worldbody>
        for el in ur.findall(sec):
            if sec == "asset":
                for item in el:
                    if item.get("file"):
                        item.set("file", str(meshdir / item.get("file")))
            root.insert(idx, el)
            idx += 1
    yaw = np.radians(a["base_yaw_deg"])
    mount = ET.SubElement(world, "body", name="ur5e_mount", pos=_v(a["base_pos"]),
                          quat=_v([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    for el in ur.find("worldbody"):
        if el.tag != "light":                              # keep the scene's lighting unchanged
            mount.append(el)
    for el in ur.findall("actuator"):
        root.append(el)

    # Suction tool on the flange: shaft + cup; tcp site at the cup face, +z = approach direction.
    t, s, cup_r = a["tool"], a["suction"], cfg["suction"]["cup_radius"]
    w3 = next(b for b in mount.iter("body") if b.get("name") == "wrist_3_link")
    site = next(si for si in w3.iter("site") if si.get("name") == "attachment_site")
    tool = ET.SubElement(w3, "body", name="tool", childclass="main",          # escape Menagerie's childclass
                         pos=site.get("pos", "0 0 0"), quat=site.get("quat", "1 0 0 0"))
    shaft = t["length"] - t["cup_len"]
    ET.SubElement(tool, "geom", name="tool_shaft", type="cylinder", group="2", mass="0.2",
                  size=_v([t["shaft_radius"], shaft / 2]), pos=_v([0, 0, shaft / 2]), rgba="0.6 0.6 0.6 1")
    ET.SubElement(tool, "geom", name="cup", type="cylinder", group="2", mass="0.02",
                  size=_v([cup_r, t["cup_len"] / 2]), pos=_v([0, 0, shaft + t["cup_len"] / 2]),
                  margin=str(s["margin"]), gap=str(s["margin"]), rgba="0.1 0.1 0.1 1")
    ET.SubElement(tool, "site", name="tcp", pos=_v([0, 0, t["length"]]))
    act = ET.SubElement(root, "actuator")
    ET.SubElement(act, "adhesion", name="suction", body="tool", ctrlrange="0 1", gain=str(s["force"]))
    
    # MuJoCo skips parent-child contacts (tool vs wrist_3) but not grandparent ones; a rigidly mounted
    # tool cannot legitimately collide with its own wrist, so exclude that pair explicitly.
    contact = ET.SubElement(root, "contact")
    ET.SubElement(contact, "exclude", body1="tool", body2="wrist_2_link")

    # Real UR controllers compensate gravity; position servos alone would sag several mm at the cup.
    for body in mount.iter("body"):
        body.set("gravcomp", "1")


def build_scene_xml(cfg, with_can=False, with_arm=False, n_cans=0):
    """with_can: legacy single body 'can' (M2-M8). n_cans > 0: bodies can_0..can_{n-1} for clutter (M9+).
    Clutter cans compile at the legacy can position, so stat.extent (camera near/far) matches M2-M8;
    ClutterDropper parks them at runtime."""
    assert not (with_can and n_cans), "with_can and n_cans are mutually exclusive"
    t, b, c, dc = cfg["table"], cfg["bin"], cfg["camera"], cfg["debug_camera"]

    root = ET.Element("mujoco", model="clutter_bin")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")   # scene itself uses no angles
    option = ET.SubElement(root, "option", timestep=str(cfg["physics"]["timestep"]))
    if n_cans:
        for k, v in cfg["clutter"]["physics"].items():
            option.set(k, str(v))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(visual, "quality", offsamples="0")                     # MSAA depth resolve is driver-defined

    if with_can or n_cans:
        cc = cfg["can"]
        asset = ET.SubElement(root, "asset")
        ET.SubElement(asset, "mesh", name="can_mesh", file=str(ROOT / cc["mesh"]), inertia="exact")

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 1.5", dir="0 0 -1", directional="true")

    # Table: top surface at z = 0.
    tx, ty, tz = t["size"]
    ET.SubElement(world, "geom", name="table", type="box",
                  size=_v([tx / 2, ty / 2, tz / 2]), pos=_v([0, 0, -tz / 2]),
                  rgba="0.85 0.82 0.70 1")

    # Bin: floor + 4 walls. x-walls span the full outer y, y-walls span inner x only.
    ix, iy = b["inner_size"]
    wt, ft, h = b["wall_thickness"], b["floor_thickness"], b["wall_height"]
    rgba = "0.95 0.85 0.10 1"
    bin_body = ET.SubElement(world, "body", name="bin", pos="0 0 0")
    ET.SubElement(bin_body, "geom", name="bin_floor", type="box",
                  size=_v([ix / 2 + wt, iy / 2 + wt, ft / 2]), pos=_v([0, 0, ft / 2]), rgba=rgba)
    for sign, tag in ((1, "px"), (-1, "nx")):
        ET.SubElement(bin_body, "geom", name=f"bin_wall_{tag}", type="box",
                      size=_v([wt / 2, iy / 2 + wt, h / 2]),
                      pos=_v([sign * (ix / 2 + wt / 2), 0, h / 2]), rgba=rgba)
    for sign, tag in ((1, "py"), (-1, "ny")):
        ET.SubElement(bin_body, "geom", name=f"bin_wall_{tag}", type="box",
                      size=_v([ix / 2, wt / 2, h / 2]),
                      pos=_v([0, sign * (iy / 2 + wt / 2), h / 2]), rgba=rgba)

    # Policy camera: straight down (MuJoCo default orientation looks along -z).
    ET.SubElement(world, "camera", name=c["name"], pos=_v([0, 0, c["height"]]),
                  fovy=str(c["fovy"]))
    # Debug camera: angled, only for human-readable images/videos.
    ET.SubElement(world, "camera", name=dc["name"], pos=_v(dc["pos"]), fovy="45",
                  xyaxes=_v(_look_at_xyaxes(dc["pos"], [0, 0, h / 2])))

    if with_can:
        x, y = cc["init_xy"]
        can = ET.SubElement(world, "body", name="can", pos=_v([x, y, b["floor_thickness"]]))
        ET.SubElement(can, "freejoint", name="can_free")
        ET.SubElement(can, "geom", name="can", type="mesh", mesh="can_mesh",
                      mass=str(cc["mass"]), rgba=_v(cc["rgba"]),
                      condim=str(cc["condim"]), friction=_v(cc["friction"]))

    for k in range(n_cans):
        x, y = cc["init_xy"]
        can = ET.SubElement(world, "body", name=f"can_{k}", pos=_v([x, y, b["floor_thickness"]]))
        ET.SubElement(can, "freejoint", name=f"can_{k}_free")
        ET.SubElement(can, "geom", name=f"can_{k}", type="mesh", mesh="can_mesh",
                      mass=str(cc["mass"]), rgba=_v(cc["rgba"]),
                      condim=str(cc["condim"]), friction=_v(cc["friction"]))

    if with_arm:
        _add_ur5e(root, world, cfg)

    ET.indent(root)
    return ET.tostring(root, encoding="unicode")