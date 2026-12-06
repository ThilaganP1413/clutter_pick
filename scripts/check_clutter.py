"""M9 piece 1: N-can clutter reset. Settle, in-bin, determinism, drift, oracle coverage, timing.
Gates: 0 failed scenes, upright rejection rate within 5 pts of tilted, bit-identical re-runs, an independent
3 s drift < verify_drift after reset (reset already verified once), >= 1 oracle-ok cell per scene.
Timeouts are reported, not gated: in clutter a can rolling off the pile is normal and the retry handles it."""
import argparse
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100, help="number of val seeds")
    p.add_argument("--oracle-every", type=int, default=1, help="run the full oracle sweep on every k-th seed")
    args = p.parse_args()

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
    from cpick.sim.camera import Camera
    from cpick.sim.geometry import backproject
    from cpick.sim.reset import ClutterDropper
    from cpick.sim.scene_builder import build_scene_xml
    from cpick.sim.suction import REASONS, SuctionChecker

    out = ROOT / "outputs" / "m9"
    out.mkdir(parents=True, exist_ok=True)
    N = cfg["clutter"]["n_cans"]
    m = mujoco.MjModel.from_xml_string(build_scene_xml(cfg, n_cans=N))
    d = mujoco.MjData(m)
    drop, checker = ClutterDropper(m, d, cfg), SuctionChecker(m, cfg)
    objects = set(drop.geoms.tolist())
    floor_z = cfg["bin"]["floor_thickness"]
    mid = m.geom_dataid[drop.geoms[0]]
    V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    c = cfg["camera"]
    seeds = list(split_seeds("val"))[:args.n]

    def pose_of(k):
        az = d.xmat[drop.bodies[k]].reshape(3, 3)[2, 2]
        return "upright" if az > 0.9 else "inverted" if az < -0.9 else "side" if abs(az) < 0.1 else "leaning"

    def lowest_z(k):
        g = drop.geoms[k]
        return float((V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())

    wall, attempts, timeouts, drawn, accepted, vrej = [], Counter(), 0, Counter(), Counter(), 0
    poses, stacked, drift, ok_cells, reasons, failures = Counter(), [], [], [], Counter(), []
    first = {}
    t0 = time.perf_counter()
    with Camera(m, c["name"], c["width"], c["height_px"]) as cam, \
         Camera(m, cfg["debug_camera"]["name"], 640, 480) as dbg:
        for n_s, s in enumerate(seeds):
            try:
                q, info = drop.reset(s)
            except RuntimeError as e:
                failures.append(str(e))
                continue
            if n_s < 5:
                first[s] = q
            wall.append(info["wall_s"])
            attempts.update(info["attempts"])
            timeouts += info["timeouts"]
            vrej += info["verify_rejects"]
            drawn.update(info["drawn"])
            accepted.update(info["accepted"])
            poses.update(pose_of(k) for k in range(N))
            stacked.append(sum(lowest_z(k) > floor_z + 0.005 for k in range(N)))

            if n_s % args.oracle_every == 0:
                depth = cam.depth(d)
                K, T = cam.intrinsics(), cam.cam_to_world(d)
                P, cam_pos = backproject(depth, K, T), T[:3, 3].copy()
                mask = checker.valid_mask(P)[::2, ::2]
                okmap = np.zeros((128, 128), bool)
                for i, j in zip(*np.nonzero(mask)):
                    r = checker.check(d, P, depth, 2 * j, 2 * i, K, cam_pos, objects)
                    reasons[r.reason] += 1
                    okmap[i, j] = r.ok
                ok_cells.append(int(okmap.sum()))
                if n_s < 3:
                    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
                    ax[0].imshow(dbg.rgb(d)); ax[0].set_title(f"seed {s} debug_cam")
                    ax[1].imshow(depth, cmap="viridis"); ax[1].set_title("top_cam depth [m]")
                    ax[2].imshow(depth[::2, ::2], cmap="gray"); ax[2].imshow(np.ma.masked_where(~okmap, okmap),
                                                                             cmap="autumn", alpha=0.8)
                    ax[2].set_title(f"oracle ok cells: {okmap.sum()}")
                    for a in ax:
                        a.axis("off")
                    fig.tight_layout(); fig.savefig(out / f"clutter_seed{s}.png", dpi=90); plt.close(fig)

            c0 = d.xipos[drop.bodies].copy()                     # independent 3 s drift after the verified reset
            for _ in range(int(round(cfg["reset"]["verify_s"] / m.opt.timestep))):
                mujoco.mj_step(m, d)
            drift.append(float(np.linalg.norm(d.xipos[drop.bodies] - c0, axis=1).max()))

        det = all(np.array_equal(drop.reset(s)[0], q) for s, q in first.items())
    elapsed = time.perf_counter() - t0

    ok_scenes = len(wall)
    print(f"seeds {len(seeds)}, reset ok {ok_scenes}, failures {len(failures)} {failures[:3]}; total {elapsed:.0f}s")
    print(f"[1] reset wall s p50/p95/max: {np.round(np.percentile(wall, [50, 95, 100]), 3)}; "
          f"timeouts {timeouts} (not gated); attempts per can {dict(sorted(attempts.items()))}; "
          f"scenes re-dropped by verify {vrej}")
    rej = {k: 1 - accepted[k] / max(drawn[k], 1) for k in ("upright", "tilted")}
    bias_ok = rej["upright"] - rej["tilted"] <= 0.05
    print(f"[2] drawn {dict(drawn)} accepted {dict(accepted)}; rejection upright {rej['upright']:.1%} "
          f"tilted {rej['tilted']:.1%} (gate: upright - tilted <= 5 pts: {bias_ok}); final poses {dict(poses)}")
    print(f"    stacked cans per scene (lowest point > floor+5mm) p50/max: {np.percentile(stacked, 50):.0f}/"
          f"{max(stacked)}; scenes with any stacked {np.mean(np.array(stacked) > 0):.0%}")
    print(f"[3] determinism (5 seeds re-run, bit-identical qpos): {det}")
    print(f"[4] 3 s drift max per scene: p95 {np.percentile(drift, 95) * 1e3:.3f} mm, max {max(drift) * 1e3:.3f} mm")
    print(f"[5] oracle ok cells per scene: min {min(ok_cells)}, p50 {np.median(ok_cells):.0f}; "
          f"reasons {({k: reasons[k] for k in REASONS})}")
    ok = (not failures and bias_ok and det and max(drift) < cfg["reset"]["verify_drift"]
          and min(ok_cells) >= 1)
    print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
