"""Non-learned pick baselines on the 128x128 action grid (cell (i, j) -> pixel (2j, 2i)). No torch."""
import numpy as np

from cpick.sim.geometry import _ball_points, surface_variation
from scipy.ndimage import distance_transform_edt


def random_in_mask(valid, rng):
    ii, jj = np.nonzero(valid)
    k = rng.integers(len(ii))
    return ii[k], jj[k]

def flattest_above_floor(P, depth, K, valid, floor_z, radius,
                         height_tol=0.005, min_frac=0.6, tie=1e-5):
    """Flattest cells above the known floor; among ties, the most interior one
    (farthest from any non-tied cell), so the pick keeps a margin from the flat region's edge.
    Balls with < min_frac of a full disc's points are skipped (truncated balls look falsely flat).
    Returns (i, j) or None if no candidate."""
    f = K[0, 0]
    var = np.full(valid.shape, np.nan)
    for i, j in zip(*np.nonzero(valid)):
        v, u = 2 * i, 2 * j
        if P[v, u, 2] < floor_z + height_tol:
            continue
        s, n = surface_variation(P, depth, u, v, radius, K)
        if n >= min_frac * np.pi * (radius * f / depth[v, u]) ** 2:
            var[i, j] = s
    if np.all(np.isnan(var)):
        return None
    cand = var <= np.nanmin(var) + tie                 # NaN compares False -> not a candidate
    dist = distance_transform_edt(cand)                # cells to the nearest non-candidate
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    return int(i), int(j)

def _footprint_ok(P, depth, K, u, v, radius, max_dev):
    """Depth-only edge test: every pixel in the cup's image footprint must lie within max_dev of the plane fit to
    the 3D ball. The ball drops points across a depth jump (so an edge looks flat); the footprint keeps them."""
    pts, _ = _ball_points(P, depth, u, v, radius, K)
    if len(pts) < 3:
        return False
    c = pts.mean(0)
    _, vecs = np.linalg.eigh((pts - c).T @ (pts - c))
    n = vecs[:, 0]
    r = K[0, 0] * radius / depth[v, u]
    rr = int(np.ceil(r))
    vv, uu = np.mgrid[max(v - rr, 0):min(v + rr + 1, depth.shape[0]), max(u - rr, 0):min(u + rr + 1, depth.shape[1])]
    disc = (vv - v) ** 2 + (uu - u) ** 2 <= r * r
    return bool(np.abs((P[vv[disc], uu[disc]] - c) @ n).max() <= max_dev)


def flattest_above_floor_v2(P, depth, K, valid, floor_z, radius, max_dev=0.002,
                            height_tol=0.005, min_frac=0.6, tie=1e-5):
    """M9 clutter heuristic: flattest_above_floor plus the depth-only footprint test. In clutter the floor filter
    no longer hides can edges (the neighbour is another can), so seams between touching cans looked flat.
    Returns (i, j) or None."""
    f = K[0, 0]
    var = np.full(valid.shape, np.nan)
    for i, j in zip(*np.nonzero(valid)):
        v, u = 2 * i, 2 * j
        if P[v, u, 2] < floor_z + height_tol:
            continue
        s, n = surface_variation(P, depth, u, v, radius, K)
        if n >= min_frac * np.pi * (radius * f / depth[v, u]) ** 2 and _footprint_ok(P, depth, K, u, v, radius, max_dev):
            var[i, j] = s
    if np.all(np.isnan(var)):
        return None
    cand = var <= np.nanmin(var) + tie
    dist = distance_transform_edt(cand)
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    return int(i), int(j)
