"""Vision Action (VA) Geometry Contract primitives: support-plane estimation and 3D object footprints."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

TABLE_Z_DEFAULT = 0.766


def table_height(pw: np.ndarray) -> float:
    """Estimate dominant tabletop elevation Z (world frame, metres) via histogram peak."""
    z = pw[..., 2][np.isfinite(pw[..., 2])]
    z = z[(z > 0.5) & (z < 1.0)]
    if z.size < 100:
        return TABLE_Z_DEFAULT
    hist, edges = np.histogram(z, bins=200, range=(0.5, 1.0))
    i = int(hist.argmax())
    return float((edges[i] + edges[i + 1]) / 2.0)


def _fit_circle(xy: np.ndarray):
    A = np.c_[2.0 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(1e-8, sol[2] + c @ c)))
    res = float(np.median(np.abs(np.linalg.norm(xy - c, axis=1) - r)))
    return c, r, res


def _min_area_rect(xy: np.ndarray):
    try:
        hull = xy[ConvexHull(xy).vertices]
    except Exception:   # noqa: BLE001
        hull = xy
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        if np.linalg.norm(e) < 1e-6:
            continue
        a = np.arctan2(e[1], e[0])
        Rm = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        p = xy @ Rm.T
        lo, hi = p.min(0), p.max(0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            ctr = Rm.T @ ((lo + hi) / 2.0)
            best = (area, a, ctr, (hi - lo) / 2.0)
    if best is None:
        lo, hi = xy.min(0), xy.max(0)
        return (lo + hi) / 2.0, (hi - lo) / 2.0, 0.0
    _, a, ctr, half = best
    return ctr, half, float(np.degrees(a))


def geometry(P: np.ndarray, table_z: float) -> dict | None:
    """Compute 3D bounding contract (center, top_z, half, yaw_deg, hollow, round, n) from world points."""
    if len(P) < 15:
        return None
    z = P[:, 2]
    top = float(np.percentile(z, 97))
    topP = P[z > top - 0.012]
    xy_all = P[:, :2]
    c, r, res = _fit_circle(topP[:, :2]) if len(topP) >= 8 else (None, None, 1.0)
    ctr_r, half_r, yaw = _min_area_rect(xy_all)
    is_round = (
        c is not None
        and res < 0.004
        and 0.015 < r < 0.12
        and np.linalg.norm(c - xy_all.mean(0)) < r + 0.02
    )
    if is_round:
        center_xy, half_xy, yaw = c, np.array([r, r]), 0.0
    else:
        if len(topP) > 0.25 * len(P) and len(topP) >= 15:
            ctr_r, half_r, yaw = _min_area_rect(topP[:, :2])
        center_xy, half_xy = ctr_r, half_r

    # Cavity detection: standard interior depression + shallow-bowl empty-centre rule
    rin = 0.5 * float(min(half_xy))
    d = np.linalg.norm(P[:, :2] - center_xy, axis=1)
    inner = P[d < rin]
    hollow = bool(len(inner) >= 8 and np.median(inner[:, 2]) < top - 0.015)
    hollow_rule = None
    height = top - table_z
    if not hollow:
        r_min = float(min(half_xy))
        n_in = int((d < 0.5 * r_min).sum())
        n_ring = int(((d >= 0.5 * r_min) & (d < 1.2 * r_min)).sum())
        if height >= 0.02 and r_min >= 0.03 and n_in < 3 and n_ring >= 40:
            hollow = True
            hollow_rule = "shallow_empty_centre"

    out = {
        "center": [float(center_xy[0]), float(center_xy[1]), float(table_z + height / 2.0)],
        "top_z": top,
        "half": [float(half_xy[0]), float(half_xy[1]), float(height / 2.0)],
        "yaw_deg": float(yaw),
        "hollow": hollow,
        "round": bool(is_round),
        "n": int(len(P)),
    }
    if hollow_rule is not None:
        out["hollow_rule"] = hollow_rule
    return out
