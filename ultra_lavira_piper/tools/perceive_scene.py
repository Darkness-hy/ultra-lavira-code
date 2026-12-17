"""Scene perception for the pour / handover code policy (no motion): the head camera (Gemini 336L, raw 1280x800
colour + aligned depth) -> the test-tube rack, its 6 holes, which holes hold a tube (and which tube), the beaker.

Why (user 2026-10-26): the tube / rack positions were hard-coded in pour_sequence.sh and the left grasped the
modelled hole blind; any re-placement of the rack (it was even put back rotated 180 deg) needed a ruler session.
Now every object position comes from this module and feeds the skills (tools/policy_pour.py).

Method (validated on the 2026-10-26 20:50 head frame against the image: the projected holes sit on the real holes):
  rack   yellow pixels with depth -> world points; the TOP PLATE = the yellow points within PLATE_BAND of the plate
         height (median, ~0.852) -> PCA of their xy = the row direction (yaw); a 1 mm occupancy grid of the plate in its
         own frame; the 6-hole row (pitch HOLE_PITCH, radius HOLE_R) matched as empty circles with a full ring around
         (the EMPTY holes carry the fit; a hole with a tube reads occupied: glass + liquid give depth at the plate).
         The rack box (collision): every yellow point above the table in the row frame (1..99 %), centre / size; the
         side of the hole row in the box tells the orientation (the rack can stand either way round).
  tubes  a hole with >= TUBE_MIN_PTS depth points standing above it (within TUBE_SEARCH_R) holds a tube; its xy = a
         circle of the tube diameter fitted to those points around the grasp height (clear glass depth reads ~2 cm far along the ray: only
         its sideways part moves the grasp xy off the hole);
         its top z = the 99th percentile of those points (glass depth reads a few mm high: the measured top only
         CLASSIFIES the tube: TUBES table, tall 200 mm / short 180 mm; the class gives the length, the top used by the
         planner and the grasp depth / open width that the real runs used); the circle = the median over every
         band (TUBE_BANDS) whose fit passes; a classified hole whose fit fails = an OBSTACLE-ONLY tube (scene
         "obstacles": planned around, never poured), an unclassified one = "unknown" (PERCEIVE_INCOMPLETE)
  beaker glass gives no depth: the rim circle (BEAKER_RIM_D, height free in RIM_Z) + the bottom circle (body, on the
         table) matched to the Canny edges of the undistorted colour frame (rack masked), grid then Nelder-Mead; the
         right-wrist LOOK refines it before the grasp (|look - this| <= LOOK_MAX in pour_bimanual)

usage (robot PC, repo root):
  PYTHONPATH=. python -m ultra_lavira_piper.tools.perceive_scene --cell config/cell.json --out DIR
  ... --from-npz /tmp/raw_cam_head.npz      (offline: a saved frame: color (RGB), depth (m), K, dist)
-> DIR/scene.json, DIR/scene_overlay.png, DIR/head_raw.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

PLATE_Z_NOM = 0.852          # rack top plate (ruler / every plan so far); the measured median replaces it if close
PLATE_BAND = 0.007           # yellow points within this of the plate height = the plate
HOLE_PITCH = 0.032           # hole spacing (model -0.249 + 0.032 k; real runs grasped holes 1 / 3 / 6 there)
HOLE_R = 0.010               # hole radius (the 16-20 mm tubes stand in it)
N_HOLES = 6
OCC_TUBE, OCC_EMPTY = 0.55, 0.30   # occupied fraction of the inner hole disc: tube / empty (between: ambiguous)
MIN_EMPTY = 2                # the row fit needs at least this many empty holes (contrast), else refused
RACK_SIZE = (0.229, 0.074)   # ruler; the measured extent is checked against it (RACK_SIZE_TOL)
RACK_SIZE_TOL = 0.015
HOLE_ROW_OFF = 0.0125        # hole row from the box centre line (across the row), measured 2026-10-26 (both ways round)
TUBE_SEARCH_R = 0.022        # tube points: within this of the hole xy (a neighbour tube's near edge is >= 22 mm off)
TUBE_BAND = 0.015            # the circle fit uses the points within this of the grasp height
TUBE_MIN_PTS = 60            # a tube needs this many points above the plate (and in the grasp band)
TUBE_RAY_MAX = 0.030         # the glass depth bias along the camera ray (2026-10-26: 15-20 mm behind the hole)
TUBE_LAT_MAX = 0.0           # sideways (across the ray) offset used for the grasp xy (+- this): 0 = the hole xy.
                             # 2026-10-26: +-3..5 mm seen, its sign disagreed with the image (tube 1); 6 mm moved
                             # tube 1 into the hole-3 grasp's finger clearance (0.03 cm): not used until verified
TUBE_LAT_NOTE = 0.006        # a sideways offset beyond this is reported
TUBE_RMS_MAX = 0.0025        # circle fit residual
CAPTURES = 5                 # live: head captures; a tube counts only if most of them see it
RACK_SHIFT_SPREAD = 0.010    # every tube circle within this of the median offset (else the row is not placed)
RACK_SHIFT_MAX = 0.030       # the plate fit vs the tubes (2026-10-26: 15-20 mm)
TUBE_CLAIM = 0.008           # an accepted tube takes the points within its radius + this (lean / noise)
# the circle-fit bands (offsets from the grasp height): EVERY band with >= TUBE_MIN_PTS points is fitted (fit, refit,
# rms / along-ray checks each), the centre = the median of the passing bands (pol_r4 try3 2026-10-28: clear glass gave
# 6 points at the tall tube's grasp height, the first band with points fitted rms 2.8 > 2.5 -> not used, its glass
# then made a ghost tube in hole 2 and the row was not placed; the -30 / -60 mm bands fit 1.6-1.8 mm)
TUBE_BANDS = (0.0, 0.015, -0.015, 0.03, -0.03, -0.045, -0.06)
# A1.3 (TRIAL, off): an accepted tube claims its whole hole disc (TUBE_SEARCH_R). With tubes in ADJACENT holes the
# 20 mm tube's near surface is exactly 22 mm from the neighbour hole centre and glass reads 15-30 mm along the ray:
# the first tube could steal its neighbour's points. No saved frame has adjacent tubes: capture one before enabling
TUBE_CLAIM_DISC = False
TUBES = {   # class: (min measured top z, length, top z for the plan, open mm, grasp below top, OUTER diameter):
    # pour_sequence.sh values; diameters measured by the user 2026-10-26 (tall 20 mm, short 18 mm)
    "tall": (0.963, 0.200, 0.971, 50, 0.050, 0.020),
    "short": (0.900, 0.180, 0.952, 45, 0.039, 0.018),
}
BEAKER_RIM_D, BEAKER_BODY_D = 0.060, 0.052
RIM_Z = (0.826, 0.846)       # rim height search band (ruler 0.841; the plans use 0.831)
BEAKER_XY_BOX = ((-0.05, 0.30), (-0.22, 0.22))   # search area (world x, y)
BEAKER_SCORE_MAX = 2.0       # mean edge distance (px) of the accepted fit
BEAKER_SCORE_SOFT = 2.5      # several captures: a fit up to this is accepted when all of them agree (BEAKER_AGREE)
BEAKER_AGREE = 0.005         # m, every capture's fit within this of the best one
YELLOW = ((18, 90, 90), (40, 255, 255))   # HSV


def grab_head(cell, n=10, captures=1):
    """captures x (n raw head frames, no resampling: colour mean (RGB uint8), depth median (m), K, dist), the cameras
    opened once"""
    from ultra_lavira_piper import real_env as RE
    cams = RE.make_real_cams(cell)
    raw = cams["cam_head"].cam
    for _ in range(20):          # 2026-10-27: the first capture right after opening (5 frames dropped) was off
        raw.read()
    out = []
    for _ in range(captures):
        C, Dp = [], []
        for _ in range(n):
            f = raw.read()
            C.append(np.asarray(f["color"], np.float32))
            Dp.append(np.asarray(f["depth"], np.float32))
        dist = getattr(raw, "dist", None)
        out.append(dict(color=np.mean(C, 0).astype(np.uint8), depth=np.median(Dp, 0),
                        K=np.asarray(f["intrinsic_matrix"], float),
                        dist=np.zeros(5) if dist is None else np.asarray(dist, float)))
    return out if captures > 1 else out[0]


def cloud(depth, K, dist, T):
    """per-pixel world points (H*W, 3), NaN where no depth"""
    import cv2
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    p = cv2.undistortPoints(np.c_[u.ravel(), v.ravel()].astype(np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    z = depth.ravel().astype(np.float64)
    ok = z > 0.2
    P = np.full((z.size, 3), np.nan)
    with np.errstate(all="ignore"):
        P[ok] = np.einsum("ij,nj->ni", T[:3, :3], np.c_[p[ok] * z[ok, None], z[ok]]) + T[:3, 3]
    return P


def yellow_mask(color):
    import cv2
    hsv = cv2.cvtColor(color, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, *YELLOW) > 0


def fit_rack(color, P, table_z):
    """(rack dict, why list). P: cloud() of the frame"""
    why = []
    yel = yellow_mask(color).ravel()
    ok = np.isfinite(P[:, 2])
    Y = P[ok & yel]
    plate = Y[np.abs(Y[:, 2] - PLATE_Z_NOM) < 0.02]
    if len(plate) < 500:
        return None, [f"rack: only {len(plate)} yellow points near the plate height {PLATE_Z_NOM}"]
    pz = float(np.median(plate[:, 2]))
    if abs(pz - PLATE_Z_NOM) > 0.006:
        why.append(f"rack: plate height {pz:.4f} vs {PLATE_Z_NOM} (> 6 mm: kept the measured one)")
    xy = plate[np.abs(plate[:, 2] - pz) < PLATE_BAND][:, :2]
    xy = xy[np.linalg.norm(xy - np.median(xy, 0), axis=1) < 0.2]
    m = xy.mean(0)
    ax = np.linalg.svd(xy - m, full_matrices=False)[2][0]
    ax = ax if ax[0] >= 0 else -ax
    n = np.r_[-ax[1], ax[0]]
    loc = np.c_[(xy - m) @ ax, (xy - m) @ n]
    lo, hi = np.percentile(loc, 1, 0), np.percentile(loc, 99, 0)
    res = 0.001
    x0, y0 = lo - 0.01
    nx, ny = int((hi - lo)[0] / res) + 21, int((hi - lo)[1] / res) + 21
    g = np.zeros((ny, nx), np.float32)
    ix = np.clip(((loc[:, 0] - x0) / res).astype(int), 0, nx - 1)
    iy = np.clip(((loc[:, 1] - y0) / res).astype(int), 0, ny - 1)
    np.add.at(g, (iy, ix), 1)
    import cv2
    occ = (cv2.GaussianBlur(g, (0, 0), 1.0) > 0.15).astype(np.float32)
    Rp = int(round(HOLE_R / res))
    yy, xx = np.ogrid[-Rp - 3:Rp + 4, -Rp - 3:Rp + 4]
    dd = np.sqrt(yy ** 2 + xx ** 2)
    inner, ring = dd <= Rp * 0.8, (dd > Rp + 1) & (dd <= Rp + 3)
    occ_p = np.pad(occ, Rp + 4)

    def disc(cx, cy):
        i0, j0 = int(round((cx - x0) / res)) + Rp + 4, int(round((cy - y0) / res)) + Rp + 4
        sub = occ_p[j0 - Rp - 3:j0 + Rp + 4, i0 - Rp - 3:i0 + Rp + 4]
        return float(sub[inner].mean()), float(sub[ring].mean())
    best = None
    for yo in np.arange(lo[1], hi[1], 0.0005):
        for xo in np.arange(lo[0], hi[0] - (N_HOLES - 1) * HOLE_PITCH + 1e-9, 0.0005):
            fill, rg = zip(*(disc(xo + HOLE_PITCH * k, yo) for k in range(N_HOLES)))
            # every hole: empty inside + full ring (a tube hole loses its inside term: the empty holes carry the fit)
            s = sum((1 - f) + r for f, r in zip(fill, rg)) / N_HOLES
            if best is None or s > best[0]:
                best = (s, xo, yo, fill)
    s, xo, yo, fill = best
    holes = [m + (xo + HOLE_PITCH * k) * ax + yo * n for k in range(N_HOLES)]
    n_empty = sum(f < OCC_EMPTY for f in fill)
    if n_empty < MIN_EMPTY:
        why.append(f"rack: only {n_empty} empty holes ({np.round(fill, 2).tolist()}): the hole row is not reliable")
    # the whole rack (collision box): every yellow point above the table, in the row frame
    A = Y[(Y[:, 2] > table_z + 0.003) & (np.linalg.norm(Y[:, :2] - m, axis=1) < 0.2)]
    hc = np.mean(holes, 0)
    LA = np.c_[(A[:, :2] - hc) @ ax, (A[:, :2] - hc) @ n]
    alo, ahi = np.percentile(LA, 1, 0), np.percentile(LA, 99, 0)
    size = ahi - alo
    side = 1.0 if (alo[1] + ahi[1]) / 2 > 0 else -1.0   # the box centre lies on this side (+n / -n) of the hole row
    if np.any(np.abs(size - RACK_SIZE) > RACK_SIZE_TOL):
        why.append(f"rack: measured extent {np.round(size * 1000).tolist()} mm vs {np.round(np.array(RACK_SIZE) * 1000)}"
                   f" (> {RACK_SIZE_TOL * 1000:.0f} mm)")
    centre = hc + side * HOLE_ROW_OFF * n            # the ruler-size box, placed from the hole row
    yaw = float(np.degrees(np.arctan2(ax[1], ax[0])))
    rack = dict(holes=[[round(float(v), 5) for v in h] for h in holes], yaw_deg=round(yaw, 2),
                centre=[round(float(v), 5) for v in centre], size=list(RACK_SIZE), top_z=round(pz, 4),
                hole_fill=[round(f, 2) for f in fill], row_score=round(float(s), 3), n_empty=int(n_empty),
                box_side="+n" if side > 0 else "-n", extent_mm=[round(float(v) * 1000, 1) for v in size])
    return rack, why


def fit_circle_r(B, r, c0):
    """centre of the fixed-radius circle through the xy points B (the visible arc of a tube): Gauss-Newton, Huber"""
    c = np.asarray(c0, float).copy()
    for _ in range(30):
        v = B - c
        dist = np.linalg.norm(v, axis=1) + 1e-9
        e = dist - r
        w = np.where(np.abs(e) < 0.0015, 1.0, 0.0015 / np.abs(e))
        J = -v / dist[:, None]
        step = np.linalg.lstsq(J * w[:, None] ** 0.5, -e * w ** 0.5, rcond=None)[0]
        c += step
        if np.linalg.norm(step) < 1e-5:
            break
    e = np.linalg.norm(B - c, axis=1) - r
    return c, float(np.sqrt(np.mean(e ** 2)))


def fit_tubes(P, rack, cam_xy, obst=None, unknown=None):
    """[{hole (1..6), xy (where the left grasps: the hole + the sideways lean seen at the grasp height), hole_xy, class,
    top_z_meas, top_z, len, open_mm, grasp_below_top, d}] for the holes that hold a tube.
    A hole with >= TUBE_MIN_PTS own points whose circle fit fails never drops out silently (2026-10-28: it vanished
    from the planner's obstacles): a known class -> appended to obst (obstacle-only: upright at the hole, the class
    length / diameter, never poured); no class -> appended to unknown (perceive: INCOMPLETE). Its column is claimed.
    2026-10-26: the plate-fill test missed a tube (fill 0.27 < OCC_EMPTY). A tube is now the depth points standing
    above its hole. Clear glass reads ~2 cm too FAR along the camera ray (the circle fitted to the tube points sat
    15-20 mm behind the hole, all of it along the ray, at every height); the image confirms the holes and the tubes'
    sideways positions. So only the component across the ray could move the grasp (TUBE_LAT_MAX, now 0: xy = hole)."""
    why = []
    pz = rack["top_z"]
    Q = P[np.isfinite(P[:, 2]) & (P[:, 2] > pz + 0.023) & (P[:, 2] < pz + 0.20)]
    free = np.ones(len(Q), bool)
    H = [np.asarray(h, float) for h in rack["holes"]]
    near = [np.linalg.norm(Q[:, :2] - h, axis=1) < TUBE_SEARCH_R for h in H]
    out = []
    # the fullest column first; its points are then taken (a neighbour's edge cannot make a second tube)
    for k in sorted(range(len(H)), key=lambda k: -int(near[k].sum())):
        h = H[k]
        S = Q[near[k] & free]
        if len(S) < TUBE_MIN_PTS:
            if near[k].sum() >= TUBE_MIN_PTS:
                why.append(f"hole {k + 1}: its {int(near[k].sum())} points belong to a neighbour's tube: not used")
            continue
        top = float(np.percentile(S[:, 2], 99))
        cls = next((c for c, v in sorted(TUBES.items(), key=lambda kv: -kv[1][0]) if top >= v[0]), None)
        if cls is None:
            if top > pz + 0.05:
                why.append(f"hole {k + 1}: {len(S)} points, top {top:.3f} below every tube class: an unknown object "
                           f"in the hole (not a tube, not an obstacle model): INCOMPLETE")
                if unknown is not None:
                    unknown.append(dict(hole=k + 1, hole_xy=[round(float(h[0]), 4), round(float(h[1]), 4)],
                                        top_z_meas=round(top, 4), n_points=int(len(S))))
            continue
        _, L, tz, op, gbt, d = TUBES[cls]
        r = h - np.asarray(cam_xy, float)
        r /= np.linalg.norm(r)
        lat_dir = np.r_[-r[1], r[0]]
        # every band with points (clear glass: the depth comes and goes along the tube), each fitted and checked
        fits = []   # (passes, |band - grasp height|, centre, rms, along, B, zg)
        for zg in top - gbt + np.asarray(TUBE_BANDS):
            B = S[np.abs(S[:, 2] - zg) < TUBE_BAND][:, :2]
            if len(B) < TUBE_MIN_PTS:
                continue
            # start: the arc median pushed one radius away from the camera (the camera sees the near side only)
            med = np.median(B, 0)
            u = med - np.asarray(cam_xy, float)
            u /= np.linalg.norm(u) + 1e-9
            c, rms = fit_circle_r(B, d / 2, med + d / 2 * u)
            B2 = S[(np.abs(S[:, 2] - zg) < TUBE_BAND) & (np.linalg.norm(S[:, :2] - c, axis=1) < d / 2 + 0.004)][:, :2]
            if len(B2) >= TUBE_MIN_PTS:     # refit on this tube's own points (a neighbour's edge dropped)
                c, rms = fit_circle_r(B2, d / 2, c)
                B = B2
            along = float((c - h) @ r)
            fits.append((rms <= TUBE_RMS_MAX and -0.005 < along < TUBE_RAY_MAX, abs(zg - (top - gbt)), c, rms, along,
                         B, zg))
        good = [f_ for f_ in fits if f_[0]]
        if not good:
            free &= ~near[k]   # the column claimed although the fit failed (else its glass makes a neighbour ghost)
            if not fits:
                why.append(f"hole {k + 1}: {cls} top {top:.3f} but < {TUBE_MIN_PTS} points in every band: no circle")
            else:
                _, _, c, rms, along, _, _ = min(fits, key=lambda f_: f_[3])
                why.append(f"hole {k + 1}: {cls} circle {np.round(c, 4).tolist()}: {along * 1000:+.1f} mm along the "
                           f"ray (0..{TUBE_RAY_MAX * 1000:.0f}), rms {rms * 1000:.1f} mm (max "
                           f"{TUBE_RMS_MAX * 1000:.1f}), best of {len(fits)} band(s): not used")
            why[-1] += " -> OBSTACLE ONLY (upright at the hole, not poured)"
            if obst is not None:   # upright in its hole (the tubes stand straight); the higher of plan / measured top
                obst.append(dict(hole=k + 1, xy=[round(float(h[0]), 4), round(float(h[1]), 4)],
                                 hole_xy=[round(float(h[0]), 4), round(float(h[1]), 4)], cls=cls,
                                 top_z_meas=round(top, 4), top_z=round(max(tz, top), 4), len=L, d=d,
                                 n_points=int(len(S)), obstacle_only=True))
            continue
        c = np.median([f_[2] for f_ in good], 0)
        rms = float(np.median([f_[3] for f_ in good]))
        _, _, _, _, _, B, zg = min(good, key=lambda f_: f_[1])   # the passing band nearest the grasp height
        along, lat = float((c - h) @ r), float((c - h) @ lat_dir)
        lat_c = float(np.clip(lat, -TUBE_LAT_MAX, TUBE_LAT_MAX))
        if abs(lat) > TUBE_LAT_NOTE:
            why.append(f"hole {k + 1}: sideways offset {lat * 1000:+.1f} mm at the grasp height (used {lat_c * 1000:+.1f})")
        xy = h + lat_c * lat_dir
        Sxy = Q[:, :2]
        # claimed: around the fitted circle AND around the upright column over the hole (2026-10-27: the tall tube's
        # glass circle read 10 mm sideways, the unclaimed rest of it made a 4th tube in the empty neighbour hole),
        # for the median AND every fitted band's circle (2026-10-28: the median alone left the glass of the bands
        # off it unclaimed: a hole-2 ghost in all four pol_r4 frames)
        cl = np.zeros(len(Q), bool) | TUBE_CLAIM_DISC
        for c_, al_ in [(c, along)] + [(f_[2], f_[4]) for f_ in fits]:
            col = h + al_ * r
            cl |= (np.linalg.norm(Sxy - c_, axis=1) < d / 2 + TUBE_CLAIM) | \
                (np.linalg.norm(Sxy - col, axis=1) < d / 2 + TUBE_CLAIM)
        free &= ~(near[k] & cl)
        out.append(dict(hole=k + 1, xy=[round(float(xy[0]), 4), round(float(xy[1]), 4)],
                        hole_xy=[round(float(h[0]), 4), round(float(h[1]), 4)], cls=cls,
                        top_z_meas=round(top, 4), top_z=tz, len=L, open_mm=op, grasp_below_top=gbt, d=d,
                        n_points=int(len(S)), n_arc=int(len(B)), depth_xy=[round(float(v), 4) for v in c],
                        ray_mm=round(along * 1000, 1), lat_mm=round(lat * 1000, 1), rms_mm=round(rms * 1000, 2),
                        bands=[len(good), len(fits)]))
    return sorted(out, key=lambda t: t["hole"]), why


def fit_beaker(color, K, dist, T, table_z, mask=None):
    """(beaker dict | None, why): rim + bottom circles on the undistorted frame's edges"""
    import cv2
    from scipy.optimize import minimize
    und = cv2.undistort(color, K, dist)
    g = cv2.cvtColor(und, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 1.2), 15, 40)
    hsv = cv2.cvtColor(und, cv2.COLOR_RGB2HSV)
    ym = cv2.dilate(cv2.inRange(hsv, *YELLOW), np.ones((25, 25), np.uint8))
    e[ym > 0] = 0
    if mask is not None:
        e[mask] = 0
    dt = cv2.distanceTransform((e == 0).astype(np.uint8), cv2.DIST_L2, 3)
    H, W = g.shape
    Ti = np.linalg.inv(T)
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)

    def proj(P):
        Pc = P @ Ti[:3, :3].T + Ti[:3, 3]
        return Pc[..., :2] / Pc[..., 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2]

    def score(C):
        S = 0.0
        for r, z in ((BEAKER_RIM_D / 2, None), (BEAKER_BODY_D / 2, table_z)):
            zz = C[:, 2:3] if z is None else np.full((len(C), 1), z)
            P = np.stack([C[:, 0:1] + r * np.cos(th), C[:, 1:2] + r * np.sin(th), np.broadcast_to(zz, (len(C), 48))], -1)
            uv = proj(P)
            inside = (uv[..., 0] >= 0) & (uv[..., 0] < W - 1) & (uv[..., 1] >= 0) & (uv[..., 1] < H - 1)
            x = np.clip(uv[..., 0], 0, W - 1).astype(int)
            y = np.clip(uv[..., 1], 0, H - 1).astype(int)
            S = S + np.where(inside, np.minimum(dt[y, x], 8.0), 8.0).mean(1)
        return S / 2
    (xa, xb), (ya, yb) = BEAKER_XY_BOX
    gx, gy = np.meshgrid(np.arange(xa, xb, 0.004), np.arange(ya, yb, 0.004))
    cands = []
    for z in np.linspace(RIM_Z[0], RIM_Z[1], 3):
        C = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, z)]
        cands += list(zip(score(C), map(tuple, C)))
    cands.sort(key=lambda x: x[0])
    seeds = []
    for s_, c_ in cands:
        if all(np.hypot(c_[0] - q[0], c_[1] - q[1]) > 0.03 for _, q in seeds):
            seeds.append((s_, c_))
        if len(seeds) >= 3:
            break
    res = []
    for _, c_ in seeds:
        r = minimize(lambda p: score(np.array([[p[0], p[1], np.clip(p[2], *RIM_Z)]]))[0] + 50 * abs(p[2] - np.clip(p[2], *RIM_Z)),
                     np.array(c_), method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-3, initial_simplex=np.array(c_) + np.r_[[[0, 0, 0]], np.eye(3) * 0.003]))
        res.append((float(r.fun), r.x))
    res.sort(key=lambda x: x[0])
    f, x = res[0]
    second = res[1][0] if len(res) > 1 else np.inf
    b = dict(xy=[round(float(x[0]), 4), round(float(x[1]), 4)], rim_z=round(float(np.clip(x[2], *RIM_Z)), 4),
             score_px=round(f, 2), second_px=round(float(second), 2))
    why = []
    if f > BEAKER_SCORE_MAX:
        why.append(f"beaker: best fit {f:.2f} px > {BEAKER_SCORE_MAX} (not found)")
        return None, why + [dict(rejected_fit=b)]
    if second - f < 0.3:
        why.append(f"beaker: two similar fits ({f:.2f} / {second:.2f} px): ambiguous")
    return b, why


def overlay(color, K, dist, T, scene, path):
    import cv2
    im = color[:, :, ::-1].copy()
    Ti = np.linalg.inv(T)

    def pr(P):
        P = np.asarray(P, float)
        uv, _ = cv2.projectPoints(P @ Ti[:3, :3].T + Ti[:3, 3], np.zeros(3), np.zeros(3), K, dist)
        return np.round(uv.reshape(-1, 2)).astype(np.int32)
    th = np.linspace(0, 2 * np.pi, 40)
    r = scene.get("rack")
    if r:
        pz = r["top_z"]
        tubes = {t["hole"]: t for t in scene.get("tubes", [])}
        obs = {t["hole"] for t in scene.get("obstacles", [])} | {t["hole"] for t in scene.get("unknown", [])}
        for k, h in enumerate(r["holes"]):
            col = (0, 200, 0) if k + 1 in tubes else (0, 140, 255) if k + 1 in obs else (0, 0, 255)
            cv2.polylines(im, [pr(np.c_[h[0] + HOLE_R * np.cos(th), h[1] + HOLE_R * np.sin(th), np.full(40, pz)])], True, col, 1)
            if k + 1 in tubes:
                t = tubes[k + 1]
                x, y = t["xy"]
                zg = t["top_z"] - t["grasp_below_top"]
                cv2.line(im, *map(tuple, pr([[x, y, pz], [x, y, t["top_z"]]])), (0, 200, 0), 1)
                cv2.polylines(im, [pr(np.c_[x + t["d"] / 2 * np.cos(th), y + t["d"] / 2 * np.sin(th), np.full(40, zg)])], True, (255, 255, 0), 1)
                cv2.putText(im, f"{k + 1}:{t['cls']}", tuple(pr([[x, y, t["top_z"] + 0.01]])[0]), 0, 0.4, (0, 255, 0), 1)
        c, (L, Wd), a = np.array(r["centre"]), r["size"], np.radians(r["yaw_deg"])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        cr = np.array([[-L / 2, -Wd / 2], [L / 2, -Wd / 2], [L / 2, Wd / 2], [-L / 2, Wd / 2]]) @ R.T + c
        for z in (pz, scene["table_z"]):
            cv2.polylines(im, [pr(np.c_[cr, np.full(4, z)])], True, (255, 0, 255), 1)
    b = scene.get("beaker")
    if b:
        for rr, z in ((BEAKER_RIM_D / 2, b["rim_z"]), (BEAKER_BODY_D / 2, scene["table_z"])):
            cv2.polylines(im, [pr(np.c_[b["xy"][0] + rr * np.cos(th), b["xy"][1] + rr * np.sin(th), np.full(40, z)])], True, (0, 255, 0), 1)
    cv2.imwrite(path, im)


def shift_rack(rack, tubes, obst=()):
    """the rack (holes, box centre, tube xy) moved by the median (tube circle - fitted hole) offset (in place) -> why.
    obst (fit_tubes' obstacle-only tubes): their holes count as holding something, their xy move with the row.
    2026-10-26 pol_r2 pour 2: the left closed 15-20 mm SHORT of the tube (it aimed at the fitted hole; the user: the
    tubes stand straight). The tube circles were right, the plate fit is pulled towards the camera (the far inside wall
    of every empty hole reads as plate within PLATE_BAND). The tubes now place the row: all of them must agree."""
    if not tubes:
        return ["rack: no tube to place the hole row: the plate fit kept (unchecked)"]
    off = np.array([np.subtract(t["depth_xy"], t["hole_xy"]) for t in tubes])
    sh = np.median(off, 0)
    spread = float(np.max(np.linalg.norm(off - sh, axis=1)))
    rack["shift_mm"] = [round(float(v) * 1000, 1) for v in sh]
    if spread > RACK_SHIFT_SPREAD or np.linalg.norm(sh) > RACK_SHIFT_MAX:
        rack["shift_ok"] = False
        return [f"rack: tube circles vs holes {np.round(off * 1000, 1).tolist()} mm disagree (spread {spread * 1000:.1f} >"
                f" {RACK_SHIFT_SPREAD * 1000:.0f}) or too far (> {RACK_SHIFT_MAX * 1000:.0f}): the hole row is not placed"]
    rack["shift_ok"] = True
    # the tubes now anchor the row: a hole without a tube that is not clearly filled (< OCC_TUBE) counts as empty
    # (2026-10-27: rack moved, the two empty holes next to tube 3 read 0.31-0.42, just over OCC_EMPTY)
    has = {t["hole"] for t in list(tubes) + list(obst)}
    rack["n_free"] = int(sum(f < OCC_TUBE for k, f in enumerate(rack["hole_fill"]) if k + 1 not in has))
    if len(has) + rack["n_free"] != len(rack["hole_fill"]):
        rack["shift_ok"] = False
        return [f"rack: holes with a tube {sorted(has)} + not-filled holes ({rack['n_free']}, fill "
                f"{rack['hole_fill']}) != {len(rack['hole_fill'])}: a hole holds something that is not a tube"]
    rack["holes"] = [[round(float(h[0] + sh[0]), 5), round(float(h[1] + sh[1]), 5), h[2]] if len(h) > 2 else
                     [round(float(h[0] + sh[0]), 5), round(float(h[1] + sh[1]), 5)] for h in rack["holes"]]
    rack["centre"] = [round(float(rack["centre"][0] + sh[0]), 5), round(float(rack["centre"][1] + sh[1]), 5)] + \
        list(rack["centre"][2:])
    for t in list(tubes) + list(obst):
        t["hole_xy"] = rack["holes"][t["hole"] - 1][:2]
        t["xy"] = [round(float(t["xy"][0] + sh[0]), 4), round(float(t["xy"][1] + sh[1]), 4)]
    return []


def perceive(fr, T, table_z):
    """frame dict (grab_head / npz) -> (scene dict, why list)"""
    P = cloud(fr["depth"], fr["K"], fr["dist"], T)
    rack, why = fit_rack(fr["color"], P, table_z)
    scene = dict(table_z=table_z, rack=rack, tubes=[], obstacles=[], unknown=[], beaker=None)
    if rack:
        scene["tubes"], w = fit_tubes(P, rack, T[:2, 3], scene["obstacles"], scene["unknown"])
        why += w
        why += shift_rack(rack, scene["tubes"], scene["obstacles"])
    scene["beaker"], w = fit_beaker(fr["color"], fr["K"], fr["dist"], T, table_z)
    scene["beaker_fit"] = scene["beaker"] or next((v["rejected_fit"] for v in w if isinstance(v, dict)), None)
    why += [v for v in w if not isinstance(v, dict)]
    # pour order: high -> low (measured top), ties (same class) left -> right along the row
    scene["order"] = [t["hole"] for t in sorted(scene["tubes"], key=lambda t: (-t["top_z"], -t["top_z_meas"], t["hole"]))]
    return scene, why


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cell", default="config/cell.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-npz", default=None, help="saved head frame(s) (color RGB, depth m, K, dist), comma-separated "
                                                     "= one capture each")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--captures", type=int, default=CAPTURES, help="live: separate head captures that vote the tubes")
    a = ap.parse_args(argv)
    cell = json.load(open(a.cell))
    T = np.asarray(cell["head_T_cam2world_cv"], float)
    table_z = float(cell["table_z"]) if isinstance(cell["table_z"], (int, float)) else 0.766
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    frs = []
    if a.from_npz:
        for f in a.from_npz.split(","):
            d = np.load(f)
            frs.append({k: d[k] for k in ("color", "depth", "K", "dist")})
    else:
        g = grab_head(cell, a.frames, max(1, a.captures))
        frs = g if isinstance(g, list) else [g]
    t1 = time.time()
    res = [perceive(fr, T, table_z) for fr in frs]
    # the tubes by majority over the captures (2026-10-27: one capture of three saw a 4th tube in an empty hole, the
    # tall neighbour's glass points; the other two did not): the first capture with exactly the voted set is used
    sets = [tuple(t["hole"] for t in sc["tubes"]) for sc, _ in res]
    votes = {h: sum(h in st for st in sets) for h in range(1, N_HOLES + 1)}
    voted = tuple(h for h, v in votes.items() if 2 * v > len(sets))
    i = next((j for j, st in enumerate(sets) if st == voted), None)
    scene, why = res[i if i is not None else 0]
    if len(sets) > 1:
        why = why + ([f"tubes per capture {[list(st) for st in sets]}: used capture {i + 1}"] if len(set(sets)) > 1
                     else [])
        if i is None:
            why.append(f"tubes per capture {[list(st) for st in sets]}: no capture has the majority {list(voted)}")
    # the beaker over the captures: the best fit; one just over BEAKER_SCORE_MAX is taken only if every capture's fit
    # lands within BEAKER_AGREE of it (2026-10-27: the beaker 2 cm farther back, fits 1.85-2.02 px; the right-wrist
    # LOOK re-measures it before the grasp anyway)
    fits = [sc.get("beaker_fit") for sc, _ in res]
    if len(fits) > 1 and all(fits):
        best = min(fits, key=lambda b_: b_["score_px"])
        spread = max(np.hypot(b_["xy"][0] - best["xy"][0], b_["xy"][1] - best["xy"][1]) for b_ in fits)
        agree = spread <= BEAKER_AGREE
        if best["score_px"] <= BEAKER_SCORE_MAX or (agree and best["score_px"] <= BEAKER_SCORE_SOFT):
            if scene["beaker"] is None or best["score_px"] < scene["beaker"]["score_px"]:
                why = [w_ for w_ in why if not w_.startswith("beaker: best fit")] + [
                    f"beaker: from the capture fits {[b_['score_px'] for b_ in fits]} px, xy spread "
                    f"{spread * 1000:.1f} mm: {best['score_px']} px used"]
            scene["beaker"] = {k: v for k, v in best.items()}
    scene["tube_votes"] = dict(sets=[list(st) for st in sets], voted=list(voted), used=None if i is None else i + 1)
    if not a.from_npz or len(frs) > 1:
        np.savez_compressed(os.path.join(a.out, "head_raw.npz"), **frs[i if i is not None else 0])
    fr = frs[i if i is not None else 0]
    scene["why"] = why
    scene["time_s"] = dict(grab=round(t1 - t0, 2), fit=round(time.time() - t1, 2))
    json.dump(scene, open(os.path.join(a.out, "scene.json"), "w"), indent=1)
    overlay(fr["color"], fr["K"], fr["dist"], T, scene, os.path.join(a.out, "scene_overlay.png"))
    r = scene["rack"]
    if r:
        print(f"[perceive] rack holes row yaw {r['yaw_deg']:+.1f} deg, box centre {r['centre']}, plate z {r['top_z']}, "
              f"fill {r['hole_fill']}, empty {r['n_empty']} (no tube, not filled: {r.get('n_free')}), box on the {r['box_side']} side, moved by the tubes "
              f"{r.get('shift_mm')} mm")
        for k, h in enumerate(r["holes"]):
            print(f"  hole {k + 1}: {h}")
    for t in scene["tubes"]:
        print(f"[perceive] tube in hole {t['hole']}: {t['cls']} (top measured {t['top_z_meas']}, plan {t['top_z']}) "
              f"xy {t['xy']} (hole {t['hole_xy']}; glass circle {t['ray_mm']} mm along the ray, {t['lat_mm']} sideways, "
              f"rms {t['rms_mm']} mm)")
    for t in scene.get("obstacles", []):
        print(f"[perceive] OBSTACLE-ONLY tube in hole {t['hole']}: {t['cls']} (circle fit failed: an obstacle of every "
              f"step at xy {t['xy']}, top {t['top_z']}, never poured)")
    for t in scene.get("unknown", []):
        print(f"[perceive] UNKNOWN object in hole {t['hole']}: {t['n_points']} points, top {t['top_z_meas']}")
    print(f"[perceive] beaker: {scene['beaker']}")
    print(f"[perceive] pour order (high -> low): holes {scene['order']}")
    for w in why:
        print(f"[perceive] NOTE {w}")
    print(f"[perceive] {scene['time_s']} -> {a.out}/scene.json")
    ok = scene["tube_votes"]["used"] is not None and bool(r) and max(r["n_empty"], r.get("n_free", 0)) >= MIN_EMPTY \
        and scene["beaker"] is not None and scene["tubes"] and r.get("shift_ok") and not scene.get("unknown")
    print("PERCEIVE_OK" if ok else "PERCEIVE_INCOMPLETE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
