"""Wrist-camera measurements for the closed-loop pour (tools/pour_bimanual.py): glass beaker rim + held test-tube mouth.
Offline study 2026-10-21 (runs 1 / 2, left wrist video): the rim fits on every static frame with the whole rim in view
(0.1-0.7 mm frame scatter); the glass tube does NOT come out of a single frame (4/186), only from many frames with a
moving background (the tube is rigid in the wrist camera: the J6 pretilt roll gives 60+ such frames, 8/8 settings
within 3.2 mm of a 70 s reference). The head camera is not used (rim ~20 px wide at 640x480: 0-6/18 within 3 mm).

Images are the sim-resampled 640x480 frames (real_env.SimIntrinsics: pinhole fx = fy = SIM_K, principal point at the
centre, no distortion; colour RGB on the robot, BGR from cv2 video files: only the grey value is used). Camera poses
are OpenCV camera -> world (FK(arm, q) @ cell wrist_T_vlink6_cam_cv[arm], real_env.cam2world without CV2USD).

  rim_fit       one frame: the rim = a HORIZONTAL circle of known radius (outer rim). Edges = Canny on the blurred grey
                image minus the edges that are rigid in the camera (tube, fingers: mask from tube_grad). Score of a
                hypothesis (x, y, rim z) = mean truncated chamfer distance (TRUNC px) of the projected circle (its
                in-image part) to the edges. Vectorised grid (2 mm, z +- 10 mm in 2.5 mm) -> Nelder-Mead on a bilinear
                distance map. z is free on purpose: the fitted circle size gives the depth, so a camera height error
                does not turn into an xy error (low view: a 3 mm height error moves a fixed-plane back-projection 9 mm)
                starts > 1 (the right-wrist fits): Nelder-Mead from several distinct grid minima (outer / inner lip
                edge, spout); zband: the height free only within the prior +- zband
  rim_measure   several static frames -> accepted fits (score, inliers, visibility, height, prior distance) -> median
                + scatter; refuses (ok False + reasons) on too few accepted frames or a scatter > RIM_SCATTER_MAX
  tube_grad     25th percentile of the gradient magnitude over frames (moving background averages out, the rigid
                tube / fingers stay)
  tube_fit      the tube in the camera frame from tube_grad + the PLANNED tube (search windows): per row the outermost
                strong edges = the glass silhouette, two robust lines -> two planes through the camera centre tangent
                to the tube; the axis = their intersection moved inward by D/2 (D = outer diameter, a REQUIRED input:
                1 mm of D error moves the mouth ~5.5 mm along the view); mouth = the axis point whose end circle's
                topmost silhouette point projects onto the detected lip row (exact for a cylinder, bisection)
  render_*      synthetic frames with the same pinhole model (offline tests / self-check)
"""
from __future__ import annotations

import numpy as np

W, H = 640, 480
BAND_TOP, BAND_BOT = 28, 4          # rows not used (black band of the resampled wrist image / bottom edge)
TRUNC = 6.0                         # px: chamfer truncation (spout, body edges, occlusion)
MIN_VIS = 0.35                      # >= 35 % of the rim circle inside the image for a hypothesis to count
N_C = 96                            # rim circle samples
RIM_R = 0.030                       # outer rim radius (glass beaker 60 mm, ruler 2026-10-21)
# acceptance of one rim fit (feasibility study 2026-10-21) and of a measurement (several frames)
RIM_SCORE_MAX, RIM_INLIER_MIN, RIM_VIS_MIN = 2.0, 0.6, 0.9
RIM_DZ_MAX, RIM_PRIOR_MAX = 0.006, 0.030
# frame scatter (xy sd of the accepted fits) of every rim measurement (look, r_hand_meas, measure, gate): 1.5 mm
# (user decision 2026-10-22, was 1.0): the e15 r_hand_meas fit was visually exact but bimodal on the glass lip (7/10
# frames at one edge, 3/10 at the other, 2.2 mm apart, mostly along the camera depth) -> sd [0.30, 1.01] mm HALTed it
RIM_MIN_FRAMES, RIM_SCATTER_MAX = 5, 0.0015
# single-frame outliers: an accepted fit > 3 mm (3D) from the median of the accepted fits is dropped before the scatter,
# as long as >= 80 % of the accepted fits stay (e18 r_hand_meas: 9/10 frames within 0.2 mm, frame 6 jumped 6.6 mm ->
# sd 1.94 mm HALTed it). A swinging / slipping beaker spreads many frames and still fails (too few left or scatter)
RIM_OUTLIER, RIM_KEEP_MIN = 0.003, 0.8
# multi-modal rim (user decision 2026-10-27, pour 3 of pol_r3): the 60 mm lip of the glass beaker gives the left wrist
# stable fits on 2-3 edges 3-4 mm apart (gate: 3 / 5 / 2 frames, the median between modes -> "only 6/10 within 3 mm";
# an all-one-mode gate read 4.5 mm off the measure). When the median rule fails, the accepted fits are grouped into
# modes (RIM_OUTLIER) and the mode with >= RIM_MIN_FRAMES fits nearest the prior (xy) is the measurement, unless the
# next qualifying mode is within RIM_MODE_MARGIN as near (ambiguous: refused as before)
RIM_MODE_MARGIN = 0.001
# partial rim (part of the circle outside the image): the radius is known, so a >= 70 % arc still fixes the centre when the
# fit is tight. Opt-in per call (the pre-correction measure step, e17: 75 % in view, score 0.52-0.71 px, inliers
# 0.90-0.97, xy scatter ~0.6 mm, refused by the 0.9 rule although the pour was reachable); the pour gate keeps 0.9
# e24 (user decision 2026-10-22: option 2): 0.70 -> 0.65 and also at the pour gate + the pour monitor (left view): the
# held rim sits at u ~520 of 640 in the left wrist view (systematic in-hand tube offset), measure1 69-73 % in view with
# the good-mode fits at 0.57-0.78 px (the 1.0x px fits were a wrong mode 3 mm off and stay refused)
RIM_PARTIAL = (0.65, 1.0, 0.85)     # (min fraction in view, max score px, min inlier fraction) when vis < RIM_VIS_MIN
# tube fit acceptance
TUBE_RMS_MAX, TUBE_MIN_ROWS, TUBE_PRED_MAX, TUBE_AXIS_MAX_DEG = 1.5, 40, 0.030, 20.0
TUBE_MIN_FRAMES = 30
# re-scan band half width (fraction of the predicted silhouette width) for a side lost to a background edge
TUBE_RESCAN_TOL = 0.15
# a silhouette line counts as lost when its image slope is > this from the planned axis (a clean background line)
TUBE_SIDE_DEG = 10.0


def K_of(f, w=W, h=H):
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])


def to_gray(im, rgb=True):
    """uint8 grey from an RGB (robot) / BGR (cv2 video) colour frame or a grey image"""
    import cv2
    im = np.asarray(im)
    if im.ndim == 2:
        return im.astype(np.uint8)
    return cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2GRAY if rgb else cv2.COLOR_BGR2GRAY)


def project(Tc, K, P):
    """world points (..., 3) -> pixels (..., 2), depth (...). Tc: OpenCV camera -> world"""
    P = np.asarray(P, float)
    Tw = np.linalg.inv(Tc)
    Pc = np.einsum("...j,ij->...i", P, Tw[:3, :3]) + Tw[:3, 3]   # (einsum: no spurious matmul fp warnings)
    z = Pc[..., 2]
    uv = Pc[..., :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[..., None] * [K[0, 0], K[1, 1]] + K[:2, 2]
    return uv, z


def project_cam(K, Pc):
    Pc = np.asarray(Pc, float)
    return Pc[..., :2] / Pc[..., 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2]


def circle3(c_xy, r, z, n=N_C):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[c_xy[0] + r * np.cos(t), c_xy[1] + r * np.sin(t), np.full(n, z)]


def in_image(uv, margin=0.0):
    return ((uv[..., 0] >= margin) & (uv[..., 0] < W - 1 - margin) & (uv[..., 1] >= BAND_TOP + margin)
            & (uv[..., 1] < H - BAND_BOT - margin))


# ---------------------------------------------------------------------------------------------- rim
def edge_dt(g, mask_static=None):
    """(distance-to-edge map (float32), edge image) of a grey frame"""
    import cv2
    b = cv2.GaussianBlur(g, (5, 5), 1.2)
    e = cv2.Canny(b, 12, 30)
    e[:BAND_TOP] = 0
    e[H - BAND_BOT:] = 0
    if mask_static is not None:
        e[mask_static] = 0
    return cv2.distanceTransform((e == 0).astype(np.uint8), cv2.DIST_L2, 3), e


def _bilinear(img, uv):
    x = np.clip(uv[..., 0], 0, img.shape[1] - 1.001)
    y = np.clip(uv[..., 1], 0, img.shape[0] - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy
            + img[y0 + 1, x0 + 1] * fx * fy)


def _scores(C, Tc, K, dt, r):
    """C (N, 3) rim centres -> (score (N,), visible fraction (N,))"""
    t = np.linspace(0, 2 * np.pi, N_C, endpoint=False)
    off = np.c_[r * np.cos(t), r * np.sin(t), np.zeros(N_C)]
    uv, z = project(Tc, K, C[:, None, :] + off[None])
    ok = in_image(uv) & (z > 0.03)
    d = np.minimum(_bilinear(dt, uv), TRUNC)
    vis = ok.mean(1)
    s = np.where(ok, d, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    return np.where(vis < MIN_VIS, TRUNC, s), vis


def rim_fit(g, Tc, K, prior_xyz, r=RIM_R, mask_static=None, span=0.03, step=0.002, zspan=0.010, zstep=0.0025,
            starts=1, zband=None):
    """one grey frame -> dict(xyz rim centre (world), score px, vis, inlier fraction, uv of the fitted circle, edges).
    starts > 1: Nelder-Mead from the best `starts` DISTINCT grid minima (>= 4 mm / 3 mm apart), the lowest final score
    wins. The glass rim gives several close local minima (outer / inner lip edge, spout, body): with one start the
    right-wrist e14 frames jumped between modes 5-7 mm apart (frame scatter > 1 mm); 6 starts: 0.1-0.3 mm.
    zband: the rim height is free only within prior z +- zband (grid and refinement; None: free, the grid +- zspan)"""
    from scipy.optimize import minimize
    dt, e = edge_dt(g, mask_static)
    px, py, pz = (float(v) for v in prior_xyz)
    if zband is not None:
        zspan, zstep = float(zband), max(float(zband) / 4, 1e-4)
    d = np.arange(-span, span + 1e-9, step)
    gx, gy = np.meshgrid(px + d, py + d)
    Cs, Ss = [], []
    for z in np.arange(pz - zspan, pz + zspan + 1e-9, zstep):
        C = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, z)]
        Cs.append(C)
        Ss.append(_scores(C, Tc, K, dt, r)[0])
    C, S = np.vstack(Cs), np.concatenate(Ss)
    seeds = []
    for i in np.argsort(S, kind="stable"):
        if all(np.linalg.norm(C[i][:2] - s_[:2]) > 0.004 or abs(C[i][2] - s_[2]) > 0.003 for s_ in seeds):
            seeds.append(C[i])
        if len(seeds) >= max(1, int(starts)):
            break

    def f(p):
        if zband is None:
            return float(_scores(p[None], Tc, K, dt, r)[0][0])
        zc = float(np.clip(p[2], pz - zband, pz + zband))
        return float(_scores(np.r_[p[:2], zc][None], Tc, K, dt, r)[0][0]) + 50.0 * abs(p[2] - zc)
    best = (float(S.min()), seeds[0])
    for x0 in seeds:
        res = minimize(f, x0, method="Nelder-Mead",
                       options=dict(xatol=1e-4, fatol=1e-3, initial_simplex=x0 + np.r_[[[0, 0, 0]], np.eye(3) * 0.002]))
        if res.fun <= best[0]:
            best = (float(res.fun), res.x)
    xyz = np.asarray(best[1], float)
    if zband is not None:
        xyz[2] = float(np.clip(xyz[2], pz - zband, pz + zband))
    s, vis = _scores(xyz[None], Tc, K, dt, r)
    uv, z = project(Tc, K, circle3(xyz[:2], r, xyz[2]))
    ok = in_image(uv) & (z > 0.03)
    inl = float((_bilinear(dt, uv[ok]) < 2.0).mean()) if ok.any() else 0.0
    return dict(xyz=xyz, score=float(s[0]), vis=float(vis[0]), inlier=inl, uv=uv[ok], edges=e)


def rim_tilt(g, Tc, K, xyz, r=RIM_R, mask_static=None, start_deg=3.5):
    """one grey frame + its accepted LEVEL rim fit xyz -> (tilt deg, level score px, tilted score px): Nelder-Mead over
    (x, y, z, tilt about world x, tilt about world y) of a tilted circle on the edge distance map, started at the level
    fit and at +-start_deg in both axes (best wins). Resolution: on 19 upright in-hand right-wrist frames (e15..e55,
    2026-10-24) 0.1..2 deg typical, 4.5 deg worst (single frame): a gross check only"""
    from scipy.optimize import minimize
    dt, _ = edge_dt(g, mask_static)
    t = np.linspace(0, 2 * np.pi, N_C, endpoint=False)
    U = np.c_[np.cos(t), np.sin(t), np.zeros(N_C)] * r

    def rot(tx, ty):
        cx, sx, cy, sy = np.cos(tx), np.sin(tx), np.cos(ty), np.sin(ty)
        return np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])

    def f(p):
        uv, z = project(Tc, K, p[:3] + U @ rot(p[3], p[4]).T)
        ok = in_image(uv) & (z > 0.03)
        if ok.mean() < MIN_VIS:
            return TRUNC
        return float(np.minimum(_bilinear(dt, uv), TRUNC)[ok].mean())
    xyz = np.asarray(xyz, float)
    s_level, best = f(np.r_[xyz, 0.0, 0.0]), None
    a = np.radians(start_deg)
    for tx0 in (-a, 0.0, a):
        for ty0 in (-a, 0.0, a):
            x0 = np.r_[xyz, tx0, ty0]
            res = minimize(f, x0, method="Nelder-Mead", options=dict(
                xatol=1e-4, fatol=1e-3, maxiter=600,
                initial_simplex=x0 + np.r_[[np.zeros(5)], np.diag([0.002, 0.002, 0.002, 0.02, 0.02])]))
            if best is None or res.fun < best.fun:
                best = res
    n = rot(best.x[3], best.x[4]) @ [0.0, 0.0, 1.0]
    return float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0)))), s_level, float(best.fun)


def rim_accept(d, z_expected, prior_xy, prior_max=RIM_PRIOR_MAX, dz_max=RIM_DZ_MAX, partial=None):
    """reasons a single rim fit is not accepted ([] = accepted). partial = (vis_min, score_max, inlier_min): a fit with
    vis_min <= vis < RIM_VIS_MIN is accepted only if it is also that tight (RIM_PARTIAL); None = full rule"""
    bad = []
    if partial is not None and partial[0] <= d["vis"] < RIM_VIS_MIN:
        if d["score"] > partial[1]:
            bad.append(f"partial rim ({d['vis']:.2f} in view): score {d['score']:.2f} px > {partial[1]}")
        if d["inlier"] < partial[2]:
            bad.append(f"partial rim ({d['vis']:.2f} in view): inliers {d['inlier']:.2f} < {partial[2]}")
        d = dict(d, vis=RIM_VIS_MIN)
    if d["score"] > RIM_SCORE_MAX:
        bad.append(f"score {d['score']:.2f} px > {RIM_SCORE_MAX}")
    if d["inlier"] < RIM_INLIER_MIN:
        bad.append(f"inliers {d['inlier']:.2f} < {RIM_INLIER_MIN}")
    if d["vis"] < RIM_VIS_MIN:
        bad.append(f"rim in view {d['vis']:.2f} < {RIM_VIS_MIN}")
    if abs(d["xyz"][2] - z_expected) > dz_max + 1e-9:
        bad.append(f"rim height {d['xyz'][2]:.4f} vs expected {z_expected:.4f} (> {dz_max * 1000:.0f} mm: bottom / "
                   f"liquid / wrong ring?)")
    if np.linalg.norm(d["xyz"][:2] - np.asarray(prior_xy, float)) > prior_max:
        bad.append(f"{np.linalg.norm(d['xyz'][:2] - np.asarray(prior_xy)) * 1000:.0f} mm from the prior")
    return bad


FIT_POOL = None   # a multiprocessing pool (handover.run_real: spawn workers): the frames fit in parallel, the same fits


def _fit_one(args):
    g, Tc, K, prior_xyz, r, mask_static, fit_kw = args
    return rim_fit(g, Tc, K, prior_xyz, r, mask_static, **fit_kw)


def _tilt_one(args):
    g, Tc, K, xyz, r = args
    return rim_tilt(g, Tc, K, xyz, r)[0]


def rim_tilts(grays, Tc, K, xyzs, r=RIM_R):
    """rim_tilt (deg) of each frame at its fitted centre (FIT_POOL: in parallel)"""
    jobs = [(g, Tc, K, x, r) for g, x in zip(grays, xyzs)]
    return FIT_POOL.map(_tilt_one, jobs) if FIT_POOL is not None and len(jobs) > 1 else [_tilt_one(j) for j in jobs]


def rim_measure(grays, Tc, K, prior_xyz, r=RIM_R, mask_static=None, z_expected=None, prior_max=RIM_PRIOR_MAX,
                dz_max=RIM_DZ_MAX, partial=None, scatter_max=RIM_SCATTER_MAX, outlier=RIM_OUTLIER, keep_min=RIM_KEEP_MIN,
                **fit_kw):
    """static frames (same camera pose) -> dict(ok, xyz median, sd (3,), n accepted, fits, reasons). fit_kw: rim_fit
    options (span / starts / zband ...); prior_max / dz_max: the per-frame acceptance window (rim_accept)"""
    z_exp = float(prior_xyz[2] if z_expected is None else z_expected)
    fits, acc = [], []
    jobs = [(g, Tc, K, prior_xyz, r, mask_static, fit_kw) for g in grays]
    for d in (FIT_POOL.map(_fit_one, jobs) if FIT_POOL is not None and len(jobs) > 1 else map(_fit_one, jobs)):
        d["why"] = rim_accept(d, z_exp, prior_xyz[:2], prior_max, dz_max, partial)
        fits.append(d)
        if not d["why"]:
            acc.append(d["xyz"])
    out = dict(ok=False, xyz=None, sd=None, n=len(acc), fits=fits, reasons=[])
    if len(acc) < min(RIM_MIN_FRAMES, len(grays)) or not acc:
        out["reasons"].append(f"only {len(acc)}/{len(grays)} frames accepted (first refusal: "
                              f"{next((f['why'] for f in fits if f['why']), '-')})")
        return out
    A = np.array(acc)
    dev = np.linalg.norm(A - np.median(A, 0), axis=1)
    keep = dev <= outlier
    if keep.sum() < max(keep_min * len(A), min(RIM_MIN_FRAMES, len(grays))):
        sel, modes = rim_mode_near(A, prior_xyz, outlier, min(RIM_MIN_FRAMES, len(grays)))
        out["modes"] = modes
        if sel is None:
            out["reasons"].append(f"only {int(keep.sum())}/{len(A)} accepted frames within {outlier * 1000:g} mm of "
                                  f"their median (deviations {np.round(dev * 1000, 1).tolist()} mm; modes "
                                  f"{[(m['n'], m['xyz'], m['d_prior']) for m in modes]}: no mode with >= "
                                  f"{min(RIM_MIN_FRAMES, len(grays))} fits {RIM_MODE_MARGIN * 1000:g} mm nearer the "
                                  f"prior than the others)")
            return out
        keep, dev = sel, np.linalg.norm(A - np.median(A[sel], 0), axis=1)
    out["outliers"] = [round(float(x) * 1000, 1) for x in dev[~keep]]
    A = A[keep]
    out["xyz"], out["sd"], out["n"] = np.median(A, 0), A.std(0), len(A)
    if np.max(out["sd"][:2]) > scatter_max:
        out["reasons"].append(f"frame scatter {np.round(out['sd'] * 1000, 2).tolist()} mm > {scatter_max * 1000:g}")
        return out
    out["ok"] = True
    return out


def rim_modes(A, outlier=RIM_OUTLIER):
    """accepted fits (N, 3) -> modes [bool mask]: greedy, the fit with the most neighbours within outlier seeds a mode
    (its members: within outlier of the seed's neighbourhood median), repeated on the rest"""
    left, modes = np.ones(len(A), bool), []
    while left.any():
        idx = np.flatnonzero(left)
        D = np.linalg.norm(A[idx][:, None] - A[idx][None], axis=2)
        seed = idx[int(np.argmax((D <= outlier).sum(1)))]
        c = np.median(A[left & (np.linalg.norm(A - A[seed], axis=1) <= outlier)], 0)
        m = left & (np.linalg.norm(A - c, axis=1) <= outlier)
        if not m.any():
            m = np.zeros(len(A), bool)
            m[seed] = True
        modes.append(m)
        left &= ~m
    return modes


def rim_mode_near(A, prior_xyz, outlier=RIM_OUTLIER, n_min=RIM_MIN_FRAMES):
    """(mask of the mode with >= n_min fits nearest the prior (xy) or None, [dict(n, xyz mm, d_prior mm)])"""
    p = np.asarray(prior_xyz, float)[:2]
    rows, ok = [], []
    for m in rim_modes(A, outlier):
        c = np.median(A[m], 0)
        d = float(np.linalg.norm(c[:2] - p))
        rows.append(dict(n=int(m.sum()), xyz=np.round(c * 1000, 1).tolist(), d_prior=round(d * 1000, 1)))
        if m.sum() >= n_min:
            ok.append((d, len(ok), m))
    ok.sort(key=lambda t: t[:2])
    if not ok or (len(ok) > 1 and ok[1][0] - ok[0][0] < RIM_MODE_MARGIN):
        return None, rows
    return ok[0][2], rows


# ---------------------------------------------------------------------------------------------- tube
def tube_grad(grays, pct=25):
    """persistent gradient magnitude (float32) over frames: the camera-rigid tube / fingers survive"""
    import cv2
    G = []
    for g in grays:
        b = cv2.GaussianBlur(np.asarray(g, np.float32), (3, 3), 0)
        G.append(np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)))
    return np.percentile(np.array(G), pct, 0).astype(np.float32)


def static_mask(G, thr=4.0, grow=5):
    """edges rigid in the camera (from tube_grad) -> bool mask removed from the rim edges"""
    import cv2
    return cv2.dilate((G > thr).astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0


def _subpix(r, i):
    if 0 < i < len(r) - 1:
        a, b, c = r[i - 1], r[i], r[i + 1]
        den = a - 2 * b + c
        return i + (0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0)
    return float(i)


def _robust_line(ys, x, it=4):
    keep = np.ones(len(ys), bool)
    res = np.zeros(len(ys))
    p = np.array([0.0, float(np.median(x))])
    for _ in range(it):
        p = np.polyfit(ys[keep], x[keep], 1)
        res = x - np.polyval(p, ys)
        s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < max(0.7, 3 * s)
    return p[::-1], float(np.std(res[keep])), int(keep.sum())   # (a, b): x = a + b y


def tube_pred(T_cam_tcp, u_tcp, d_top, D, tube_len=0.200, pad_up=0.010):
    """planned tube in the camera frame: dict(mouth, u (bottom -> mouth), pad (point where the fingers start), D,
    len). T_cam_tcp: camera <- TCP-frame (4x4: inv(wrist_T) with the TCP translation), u_tcp: tube axis in that frame"""
    R, t = T_cam_tcp[:3, :3], T_cam_tcp[:3, 3]
    u = R @ np.asarray(u_tcp, float)
    return dict(mouth=t + d_top * u, u=u, pad=t + pad_up * u, tcp=t, D=float(D), len=float(tube_len))


def tube_fit(G, pred, K, D=None, lip_rows=14, pad_rows=8, win=30):
    """tube mouth / axis in the camera frame from the persistent gradient G and the planned tube pred (windows only).
    D: outer diameter (default pred['D']). Returns dict(ok, why, mouth, axis, top, lines, rms, n, w_px)"""
    D = float(pred["D"] if D is None else D)
    f = K[0, 0]
    m_uv, p_uv = project_cam(K, pred["mouth"]), project_cam(K, pred["pad"])
    hw = f * D / 2 / pred["mouth"][2]                       # predicted half width (px) at the mouth depth
    v_pad = int(round(p_uv[1]))
    out = dict(ok=False, why=[], mouth=None, axis=None)
    if not (BAND_TOP + 10 < m_uv[1] < v_pad - 30 and 0 < m_uv[0] < W and v_pad < H):
        out["why"].append(f"planned tube outside the image (mouth px {np.round(m_uv).tolist()}, pad row {v_pad})")
        return out

    def cx(v):   # planned axis column at row v
        return m_uv[0] + (p_uv[0] - m_uv[0]) * (v - m_uv[1]) / (p_uv[1] - m_uv[1])
    # background threshold from columns beside the window (moving background -> ~0 in the low percentile)
    c0 = int(round(cx(m_uv[1])))
    bl = G[int(m_uv[1]):v_pad - 20, max(0, c0 - int(hw) - win - 70):max(1, c0 - int(hw) - win - 10)]
    thr = max(2.5, (np.percentile(bl, 99) if bl.size else 0.0) * 2.0)
    # lip row: first row (from the top) whose strongest window edges exceed half the window maximum
    v0, v1 = max(BAND_TOP, int(m_uv[1]) - 60), v_pad
    rowmax = []
    for v in range(v0, v1):
        c = int(round(cx(v)))
        seg = G[v, max(0, c - int(hw) + 4):min(W, c + int(hw) - 3)]
        rowmax.append(np.sort(seg)[-15:].mean() if seg.size >= 15 else 0.0)
    rowmax = np.asarray(rowmax)
    if not rowmax.size or rowmax.max() <= thr:
        out["why"].append("no tube lip edge in the window")
        return out
    top = v0 + int(np.argmax(rowmax > 0.5 * rowmax.max()))
    ys, xl, xr = [], [], []
    for v in range(top + 12, v_pad - pad_rows):
        c = cx(v)
        lo, hi = int(max(0, c - hw - win)), int(min(W - 1, c + hw + win))
        r = G[v, lo:hi]
        mid = int(round(c)) - lo
        L = np.nonzero(r[:mid] > thr)[0]
        Rr = np.nonzero(r[mid:] > thr)[0]
        if not len(L) or not len(Rr):
            continue
        il = L[0]
        while il + 1 < len(r) and r[il + 1] > r[il]:
            il += 1
        ir = mid + Rr[-1]
        while ir - 1 > 0 and r[ir - 1] > r[ir]:
            ir -= 1
        ys.append(v)
        xl.append(lo + _subpix(r, il))
        xr.append(lo + _subpix(r, ir))
    ys, xl, xr = (np.asarray(a, float) for a in (ys, xl, xr))
    k = ys > top + lip_rows
    if k.sum() < TUBE_MIN_ROWS:
        out["why"].append(f"only {int(k.sum())} silhouette rows (< {TUBE_MIN_ROWS})")
        return out
    pl, sl, nl = _robust_line(ys[k], xl[k])
    pr, sr, nr = _robust_line(ys[k], xr[k])
    # one side lost to a background edge (e20: the left line ran 42 deg across the tube, rms 12 px, the right line
    # exact): re-scan that side only in a band one tube diameter (known D, planned depth) from the good line,
    # strongest edge per row. Both sides bad -> unchanged (refused below)
    b_pl = (p_uv[0] - m_uv[0]) / (p_uv[1] - m_uv[1])           # planned axis slope (px / row)
    tilt = [abs(np.degrees(np.arctan(p[1]) - np.arctan(b_pl))) for p in (pl, pr)]
    good = tuple(s_ <= TUBE_RMS_MAX and n_ >= TUBE_MIN_ROWS and t_ <= TUBE_SIDE_DEG
                 for s_, n_, t_ in ((sl, nl, tilt[0]), (sr, nr, tilt[1])))
    if good[0] != good[1]:
        hw_p = f * D / 2 / pred["pad"][2]
        pg, sgn = (pl, 1.0) if good[0] else (pr, -1.0)
        ys2, xs2 = [], []
        for v in range(top + lip_rows + 1, v_pad - pad_rows):
            w2 = 2 * (hw + (hw_p - hw) * (v - m_uv[1]) / (p_uv[1] - m_uv[1]))
            x_exp, tol = pg[0] + pg[1] * v + sgn * w2, max(6.0, TUBE_RESCAN_TOL * w2)
            lo, hi = int(max(1, x_exp - tol)), int(min(W - 2, x_exp + tol))
            if hi - lo < 3:
                continue
            r = G[v, lo - 1:hi + 2]
            pk = np.nonzero((r[1:-1] > thr) & (r[1:-1] >= r[:-2]) & (r[1:-1] >= r[2:]))[0] + 1
            if len(pk):
                i = pk[np.argmax(r[pk])]
                ys2.append(v)
                xs2.append(lo - 1 + _subpix(r, i))
        if len(ys2) >= TUBE_MIN_ROWS:
            p2, s2, n2 = _robust_line(np.asarray(ys2, float), np.asarray(xs2, float))
            out["rescan"] = dict(side="right" if good[0] else "left", rms_before=round(float(sr if good[0] else sl), 2),
                                 tilt_before=round(float(tilt[0 if good[1] else 1]), 1), rms=round(float(s2), 2), n=n2)
            if good[0]:
                pr, sr, nr = p2, s2, n2
            else:
                pl, sl, nl = p2, s2, n2
    out.update(top=top, lines=(pl, pr), rms=(sl, sr), n=(nl, nr), thr=thr)
    c = K[:2, 2]

    def ray(u, v):
        return np.array([(u - c[0]) / f, (v - c[1]) / f, 1.0])
    y0, y1 = float(top), float(v_pad)
    mid = ray((pl[0] + pr[0]) / 2 + (pl[1] + pr[1]) / 2 * (y0 + y1) / 2, (y0 + y1) / 2)

    def plane(p):
        n = np.cross(ray(p[0] + p[1] * y0, y0), ray(p[0] + p[1] * y1, y1))
        n /= np.linalg.norm(n)
        return n if n @ mid > 0 else -n                       # normal pointing into the tube
    nL, nR = plane(pl), plane(pr)
    d = np.cross(nL, nR)
    d /= np.linalg.norm(d)
    rr = D / 2
    X0 = np.linalg.solve(np.vstack([nL, nR, d]), np.r_[rr, rr, 0.0])
    if d @ pred["u"] < 0:                                     # axis towards the mouth like the plan
        d = -d
    # mouth: the axis point whose end circle (radius D/2, normal d) has its topmost image point on the lip row
    e1 = np.cross(d, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    ph = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    ring = rr * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)

    def vtop(t):
        P = X0 + t * d + ring
        if P[:, 2].min() < 0.03:
            return np.nan
        return float((P[:, 1] / P[:, 2] * f + c[1]).min())
    # bracket by a 1 mm scan around the axis point nearest the planned mouth (stays in front of the camera), then
    # bisection: vtop decreases towards the mouth (the axis points image-up there)
    t0 = float((pred["mouth"] - X0) @ d)
    ts = t0 + np.arange(-0.06, 0.0605, 0.001)
    vs = np.array([vtop(t) for t in ts])
    hit = np.nonzero(np.isfinite(vs[:-1]) & np.isfinite(vs[1:]) & (vs[:-1] >= top) & (vs[1:] < top))[0]
    if not len(hit):
        out["why"].append("lip row not reachable on the fitted axis")
        return out
    t_lo, t_hi = ts[hit[0]], ts[hit[0] + 1]
    for _ in range(40):
        tm = (t_lo + t_hi) / 2
        if vtop(tm) > top:
            t_lo = tm
        else:
            t_hi = tm
    mouth = X0 + (t_lo + t_hi) / 2 * d
    out.update(mouth=mouth, axis=d, w_px=((pr[0] - pl[0]) + (pr[1] - pl[1]) * (top + lip_rows),
                                          (pr[0] - pl[0]) + (pr[1] - pl[1]) * (v_pad - pad_rows)))
    if max(sl, sr) > TUBE_RMS_MAX:
        out["why"].append(f"silhouette line rms {max(sl, sr):.2f} px > {TUBE_RMS_MAX}")
    if min(nl, nr) < TUBE_MIN_ROWS:
        out["why"].append(f"silhouette inliers {min(nl, nr)} < {TUBE_MIN_ROWS}")
    dm = float(np.linalg.norm(mouth - pred["mouth"]))
    if dm > TUBE_PRED_MAX:
        out["why"].append(f"mouth {dm * 1000:.0f} mm from the planned mouth (> {TUBE_PRED_MAX * 1000:.0f})")
    ang = float(np.degrees(np.arccos(np.clip(d @ pred["u"], -1, 1))))
    if ang > TUBE_AXIS_MAX_DEG:
        out["why"].append(f"axis {ang:.1f} deg from the planned axis (> {TUBE_AXIS_MAX_DEG})")
    out["ok"] = not out["why"]
    return out


# ---------------------------------------------------------------------------------------------- synthetic frames
def _background(rng, shape=(H, W), contrast=40.0, blur=9):
    import cv2
    n = rng.normal(0, 1, (shape[0] // 8 + 2, shape[1] // 8 + 2)).astype(np.float32)
    b = cv2.resize(n, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    b = cv2.GaussianBlur(b, (0, 0), blur)
    b = (b - b.mean()) / (b.std() + 1e-9)
    return 120.0 + contrast * b


def render_rim(Tc, K, xyz, r=RIM_R, seed=0, noise=1.0, amp=60.0):
    """grey frame: smooth background, the beaker top seen as a filled ellipse brighter than the background (a single
    step edge on the OUTER rim circle, anti-aliased by 4x supersampling)"""
    import cv2
    rng = np.random.default_rng(seed)
    img = _background(rng, contrast=10.0, blur=25)
    uv, z = project(Tc, K, circle3(xyz[:2], r, xyz[2], 720))
    lay = np.zeros((H * 4, W * 4), np.uint8)
    pts = np.round((uv[z > 0] + 0.5) * 4 - 0.5).astype(np.int32)
    cv2.fillPoly(lay, [pts], 255, cv2.LINE_AA)
    lay = cv2.resize(lay.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) / 255.0
    img = img + amp * lay + rng.normal(0, noise, img.shape)
    img[:BAND_TOP] = 0
    return np.clip(img, 0, 255).astype(np.uint8)


def render_tube(K, pred, n=40, seed=0, ss=3):
    """n grey frames: a moving textured background + the (camera-rigid) tube of pred (cylinder D, from the mouth back
    to the pad point, ray-cast with ss x ss supersampling: exact silhouette and mouth end) + the two finger blocks"""
    import cv2
    rng = np.random.default_rng(seed)
    f, c = K[0, 0], K[:2, 2]
    u, v = np.meshgrid((np.arange(W * ss) + 0.5) / ss - 0.5, (np.arange(H * ss) + 0.5) / ss - 0.5)
    Rd = np.stack([(u - c[0]) / f, (v - c[1]) / f, np.ones_like(u)], -1)
    Rd /= np.linalg.norm(Rd, axis=-1, keepdims=True)
    a, d, r = pred["mouth"], -pred["u"], pred["D"] / 2            # axis from the mouth towards the bottom
    L = float(np.linalg.norm(pred["mouth"] - pred["pad"])) + 0.03
    # exact ray cast of the open tube wall (cylinder radius r, axis parameter t in [0, L] from the mouth): a pixel
    # shows glass if the ray meets the cylinder surface at t in [0, L] (entry or exit wall)
    w0 = -a
    b_ = np.einsum("...j,j->...", Rd, d)
    e_ = float(d @ w0)
    m = Rd - b_[..., None] * d
    nv = w0 - e_ * d
    A = (m * m).sum(-1)
    B = 2 * np.einsum("...j,j->...", m, nv)
    C = float(nv @ nv) - r * r
    disc = B * B - 4 * A * C
    ok = disc >= 0
    sq = np.sqrt(np.where(ok, disc, 0.0))
    mask = np.zeros(A.shape, bool)
    for sgn in (-1.0, 1.0):
        s = (-B + sgn * sq) / (2 * np.where(A < 1e-12, 1e-12, A))
        t = s * b_ + e_
        mask |= ok & (s > 0) & (t >= 0) & (t <= L)
    tube = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    pad_uv = project_cam(K, pred["pad"])
    fing = np.zeros((H, W), np.float32)
    x0, y0 = int(pad_uv[0]), int(pad_uv[1])
    fing[y0:, max(0, x0 - 140):max(0, x0 - int(f * r / pred["pad"][2]) - 2)] = 1.0
    fing[y0:, min(W, x0 + int(f * r / pred["pad"][2]) + 2):min(W, x0 + 140)] = 1.0
    out = []
    for i in range(n):
        bg = _background(rng, contrast=35.0, blur=6)
        img = bg * (1 - tube) + (bg * 0.55 + 95.0) * tube        # glass: brighter, background shows through
        img = img * (1 - fing) + 60.0 * fing
        img += rng.normal(0, 1.0, img.shape)
        img[:BAND_TOP] = 0
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out
