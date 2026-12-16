"""Robot Action (RA) Geometry Planner: 3D narrow-waist/rim refinement and batched IK ranking.

Consumes only the anonymous 3D Geometry Contract emitted by Vision Action (VA).
"""
from __future__ import annotations

import numpy as np


def _scan_axis(
    Pu: np.ndarray,
    other_pts: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    c_xy: np.ndarray,
    table_z: float,
    max_body_grasp: float,
) -> dict | None:
    """Scan local 24 mm windows along `u`, measuring cross-width along `v` and outer jaw clearance."""
    rel = Pu[:, :2] - c_xy
    s = rel @ u
    t = rel @ v
    s_min, s_max = float(s.min()), float(s.max())
    if s_max - s_min < 0.010:
        return None
    half_win = 0.012
    steps = np.arange(s_min + half_win * 0.5, s_max - half_win * 0.5 + 1e-6, 0.010)
    if len(steps) == 0:
        steps = np.array([0.5 * (s_min + s_max)])

    other_s = None
    other_t = None
    other_z = None
    if len(other_pts) > 0:
        o_rel = other_pts[:, :2] - c_xy
        other_s = o_rel @ u
        other_t = o_rel @ v
        other_z = other_pts[:, 2]

    best = None
    max_width = float(max_body_grasp) - 0.004
    for s_mid in steps:
        win = np.abs(s - s_mid) <= half_win
        if int(win.sum()) < 8:
            continue
        t_win = t[win]
        z_win = Pu[win, 2]
        t_lo, t_hi = np.percentile(t_win, [5.0, 95.0])
        w = float(t_hi - t_lo)
        if not (0.010 <= w <= max_width):
            continue
        t_mid = 0.5 * float(t_lo + t_hi)
        top_loc = float(np.percentile(z_win, 95))

        pad_win = (np.abs(s - s_mid) <= 0.025) & (Pu[:, 2] > top_loc - 0.055)
        if int(pad_win.sum()) >= 8:
            if float(np.ptp(t[pad_win])) > float(max_body_grasp):
                continue

        jaw_clear_band = (
            (np.abs(s - s_mid) <= 0.020)
            & (np.abs(t - t_mid) >= w * 0.5 + 0.003)
            & (np.abs(t - t_mid) <= w * 0.5 + 0.028)
            & (Pu[:, 2] > top_loc - 0.055)
        )
        n_col = int(jaw_clear_band.sum())
        if other_s is not None:
            o_col = (
                (np.abs(other_s - s_mid) <= 0.020)
                & (np.abs(other_t - t_mid) >= w * 0.5 + 0.003)
                & (np.abs(other_t - t_mid) <= w * 0.5 + 0.028)
                & (other_z > top_loc - 0.055)
            )
            n_col += int(o_col.sum())
        if n_col > 8:
            continue

        score = -2.0 * abs(float(s_mid)) - 0.8 * w + 0.5 * (top_loc - table_z) - 0.02 * n_col
        if best is None or score > best["score"]:
            c_loc_xy = c_xy + u * float(s_mid) + v * t_mid
            h_loc = max(0.010, top_loc - table_z)
            h_narrow = max(0.005, 0.5 * w)
            yaw_deg = float(np.degrees(np.arctan2(v[1], v[0])))
            best = {
                "score": float(score),
                "center": [float(c_loc_xy[0]), float(c_loc_xy[1]), float(table_z + 0.5 * h_loc)],
                "top_z": top_loc,
                "half": [h_narrow, h_narrow + 0.012, 0.5 * h_loc],
                "yaw_deg": yaw_deg,
                "width": w,
                "n_col": n_col,
            }
    return best


def refine_for_grasp(
    obj: dict,
    all_objs: list[dict],
    max_body_grasp: float,
    table_z: float,
) -> dict:
    """Derive a graspable narrow-waist/handle sub-segment for irregular or wide objects."""
    ref = dict(obj)
    half = np.asarray(obj["half"], float)
    w_narrow = 2.0 * min(float(half[0]), float(half[1]))
    w_long = 2.0 * max(float(half[0]), float(half[1]))
    v_shape_sparse = False
    if w_narrow <= float(max_body_grasp):
        P_chk = obj.get("points")
        if w_long >= 0.11 and w_narrow >= 0.048 and P_chk is not None and len(P_chk) >= 40:
            P_a = np.asarray(P_chk, float)
            c2 = np.asarray(obj["center"][:2], float)
            center_frac = float(np.mean(np.linalg.norm(P_a[:, :2] - c2[None, :], axis=1) <= 0.015))
            if center_frac < 0.12:
                v_shape_sparse = True
        if not v_shape_sparse:
            ref["grasp_refined"] = False
            ref["grasp_hint"] = "body"
            return ref
    if _is_rimmed_container(obj, table_z, max_body_grasp):
        ref["grasp_refined"] = False
        ref["grasp_hint"] = "rim"
        return ref

    P = obj.get("points")
    if P is None or len(P) < 20:
        ref["grasp_refined"] = False
        ref["grasp_hint"] = "too_wide"
        return ref
    P = np.asarray(P, float)
    top_z = float(obj["top_z"])
    Pu = P[P[:, 2] >= max(float(table_z) + 0.006, top_z - 0.06)]
    if len(Pu) < 15:
        Pu = P

    c_xy = np.mean(Pu[:, :2], axis=0)
    centered = Pu[:, :2] - c_xy
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    u = eigvecs[:, idx[0]]
    v = np.array([-u[1], u[0]], dtype=float)

    other_list = [
        np.asarray(o["points"], float)
        for o in (all_objs or [])
        if o is not obj and o.get("points") is not None and len(o["points"]) > 0
    ]
    other_pts = np.vstack(other_list) if other_list else np.zeros((0, 3), dtype=float)

    cand_u = _scan_axis(Pu, other_pts, u, v, c_xy, float(table_z), float(max_body_grasp))
    cand_v = _scan_axis(Pu, other_pts, v, -u, c_xy, float(table_z), float(max_body_grasp))
    cands = [c for c in (cand_u, cand_v) if c is not None]
    if not cands:
        ref["grasp_refined"] = False
        ref["grasp_hint"] = "body" if v_shape_sparse else "too_wide"
        return ref

    best = max(cands, key=lambda c: c["score"])
    if v_shape_sparse and float(best["width"]) > 0.038:
        ref["grasp_refined"] = False
        ref["grasp_hint"] = "body"
        return ref
    ref["raw_center"] = list(obj["center"])
    ref["raw_half"] = list(obj["half"])
    ref["center"] = best["center"]
    ref["top_z"] = best["top_z"]
    ref["half"] = best["half"]
    ref["yaw_deg"] = best["yaw_deg"]
    ref["hollow"] = False
    ref["round"] = False
    ref["grasp_refined"] = True
    ref["grasp_hint"] = "local"
    return ref


def _is_rimmed_container(obj: dict, table_z: float, max_body_grasp: float) -> bool:
    """True for cups, bowls, plates, and trays whose rim surrounds a lower interior cavity."""
    half = np.asarray(obj["half"], float)
    if 2.0 * min(float(half[0]), float(half[1])) <= float(max_body_grasp):
        return False
    P = obj.get("points")
    if P is None or len(P) < 40:
        return bool(obj.get("hollow"))
    P = np.asarray(P, float)
    top_z = float(obj["top_z"])
    if top_z - float(table_z) < 0.014:
        return False
    c_xy = np.mean(P[:, :2], axis=0)
    r = np.linalg.norm(P[:, :2] - c_xy, axis=1)
    r_max = float(np.percentile(r, 95))
    if r_max < 0.035:
        return False
    inner = r < 0.48 * r_max
    outer = r > 0.72 * r_max
    n_in = int(inner.sum())
    n_out = int(outer.sum())
    if n_out < 10:
        return False
    ang_out = np.arctan2(P[outer, 1] - c_xy[1], P[outer, 0] - c_xy[0])
    bins = np.floor((ang_out + np.pi) / (2.0 * np.pi) * 16.0).astype(int) % 16
    if len(np.unique(bins)) < 10:
        return False
    if n_in >= 12:
        rim_z = float(np.percentile(P[outer, 2], 80))
        core_z = float(np.percentile(P[inner, 2], 55))
        core_hi = float(np.percentile(P[inner, 2], 85))
        if (rim_z - core_z) < 0.006 or (rim_z - core_hi) < 0.006:
            return False
        return True
    return bool(obj.get("hollow"))


def _batch_reach(ctl, poses: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Batch-solve reachability for `(tcp, R)` poses and populate `ctl._reach_cache`."""
    from ultra_lavira.core import kin, ra

    if not poses:
        return
    cache = ctl.__dict__.setdefault("_reach_cache", {})
    uncached_keys = []
    uncached_Ts = []
    seen = set()
    arm = ctl.arm
    for tcp, R in poses:
        tcp_a = np.asarray(tcp, float)
        R_a = np.asarray(R, float)
        key = (arm, *np.round(tcp_a, 3), *np.round(R_a.ravel(), 3))
        if key in cache or key in seen:
            continue
        seen.add(key)
        uncached_keys.append(key)
        uncached_Ts.append(kin._T(kin.tcp_to_link6(tcp_a, R_a), R_a))
    if not uncached_keys:
        return

    ik = ra.get_ik()
    seed = ctl.q_home if ctl.q_home is not None else getattr(ik, "q_pref", np.zeros(7, float))
    if len(uncached_keys) >= 2 and hasattr(ik, "solve_many"):
        qs = ik.solve_many(arm, np.asarray(uncached_Ts, float), seed)
        for key, q in zip(uncached_keys, qs):
            cache[key] = q is not None
    else:
        for key, T in zip(uncached_keys, uncached_Ts):
            cache[key] = ik.solve(arm, T, seed) is not None


def _reach_cached(ctl, tcp, R) -> bool:
    tcp_a = np.asarray(tcp, float)
    R_a = np.asarray(R, float)
    key = (ctl.arm, *np.round(tcp_a, 3), *np.round(R_a.ravel(), 3))
    cache = ctl.__dict__.get("_reach_cache")
    if cache is not None and key in cache:
        return bool(cache[key])
    return bool(ctl.reach(tcp_a, R_a))


def _grasp_R_cands(ctl, tcp, finger_dir_deg=None, pitches=(90, 75, 60, 45), up=0.08, square=False) -> list[tuple]:
    from ultra_lavira.core import kin, ra

    tcp_a = np.asarray(tcp, float)
    tcp_up = np.r_[tcp_a[:2], tcp_a[2] + float(up)]
    rad = ra.radial_deg(ctl.arm, tcp_a)
    out = []
    for p in pitches:
        if finger_dir_deg is not None:
            heads = [finger_dir_deg - 90, finger_dir_deg + 90] + (
                [finger_dir_deg, finger_dir_deg + 180] if square else []
            )
            if p < 89:
                heads = heads + [rad, rad + 45, rad - 45, rad + 90]
        else:
            heads = [rad, rad + 45, rad - 45, rad + 90]
        n_al = len(heads) if finger_dir_deg is None else (4 if square else 2)
        heads = sorted(
            heads[:n_al],
            key=lambda h: (not ctl.lut.feasible(ctl.arm, tcp_a, p, ra.wrap180(h - rad)), abs(ra.wrap180(h - rad))),
        ) + heads[n_al:]
        for h in heads:
            R = kin.tool_R(p, h)
            out.append((R, p, h, tcp_a, tcp_up))
    return out


def _rim_geom_candidates(obj: dict, ctl, table_z: float, fingertip_past_tcp: float = 0.010):
    from ultra_lavira.core import kin, ra

    P = obj.get("points")
    if P is None or len(P) < 25:
        return None
    P = np.asarray(P, float)
    c = np.asarray(obj["center"], float)
    top_z = float(obj["top_z"])
    h = max(0.012, top_z - float(table_z))
    b_xy = np.asarray(kin.BASES[ctl.arm], float)[:2]

    rim_band = min(0.012, max(0.005, 0.35 * h))
    P_rim = P[P[:, 2] >= top_z - rim_band]
    if len(P_rim) < 15:
        z_cut = float(np.percentile(P[:, 2], 75))
        P_rim = P[P[:, 2] >= z_cut]
    if len(P_rim) < 10:
        return None

    rim_bite = min(0.024, max(0.008, 0.60 * h))
    rel = P_rim[:, :2] - c[:2]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    rad = np.linalg.norm(rel, axis=1)
    n_bins = 16
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)

    cands: list[dict] = []
    for bi in range(n_bins):
        sel = (ang >= edges[bi]) & (ang < edges[bi + 1])
        if int(sel.sum()) < 4:
            continue
        sec_pts = P_rim[sel]
        sec_rad = rad[sel]
        r_thr = float(np.percentile(sec_rad, 65))
        wall_pts = sec_pts[sec_rad >= r_thr]
        if len(wall_pts) < 2:
            wall_pts = sec_pts
        p_rim = np.median(wall_pts[:, :2], axis=0)
        z_loc = float(np.percentile(wall_pts[:, 2], 80))

        d_nb = np.linalg.norm(P_rim[:, :2] - p_rim[None, :], axis=1)
        nb = P_rim[d_nb <= 0.030, :2]
        outward = p_rim - c[:2]
        out_norm = float(np.linalg.norm(outward))
        if out_norm < 1e-5:
            continue
        outward = outward / out_norm

        flatness = 1.0
        n_vec = outward
        if len(nb) >= 6:
            nb_c = nb - np.mean(nb, axis=0)
            cov = np.cov(nb_c.T)
            evals, evecs = np.linalg.eigh(cov)
            t_vec = evecs[:, 1]
            n_cand = np.array([-t_vec[1], t_vec[0]], float)
            if float(n_cand @ outward) < 0:
                n_cand = -n_cand
            if float(n_cand @ outward) > 0.55:
                n_vec = n_cand
                flatness = float(evals[1] / max(float(evals[0]), 1e-7))

        p_grasp = p_rim - n_vec * 0.002
        d_base = float(np.linalg.norm(p_grasp - b_xy))
        corner_pen = 0.0 if flatness >= 3.0 else 0.25
        score = -d_base - corner_pen + 0.003 * min(flatness, 15.0)
        cands.append({
            "p_grasp": p_grasp,
            "n_vec": n_vec,
            "z_loc": min(z_loc, top_z),
            "score": score,
        })

    if not cands:
        return None
    cands.sort(key=lambda x: x["score"], reverse=True)

    open_g = 0.68
    min_tip_clear = max(0.016, float(ra.MIN_TCP_Z) - float(ra.TABLE_Z) - float(fingertip_past_tcp))
    valid: list[tuple[np.ndarray, float]] = []
    for cand in cands[:8]:
        z_floor_tcp = max(float(table_z) + min_tip_clear + float(fingertip_past_tcp), float(ra.MIN_TCP_Z))
        z_bite_tcp = max(cand["z_loc"] - rim_bite, float(table_z) + min_tip_clear) + float(fingertip_past_tcp)
        z_use = max(min(z_bite_tcp, cand["z_loc"] - 0.005), z_floor_tcp)

        n_v = cand["n_vec"]
        t_v = np.array([-n_v[1], n_v[0]], float)
        dP = P[:, :2] - cand["p_grasp"][None, :]
        dn = dP @ n_v
        dt = dP @ t_v
        z_above_tip = P[:, 2] >= (z_use - float(fingertip_past_tcp) + 0.004)
        wall_hit = int(((np.abs(dn) <= 0.012) & (np.abs(dt) <= 0.015) & z_above_tip).sum())
        if wall_hit < 2:
            continue
        finger_col = int((
            (np.abs(dn) >= 0.022) & (np.abs(dn) <= 0.032) & (np.abs(dt) <= 0.010) & (P[:, 2] >= z_use - 0.002)
        ).sum())
        if finger_col > 8:
            continue

        tcp = np.array([cand["p_grasp"][0], cand["p_grasp"][1], z_use], float)
        fdeg = float(np.degrees(np.arctan2(cand["n_vec"][1], cand["n_vec"][0])))
        valid.append((tcp, fdeg))
    if not valid:
        return None
    return c, open_g, valid


def _build_rim_grasp_cands(ctl, rim_spec) -> tuple[list[tuple], list[tuple], list[tuple]]:
    _c, _open_g, valid = rim_spec
    all_cands: list[tuple] = []
    tier1: list[tuple] = []
    tier2: list[tuple] = []
    for idx, (tcp, fdeg) in enumerate(valid):
        cs = _grasp_R_cands(ctl, tcp, finger_dir_deg=fdeg, pitches=(90, 75))
        for item in cs:
            all_cands.append(item)
            if idx < 2 and item[1] == 90:
                tier1.append(item)
            else:
                tier2.append(item)
    return all_cands, tier1, tier2


def _finish_rim_gp(c: np.ndarray, open_g: float, table_z: float, hit: tuple) -> dict:
    from ultra_lavira.core import ra

    R, pitch, _head, tcp, _tcp_up = hit
    tcp_use = np.asarray(tcp, float)
    if pitch < 89:
        tcp_use = np.r_[tcp_use[:2], max(tcp_use[2], float(table_z) + 0.032, float(ra.MIN_TCP_Z) + 0.010)]
    return {
        "tcp": tcp_use,
        "R": R,
        "pitch": pitch,
        "mode": "rim",
        "hold_dxy": tcp_use[:2] - c[:2],
        "hold_dz": float(tcp_use[2] - float(table_z)),
        "open": open_g,
    }


def plan_rim_from_points(
    obj: dict,
    ctl,
    table_z: float,
    fingertip_past_tcp: float = 0.010,
) -> dict | None:
    """Point-cloud-exact rim grasp for circular bowls/plates and rectangular trays."""
    rim_spec = _rim_geom_candidates(obj, ctl, table_z, fingertip_past_tcp=fingertip_past_tcp)
    if rim_spec is None:
        return None
    c, open_g, _valid = rim_spec
    all_cands, tier1, tier2 = _build_rim_grasp_cands(ctl, rim_spec)

    poses1 = []
    for R, _p, _h, tcp, tcp_up in tier1:
        poses1.append((tcp, R))
        poses1.append((tcp_up, R))
    _batch_reach(ctl, poses1)
    tier1_set = {id(x) for x in tier1}
    for item in all_cands:
        if id(item) not in tier1_set:
            break
        R, _p, _h, tcp, tcp_up = item
        if _reach_cached(ctl, tcp, R) and _reach_cached(ctl, tcp_up, R):
            return _finish_rim_gp(c, open_g, table_z, item)

    poses2 = []
    for R, _p, _h, tcp, tcp_up in tier2:
        poses2.append((tcp, R))
        poses2.append((tcp_up, R))
    _batch_reach(ctl, poses2)
    for item in all_cands:
        R, _p, _h, tcp, tcp_up = item
        if _reach_cached(ctl, tcp, R) and _reach_cached(ctl, tcp_up, R):
            return _finish_rim_gp(c, open_g, table_z, item)
    return None


def _build_body_grasp_spec(ctl, obj: dict, pitches=(90, 75, 60, 45)):
    from ultra_lavira.core import kin, ra

    c = np.asarray(obj["center"], float)
    half = np.asarray(obj["half"], float)
    top = float(obj["top_z"])
    yaw = float(obj.get("yaw_deg", 0.0))
    if 2 * min(half[0], half[1]) <= ra.MAX_BODY_GRASP:
        depth = 0.055 if 2 * half[2] > 0.12 else 0.25 * 2 * half[2]
        tcp = np.r_[c[:2], max(top - depth, ra.MIN_TCP_Z)]
        cands = _grasp_R_cands(
            ctl,
            tcp,
            finger_dir_deg=yaw if half[0] <= half[1] else yaw + 90,
            pitches=pitches,
            square=abs(half[0] - half[1]) < 0.004,
        )
        mode = "body"
    elif obj.get("hollow"):
        b = kin.BASES[ctl.arm][:2]
        d = (b - c[:2]) / max(1e-6, np.linalg.norm(b - c[:2]))
        tcp = np.r_[c[:2] + d * (max(half[0], half[1]) - 0.006), max(top - ra.RIM_DEPTH, ra.MIN_TCP_Z)]
        cands = _grasp_R_cands(
            ctl,
            tcp,
            finger_dir_deg=float(np.degrees(np.arctan2(d[1], d[0]))),
            pitches=tuple(p for p in pitches if p >= 60) or (60,),
        )
        mode = "rim"
    else:
        return None
    tier1 = [x for x in cands if x[1] == pitches[0]]
    tier2 = [x for x in cands if x[1] != pitches[0]]
    return {"mode": mode, "c": c, "half": half, "top": top, "all": cands, "tier1": tier1, "tier2": tier2}


def _finish_body_gp(spec: dict, hit: tuple) -> dict:
    from ultra_lavira.core import ra

    R, pitch, _head, tcp, _tcp_up = hit
    tcp_use = np.asarray(tcp, float)
    if pitch < 89:
        tcp_use = np.r_[tcp_use[:2], max(tcp_use[2], ra.MIN_TCP_Z + 0.012)]
    c = spec["c"]
    half = spec["half"]
    top = spec["top"]
    return {
        "tcp": tcp_use,
        "R": R,
        "pitch": pitch,
        "mode": spec["mode"],
        "hold_dxy": tcp_use[:2] - c[:2],
        "hold_dz": tcp_use[2] - (top - 2 * half[2]),
        "open": 1.0,
    }


def batch_place_plan(
    ctl,
    gp: dict,
    xy,
    support_top_z: float,
    carry_z: float,
    clearance: float = 0.010,
    dpsi_target=None,
    dpsi_tol=None,
):
    """Batched equivalent of `ra.place_plan` using `_batch_reach`."""
    from ultra_lavira.core import ra

    if dpsi_target is None:
        cands = (0, 30, -30, 60, -60, 90, -90, 135, -135, 180)
    else:
        tol = 10 if dpsi_tol is None else dpsi_tol
        cands = tuple(dpsi_target + d for d in (0, tol / 2, -tol / 2, tol, -tol))

    xy_arr = np.asarray(xy, float)[:2]
    hold_dxy = np.asarray(gp["hold_dxy"], float)[:2]
    z_place = float(support_top_z) + float(gp["hold_dz"]) + float(clearance)
    cz = float(carry_z)

    poses = []
    meta = []
    for dpsi in cands:
        Rz = ra.Rz(dpsi)
        R = Rz @ gp["R"]
        dxy = Rz[:2, :2] @ hold_dxy
        tcp_p = np.r_[xy_arr + dxy, z_place]
        tcp_c = np.r_[xy_arr + dxy, cz]
        poses.append((tcp_p, R))
        poses.append((tcp_c, R))
        meta.append((R, dxy, float(dpsi), tcp_p, tcp_c))

    _batch_reach(ctl, poses)
    for R, dxy, dpsi, tcp_p, tcp_c in meta:
        if _reach_cached(ctl, tcp_p, R) and _reach_cached(ctl, tcp_c, R):
            return R, dxy, dpsi
    return None


def evaluate_and_rank(
    objs: list[dict],
    ctl,
    place_xy_world,
    place_z_world: float,
    max_body_grasp: float,
    table_z: float,
    *,
    drop_radius: float = 0.09,
    skip_centers=(),
    skip_radius: float = 0.045,
    carry_z_min: float | None = None,
) -> tuple[list[dict], list[dict]]:
    """Pre-check grasp and place IK feasibility for all detected objects and rank targets."""
    from ultra_lavira.core import kin, ra

    pxy = np.asarray(place_xy_world, float)[:2]
    b_xy = np.asarray(kin.BASES[ctl.arm], float)[:2]

    entries: list[dict] = []
    for o in objs:
        c2 = np.asarray(o["center"][:2], float)
        in_circle = float(np.linalg.norm(c2 - pxy)) < float(drop_radius)
        side_margin = 0.18 if float(pxy[0]) >= 0.40 else 0.14
        side_y_span = 0.34 if float(pxy[0]) >= 0.40 else 0.28
        in_side_basket = (
            float(pxy[0]) >= 0.34
            and float(c2[0]) >= float(pxy[0]) - side_margin
            and abs(float(c2[1]) - float(pxy[1])) <= side_y_span
        )
        o["in_drop_zone"] = bool(in_circle or in_side_basket)
        o["skipped"] = any(
            float(np.linalg.norm(c2 - np.asarray(sc, float)[:2])) < float(skip_radius)
            for sc in (skip_centers or ())
        )
        o["graspable"] = False
        o["grasp_mode"] = None
        o["grasp_plan"] = None
        o["grasp_obj"] = o
        o["skip_reason"] = None

        if o["in_drop_zone"]:
            o["skip_reason"] = "in_drop_zone"
            continue
        if o["skipped"]:
            o["skip_reason"] = "done_or_failed"
            continue

        is_rim = _is_rimmed_container(o, table_z, max_body_grasp)
        rim_spec = _rim_geom_candidates(o, ctl, table_z) if is_rim else None
        rim_pack = _build_rim_grasp_cands(ctl, rim_spec) if rim_spec is not None else None

        ref_body = refine_for_grasp(o, objs, max_body_grasp, table_z)
        if not is_rim:
            ref_body["hollow"] = False
        too_wide_round = False
        if not ref_body.get("grasp_refined"):
            P_obj = ref_body.get("points")
            h_obj = float(ref_body["top_z"]) - float(table_z)
            top_span_xy = None
            if P_obj is not None and len(P_obj) >= 30 and h_obj >= 0.032:
                P_arr = np.asarray(P_obj, float)
                band = 0.024 if h_obj >= 0.120 else min(0.016, 0.30 * h_obj)
                min_top_pts = 10 if h_obj >= 0.120 else 20
                P_top = P_arr[P_arr[:, 2] >= float(ref_body["top_z"]) - band]
                if len(P_top) >= min_top_pts:
                    lo_xy = np.percentile(P_top[:, :2], 5.0, axis=0)
                    hi_xy = np.percentile(P_top[:, :2], 95.0, axis=0)
                    c_top_xy = 0.5 * (lo_xy + hi_xy)
                    top_span_xy = hi_xy - lo_xy
                    shift = c_top_xy - np.asarray(ref_body["center"][:2], float)
                    sh_norm = float(np.linalg.norm(shift))
                    if 0.002 < sh_norm <= 0.024:
                        ref_body["center"] = [float(c_top_xy[0]), float(c_top_xy[1]), float(ref_body["center"][2])]
                    elif sh_norm > 0.024:
                        c_clamped = np.asarray(ref_body["center"][:2], float) + shift * (0.024 / sh_norm)
                        ref_body["center"] = [float(c_clamped[0]), float(c_clamped[1]), float(ref_body["center"][2])]

            rh = np.asarray(ref_body["half"], float)
            s_min = 2.0 * min(float(rh[0]), float(rh[1]))
            s_max = 2.0 * max(float(rh[0]), float(rh[1]))
            is_round_wide = (s_max > float(max_body_grasp)) and ((s_max / max(s_min, 1e-4)) <= 1.25)
            if (not is_round_wide) and (top_span_xy is not None):
                tx_min, tx_max = float(min(top_span_xy[0], top_span_xy[1])), float(max(top_span_xy[0], top_span_xy[1]))
                if tx_max > float(max_body_grasp) and (tx_max / max(tx_min, 1e-4)) <= 1.25:
                    is_round_wide = True
                    s_max = tx_max
            if is_round_wide:
                if s_max > 0.074:
                    too_wide_round = True
                    ref_body["grasp_hint"] = "too_wide"
                else:
                    ref_body["half"] = [min(float(rh[0]), float(rh[1])), max(float(rh[0]), float(rh[1])) + 0.008, float(rh[2])]
                    ref_body["yaw_deg"] = 0.0
                    ref_body["round"] = False

        body_spec = None if too_wide_round else _build_body_grasp_spec(ctl, ref_body)
        entries.append({
            "o": o,
            "is_rim": is_rim,
            "rim_spec": rim_spec,
            "rim_pack": rim_pack,
            "ref_body": ref_body,
            "body_spec": body_spec,
            "gp": None,
            "ref": ref_body,
            "from_rim": False,
        })

    # Pass 2: Tier-1 batched reachability across all objects
    poses_t1: list[tuple[np.ndarray, np.ndarray]] = []
    for e in entries:
        if e["rim_pack"] is not None:
            for R, _p, _h, tcp, tcp_up in e["rim_pack"][1]:
                poses_t1.append((tcp, R))
                poses_t1.append((tcp_up, R))
        elif e["body_spec"] is not None:
            for R, _p, _h, tcp, tcp_up in e["body_spec"]["tier1"]:
                poses_t1.append((tcp, R))
                poses_t1.append((tcp_up, R))
    _batch_reach(ctl, poses_t1)

    for e in entries:
        if e["rim_pack"] is not None:
            all_cands, tier1, _tier2 = e["rim_pack"]
            t1_ids = {id(x) for x in tier1}
            for item in all_cands:
                if id(item) not in t1_ids:
                    break
                R, _p, _h, tcp, tcp_up = item
                if _reach_cached(ctl, tcp, R) and _reach_cached(ctl, tcp_up, R):
                    c, open_g, _v = e["rim_spec"]
                    e["gp"] = _finish_rim_gp(c, open_g, table_z, item)
                    ref_r = dict(e["o"])
                    ref_r["grasp_refined"] = False
                    ref_r["grasp_hint"] = "rim"
                    e["ref"] = ref_r
                    e["from_rim"] = True
                    break
        elif e["body_spec"] is not None:
            for item in e["body_spec"]["tier1"]:
                R, _p, _h, tcp, tcp_up = item
                if _reach_cached(ctl, tcp, R) and _reach_cached(ctl, tcp_up, R):
                    e["gp"] = _finish_body_gp(e["body_spec"], item)
                    e["ref"] = e["ref_body"]
                    break

    # Pass 3: Tier-2 batched reachability for unresolved objects
    poses_t2: list[tuple[np.ndarray, np.ndarray]] = []
    for e in entries:
        if e["gp"] is not None:
            continue
        if e["rim_pack"] is not None:
            for R, _p, _h, tcp, tcp_up in e["rim_pack"][2]:
                poses_t2.append((tcp, R))
                poses_t2.append((tcp_up, R))
            if e["body_spec"] is not None:
                for R, _p, _h, tcp, tcp_up in e["body_spec"]["tier1"]:
                    poses_t2.append((tcp, R))
                    poses_t2.append((tcp_up, R))
        elif e["body_spec"] is not None:
            for R, _p, _h, tcp, tcp_up in e["body_spec"]["tier2"]:
                poses_t2.append((tcp, R))
                poses_t2.append((tcp_up, R))
    if poses_t2:
        _batch_reach(ctl, poses_t2)

    rim_fallback_t2: list[dict] = []
    for e in entries:
        if e["gp"] is not None:
            continue
        if e["rim_pack"] is not None:
            for item in e["rim_pack"][0]:
                R, _p, _h, tcp, tcp_up = item
                if _reach_cached(ctl, tcp, R) and _reach_cached(ctl, tcp_up, R):
                    c, open_g, _v = e["rim_spec"]
                    e["gp"] = _finish_rim_gp(c, open_g, table_z, item)
                    ref_r = dict(e["o"])
                    ref_r["grasp_refined"] = False
                    ref_r["grasp_hint"] = "rim"
                    e["ref"] = ref_r
                    e["from_rim"] = True
                    break
            if e["gp"] is None and e["body_spec"] is not None:
                for item in e["body_spec"]["tier1"]:
                    R, _p, _h, tcp, tcp_up = item
                    if _reach_cached(ctl, tcp, R) and _reach_cached(ctl, tcp_up, R):
                        e["gp"] = _finish_body_gp(e["body_spec"], item)
                        e["ref"] = e["ref_body"]
                        break
                if e["gp"] is None and e["body_spec"]["tier2"]:
                    rim_fallback_t2.append(e)
        elif e["body_spec"] is not None:
            for item in e["body_spec"]["all"]:
                R, _p, _h, tcp, tcp_up = item
                if _reach_cached(ctl, tcp, R) and _reach_cached(ctl, tcp_up, R):
                    e["gp"] = _finish_body_gp(e["body_spec"], item)
                    e["ref"] = e["ref_body"]
                    break

    if rim_fallback_t2:
        poses_fb: list[tuple[np.ndarray, np.ndarray]] = []
        for e in rim_fallback_t2:
            for R, _p, _h, tcp, tcp_up in e["body_spec"]["tier2"]:
                poses_fb.append((tcp, R))
                poses_fb.append((tcp_up, R))
        _batch_reach(ctl, poses_fb)
        for e in rim_fallback_t2:
            for item in e["body_spec"]["all"]:
                R, _p, _h, tcp, tcp_up = item
                if _reach_cached(ctl, tcp, R) and _reach_cached(ctl, tcp_up, R):
                    e["gp"] = _finish_body_gp(e["body_spec"], item)
                    e["ref"] = e["ref_body"]
                    break

    # Pass 4: Batched palm-clearance & table-clearance Z clamp (body grasps only)
    clamp_items: list[tuple[dict, np.ndarray]] = []
    for e in entries:
        gp = e["gp"]
        if gp is None or e["from_rim"]:
            continue
        ref = e["ref"]
        min_safe_tcp_z = float(table_z) + 0.020
        h_ref = float(ref["top_z"]) - float(table_z)
        palm_bite = 0.017 if h_ref >= 0.120 else 0.025
        min_palm_tcp_z = float(ref["top_z"]) - palm_bite
        z_lo = max(min_safe_tcp_z, min_palm_tcp_z)
        if float(gp["tcp"][2]) < z_lo:
            tcp_safe = np.asarray(gp["tcp"], float).copy()
            tcp_safe[2] = z_lo
            clamp_items.append((e, tcp_safe))
    if clamp_items:
        _batch_reach(ctl, [(tcp_safe, e["gp"]["R"]) for e, tcp_safe in clamp_items])
        for e, tcp_safe in clamp_items:
            if _reach_cached(ctl, tcp_safe, e["gp"]["R"]):
                e["gp"] = dict(e["gp"], tcp=tcp_safe, hold_dz=float(tcp_safe[2] - float(table_z)))

    # Pass 5: Cross-object batched place reachability check
    place_entries: list[dict] = []
    for e in entries:
        if e["gp"] is None:
            e["o"]["skip_reason"] = (
                e["ref"].get("grasp_hint") if e["ref"].get("grasp_hint") == "too_wide" else "no_grasp_ik"
            )
            continue
        gp = e["gp"]
        ref = e["ref"]
        cz = max(
            float(carry_z_min if carry_z_min is not None else float(table_z) + 0.16),
            float(ref["top_z"]) + 0.10,
            float(place_z_world) + float(gp["hold_dz"]) + 0.08,
        )
        e["cz"] = cz
        hold_dxy = np.asarray(gp["hold_dxy"], float)[:2]
        z_place = float(place_z_world) + float(gp["hold_dz"]) + 0.010
        pm_t1 = []
        pm_t2 = []
        for dpsi in (0, 30, -30, 60, -60, 90, -90, 135, -135, 180):
            Rz = ra.Rz(dpsi)
            R = Rz @ gp["R"]
            dxy = Rz[:2, :2] @ hold_dxy
            tcp_p = np.r_[pxy + dxy, z_place]
            tcp_c = np.r_[pxy + dxy, cz]
            row = (R, dxy, float(dpsi), tcp_p, tcp_c)
            if dpsi in (0, 30, -30):
                pm_t1.append(row)
            else:
                pm_t2.append(row)
        e["pm_t1"] = pm_t1
        e["pm_t2"] = pm_t2
        e["pp"] = None
        place_entries.append(e)

    if place_entries:
        p_poses1: list[tuple[np.ndarray, np.ndarray]] = []
        for e in place_entries:
            for R, _dxy, _dpsi, tcp_p, tcp_c in e["pm_t1"]:
                p_poses1.append((tcp_p, R))
                p_poses1.append((tcp_c, R))
        _batch_reach(ctl, p_poses1)

        need_p2: list[dict] = []
        for e in place_entries:
            for R, dxy, dpsi, tcp_p, tcp_c in e["pm_t1"]:
                if _reach_cached(ctl, tcp_p, R) and _reach_cached(ctl, tcp_c, R):
                    e["pp"] = (R, dxy, dpsi)
                    break
            if e["pp"] is None:
                need_p2.append(e)

        if need_p2:
            p_poses2: list[tuple[np.ndarray, np.ndarray]] = []
            for e in need_p2:
                for R, _dxy, _dpsi, tcp_p, tcp_c in e["pm_t2"]:
                    p_poses2.append((tcp_p, R))
                    p_poses2.append((tcp_c, R))
            _batch_reach(ctl, p_poses2)
            for e in need_p2:
                for R, dxy, dpsi, tcp_p, tcp_c in e["pm_t2"]:
                    if _reach_cached(ctl, tcp_p, R) and _reach_cached(ctl, tcp_c, R):
                        e["pp"] = (R, dxy, dpsi)
                        break

    graspable: list[dict] = []
    for e in place_entries:
        o = e["o"]
        if e["pp"] is None:
            o["skip_reason"] = "no_place_ik"
            continue
        gp = dict(e["gp"])
        cz = e["cz"]
        gp["_place_plan_cache"] = {
            "key": (round(float(pxy[0]), 4), round(float(pxy[1]), 4), round(float(place_z_world), 4), round(cz, 4)),
            "pp": e["pp"],
        }
        ref = e["ref"]
        o["grasp_obj"] = ref
        o["grasp_plan"] = gp
        o["graspable"] = True
        o["grasp_mode"] = "local" if ref.get("grasp_refined") else str(gp.get("mode", "body"))
        o["carry_z_est"] = round(cz, 4)
        graspable.append(o)

    def _rank_key(o: dict) -> tuple:
        qsc = float(o.get("query_score", 0.0))
        mode_prio = 2 if o.get("grasp_mode") in ("body", "local") else 1
        top_z = float(o["top_z"])
        d_base = float(np.linalg.norm(np.asarray(o["center"][:2], float) - b_xy))
        sc = float(o.get("score", 0.0))
        return (round(qsc, 3), mode_prio, round(top_z, 3), round(-d_base, 3), round(sc, 3))

    ranked = sorted(graspable, key=_rank_key, reverse=True)
    return objs, ranked


rank_targets = evaluate_and_rank
