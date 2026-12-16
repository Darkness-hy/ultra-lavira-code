"""Vision Action (VA): Pixels-to-3D Geometry Contract for tabletop RGB-D scenes.

Turns calibrated RGB-D frames into anonymous 3D surface geometry and support planes
using local open-vocabulary detection (YOLOE) + SAM 2.1 + depth foreground fallback,
with zero cloud LLM/VLM calls.
"""
from __future__ import annotations

import re
import time

import cv2
import numpy as np
from scipy import ndimage

DEFAULT_WORKSPACE_BASE = {
    "x": (0.20, 0.85),
    "y": (-0.50, 0.50),
    "z_min": 0.004,
    "z_max": 0.40,
}

BG_LABELS = frozenset({
    "still life", "studio shot", "table", "dining table", "desk", "floor", "wall",
    "mat", "mousepad", "person", "hand", "arm", "robot", "background",
    "surface", "countertop", "workbench", "sink", "shelf", "cabinet",
    "door", "curtain", "counter", "ledge", "panel", "frame",
    "flame", "light", "reflection", "glare", "shadow", "flare", "beam", "glow", "laser", "spark",
})

COLOR_SYNONYMS = {
    "gray": "grey",
    "magenta": "pink",
    "rose": "pink",
    "violet": "purple",
    "lime": "green",
    "cyan": "blue",
    "teal": "blue",
}

ALL_COLOR_WORDS = frozenset({
    "red", "orange", "yellow", "green", "blue", "pink", "purple", "white", "black", "grey",
} | set(COLOR_SYNONYMS.keys()))

STOPWORDS = frozenset({"the", "a", "an", "on", "table", "in", "of", "with"})
GENERIC_NOUNS = frozenset({"object", "item", "thing", "stuff", "prop"})


def _normalize_color_word(tok: str) -> str | None:
    t = tok.strip().lower()
    if t in COLOR_SYNONYMS:
        return COLOR_SYNONYMS[t]
    if t in ALL_COLOR_WORDS:
        return t
    return None


def _parse_prompt_query(phrase: str) -> tuple[set[str], list[str]]:
    tokens = [t for t in re.findall(r"[a-z0-9]+", str(phrase).lower()) if t not in STOPWORDS]
    colors: set[str] = set()
    nouns: list[str] = []
    for t in tokens:
        cw = _normalize_color_word(t)
        if cw is not None:
            colors.add(cw)
        else:
            nouns.append(t)
    return colors, nouns


def expand_text_prompts(prompts: list[str] | str | None) -> tuple[list[str], list[str]]:
    """Expand user target query strings into `(user_queries, server_prompts)`."""
    if not prompts:
        return [], []
    if isinstance(prompts, str):
        raw = [p.strip() for p in re.split(r"[,;]+", prompts) if p.strip()]
    else:
        raw = [str(p).strip() for p in prompts if str(p).strip()]
    server: list[str] = []
    for q in raw:
        if q not in server:
            server.append(q)
        _, nouns = _parse_prompt_query(q)
        if nouns:
            noun_phrase = " ".join(nouns)
            if noun_phrase not in server:
                server.append(noun_phrase)
    if server and "object" not in server:
        server.append("object")
    return raw, server


def _color_tag(rgb: np.ndarray, mask: np.ndarray | None) -> str:
    """Fast dominant HSV colour tag over masked object pixels."""
    if mask is None or not np.any(mask):
        return "unknown"
    pts = np.asarray(rgb, np.uint8)[mask]
    if len(pts) == 0:
        return "unknown"
    if len(pts) > 400:
        step = max(1, len(pts) // 400)
        pts = pts[::step]
    hsv = cv2.cvtColor(pts.reshape(1, -1, 3), cv2.COLOR_RGB2HSV)[0].astype(float)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    med_v = float(np.median(v))
    med_s = float(np.median(s))
    if med_v < 55:
        return "black"
    if med_s < 42:
        return "white" if med_v > 165 else "grey"
    sat_mask = (s >= 42) & (v >= 45)
    hue_vals = h[sat_mask] if np.any(sat_mask) else h
    mh = float(np.median(hue_vals))
    if mh < 7 or mh >= 174:
        return "red"
    if mh < 21:
        return "orange"
    if mh < 35:
        return "yellow"
    if mh < 86:
        return "green"
    if mh < 126:
        return "blue"
    if mh < 152:
        return "purple"
    return "pink"


def _fast_backproject(v: dict) -> np.ndarray:
    """Fast float32 depth back-projection into world frame (H, W, 3)."""
    D = np.asarray(v["depth"], np.float32)
    H, W = D.shape
    K = np.asarray(v["intrinsic_matrix"], np.float32)
    T = (np.asarray(v["extrinsic_matrix"], np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0])).astype(np.float32)
    u = (np.arange(W, dtype=np.float32) - K[0, 2]) / K[0, 0]
    vv = (np.arange(H, dtype=np.float32) - K[1, 2]) / K[1, 1]
    bad = (~np.isfinite(D)) | (D <= 0.01)
    D_clean = np.where(bad, np.nan, D)
    x = D_clean * u[None, :]
    y = D_clean * vv[:, None]
    R = T[:3, :3]
    t = T[:3, 3]
    pw = np.empty((H, W, 3), dtype=np.float32)
    pw[..., 0] = x * R[0, 0] + y * R[0, 1] + D_clean * R[0, 2] + t[0]
    pw[..., 1] = x * R[1, 0] + y * R[1, 1] + D_clean * R[1, 2] + t[1]
    pw[..., 2] = x * R[2, 0] + y * R[2, 1] + D_clean * R[2, 2] + t[2]
    return pw


def _workspace_mask(pw: np.ndarray, cell: dict | None) -> tuple[np.ndarray, dict]:
    H, W = pw.shape[:2]
    stride = 2 if W >= 480 else 1
    pw_s = np.asarray(pw[::stride, ::stride], np.float32)
    z_ok = np.isfinite(pw_s[..., 2])
    if cell is None:
        mask_s = z_ok & (pw_s[..., 0] >= -0.75) & (pw_s[..., 0] <= 0.75) & (pw_s[..., 1] >= -0.50) & (pw_s[..., 1] <= 0.45)
        mask = cv2.resize(mask_s.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if stride > 1 else mask_s
        return mask, {"frame": "world", "x": (-0.75, 0.75), "y": (-0.50, 0.45)}
    from ultra_lavira.franka import robot_spec as RS

    wb = cell.get("workspace_base") or {}
    x_rng = wb.get("x", DEFAULT_WORKSPACE_BASE["x"])
    y_rng = wb.get("y", DEFAULT_WORKSPACE_BASE["y"])
    # Stay >= 0.29 m in front of Franka base column for J4 self-collision margin
    x_lo, x_hi = max(float(x_rng[0]) - 0.03, 0.29), float(x_rng[1]) + 0.03
    y_lo, y_hi = float(y_rng[0]) - 0.03, float(y_rng[1]) + 0.03

    Tb_inv = np.linalg.inv(RS.T_world_base(cell))
    Tb_inv32 = Tb_inv.astype(np.float32)
    flat = pw_s[z_ok]
    if len(flat) == 0:
        return np.zeros((H, W), dtype=bool), {"frame": "base", "x": (x_lo, x_hi), "y": (y_lo, y_hi), "Tb_inv": Tb_inv}
    pb = flat @ Tb_inv32[:3, :3].T + Tb_inv32[:3, 3]
    # Exclude rear-left corner behind the side drop zone (x_base < 0.38 and y_base < -0.18)
    rear_corner = (pb[:, 0] < 0.38) & (pb[:, 1] < -0.18)
    inside = (pb[:, 0] >= x_lo) & (pb[:, 0] <= x_hi) & (pb[:, 1] >= y_lo) & (pb[:, 1] <= y_hi) & (~rear_corner)
    # Active pick-zone mask excludes far-side drop basket (y_base < -0.28) during continuous watch
    inside_pick = (pb[:, 0] >= x_lo) & (pb[:, 0] <= x_hi) & (pb[:, 1] >= max(y_lo, -0.28)) & (pb[:, 1] <= y_hi) & (~rear_corner)
    mask_s = np.zeros(pw_s.shape[:2], dtype=bool)
    mask_s[z_ok] = inside
    pick_s = np.zeros(pw_s.shape[:2], dtype=bool)
    pick_s[z_ok] = inside_pick
    mask = cv2.resize(mask_s.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if stride > 1 else mask_s
    pick_mask = cv2.resize(pick_s.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if stride > 1 else pick_s
    return mask, {"frame": "base", "x": (x_lo, x_hi), "y": (y_lo, y_hi), "Tb_inv": Tb_inv, "pick_mask": pick_mask}


def _point_in_ws(center_world: np.ndarray, ws_info: dict) -> bool:
    c = np.asarray(center_world, float)[:3]
    if ws_info["frame"] == "base":
        pb = ws_info["Tb_inv"][:3, :3] @ c + ws_info["Tb_inv"][:3, 3]
        px, py = float(pb[0]), float(pb[1])
        if px < 0.38 and py < -0.18:
            return False
    else:
        px, py = float(c[0]), float(c[1])
    return ws_info["x"][0] <= px <= ws_info["x"][1] and ws_info["y"][0] <= py <= ws_info["y"][1]


def _fit_table_plane(pw: np.ndarray, tz: float, rm: np.ndarray, ws_mask: np.ndarray) -> np.ndarray:
    """Robust 2-step 3D table plane `z_plane(x, y) = a*x + b*y + c` (~0.5 ms)."""
    z_map = pw[..., 2]
    H, W = z_map.shape
    tbl = np.isfinite(z_map) & (np.abs(z_map - float(tz)) < 0.030) & (~rm) & ws_mask
    n_tbl = int(tbl.sum())
    if n_tbl < 80:
        return np.full((H, W), float(tz), dtype=np.float32)
    stride = max(1, n_tbl // 2000)
    P_t = pw[tbl][::stride]
    A = np.c_[P_t[:, 0], P_t[:, 1], np.ones(len(P_t), dtype=np.float64)]
    y = P_t[:, 2].astype(np.float64)
    try:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        in1 = np.abs(y - (A @ coef)) < 0.008
        if int(in1.sum()) >= 50:
            coef, *_ = np.linalg.lstsq(A[in1], y[in1], rcond=None)
        if abs(float(coef[0])) > 0.07 or abs(float(coef[1])) > 0.07:
            return np.full((H, W), float(tz), dtype=np.float32)
        z_plane = (
            pw[..., 0] * np.float32(coef[0])
            + pw[..., 1] * np.float32(coef[1])
            + np.float32(coef[2])
        ).astype(np.float32)
        z_plane = np.where(np.isfinite(z_plane), z_plane, np.float32(tz))
        return z_plane
    except Exception:   # noqa: BLE001
        return np.full((H, W), float(tz), dtype=np.float32)


def _has_true_3d_relief(
    mask: np.ndarray,
    z_map: np.ndarray,
    z_plane: np.ndarray,
    rm: np.ndarray,
    ws_mask: np.ndarray,
) -> tuple[bool, float]:
    """Verify a candidate mask has genuine 3D physical relief above the local table surface."""
    m_eval = _erode_mask(mask)
    valid = m_eval & np.isfinite(z_map) & (~rm) & ws_mask
    if int(valid.sum()) < 15:
        valid = mask & np.isfinite(z_map) & (~rm) & ws_mask
        if int(valid.sum()) < 15:
            return False, 0.0

    z_val = z_map[valid]
    dz_pl = z_val - z_plane[valid]

    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    y1, y2 = max(0, int(ys.min()) - 12), min(H, int(ys.max()) + 13)
    x1, x2 = max(0, int(xs.min()) - 12), min(W, int(xs.max()) + 13)
    m_sub = mask[y1:y2, x1:x2].astype(np.uint8)
    outer = cv2.dilate(m_sub, np.ones((21, 21), np.uint8)) > 0
    inner = cv2.dilate(m_sub, np.ones((7, 7), np.uint8)) > 0
    ring = outer & (~inner)
    z_sub = z_map[y1:y2, x1:x2]
    zp_sub = z_plane[y1:y2, x1:x2]
    ring_tbl = ring & np.isfinite(z_sub) & (~rm[y1:y2, x1:x2]) & (np.abs(z_sub - zp_sub) < 0.018)
    if int(ring_tbl.sum()) >= 20:
        z_ring = float(np.median(z_sub[ring_tbl]))
        dz_rg = z_val - z_ring
        dz_loc = np.minimum(dz_pl, dz_rg)
    else:
        dz_loc = dz_pl

    p50 = float(np.median(dz_loc))
    p80 = float(np.percentile(dz_loc, 80))
    p90 = float(np.percentile(dz_loc, 90))
    frac_8mm = float(np.mean(dz_loc > 0.008))

    if p80 < 0.010:
        return False, p50 * 1000.0
    if frac_8mm < 0.30:
        return False, p50 * 1000.0
    if p50 < 0.0055 and p90 < 0.018:
        return False, p50 * 1000.0
    return True, p50 * 1000.0


def _depth_foreground_proposals(
    pw: np.ndarray,
    tz: float,
    rm: np.ndarray,
    ws_mask: np.ndarray,
    min_area: int = 150,
    max_obj_h: float = 0.22,
    z_plane: np.ndarray | None = None,
) -> tuple[list[list[float]], list[dict]]:
    """Connected foreground blobs above the table outside the robot mask."""
    z = pw[..., 2]
    z_ref = z_plane if z_plane is not None else float(tz)
    fg = (np.isfinite(z) & (z > z_ref + 0.014) & (z < z_ref + max_obj_h) & (~rm) & ws_mask).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    H, W = fg.shape
    max_area = int(0.35 * H * W)
    boxes: list[list[float]] = []
    dets: list[dict] = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in st[i]]
        if area < min_area or area > max_area:
            continue
        box = [
            round(1000.0 * x / W, 2),
            round(1000.0 * y / H, 2),
            round(1000.0 * (x + w) / W, 2),
            round(1000.0 * (y + h) / H, 2),
        ]
        boxes.append(box)
        dets.append({
            "box": box,
            "label": "object",
            "score": 0.50,
            "sam_score": 0.50,
            "src": "depth",
            "mask": (lab == i),
        })
    return boxes, dets


def _erode_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return mask
    span = min(int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1)
    if span <= 14:
        m1 = ndimage.binary_erosion(mask, iterations=1)
        return m1 if int(m1.sum()) >= 20 else mask
    m2 = ndimage.binary_erosion(mask, iterations=2)
    if int(m2.sum()) >= 25:
        return m2
    m1 = ndimage.binary_erosion(mask, iterations=1)
    return m1 if int(m1.sum()) >= 20 else mask


def _extract_cloud(
    pw: np.ndarray,
    mask: np.ndarray,
    tz: float,
    rm: np.ndarray,
    ws_mask: np.ndarray,
    min_h: float = 0.006,
    max_h: float = 0.22,
    z_plane: np.ndarray | None = None,
) -> np.ndarray:
    """Back-projected 3D points of a mask, keeping its dominant depth-connected component."""
    m = _erode_mask(np.asarray(mask, dtype=bool))
    z = pw[..., 2]
    z_ref = z_plane if z_plane is not None else float(tz)
    sel = m & np.isfinite(z) & (z > z_ref + min_h) & (z < z_ref + max_h) & (~rm) & ws_mask
    if int(sel.sum()) < 15:
        sel = mask & np.isfinite(z) & (z > z_ref + min_h) & (z < z_ref + max_h) & (~rm) & ws_mask
        if int(sel.sum()) < 15:
            return np.zeros((0, 3), dtype=float)
    ys, xs = np.nonzero(sel)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    sub, ms = pw[y1:y2, x1:x2], sel[y1:y2, x1:x2]
    lab, n = ndimage.label(ms)
    if n > 1:
        sizes = ndimage.sum(ms, lab, range(1, n + 1))
        keep = int(np.argmax(sizes)) + 1
        cen = np.nanmean(sub[lab == keep], axis=0)
        ok = np.zeros_like(ms)
        for i in range(1, n + 1):
            pts = sub[lab == i]
            if i == keep or (sizes[i - 1] > 10 and float(np.linalg.norm(np.nanmean(pts, 0) - cen)) < 0.03):
                ok |= (lab == i)
        ms = ok
    pts = sub[ms].reshape(-1, 3)
    if len(pts) > 1600:
        stride_p = max(1, len(pts) // 1600)
        pts = pts[::stride_p]
    return pts


def _box_mask(box: list[float], H: int, W: int) -> np.ndarray:
    x1 = max(0, int(box[0] / 1000.0 * W))
    y1 = max(0, int(box[1] / 1000.0 * H))
    x2 = min(W, int(np.ceil(box[2] / 1000.0 * W)))
    y2 = min(H, int(np.ceil(box[3] / 1000.0 * H)))
    m = np.zeros((H, W), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def _box_contain(ba: list[float], bb: list[float]) -> float:
    ix1, iy1 = max(ba[0], bb[0]), max(ba[1], bb[1])
    ix2, iy2 = min(ba[2], bb[2]), min(ba[3], bb[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (ba[2] - ba[0]) * (ba[3] - ba[1]))
    ab = max(1.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
    return float(inter / min(aa, ab))


def _mask_overlap(ma: np.ndarray, mb: np.ndarray) -> tuple[float, float]:
    inter = int(np.logical_and(ma, mb).sum())
    if inter == 0:
        return 0.0, 0.0
    aa, ab = int(ma.sum()), int(mb.sum())
    iou = inter / max(1, aa + ab - inter)
    contain = inter / max(1, min(aa, ab))
    return float(iou), float(contain)


def _match_user_queries(obj: dict, user_queries: list[str]) -> tuple[bool, float]:
    """Check whether a segmented object matches `--target` queries (colour + semantic label)."""
    if not user_queries:
        return True, float(obj.get("score", 0.5))
    obj_color = str(obj.get("color", "unknown")).lower()
    tx_score = float(obj.get("text_score", 0.0) or 0.0)
    pf_score = float(obj.get("pf_score", obj.get("score", 0.0)) or 0.0)

    best_score = -1.0
    for q in user_queries:
        q_colors, q_nouns = _parse_prompt_query(q)
        if q_colors and obj_color not in q_colors:
            continue
        score = 0.0
        if not q_nouns or all(n in GENERIC_NOUNS for n in q_nouns):
            score = (1.0 if q_colors else 0.0) + max(tx_score, 0.4 * pf_score) + 0.1
        else:
            q_noun_str = " ".join(q_nouns)
            tx_lbl = str(obj.get("text_label") or "").lower()
            pf_lbl = str(obj.get("pf_label") or obj.get("raw_label") or "").lower()
            tx_hit = any(n in tx_lbl for n in q_nouns) and tx_score >= 0.05
            pf_hit = any(n in pf_lbl for n in q_nouns) and pf_score >= 0.15
            color_cup_hint = bool(q_colors) and (
                q_noun_str in ("cup", "mug", "bowl", "block", "cube", "bottle", "box")
                and (obj.get("src") in ("depth+sam", "yolo+sam", "yolo_pf+sam", "yolo_text+sam", "depth") or tx_hit or pf_hit)
            )
            if tx_hit:
                score += 1.0 + tx_score
            if pf_hit:
                score += 0.8 + pf_score
            if color_cup_hint and not (tx_hit or pf_hit):
                score += 0.65 + 0.3 * max(tx_score, pf_score)
            if score <= 0.0:
                continue
        if q_colors and obj_color in q_colors:
            score += 1.0
        if score > best_score:
            best_score = score
    return best_score >= 0.0, float(best_score)


def _priority_key(d: dict) -> tuple:
    src = str(d.get("src", ""))
    src_rank = 2 if ("yolo" in src) else 1
    tx = float(d.get("text_score", 0.0) or 0.0)
    sc = float(d.get("score", 0.0) or 0.0)
    return (src_rank, round(tx, 3), round(sc, 3), int(d.get("n", 0)))


def _expanded_robot_mask(pw: np.ndarray, state: dict | None, tz: float, dilate_px: int = 11) -> np.ndarray:
    """Fast vectorized float32 3D capsule + image-dilated robot self-mask."""
    H, W = pw.shape[:2]
    if not state:
        return np.zeros((H, W), dtype=bool)
    stride = 2 if W >= 480 else 1
    pw_s = np.asarray(pw[::stride, ::stride], np.float32)
    hs, ws = pw_s.shape[:2]
    z = pw_s[..., 2]
    sel = np.isfinite(z) & (z > np.float32(tz + 0.008))
    if not np.any(sel):
        return np.zeros((H, W), dtype=bool)
    from ultra_lavira.core import kin

    pts = pw_s[sel]
    hit = np.zeros(len(pts), dtype=bool)
    try:
        for arm in ("right", "left"):
            q = state.get(f"{arm}_arm_joint_state")
            if q is None:
                continue
            joints, Tw = kin.fk_all(arm, np.asarray(q, float))
            origins = [np.asarray(o, np.float32) for o, _ in joints]
            Tw32 = np.asarray(Tw, np.float32)
            tcp_pt = Tw32[:3, 3] + Tw32[:3, 0] * np.float32(kin.TCP_OFFSET + 0.03)
            segs = []
            for i in range(len(origins) - 1):
                r_seg = 0.115 if i >= len(origins) - 3 else 0.095
                segs.append((origins[i], origins[i + 1], r_seg))
            segs.append((origins[-1], Tw32[:3, 3], 0.125))
            segs.append((Tw32[:3, 3], tcp_pt, 0.120))
            for a, b, rad in segs:
                ab = b - a
                L2 = float(ab @ ab)
                diff = pts - a
                if L2 < 1e-9:
                    d2 = np.einsum("ij,ij->i", diff, diff)
                else:
                    t = np.clip((diff @ ab) / np.float32(L2), np.float32(0.0), np.float32(1.0))
                    proj = diff - t[:, None] * ab[None, :]
                    d2 = np.einsum("ij,ij->i", proj, proj)
                hit |= (d2 <= np.float32(rad * rad))
    except Exception:   # noqa: BLE001
        pass
    rm_s = np.zeros((hs, ws), dtype=bool)
    rm_s[sel] = hit
    if stride > 1:
        rm = cv2.resize(rm_s.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    else:
        rm = rm_s
    dp = max(3, int(round(dilate_px * W / 640.0)))
    if dp % 2 == 0:
        dp += 1
    if dp > 1 and np.any(rm):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dp, dp))
        rm = cv2.dilate(rm.astype(np.uint8), k) > 0
    return rm


def perceive_scene(
    obs: dict,
    client=None,
    *,
    cell: dict | None = None,
    prompts: list[str] | str | None = None,
    conf: float = 0.20,
    max_det: int = 25,
    use_depth_fallback: bool = True,
    use_sam: bool = True,
    max_obj_h: float = 0.25,
    max_float_z: float = 0.045,
    cam: str = "cam_head",
) -> dict:
    """Detect and segment arbitrary tabletop objects -> World-frame geometry contracts + timing."""
    from ultra_lavira.core import geom

    t0 = time.time()
    v = obs["vision"][cam]
    rgb_full = np.ascontiguousarray(np.asarray(v["color"], np.uint8)[..., :3])
    H_full, W_full = rgb_full.shape[:2]

    down = W_full >= 960
    if down:
        H, W = H_full // 2, W_full // 2
        rgb = cv2.resize(rgb_full, (W, H), interpolation=cv2.INTER_AREA)
        depth_sub = np.asarray(v["depth"], np.float32)[::2, ::2]
        K_sub = np.asarray(v["intrinsic_matrix"], float).copy()
        K_sub[0, :] *= 0.5
        K_sub[1, :] *= 0.5
        v_work = {
            "color": rgb,
            "depth": depth_sub,
            "intrinsic_matrix": K_sub,
            "extrinsic_matrix": v["extrinsic_matrix"],
        }
    else:
        H, W = H_full, W_full
        rgb = rgb_full
        v_work = v

    pw = _fast_backproject(v_work)
    tz = float(geom.table_height(pw[::2, ::2] if W >= 480 else pw))
    ws_mask, ws_info = _workspace_mask(pw, cell)
    rm = _expanded_robot_mask(pw, obs.get("state"), tz, dilate_px=11)
    z_plane = _fit_table_plane(pw, tz, rm, ws_mask)

    z_map = pw[..., 2]
    suppress = rm | (np.isfinite(z_map) & (z_map > z_plane + float(max_obj_h)))
    rgb_det = rgb
    if np.any(suppress):
        tbl_px = np.isfinite(z_map) & (np.abs(z_map - z_plane) < 0.015) & (~rm)
        if int(tbl_px.sum()) >= 50:
            fill_rgb = np.median(rgb[tbl_px][::max(1, int(tbl_px.sum()) // 500)], axis=0).astype(np.uint8)
        else:
            fill_rgb = np.array([135, 135, 135], dtype=np.uint8)
        rgb_det = rgb.copy()
        rgb_det[suppress] = fill_rgb
    t_prep = time.time()

    user_queries, server_prompts = expand_text_prompts(prompts)
    want_names = {q.lower() for q in user_queries}

    extra_boxes: list[list[float]] = []
    depth_dets: list[dict] = []
    if use_depth_fallback:
        min_a = max(150, int(round(150.0 * (H * W) / (640.0 * 480.0))))
        extra_boxes, depth_dets = _depth_foreground_proposals(
            pw, tz, rm, ws_mask, min_area=min_a, max_obj_h=float(max_obj_h), z_plane=z_plane,
        )
    t_depth = time.time()

    rpc_meta = {"ms": 0.0, "yolo_ms": 0.0, "sam_ms": 0.0}
    raw_dets: list[dict] = []
    if client is not None and getattr(client, "has_yolo", False):
        include_pf = bool(server_prompts)
        raw_dets, rpc_meta = client.detect_and_sam(
            rgb_det,
            prompts=server_prompts or None,
            extra_boxes=extra_boxes if use_depth_fallback else None,
            conf=float(conf),
            max_det=int(max_det),
            use_sam=bool(use_sam),
            include_pf=include_pf,
        )
    else:
        for dd in depth_dets:
            item = dict(dd)
            if use_sam and client is not None and getattr(client, "has_sam", False):
                sm, sc = client.sam_mask(rgb_det, dd["box"])
                if sm is not None:
                    item["mask"] = sm
                    item["sam_score"] = round(float(sc), 4)
                    item["src"] = "depth+sam"
            raw_dets.append(item)
    t_det = time.time()

    candidates: list[dict] = []
    for d in raw_dets:
        b = [float(x) for x in d["box"]]
        box_area_frac = max(0.0, (b[2] - b[0]) * (b[3] - b[1])) / 1e6
        if box_area_frac > 0.45:
            continue
        border_hits = int(b[0] <= 8.0) + int(b[1] <= 8.0) + int(b[2] >= 992.0) + int(b[3] >= 992.0)
        if border_hits >= 1:
            continue
        raw_lbl = str(d.get("label", "object")).strip()
        if raw_lbl.lower() in BG_LABELS and raw_lbl.lower() not in want_names:
            continue
        mask = d.get("mask")
        if mask is None:
            mask = _box_mask(b, H, W)
        else:
            mask = np.asarray(mask, dtype=bool)
        area = int(mask.sum())
        if area < 30 or area > 0.40 * H * W:
            continue
        if int((mask & rm).sum()) > 0.20 * area:
            continue

        src_raw = str(d.get("src", "yolo"))
        is_depth_only = src_raw.startswith("depth")
        if is_depth_only and use_sam and d.get("sam_score") is not None and float(d["sam_score"]) < 0.72:
            if not (client is None or not getattr(client, "has_sam", False)):
                continue

        has_relief, dz_p50_mm = _has_true_3d_relief(mask, z_map, z_plane, rm, ws_mask)
        if not has_relief:
            continue

        P = _extract_cloud(pw, mask, tz, rm, ws_mask, max_h=float(max_obj_h), z_plane=z_plane)
        if len(P) < (40 if is_depth_only else 15):
            continue
        z_lo = float(np.percentile(P[:, 2], 5))
        z_hi = float(np.percentile(P[:, 2], 95))
        if (z_lo - tz) > float(max_float_z) or (z_hi - tz) > float(max_obj_h):
            continue
        g = geom.geometry(P, tz)
        if g is None:
            continue
        if not _point_in_ws(g["center"], ws_info):
            continue
        if (float(g["top_z"]) - tz) > float(max_obj_h) + 0.01:
            continue
        if 2.0 * float(g["half"][2]) < (0.015 if is_depth_only else 0.012) or max(float(g["half"][0]), float(g["half"][1])) > 0.25:
            continue
        if border_hits >= 1 and max(2.0 * float(g["half"][0]), 2.0 * float(g["half"][1])) > 0.20:
            continue
        if min(2.0 * float(g["half"][0]), 2.0 * float(g["half"][1])) < (0.012 if is_depth_only else 0.008):
            continue

        color = _color_tag(rgb, mask)
        src = src_raw
        if use_sam and "sam" not in src and d.get("sam_score") is not None and (client is not None and getattr(client, "has_sam", False)):
            src = f"{src}+sam"
        nice_lbl = raw_lbl if raw_lbl.lower() not in ("object", "still life") else "object"
        disp_name = f"{color} {nice_lbl}" if color not in ("unknown", nice_lbl.lower()) and color not in nice_lbl.lower() else nice_lbl
        if g.get("hollow") and nice_lbl == "object":
            disp_name = f"{color} container" if color != "unknown" else "container"

        cand = dict(g)
        cand.update({
            "raw_label": raw_lbl,
            "label": disp_name,
            "name": disp_name,
            "desc": f"{disp_name} ({src})",
            "color": color,
            "score": float(d.get("score", 0.5)),
            "sam_score": float(d.get("sam_score", 0.0) or 0.0),
            "text_label": d.get("text_label"),
            "text_score": float(d.get("text_score", 0.0) or 0.0),
            "pf_label": d.get("pf_label") or (raw_lbl if "pf" in str(d.get("src", "")) else None),
            "pf_score": float(d.get("pf_score", d.get("score", 0.0)) or 0.0),
            "src": src,
            "box": b,
            "mask": mask,
            "points": P,
            "cam": cam,
            "dz_p50_mm": round(float(dz_p50_mm), 1),
        })
        candidates.append(cand)

    candidates.sort(key=_priority_key, reverse=True)
    kept: list[dict] = []
    for c in candidates:
        dup_idx = None
        for idx, prev in enumerate(kept):
            iou, contain = _mask_overlap(c["mask"], prev["mask"])
            b_cont = _box_contain(c["box"], prev["box"])
            dxy = float(np.hypot(c["center"][0] - prev["center"][0], c["center"][1] - prev["center"][1]))
            dz_top = abs(float(c["top_z"]) - float(prev["top_z"]))
            edge_shadow = (
                str(c.get("src", "")).startswith("depth")
                and "yolo" in str(prev.get("src", ""))
                and dxy < 0.06
                and int(c["n"]) < 0.30 * int(prev["n"])
            )
            outer_c = c if int(c["n"]) >= int(prev["n"]) else prev
            outer_span = 2.0 * max(float(outer_c["half"][0]), float(outer_c["half"][1]))
            nested_part = (
                b_cont > 0.72
                and dz_top < 0.065
                and max(int(c["n"]), int(prev["n"])) >= 1.8 * max(1, min(int(c["n"]), int(prev["n"])))
                and (bool(outer_c.get("hollow")) or outer_span < 0.17)
            )
            low_c, tall_c = (c, prev) if float(c["top_z"]) <= float(prev["top_z"]) else (prev, c)
            base_reflection = (
                b_cont > 0.72
                and dxy < 0.06
                and (float(tall_c["top_z"]) - float(low_c["top_z"])) > 0.06
                and float(low_c.get("dz_p50_mm", 99.0)) < 15.0
                and (low_c.get("color") == tall_c.get("color") or contain > 0.40)
            )
            if (
                iou > 0.45
                or (contain > 0.50 and dz_top < 0.055)
                or (dxy < 0.025 and dz_top < 0.045)
                or edge_shadow
                or nested_part
                or base_reflection
            ):
                dup_idx = idx
                break
        if dup_idx is not None:
            prev = kept[dup_idx]
            if int(c["n"]) > 1.8 * int(prev["n"]) and c["score"] >= 0.20 and "yolo" in str(c["src"]):
                kept[dup_idx] = c
            continue
        kept.append(c)

    if user_queries:
        matched: list[dict] = []
        for c in kept:
            ok, qsc = _match_user_queries(c, user_queries)
            if ok:
                c["query_score"] = round(qsc, 4)
                matched.append(c)
        matched.sort(key=lambda o: float(o.get("query_score", 0.0)), reverse=True)
        objs = matched
    else:
        objs = sorted(
            kept,
            key=lambda o: (
                round(0.5 * (float(o["box"][0]) + float(o["box"][2])), 1),
                round(0.5 * (float(o["box"][1]) + float(o["box"][3])), 1),
            ),
        )

    obj_union = np.zeros((H, W), dtype=bool)
    for idx, o in enumerate(objs):
        o["mark"] = idx + 1
        o["id"] = f"va{idx}"
        m_work = o.get("mask")
        if m_work is not None and m_work.shape == (H, W):
            obj_union |= m_work
        if down and m_work is not None:
            o["mask"] = cv2.resize(
                np.asarray(m_work, np.uint8), (W_full, H_full), interpolation=cv2.INTER_NEAREST
            ) > 0

    bg_mask = ws_mask & (~rm) & np.isfinite(z_map) & (z_map > z_plane + 0.016)
    if np.any(obj_union):
        obj_dil = cv2.dilate(obj_union.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        bg_mask = bg_mask & (~obj_dil)
    if np.any(bg_mask):
        bg_mask = cv2.morphologyEx(bg_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    bg_pts = pw[bg_mask]
    if len(bg_pts) > 2048:
        bg_pts = bg_pts[np.linspace(0, len(bg_pts) - 1, 2048, dtype=int)]
    scene_bg_pc = np.ascontiguousarray(bg_pts, dtype=np.float32).reshape(-1, 3)

    t_end = time.time()
    timing_ms = {
        "prep_ms": round((t_prep - t0) * 1000.0, 1),
        "depth_fg_ms": round((t_depth - t_prep) * 1000.0, 1),
        "gpu_rpc_ms": round((t_det - t_depth) * 1000.0, 1),
        "yolo_ms": round(float(rpc_meta.get("yolo_ms", 0.0)), 1),
        "sam_ms": round(float(rpc_meta.get("sam_ms", 0.0)), 1),
        "geom_ms": round((t_end - t_det) * 1000.0, 1),
        "total_ms": round((t_end - t0) * 1000.0, 1),
    }
    pick_mask = ws_info.get("pick_mask")
    if pick_mask is None:
        pick_mask = ws_mask
    hand_z_thr = tz + max(float(max_obj_h) + 0.02, 0.27)
    hand_px = int((pick_mask & (~rm) & np.isfinite(z_map) & (z_map > hand_z_thr)).sum())
    d_sub = np.asarray(v_work["depth"], np.float32)
    depth_ws = np.where(pick_mask & (~rm) & np.isfinite(z_map), d_sub, np.nan)[::2, ::2].copy()

    return {
        "objs": objs,
        "table_z": tz,
        "timing_ms": timing_ms,
        "n_raw": len(raw_dets),
        "prompts": user_queries,
        "rgb": rgb_full,
        "hand_px": hand_px,
        "depth_ws": depth_ws,
        "scene_bg_pc": scene_bg_pc,
    }


def quick_depth_watch(
    obs: dict,
    *,
    cell: dict | None = None,
    tz_hint: float | None = None,
    max_obj_h: float = 0.25,
    cam: str = "cam_head",
) -> dict:
    """Fast (~4-6 ms) pure-depth tabletop monitor for hand intrusion, motion, and new foreground presence."""
    from ultra_lavira.core import geom

    v = obs["vision"][cam]
    rgb_full = np.ascontiguousarray(np.asarray(v["color"], np.uint8)[..., :3])
    H_full, W_full = rgb_full.shape[:2]
    stride = 4 if W_full >= 960 else 2
    depth_sub = np.asarray(v["depth"], np.float32)[::stride, ::stride]
    K_sub = np.asarray(v["intrinsic_matrix"], float).copy()
    K_sub[0, :] /= float(stride)
    K_sub[1, :] /= float(stride)
    v_small = {
        "depth": depth_sub,
        "intrinsic_matrix": K_sub,
        "extrinsic_matrix": v["extrinsic_matrix"],
    }
    pw = _fast_backproject(v_small)
    tz = float(tz_hint) if tz_hint is not None else float(geom.table_height(pw))
    ws_mask, ws_info = _workspace_mask(pw, cell)
    pick_mask = ws_info.get("pick_mask")
    if pick_mask is None:
        pick_mask = ws_mask
    rm = _expanded_robot_mask(pw, obs.get("state"), tz, dilate_px=max(5, 11 * 2 // stride))
    z_plane = _fit_table_plane(pw, tz, rm, ws_mask)
    z_map = pw[..., 2]
    z_ok = pick_mask & (~rm) & np.isfinite(z_map)
    hand_z_thr = tz + max(float(max_obj_h) + 0.02, 0.27)
    scale = (stride / (2.0 if W_full >= 960 else 1.0)) ** 2
    hand_px = int(round(int((z_ok & (z_map > hand_z_thr)).sum()) * scale))
    fg_px = int(round(int((z_ok & (z_map > z_plane + 0.012) & (z_map <= z_plane + float(max_obj_h))).sum()) * scale))
    depth_ws = np.where(z_ok, depth_sub, np.nan).copy()
    return {
        "hand_px": hand_px,
        "fg_px": fg_px,
        "depth_ws": depth_ws,
        "table_z": tz,
        "rgb": rgb_full,
    }
