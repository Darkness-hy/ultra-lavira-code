"""CPU-only 30Hz RGB-D Set-of-Mark (SoM) proposal extractor, dynamic target tracker,
and human-hand intrusion guard."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from ultra_lavira_marvin.perception.object_geometry import WorkspaceConfig

CV2USD = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
DEFAULT_TABLE_Z: float = 0.755
DEFAULT_WORKSPACE_XY: tuple[tuple[float, float], tuple[float, float]] = ((-0.65, 0.65), (-0.45, 0.45))

_SOM_PALETTE_RGB: tuple[tuple[int, int, int], ...] = (
    (0, 212, 255), (255, 145, 0), (80, 230, 110), (255, 75, 130), (255, 225, 40),
    (165, 115, 255), (50, 225, 200), (255, 105, 80), (140, 210, 255), (200, 240, 70),
)
_DEFAULT_HEAD_K_640 = np.array([[606.0, 0.0, 320.0], [0.0, 606.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
_H_BINS, _S_BINS, _V_BINS = 16, 4, 16
_HSV_HIST_DIM = _H_BINS * _S_BINS + _V_BINS


def load_cell_config(cell_path: str | Path | None = None) -> dict[str, Any]:
    if cell_path is None:
        return {}
    try:
        return json.loads(Path(cell_path).read_text(encoding="utf-8"))
    except OSError:
        return {}


def _extract_cam_dict(obs_or_cam: dict[str, Any], cam_name: str = "cam_head") -> dict[str, Any]:
    if not isinstance(obs_or_cam, dict):
        raise TypeError(f"Expected obs or cam dict, got {type(obs_or_cam).__name__}")
    vis = obs_or_cam.get("vision")
    if isinstance(vis, dict) and isinstance(vis.get(cam_name), dict):
        return vis[cam_name]
    if "depth" in obs_or_cam or "color" in obs_or_cam or "rgb" in obs_or_cam:
        return obs_or_cam
    raise KeyError(f"Could not find camera '{cam_name}' in observation dict")


def _extract_rgb_depth(cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    rgb = cam.get("color") if cam.get("color") is not None else cam.get("rgb")
    depth = cam.get("depth")
    if rgb is None or depth is None:
        raise ValueError("Camera dict must contain both 'color'/'rgb' and 'depth'")
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
    dep_arr = np.asarray(depth)
    dep_f32 = (dep_arr.astype(np.float32) * np.float32(0.001)) if dep_arr.dtype == np.uint16 else np.ascontiguousarray(dep_arr, dtype=np.float32)
    if dep_f32.ndim == 3 and dep_f32.shape[-1] == 1:
        dep_f32 = dep_f32[..., 0]
    if dep_f32.shape[:2] != rgb_u8.shape[:2]:
        h, w = rgb_u8.shape[:2]
        dep_f32 = cv2.resize(dep_f32, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    return rgb_u8, dep_f32


def _extract_K(cam: dict[str, Any], width: int, height: int) -> np.ndarray:
    K_raw = cam.get("intrinsic_matrix") if cam.get("intrinsic_matrix") is not None else cam.get("K")
    if K_raw is not None:
        return np.asarray(K_raw, dtype=np.float64).reshape(3, 3)
    K = _DEFAULT_HEAD_K_640.copy()
    sx, sy = float(width) / 640.0, float(height) / 480.0
    K[0, 0] *= sx; K[0, 2] *= sx; K[1, 1] *= sy; K[1, 2] *= sy
    return K


def _extract_T_cv(cam: dict[str, Any], default_T_cv: np.ndarray | None = None) -> np.ndarray:
    for k in ("T_world_cam_cv", "T_cam2world_cv"):
        if cam.get(k) is not None:
            return np.asarray(cam[k], dtype=np.float64).reshape(4, 4)
    if cam.get("extrinsic_matrix") is not None:
        return np.asarray(cam["extrinsic_matrix"], dtype=np.float64).reshape(4, 4) @ CV2USD
    for k in ("extrinsic", "T_world_cam"):
        if cam.get(k) is not None:
            T = np.asarray(cam[k], dtype=np.float64).reshape(4, 4)
            return (T @ CV2USD) if float(T[2, 2]) > 0.0 else T
    if default_T_cv is not None:
        return default_T_cv
    raise ValueError("Camera dict missing extrinsics and no default cell extrinsic available")


def backproject_cam(cam: dict[str, Any], default_T_cv: np.ndarray | None = None) -> np.ndarray:
    rgb, dep = _extract_rgb_depth(cam)
    h, w = rgb.shape[:2]
    K = _extract_K(cam, w, h)
    T_cv = _extract_T_cv(cam, default_T_cv=default_T_cv)
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    rx = (u - np.float32(K[0, 2])) / np.float32(K[0, 0])
    ry = (v - np.float32(K[1, 2])) / np.float32(K[1, 1])
    R, t = T_cv[:3, :3].astype(np.float32), T_cv[:3, 3].astype(np.float32)
    ok = np.isfinite(dep) & (dep > 0.01) & (dep < 5.0)
    pw = np.empty((h, w, 3), dtype=np.float32)
    pw[..., 0] = t[0] + dep * (rx * R[0, 0] + ry * R[0, 1] + R[0, 2])
    pw[..., 1] = t[1] + dep * (rx * R[1, 0] + ry * R[1, 1] + R[1, 2])
    pw[..., 2] = t[2] + dep * (rx * R[2, 0] + ry * R[2, 1] + R[2, 2])
    pw[~ok] = np.nan
    return pw


def project_world_to_uv(cam: dict[str, Any], xyz: Sequence[float] | np.ndarray, default_T_cv: np.ndarray | None = None) -> tuple[int, int] | None:
    ref = cam.get("color") if cam.get("color") is not None else (cam.get("rgb") if cam.get("rgb") is not None else cam.get("depth"))
    if ref is None:
        return None
    h, w = ref.shape[:2]
    K = _extract_K(cam, w, h)
    T_cv = _extract_T_cv(cam, default_T_cv=default_T_cv)
    pc = T_cv[:3, :3].T @ (np.asarray(xyz, dtype=np.float64).reshape(3) - T_cv[:3, 3])
    if pc[2] <= 0.02:
        return None
    u, v = float(K[0, 0] * pc[0] / pc[2] + K[0, 2]), float(K[1, 1] * pc[1] / pc[2] + K[1, 2])
    return (int(round(u)), int(round(v))) if (0.0 <= u < float(w) and 0.0 <= v < float(h)) else None


def fit_table_plane_points(pts_xyz: np.ndarray, nominal_table_z: float | None = None, *, inlier_thresholds: Sequence[float] = (0.015, 0.008, 0.006), min_inliers: int = 120, max_tilt: float = 0.12, max_z_offset: float = 0.035) -> tuple[tuple[float, float, float], float]:
    """Fit a robust IRLS 3D plane `z = a*x + b*y + c` to tabletop points."""
    pts = np.asarray(pts_xyz, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    fb_z = float(nominal_table_z if nominal_table_z is not None else (np.median(pts[:, 2]) if len(pts) else DEFAULT_TABLE_Z))
    if len(pts) < max(3, min_inliers):
        return (0.0, 0.0, fb_z), 0.0
    A = np.column_stack((pts[:, 0], pts[:, 1], np.ones(len(pts), dtype=np.float64)))
    zs = pts[:, 2]
    try:
        coef, *_ = np.linalg.lstsq(A, zs, rcond=None)
        for thr in inlier_thresholds:
            inl = np.abs(zs - (A @ coef)) < float(thr)
            if int(np.count_nonzero(inl)) < min_inliers:
                break
            coef, *_ = np.linalg.lstsq(A[inl], zs[inl], rcond=None)
        res = zs - (A @ coef)
        inl_f = np.abs(res) < max(0.008, float(inlier_thresholds[-1]))
        n_inl = int(np.count_nonzero(inl_f))
        ca, cb, cc = float(coef[0]), float(coef[1]), float(coef[2])
        if n_inl >= min_inliers and (n_inl / float(len(pts))) >= 0.45 and abs(ca) <= max_tilt and abs(cb) <= max_tilt and (nominal_table_z is None or abs(cc - fb_z) <= max_z_offset):
            return (ca, cb, cc), float(np.sqrt(np.mean(res[inl_f] ** 2)))
    except np.linalg.LinAlgError:
        pass
    return (0.0, 0.0, fb_z), 0.0


def _classify_hsv_pixels(pix: np.ndarray) -> tuple[str, float]:
    n = int(pix.shape[0])
    if n == 0:
        return "", 0.0
    if n > 512:
        pix = pix[:: max(1, n // 512)]
    if pix.shape[0] >= 12:
        lit = pix[pix[:, 2] >= np.percentile(pix[:, 2], 40.0)]
        if lit.shape[0] >= 4:
            pix = lit
    s_med, v_med = float(np.median(pix[:, 1])), float(np.median(pix[:, 2]))
    if v_med < 26.0 or (v_med < 48.0 and s_med < 70.0):
        return "black", s_med
    if s_med < 42.0:
        return ("white" if v_med >= 175.0 else ("black" if v_med < 75.0 else "gray")), s_med
    chroma = pix[(pix[:, 1] >= 42) & (pix[:, 2] >= 25)]
    if chroma.shape[0] < 3:
        chroma = pix
    ang = chroma[:, 0].astype(np.float64) * (2.0 * np.pi / 180.0)
    h_cv = (float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))) % (2.0 * np.pi)) * (180.0 / (2.0 * np.pi))
    if h_cv < 6.0 or h_cv >= 165.0: return "red", s_med
    if h_cv < 18.0: return ("brown" if (v_med < 105.0 and s_med < 165.0) else "orange"), s_med
    if h_cv < 36.0: return "yellow", s_med
    if h_cv < 85.0: return "green", s_med
    if h_cv < 132.0: return "blue", s_med
    return "purple", s_med


def _hsv_hist_and_color(rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, str, float]:
    if rgb.size == 0:
        return np.full(_HSV_HIST_DIM, 1.0 / _HSV_HIST_DIM, dtype=np.float32), "", 0.0
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    if mask is not None:
        m = mask.astype(bool)
        if not np.any(m):
            return np.full(_HSV_HIST_DIM, 1.0 / _HSV_HIST_DIM, dtype=np.float32), "", 0.0
        pix = hsv[m]
        ch, cw = m.shape[:2]
        if ch >= 8 and cw >= 8:
            im = m[ch // 4 : max(ch // 4 + 1, ch - ch // 4), cw // 4 : max(cw // 4 + 1, cw - cw // 4)]
            interior = hsv[ch // 4 : max(ch // 4 + 1, ch - ch // 4), cw // 4 : max(cw // 4 + 1, cw - cw // 4)][im] if np.count_nonzero(im) >= 12 else pix
        else:
            interior = pix
    else:
        pix = interior = hsv.reshape(-1, 3)
    h_i = np.minimum((pix[:, 0].astype(np.int32) * _H_BINS) // 180, _H_BINS - 1)
    s_i = np.minimum((pix[:, 1].astype(np.int32) * _S_BINS) >> 8, _S_BINS - 1)
    v_i = np.minimum((pix[:, 2].astype(np.int32) * _V_BINS) >> 8, _V_BINS - 1)
    hs_h = np.bincount(h_i * _S_BINS + s_i, minlength=_H_BINS * _S_BINS).astype(np.float32)
    v_h = np.bincount(v_i, minlength=_V_BINS).astype(np.float32)
    if float(hs_h.sum()) > 0.0:
        hs_h *= np.float32(0.70 / float(hs_h.sum()))
    if float(v_h.sum()) > 0.0:
        v_h *= np.float32(0.30 / float(v_h.sum()))
    out = np.concatenate([hs_h, v_h])
    if float(out.sum()) > 0.0:
        out /= np.float32(float(out.sum()))
    cname, s_med = _classify_hsv_pixels(interior)
    return out, cname, s_med


def compute_hsv_hist(rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    return _hsv_hist_and_color(rgb, mask)[0]


def classify_color_name(rgb: np.ndarray, mask: np.ndarray | None = None) -> str:
    return _hsv_hist_and_color(rgb, mask)[1]


def _hist_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(np.clip(np.sum(np.sqrt(np.maximum(h1 * h2, 0.0))), 0.0, 1.0)) if h1.shape == h2.shape else 0.0


def _size_similarity(half_a: np.ndarray, half_b: np.ndarray) -> float:
    ha, hb = np.asarray(half_a, float).reshape(3), np.asarray(half_b, float).reshape(3)
    da, db = np.array([min(ha[0], ha[1]), max(ha[0], ha[1]), ha[2]]), np.array([min(hb[0], hb[1]), max(hb[0], hb[1]), hb[2]])
    return float(np.exp(-1.5 * float(np.mean(np.abs(da - db) / np.maximum(np.maximum(da, db), 0.015)))))


@dataclass
class Proposal:
    som_id: int
    box_1000: list[int]
    box_px: list[int]
    center_uv: tuple[int, int]
    center_xyz: np.ndarray
    half_xyz: np.ndarray
    points_xyz: np.ndarray
    hsv_hist: np.ndarray
    n_pts: int
    area_px: int
    color_name: str = ""
    track_id: int | None = None

    @property
    def top_z(self) -> float:
        return float(self.center_xyz[2] + self.half_xyz[2])


SoMProposal = Proposal


@dataclass
class SceneSnapshot:
    timestamp: float
    rgb: np.ndarray
    depth: np.ndarray
    proposals: list[Proposal]
    som_rgb: np.ndarray
    extract_ms: float
    cam_origin_world: np.ndarray | None = None
    T_world_cam_cv: np.ndarray | None = None
    captured_mono: float = 0.0


@dataclass
class TrackTarget:
    target_id: str
    role: str
    desc: str
    xyz: np.ndarray
    half_xyz: np.ndarray
    box_1000: list[int]
    hsv_hist: np.ndarray | None = None
    som_id: int | None = None
    raw_track_xy: np.ndarray | None = None

    def track_ref_xyz(self) -> np.ndarray:
        """Unrefined raw SoM centroid reference for live proposal shift matching."""
        ref = np.asarray(self.xyz, dtype=np.float64).reshape(3).copy()
        if self.raw_track_xy is not None:
            rxy = np.asarray(self.raw_track_xy, dtype=np.float64).reshape(-1)
            if rxy.size >= 2 and np.all(np.isfinite(rxy[:2])):
                ref[0], ref[1] = float(rxy[0]), float(rxy[1])
        return ref

    @classmethod
    def from_proposal(cls, proposal: Proposal, target_id: str = "", role: str = "pick", desc: str = "") -> "TrackTarget":
        c = np.asarray(proposal.center_xyz, dtype=np.float64).copy()
        return cls(target_id or f"som_{proposal.som_id}", role, desc or f"object [{proposal.som_id}]", c, np.asarray(proposal.half_xyz, float).copy(), list(proposal.box_1000), proposal.hsv_hist.copy(), int(proposal.som_id), c[:2].copy())


@dataclass
class TrackEvent:
    kind: str  # "ok" | "hand_hold" | "hand_clear" | "retarget" | "target_vanished" | "need_vlm_reground"
    new_xyz: np.ndarray | None = None
    new_box_1000: list[int] | None = None
    new_som_id: int | None = None
    shift_m: float = 0.0
    confidence: float = 1.0
    latency_ms: float = 0.0
    reason: str = ""


@dataclass
class _TrackState:
    target_id: str = ""
    hand_hold_active: bool = False
    hand_clear_since: float | None = None
    hand_clear_mono_since: float | None = None
    hand_hold_static_since: float | None = None
    hand_hold_static_mono_since: float | None = None
    ref_depth: np.ndarray | None = None
    prev_depth: np.ndarray | None = None
    prev_proposals: list[Proposal] = field(default_factory=list)
    baseline_distractors: list[Proposal] | None = None
    last_target_xyz: np.ndarray | None = None
    cached_hist: np.ndarray | None = None
    cached_area_px: int = 0
    old_spot_empty_frames: int = 0


def annotate_som(rgb: np.ndarray, proposals: Sequence[Proposal], active_ids: Iterable[int] = (), track_arrow: Any = None, hand_hold: bool = False) -> np.ndarray:
    """Render `[1]..[N]` SoM boxes, badges, lock ticks, retarget arrow, and hand-hold banner."""
    out = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
    h, w = out.shape[:2]
    active_set = {int(i) for i in (active_ids or ())}
    scale = max(0.42, min(0.75, float(w) / 1150.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    placed: list[tuple[int, int, int, int]] = []

    for prop in proposals:
        sid = int(prop.som_id)
        x0, y0, x1, y1 = (int(v) for v in prop.box_px)
        is_act = sid in active_set
        color = (0, 255, 170) if is_act else _SOM_PALETTE_RGB[(sid - 1) % len(_SOM_PALETTE_RGB)]
        thick = 3 if is_act else 2
        cv2.rectangle(out, (x0, y0), (x1, y1), (15, 18, 22), thick + 2, cv2.LINE_AA)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, thick, cv2.LINE_AA)
        if is_act:
            cl = max(8, min(18, (x1 - x0) // 3, (y1 - y0) // 3))
            for cx, cy, dx, dy in ((x0, y0, cl, cl), (x1, y0, -cl, cl), (x0, y1, cl, -cl), (x1, y1, -cl, -cl)):
                cv2.line(out, (cx, cy), (cx + dx, cy), (255, 255, 255), 3, cv2.LINE_AA)
                cv2.line(out, (cx, cy), (cx, cy + dy), (255, 255, 255), 3, cv2.LINE_AA)
        label = f"[{sid}] LOCK" if is_act else f"[{sid}]"
        (tw, th), base = cv2.getTextSize(label, font, scale, 2)
        bw_b, bh_b = tw + 8, th + base + 6
        def _rect(ax, ay):
            cx0, cy0 = max(2, min(w - bw_b - 2, ax)), max(2, min(h - bh_b - 2, ay))
            return (cx0, cy0, cx0 + bw_b, cy0 + bh_b)
        anchors = [_rect(x0, y0 - bh_b - 2), _rect(x1 - bw_b, y0 - bh_b - 2), _rect(x0, y1 + 2), _rect(x0 + 2, y0 + 2), _rect(x1 - bw_b, y1 + 2)]
        chosen = next((c for c in anchors if not any(c[0] < p[2] and c[2] > p[0] and c[1] < p[3] and c[3] > p[1] for p in placed)), anchors[0])
        placed.append(chosen)
        cv2.rectangle(out, (chosen[0], chosen[1]), (chosen[2], chosen[3]), (18, 22, 28), -1)
        cv2.rectangle(out, (chosen[0], chosen[1]), (chosen[2], chosen[3]), color, 2, cv2.LINE_AA)
        cv2.putText(out, label, (chosen[0] + 4, chosen[1] + 3 + th), font, scale, (255, 255, 255), 2, cv2.LINE_AA)

    if track_arrow is not None:
        p0, p1 = (track_arrow.get("from_uv") or track_arrow.get("from") or track_arrow.get("start"), track_arrow.get("to_uv") or track_arrow.get("to") or track_arrow.get("end")) if isinstance(track_arrow, dict) else (track_arrow[0], track_arrow[1]) if isinstance(track_arrow, (list, tuple)) and len(track_arrow) == 2 else (None, None)
        if p0 is not None and p1 is not None:
            pt0, pt1 = (int(round(float(p0[0]))), int(round(float(p0[1])))), (int(round(float(p1[0]))), int(round(float(p1[1]))))
            tl = float(np.clip(20.0 / max(float(np.hypot(pt1[0] - pt0[0], pt1[1] - pt0[1])), 1.0), 0.06, 0.30))
            cv2.arrowedLine(out, pt0, pt1, (15, 18, 22), 6, cv2.LINE_AA, tipLength=tl)
            cv2.arrowedLine(out, pt0, pt1, (255, 220, 40), 3, cv2.LINE_AA, tipLength=tl)

    if hand_hold:
        bh = max(36, int(round(h * 0.085)))
        out[:bh, :] = np.clip(out[:bh, :].astype(np.float32) * 0.30 + np.array([195.0, 28.0, 28.0]) * 0.70, 0, 255).astype(np.uint8)
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (240, 50, 50), 4)
        msg, ms = "HAND INTRUSION DETECTED - HOLDING", max(0.6, min(1.0, float(w) / 760.0))
        (tw, th), _ = cv2.getTextSize(msg, font, ms, 2)
        cv2.putText(out, msg, (max(8, (w - tw) // 2), (bh + th) // 2), font, ms, (255, 255, 255), 2, cv2.LINE_AA)
    return out


class SoMTracker:
    """CPU-only RGB-D tabletop SoM proposal extractor, dynamic target tracker, and hand-intrusion guard."""

    def __init__(
        self,
        workspace: WorkspaceConfig | tuple[tuple[float, float], tuple[float, float]] | None = None,
        table_z: float | None = None,
        *,
        workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
        min_height_m: float = 0.010,
        min_peak_height_m: float = 0.012,
        thin_min_height_m: float = 0.005,
        thin_min_peak_height_m: float = 0.007,
        thin_min_aspect_2d: float = 2.5,
        thin_min_length_m: float = 0.065,
        thin_min_bg_contrast: float = 16.0,
        thin_min_area_px: int = 30,
        thin_min_pts: int = 20,
        max_height_m: float = 0.45,
        min_area_px: int = 80,
        min_pts: int = 40,
        max_proposals: int = 30,
        depth_edge_jump_m: float = 0.045,
        shift_threshold_m: float = 0.02,
        retarget_conf_min: float = 0.65,
        retarget_margin_min: float = 0.10,
        hand_clear_stable_ms: float = 200.0,
        hand_hold_static_timeout_s: float = 4.0,
        hand_min_area_frac: float = 0.014,
        fit_table_plane: bool = True,
        table_plane_refresh_s: float = 10.0,
        cell_path: str | Path | None = None,
    ) -> None:
        if isinstance(workspace, WorkspaceConfig):
            self.workspace = workspace
            res_ws = workspace.workspace_xy
            res_tz = float(table_z) if table_z is not None else float(workspace.table_z)
        else:
            ws_src = workspace if workspace is not None else (workspace_xy if workspace_xy is not None else DEFAULT_WORKSPACE_XY)
            res_ws = ((float(ws_src[0][0]), float(ws_src[0][1])), (float(ws_src[1][0]), float(ws_src[1][1])))
            res_tz = float(table_z) if table_z is not None else DEFAULT_TABLE_Z
            self.workspace = WorkspaceConfig(x_min=res_ws[0][0], x_max=res_ws[0][1], y_min=res_ws[1][0], y_max=res_ws[1][1], table_z=res_tz)

        self.table_z, self.workspace_xy = float(res_tz), res_ws
        self.min_height_m, self.min_peak_height_m = float(min_height_m), float(min_peak_height_m)
        self.thin_min_height_m, self.thin_min_peak_height_m = float(thin_min_height_m), float(thin_min_peak_height_m)
        self.thin_min_aspect_2d, self.thin_min_length_m, self.thin_min_bg_contrast = float(thin_min_aspect_2d), float(thin_min_length_m), float(thin_min_bg_contrast)
        self.thin_min_area_px, self.thin_min_pts = int(thin_min_area_px), int(thin_min_pts)
        self.max_height_m, self.min_area_px, self.min_pts, self.max_proposals = float(max_height_m), int(min_area_px), int(min_pts), int(max_proposals)
        self.depth_edge_jump_m, self.shift_threshold_m = float(depth_edge_jump_m), float(shift_threshold_m)
        self.retarget_conf_min, self.retarget_margin_min = float(retarget_conf_min), float(retarget_margin_min)
        self.hand_clear_stable_ms, self.hand_hold_static_timeout_s = float(hand_clear_stable_ms), float(hand_hold_static_timeout_s)
        self.hand_min_area_frac, self.fit_table_plane, self.table_plane_refresh_s = float(hand_min_area_frac), bool(fit_table_plane), float(table_plane_refresh_s)

        self._lock = threading.RLock()
        self._ray_cache_key: tuple[Any, ...] | None = None
        self._ray_cache_val: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._plane_cache_key: tuple[Any, ...] | None = None
        self._plane_coef: tuple[float, float, float] = (0.0, 0.0, self.table_z)
        self._plane_rms_m, self._plane_fit_t = 0.0, 0.0
        self._plane_h_bias, self._plane_h_slope = np.float32(0.0), None
        self._morph_open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._arm_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        self._track = _TrackState()
        self._default_T_cv: np.ndarray | None = None
        cell = load_cell_config(cell_path)
        if cell.get("head_T_cam2world_cv") is not None:
            self._default_T_cv = np.asarray(cell["head_T_cam2world_cv"], dtype=np.float64).reshape(4, 4)

    @property
    def table_plane(self) -> tuple[float, float, float]:
        with self._lock:
            return self._plane_coef

    @property
    def table_plane_rms_m(self) -> float:
        with self._lock:
            return self._plane_rms_m

    @classmethod
    def from_cell(cls, cell_path: str | Path | None = None, workspace: WorkspaceConfig | None = None, **kwargs: Any) -> "SoMTracker":
        ws = workspace if workspace is not None else WorkspaceConfig.from_cell(load_cell_config(cell_path))
        return cls(workspace=ws, cell_path=cell_path, **kwargs)

    def reset_track(self) -> None:
        with self._lock:
            self._track = _TrackState()
            self._plane_cache_key = None

    def _get_world_rays(self, h: int, w: int, stride: int, K: np.ndarray, T_cv: np.ndarray):
        key = (h, w, stride, K.tobytes(), T_cv.tobytes())
        if self._ray_cache_key == key and self._ray_cache_val is not None:
            return self._ray_cache_val
        rx = (np.arange(0, w, stride, dtype=np.float32) - np.float32(K[0, 2])) / np.float32(K[0, 0])
        ry = (np.arange(0, h, stride, dtype=np.float32) - np.float32(K[1, 2])) / np.float32(K[1, 1])
        R, t = T_cv[:3, :3].astype(np.float32), T_cv[:3, 3].astype(np.float32)
        val = (
            np.ascontiguousarray((ry[:, None] * R[0, 1]) + (rx[None, :] * R[0, 0] + R[0, 2]), np.float32),
            np.ascontiguousarray((ry[:, None] * R[1, 1]) + (rx[None, :] * R[1, 0] + R[1, 2]), np.float32),
            np.ascontiguousarray((ry[:, None] * R[2, 1]) + (rx[None, :] * R[2, 0] + R[2, 2]), np.float32),
            t,
        )
        self._ray_cache_key, self._ray_cache_val = key, val
        return val

    def _get_table_plane(self, dep_s, ray_x, ray_y, ray_z, t_vec, ray_key, allow_refit: bool = True):
        now = time.monotonic()
        pkey = (ray_key, round(self.table_z, 5), self.workspace_xy, self.fit_table_plane)
        need = (self._plane_cache_key != pkey) or (self._plane_h_slope is None) or (allow_refit and self.fit_table_plane and self.table_plane_refresh_s > 0.0 and (now - self._plane_fit_t) >= self.table_plane_refresh_s)
        if not need and self._plane_h_slope is not None:
            return self._plane_coef, self._plane_rms_m, self._plane_h_bias, self._plane_h_slope
        a, b, c, rms = 0.0, 0.0, self.table_z, 0.0
        if self.fit_table_plane:
            sd, srx, sry, srz = dep_s[::4, ::4], ray_x[::4, ::4], ray_y[::4, ::4], ray_z[::4, ::4]
            pz = t_vec[2] + sd * srz
            near = np.isfinite(sd) & (sd > np.float32(0.15)) & (sd < np.float32(2.8)) & (np.abs(pz - np.float32(self.table_z)) <= np.float32(0.035))
            if int(np.count_nonzero(near)) >= 200:
                dn = sd[near]
                pxn, pyn, pzn = t_vec[0] + dn * srx[near], t_vec[1] + dn * sry[near], pz[near]
                (x0, x1), (y0, y1) = self.workspace_xy
                in_ws = (pxn >= np.float32(x0)) & (pxn <= np.float32(x1)) & (pyn >= np.float32(y0)) & (pyn <= np.float32(y1))
                if int(np.count_nonzero(in_ws)) >= 200:
                    (a, b, c), rms = fit_table_plane_points(np.column_stack((pxn[in_ws], pyn[in_ws], pzn[in_ws])), nominal_table_z=self.table_z, min_inliers=200)
        h_bias = np.float32(float(t_vec[2]) - a * float(t_vec[0]) - b * float(t_vec[1]) - c)
        h_slope = ray_z if (a == 0.0 and b == 0.0) else np.ascontiguousarray(ray_z - np.float32(a) * ray_x - np.float32(b) * ray_y, np.float32)
        self._plane_cache_key, self._plane_coef, self._plane_rms_m, self._plane_fit_t, self._plane_h_bias, self._plane_h_slope = pkey, (a, b, c), rms, now, h_bias, h_slope
        return self._plane_coef, rms, h_bias, h_slope

    def _extract_core(self, obs: dict[str, Any], arm_exclude_mask: np.ndarray | None = None, allow_plane_refit: bool = True):
        cam = _extract_cam_dict(obs)
        rgb, dep = _extract_rgb_depth(cam)
        h, w = rgb.shape[:2]
        K = _extract_K(cam, w, h)
        T_cv = _extract_T_cv(cam, default_T_cv=self._default_T_cv)
        stride = 2 if w >= 1000 else 1
        dep_s = dep[::stride, ::stride] if stride > 1 else dep
        rgb_s = rgb[::stride, ::stride] if stride > 1 else rgb
        hs, ws = dep_s.shape[:2]

        with self._lock:
            ray_x, ray_y, ray_z, t_vec = self._get_world_rays(h, w, stride, K, T_cv)
            plane_coef, plane_rms, h_bias, h_slope = self._get_table_plane(dep_s, ray_x, ray_y, ray_z, t_vec, self._ray_cache_key, allow_refit=allow_plane_refit)

        h_lo, thin_h_lo, h_hi = np.float32(self.min_height_m), np.float32(min(self.min_height_m, max(self.thin_min_height_m, 2.2 * plane_rms))), np.float32(self.max_height_m)
        h_above = h_bias + dep_s * h_slope
        valid_d = np.isfinite(dep_s) & (dep_s > np.float32(0.12)) & (dep_s < np.float32(3.0))
        fg_low = valid_d & (h_above > thin_h_lo) & (h_above < h_hi)

        if arm_exclude_mask is not None:
            ex = np.asarray(arm_exclude_mask, dtype=bool)
            if ex.shape == (h, w):
                fg_low &= ~(ex[::stride, ::stride] if stride > 1 else ex)
            elif ex.shape == (hs, ws):
                fg_low &= ~ex

        ys_l, xs_l = np.nonzero(fg_low)
        if ys_l.size > 0:
            d_fg = dep_s[ys_l, xs_l]
            px_fg, py_fg = t_vec[0] + d_fg * ray_x[ys_l, xs_l], t_vec[1] + d_fg * ray_y[ys_l, xs_l]
            (x0, x1), (y0, y1) = self.workspace_xy
            in_ws = (px_fg >= np.float32(x0)) & (px_fg <= np.float32(x1)) & (py_fg >= np.float32(y0)) & (py_fg <= np.float32(y1))
            if not np.all(in_ws):
                fg_low[ys_l[~in_ws], xs_l[~in_ws]] = False

        fg = fg_low & (h_above > h_lo)
        m_u8 = cv2.morphologyEx(cv2.morphologyEx(fg.view(np.uint8) * np.uint8(255), cv2.MORPH_OPEN, self._morph_open_kernel), cv2.MORPH_CLOSE, self._morph_close_kernel)
        fg_clean = (m_u8 > 0) & fg

        rs_w = float(hs * ws) / float(640 * 480)
        rs_lin = float(np.sqrt(max(rs_w, 1e-4)))
        min_area_s, min_pts_s = max(20, int(round(self.min_area_px * rs_w))), max(15, int(round(self.min_pts * rs_w)))
        min_thin_a, min_thin_p = max(10, int(round(self.thin_min_area_px * rs_w))), max(10, int(round(self.thin_min_pts * rs_w)))
        peak_h_req, thin_peak_req = max(self.min_peak_height_m, 4.5 * plane_rms), max(self.thin_min_peak_height_m, 2.5 * plane_rms)

        def _elong_2d(lx, ly, area):
            if lx.size < 3:
                return 1.0, float(lx.size), 1.0, 0.0
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.column_stack((lx, ly)).astype(np.float32, copy=False))
            rl, rs = float(max(rw, rh)), max(float(min(rw, rh)), 1.0)
            return rl / rs, rl, float(min(rw, rh)), float(area) / max(1.0, rl * rs)

        def _thin_ok(gx, gy, x0_b, y0_b, x1_b, y1_b, lmask, pk_h):
            dt = dep_s[gy, gx]
            xy = np.column_stack((t_vec[0] + dt * ray_x[gy, gx], t_vec[1] + dt * ray_y[gy, gx])).astype(np.float64)
            if len(xy) < 6:
                return False
            xy_c = xy - xy.mean(0)
            ev, evec = np.linalg.eigh((xy_c.T @ xy_c) / float(len(xy)))
            proj = xy_c @ evec[:, int(np.argmax(ev))]
            long_3d = float(np.percentile(proj, 98) - np.percentile(proj, 2)) if proj.size >= 20 else float(proj.max() - proj.min())
            if long_3d < self.thin_min_length_m:
                return False
            if pk_h >= 0.011:
                return True
            obj_p = rgb_s[y0_b:y1_b, x0_b:x1_b][lmask]
            if obj_p.size == 0:
                return False
            if float(np.median(cv2.cvtColor(obj_p.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)[..., 1])) >= 28.0:
                return True
            rx0, ry0, rx1, ry1 = max(0, x0_b - 4), max(0, y0_b - 4), min(ws, x1_b + 4), min(hs, y1_b + 4)
            rmask = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
            rmask[y0_b - ry0 : y1_b - ry0, x0_b - rx0 : x1_b - rx0] &= ~lmask
            rmask &= valid_d[ry0:ry1, rx0:rx1] & (h_above[ry0:ry1, rx0:rx1] <= thin_h_lo)
            if int(np.count_nonzero(rmask)) < 8:
                return True
            bg_p = rgb_s[ry0:ry1, rx0:rx1][rmask]
            ol = 0.299 * obj_p[:, 0].astype(np.float32) + 0.587 * obj_p[:, 1].astype(np.float32) + 0.114 * obj_p[:, 2].astype(np.float32)
            bl = float(np.median(0.299 * bg_p[:, 0].astype(np.float32) + 0.587 * bg_p[:, 1].astype(np.float32) + 0.114 * bg_p[:, 2].astype(np.float32)))
            return abs(float(np.median(ol)) - bl) >= self.thin_min_bg_contrast or float(np.percentile(np.abs(ol - bl), 85.0)) >= max(24.0, 1.5 * self.thin_min_bg_contrast)

        def _cut_jumps(u8_mask, b_mask):
            if self.depth_edge_jump_m > 0.0 and ys_l.size > 0:
                j = np.float32(self.depth_edge_jump_m)
                dx = (np.abs(dep_s[:, 1:] - dep_s[:, :-1]) > j) & b_mask[:, 1:] & b_mask[:, :-1]
                dy = (np.abs(dep_s[1:, :] - dep_s[:-1, :]) > j) & b_mask[1:, :] & b_mask[:-1, :]
                u8_mask[:, 1:][dx] = 0; u8_mask[:, :-1][dx] = 0; u8_mask[1:, :][dy] = 0; u8_mask[:-1, :][dy] = 0

        if ys_l.size > 0:
            low_u8 = fg_low.view(np.uint8).copy()
            _cut_jumps(low_u8, fg_low)
            n_lo, lab_lo, st_lo, _ = cv2.connectedComponentsWithStats(low_u8, connectivity=8)
            for lid in range(1, n_lo):
                la = int(st_lo[lid, cv2.CC_STAT_AREA])
                if la < min_thin_a:
                    continue
                lx0, ly0, lbw, lbh = int(st_lo[lid, cv2.CC_STAT_LEFT]), int(st_lo[lid, cv2.CC_STAT_TOP]), int(st_lo[lid, cv2.CC_STAT_WIDTH]), int(st_lo[lid, cv2.CC_STAT_HEIGHT])
                lm = lab_lo[ly0 : ly0 + lbh, lx0 : lx0 + lbw] == lid
                lly, llx = np.nonzero(lm)
                if lly.size < min_thin_p:
                    continue
                asp, rl, rs, fl = _elong_2d(llx, lly, la)
                if asp >= self.thin_min_aspect_2d and rl >= 14.0 * rs_lin and rs <= 24.0 * rs_lin and fl >= 0.28:
                    hl = h_above[lly + ly0, llx + lx0]
                    pkl = float(np.percentile(hl, 95.0)) if lly.size >= 15 else float(hl.max())
                    if thin_peak_req <= pkl <= 0.055 and _thin_ok(llx + lx0, lly + ly0, lx0, ly0, lx0 + lbw, ly0 + lbh, lm, pkl):
                        cl = cv2.morphologyEx(lm.view(np.uint8) * np.uint8(255), cv2.MORPH_CLOSE, self._morph_close_kernel)
                        fg_clean[ly0 : ly0 + lbh, lx0 : lx0 + lbw] |= lm | ((cl > 0) & valid_d[ly0 : ly0 + lbh, lx0 : lx0 + lbw])

        clean_u8 = fg_clean.view(np.uint8).copy()
        _cut_jumps(clean_u8, fg_clean)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_u8, connectivity=4)
        pa, pb, pc = plane_coef
        cands: list[tuple[int, Proposal]] = []
        inv_w, inv_h, s_sq = 1000.0 / float(w), 1000.0 / float(h), stride * stride

        for cid in range(1, num_labels):
            area_s = int(stats[cid, cv2.CC_STAT_AREA])
            if area_s < min_thin_a:
                continue
            x0, y0, bw, bh = int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP]), int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
            x1, y1 = x0 + bw, y0 + bh
            cmask = labels[y0:y1, x0:x1] == cid
            ly, lx = np.nonzero(cmask)
            n_pts = int(ly.size)
            if n_pts < min_thin_p:
                continue
            gy, gx = ly + y0, lx + x0
            h_c = h_above[gy, gx]
            peak_h = float(np.percentile(h_c, 95.0)) if n_pts >= 20 else float(h_c.max())
            is_elong = False
            if area_s < min_area_s or n_pts < min_pts_s or peak_h < max(peak_h_req, 0.020):
                asp, rl, rs, fl = _elong_2d(lx, ly, area_s)
                is_elong = bool(asp >= self.thin_min_aspect_2d and rl >= 14.0 * rs_lin and rs <= 24.0 * rs_lin and fl >= 0.28 and _thin_ok(gx, gy, x0, y0, x1, y1, cmask, peak_h))
            if (not is_elong and (area_s < min_area_s or n_pts < min_pts_s or peak_h < peak_h_req)) or (is_elong and peak_h < thin_peak_req):
                continue

            d_c = dep_s[gy, gx]
            pts = np.column_stack((t_vec[0] + d_c * ray_x[gy, gx], t_vec[1] + d_c * ray_y[gy, gx], t_vec[2] + d_c * ray_z[gy, gx])).astype(np.float32, copy=False)
            lo, hi = np.percentile(pts[:: max(1, n_pts // 512)] if n_pts > 512 else pts, (2.0, 98.0), axis=0) if n_pts >= 25 else (pts.min(0), pts.max(0))
            ext_x, ext_y = float(hi[0] - lo[0]), float(hi[1] - lo[1])
            area_full = area_s * s_sq
            area_1280 = float(area_full) * (float(1280 * 720) / float(max(1, w * h)))
            if max(ext_x, ext_y) < 0.020 and area_1280 < 500.0:
                continue

            cx_w, cy_w = 0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1])
            local_tz = pa * cx_w + pb * cy_w + pc
            z_bot = min(float(lo[2]), local_tz) if float(lo[2]) < local_tz + 0.03 else float(lo[2])
            z_top = max(float(hi[2]), z_bot + (0.006 if is_elong else 0.01))
            fx0, fy0, fx1, fy1 = x0 * stride, y0 * stride, min(w, x1 * stride), min(h, y1 * stride)
            hsv_hist, cname, s_med = _hsv_hist_and_color(rgb_s[y0:y1, x0:x1], cmask)
            if (not is_elong) and area_1280 < 1200.0 and peak_h < 0.018 and s_med < 45.0:
                continue
            cands.append((area_full, Proposal(
                0,
                [int(np.clip(round(fx0 * inv_w), 0, 1000)), int(np.clip(round(fy0 * inv_h), 0, 1000)), int(np.clip(round(fx1 * inv_w), 0, 1000)), int(np.clip(round(fy1 * inv_h), 0, 1000))],
                [fx0, fy0, fx1, fy1],
                (int(np.clip(round(float(gx.mean()) * stride), 0, w - 1)), int(np.clip(round(float(gy.mean()) * stride), 0, h - 1))),
                np.array([cx_w, cy_w, 0.5 * (z_bot + z_top)], float),
                np.array([max(0.005, 0.5 * ext_x), max(0.005, 0.5 * ext_y), max(0.005, 0.5 * (z_top - z_bot))], float),
                pts, hsv_hist, n_pts, area_full, cname,
            )))

        if len(cands) > self.max_proposals:
            cands.sort(key=lambda item: item[0], reverse=True)
            cands = cands[: self.max_proposals]
        proposals = sorted((p for _, p in cands), key=lambda p: (p.center_uv[0], p.center_uv[1]))
        for idx, prop in enumerate(proposals, start=1):
            prop.som_id = idx
        return rgb, dep, dep_s, proposals, fg_clean, h_above, ray_x, ray_y, t_vec, T_cv, stride

    def extract(self, obs: dict[str, Any], arm_exclude_mask: np.ndarray | None = None, render: bool = True) -> SceneSnapshot:
        t0 = time.perf_counter()
        rgb, dep_full, _, proposals, _, _, _, _, t_vec, T_cv, _ = self._extract_core(obs, arm_exclude_mask=arm_exclude_mask)
        som_rgb = annotate_som(rgb, proposals) if render else rgb.copy()
        ts = float(obs["timestamp"]) if isinstance(obs, dict) and obs.get("timestamp") is not None else time.time()
        return SceneSnapshot(ts, rgb, dep_full, proposals, som_rgb, round((time.perf_counter() - t0) * 1000.0, 3), np.asarray(t_vec, float).reshape(3).copy() if t_vec is not None else None, T_cv.copy(), time.monotonic())

    def render_som(self, rgb: np.ndarray, proposals: Sequence[Proposal], active_ids: Iterable[int] = (), track_arrow: Any = None, hand_hold: bool = False) -> np.ndarray:
        return annotate_som(rgb, proposals, active_ids=active_ids, track_arrow=track_arrow, hand_hold=hand_hold)

    annotate_som = render_som

    def _arm_mask_working(self, arm_exclude_mask: np.ndarray | None, hs: int, ws: int, stride: int) -> np.ndarray | None:
        if arm_exclude_mask is None:
            return None
        ex = np.asarray(arm_exclude_mask, dtype=bool)
        if ex.shape == (hs, ws):
            return ex
        if stride > 1 and ex.shape[0] >= hs * stride and ex.shape[1] >= ws * stride:
            return ex[: hs * stride, : ws * stride].reshape(hs, stride, ws, stride).any(axis=(1, 3))
        return ex[:hs, :ws] if (ex.shape[0] >= hs and ex.shape[1] >= ws) else None

    def _arm_zone_working(self, arm_exclude_mask: np.ndarray | None, hs: int, ws: int, stride: int) -> np.ndarray | None:
        ex_s = self._arm_mask_working(arm_exclude_mask, hs, ws, stride)
        if ex_s is None:
            return None
        return (cv2.dilate(ex_s.view(np.uint8), self._arm_dilate_kernel) > 0) if np.any(ex_s) else np.zeros((hs, ws), dtype=bool)

    def _detect_hand_intrusion_core(self, cam, dep_s, h_above_s, fg_mask_s, proposals, target: TrackTarget | None, arm_zone_s, state: _TrackState, stride: int) -> tuple[bool, str]:
        hs, ws = dep_s.shape[:2]
        full_h, full_w, stride_sq = hs * stride, ws * stride, max(1, stride * stride)
        res_scale = float(hs * ws) / float(640 * 480)
        edge_px = max(10, int(round(16 * np.sqrt(float(full_h * full_w) / float(640 * 480)))))
        robot_bot_y = int(round(0.82 * full_h))
        (x_min, x_max), (y_min, y_max) = self.workspace_xy
        min_hand_full = max(2500, int(round(self.hand_min_area_frac * float(full_w * full_h))))
        min_hand_work = max(1, min_hand_full // stride_sq)
        unmasked = (~arm_zone_s) if arm_zone_s is not None else None

        if target is not None:
            t_xyz = target.track_ref_xyz()
            t_half = np.asarray(target.half_xyz, float).reshape(3)
            pa, pb, pc = self._plane_coef
            target_top_h = float(t_xyz[2] + t_half[2]) - (pa * float(t_xyz[0]) + pb * float(t_xyz[1]) + pc)
            target_area_work = max(state.cached_area_px // stride_sq, int(round(400 * res_scale)))
            pad = int(round(85 * np.sqrt(res_scale)))
            if target.box_1000 and len(target.box_1000) == 4:
                cx0, cy0 = max(0, int(round(target.box_1000[0] * ws / 1000.0)) - pad), max(0, int(round(target.box_1000[1] * hs / 1000.0)) - pad)
                cx1, cy1 = min(ws, int(round(target.box_1000[2] * ws / 1000.0)) + pad), min(hs, int(round(target.box_1000[3] * hs / 1000.0)) + pad)
            else:
                uv = project_world_to_uv(cam, t_xyz, default_T_cv=self._default_T_cv)
                cx0, cy0, cx1, cy1 = (max(0, uv[0] // stride - pad), max(0, uv[1] // stride - pad), min(ws, uv[0] // stride + pad), min(hs, uv[1] // stride + pad)) if uv else (0, 0, ws, hs)
        else:
            t_xyz, target_top_h, target_area_work, cx0, cy0, cx1, cy1 = None, 0.08, int(round(400 * res_scale)), 0, 0, ws, hs

        # Signal 1: Large foreground entering from top or side frame borders
        for p in proposals:
            if target is not None and ((target.som_id is not None and int(p.som_id) == int(target.som_id)) or (t_xyz is not None and float(np.linalg.norm(p.center_xyz[:2] - t_xyz[:2])) < 0.04)):
                continue
            if p.area_px < min_hand_full:
                continue
            fx0, fy0, fx1, fy1 = p.box_px
            touches_top = (fy0 <= edge_px) or (float(p.center_xyz[1] + p.half_xyz[1]) >= y_max - 0.045)
            touches_side = ((fx0 <= edge_px) or (fx1 >= full_w - edge_px) or (float(p.center_xyz[0] - p.half_xyz[0]) <= x_min + 0.045) or (float(p.center_xyz[0] + p.half_xyz[0]) >= x_max - 0.045)) and (int(p.center_uv[1]) < robot_bot_y)
            if not (touches_top or touches_side):
                continue
            sx0, sy0, sx1, sy1 = fx0 // stride, fy0 // stride, min(ws, (fx1 + stride - 1) // stride), min(hs, (fy1 + stride - 1) // stride)
            if arm_zone_s is not None and sy1 > sy0 and sx1 > sx0 and (np.any(arm_zone_s[sy0:sy1, sx0:sx1] & fg_mask_s[sy0:sy1, sx0:sx1]) or (fy1 >= robot_bot_y and np.any(arm_zone_s[sy0:sy1, sx0:sx1]))):
                continue
            p_aw = p.area_px // stride_sq
            if state.prev_proposals and any(float(np.linalg.norm(p.center_xyz[:2] - pp.center_xyz[:2])) < 0.035 and p_aw < int(round(1.6 * max(1, pp.area_px // stride_sq))) for pp in state.prev_proposals):
                continue
            if state.ref_depth is not None and state.ref_depth.shape == dep_s.shape:
                dr, dc = state.ref_depth[sy0:sy1, sx0:sx1], dep_s[sy0:sy1, sx0:sx1]
                vc = np.isfinite(dr) & np.isfinite(dc) & (dr > 0.12) & (dc > 0.12)
                if unmasked is not None:
                    vc &= unmasked[sy0:sy1, sx0:sx1]
                if np.any(vc) and int(np.sum((dr[vc] - dc[vc]) > 0.045)) >= int(round(600 * res_scale)):
                    return True, f"edge_intrusion(som={p.som_id},area={p.area_px})"
            else:
                # Fallback when ref_depth is unprimed (e.g. frame 1) so an already-present hand is never baked into ref_depth
                if (p.top_z - self.table_z) >= max(target_top_h + 0.045, 0.12):
                    return True, f"edge_elevated_intrusion(som={p.som_id},area={p.area_px})"

        # Signal 2: Elevated or sudden large depth intrusion in target corridor
        if cx1 > cx0 and cy1 > cy0:
            dc_c, ha_c, fg_c = dep_s[cy0:cy1, cx0:cx1], h_above_s[cy0:cy1, cx0:cx1], fg_mask_s[cy0:cy1, cx0:cx1]
            elev_mask = fg_c & (ha_c > max(target_top_h + 0.045, 0.12))
            if unmasked is not None:
                elev_mask &= unmasked[cy0:cy1, cx0:cx1]
            if state.ref_depth is not None and state.ref_depth.shape == dep_s.shape:
                dr_c = state.ref_depth[cy0:cy1, cx0:cx1]
                closer = np.isfinite(dr_c) & np.isfinite(dc_c) & (dr_c > 0.12) & (dc_c > 0.12) & ((dr_c - dc_c) > 0.05)
                elev_closer = int(np.sum(elev_mask & closer))
                if elev_closer >= min_hand_work:
                    return True, f"corridor_depth_jump(px={elev_closer})"
                closer_c = fg_c & closer & ((dr_c - dc_c) > 0.055)
                if unmasked is not None:
                    closer_c &= unmasked[cy0:cy1, cx0:cx1]
                if int(np.sum(closer_c)) >= max(min_hand_work, int(round(2.3 * target_area_work))):
                    return True, f"corridor_large_intrusion(px={int(np.sum(closer_c))})"
            else:
                elev_px = int(np.sum(elev_mask))
                if elev_px >= min_hand_work:
                    return True, f"corridor_elevated(px={elev_px})"
        return False, ""

    def detect_hand_intrusion(self, obs: dict[str, Any], target: TrackTarget | None = None, arm_exclude_mask: np.ndarray | None = None) -> tuple[bool, str]:
        """Public human-hand intrusion check on an RGB-D observation."""
        cam = _extract_cam_dict(obs)
        _, _, dep_s, proposals, fg_mask_s, h_above_s, _, _, _, _, stride = self._extract_core(obs, arm_exclude_mask=arm_exclude_mask, allow_plane_refit=False)
        arm_zone_s = self._arm_zone_working(arm_exclude_mask, dep_s.shape[0], dep_s.shape[1], stride)
        with self._lock:
            return self._detect_hand_intrusion_core(cam, dep_s, h_above_s, fg_mask_s, proposals, target, arm_zone_s, self._track, stride)

    def _match_target(self, proposals: list[Proposal], target: TrackTarget, state: _TrackState):
        if not proposals:
            return None, 0.0, 0.0, float("inf")
        t_xyz, t_half = target.track_ref_xyz(), np.asarray(target.half_xyz, float).reshape(3)
        t_hist = target.hsv_hist if target.hsv_hist is not None else state.cached_hist
        base_props = state.baseline_distractors if state.baseline_distractors is not None else state.prev_proposals
        distractors = [pp for pp in base_props if float(np.linalg.norm(pp.center_xyz[:2] - t_xyz[:2])) > 0.04]
        scored = []
        for prop in proposals:
            d3 = float(np.linalg.norm(prop.center_xyz - t_xyz))
            s_sz, s_pr = _size_similarity(prop.half_xyz, t_half), float(np.exp(-0.5 * (d3 / 0.30) ** 2))
            sc = (0.48 * _hist_similarity(t_hist, prop.hsv_hist) + 0.32 * s_sz + 0.20 * s_pr) if (t_hist is not None and t_hist.shape == prop.hsv_hist.shape) else (0.55 * s_sz + 0.45 * s_pr)
            if d3 > self.shift_threshold_m and distractors and any(float(np.linalg.norm(prop.center_xyz[:2] - pp.center_xyz[:2])) < 0.018 for pp in distractors):
                sc -= 0.25
            scored.append((float(np.clip(sc, 0.0, 1.0)), d3, prop))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][2], scored[0][0], scored[0][0] - (scored[1][0] if len(scored) >= 2 else 0.0), scored[0][1]

    def _is_old_spot_unoccluded_empty(self, cam, dep_s, h_above_s, proposals, target: TrackTarget, arm_zone_s, stride: int) -> tuple[bool, str]:
        t_xyz, t_half = target.track_ref_xyz(), np.asarray(target.half_xyz, float).reshape(3)
        if any(float(np.linalg.norm(p.center_xyz[:2] - t_xyz[:2])) <= max(0.055, float(max(t_half[0], t_half[1])) + 0.028) for p in proposals):
            return False, "proposal_nearby"
        hs_d, ws_d = dep_s.shape[:2]
        ref_arr = cam.get("color") if cam.get("color") is not None else (cam.get("rgb") if cam.get("rgb") is not None else cam.get("depth"))
        if ref_arr is None:
            return False, "no_frame"
        K = _extract_K(cam, ref_arr.shape[1], ref_arr.shape[0])
        T_cv = _extract_T_cv(cam, default_T_cv=self._default_T_cv)
        pa, pb, pc = self.table_plane
        ltz = pa * float(t_xyz[0]) + pb * float(t_xyz[1]) + pc
        hx, hy = max(0.014, 0.65 * float(t_half[0])), max(0.014, 0.65 * float(t_half[1]))
        probes = np.array([[t_xyz[0], t_xyz[1], t_xyz[2]], [t_xyz[0] - hx, t_xyz[1] - hy, ltz + 0.005], [t_xyz[0] + hx, t_xyz[1] - hy, ltz + 0.005], [t_xyz[0] - hx, t_xyz[1] + hy, ltz + 0.005], [t_xyz[0] + hx, t_xyz[1] + hy, ltz + 0.005]], float)
        pc_p = (probes - T_cv[:3, 3]) @ T_cv[:3, :3]
        if float(pc_p[0, 2]) <= 0.05:
            return False, "behind_cam"
        vc = pc_p[:, 2] > 0.05
        us = (K[0, 0] * pc_p[vc, 0] / pc_p[vc, 2] + K[0, 2]) / float(max(1, stride))
        vs = (K[1, 1] * pc_p[vc, 1] / pc_p[vc, 2] + K[1, 2]) / float(max(1, stride))
        if not (2.0 <= float(us[0]) < ws_d - 2 and 2.0 <= float(vs[0]) < hs_d - 2):
            return False, "out_of_fov"
        sx0, sx1 = max(0, int(np.floor(min(float(us.min()), float(us[0]) - 3.0)))), min(ws_d, int(np.ceil(max(float(us.max()), float(us[0]) + 3.0))) + 1)
        sy0, sy1 = max(0, int(np.floor(min(float(vs.min()), float(vs[0]) - 3.0)))), min(hs_d, int(np.ceil(max(float(vs.max()), float(vs[0]) + 3.0))) + 1)
        if (sx1 - sx0) < 4 or (sy1 - sy0) < 4:
            return False, "tiny_roi"
        vis_m = (~arm_zone_s[sy0:sy1, sx0:sx1]) if (arm_zone_s is not None and arm_zone_s.shape == dep_s.shape) else np.ones((sy1 - sy0, sx1 - sx0), bool)
        if float(np.mean(vis_m)) < 0.45:
            return False, "occluded"
        dr, hr = dep_s[sy0:sy1, sx0:sx1], h_above_s[sy0:sy1, sx0:sx1]
        vv = vis_m & np.isfinite(dr) & (dr > 0.12) & np.isfinite(hr)
        if int(np.count_nonzero(vv)) < 12:
            return False, "low_depth"
        hv = hr[vv]
        eth = min(0.010, max(0.004, 0.35 * max(float(t_xyz[2] + t_half[2]) - ltz, 0.008)))
        if float(np.mean(hv > eth)) > 0.12 or float(np.median(hv)) > 0.008:
            return False, "still_present"
        return True, "empty"

    def update_track(self, obs: dict[str, Any], target: TrackTarget, arm_exclude_mask: np.ndarray | None = None) -> TrackEvent:
        """Track `target` across live frames with hand-hold pause, static timeout, and retargeting."""
        t0 = time.perf_counter()
        cam = _extract_cam_dict(obs)
        with self._lock:
            allow_refit = not self._track.hand_hold_active
        _, _, dep_s, proposals, fg_mask_s, h_above_s, _, _, _, _, stride = self._extract_core(obs, arm_exclude_mask=arm_exclude_mask, allow_plane_refit=allow_refit)
        mono_now = time.monotonic()
        now = float(obs["timestamp"]) if isinstance(obs, dict) and obs.get("timestamp") is not None else mono_now

        with self._lock:
            st = self._track
            tgt_xyz = target.track_ref_xyz()
            if st.target_id != target.target_id:
                st = _TrackState(target_id=target.target_id, last_target_xyz=tgt_xyz.copy())
                self._track = st
            elif st.last_target_xyz is not None and float(np.linalg.norm(tgt_xyz[:2] - st.last_target_xyz[:2])) > 0.025:
                st.baseline_distractors, st.old_spot_empty_frames, st.last_target_xyz = None, 0, tgt_xyz.copy()
            elif st.last_target_xyz is None:
                st.last_target_xyz = tgt_xyz.copy()
            if target.hsv_hist is not None:
                st.cached_hist = np.asarray(target.hsv_hist, dtype=np.float32)

            hs_d, ws_d = dep_s.shape[:2]
            arm_zone_s = self._arm_zone_working(arm_exclude_mask, hs_d, ws_d, stride)
            hand_now, hand_reason = self._detect_hand_intrusion_core(cam, dep_s, h_above_s, fg_mask_s, proposals, target, arm_zone_s, st, stride)
            rs_scale = float(hs_d * ws_d) / float(640 * 480)
            just_cleared = False

            def _moved_px() -> int:
                if st.prev_depth is None or st.prev_depth.shape != dep_s.shape:
                    return 0
                vm = np.isfinite(st.prev_depth) & np.isfinite(dep_s) & (st.prev_depth > 0.12) & (dep_s > 0.12) & fg_mask_s & (np.abs(dep_s - st.prev_depth) > 0.035)
                if arm_zone_s is not None:
                    vm &= ~arm_zone_s
                return int(np.sum(vm))

            if hand_now:
                if not st.hand_hold_active or st.prev_depth is None or _moved_px() >= int(round(300 * rs_scale)) or st.hand_hold_static_since is None or now < st.hand_hold_static_since:
                    st.hand_hold_static_since, st.hand_hold_static_mono_since = now, mono_now
                static_s = max(now - st.hand_hold_static_since, mono_now - (st.hand_hold_static_mono_since or mono_now))
                if st.hand_hold_active and self.hand_hold_static_timeout_s > 0.0 and static_s >= self.hand_hold_static_timeout_s:
                    st.hand_hold_active = False
                    st.hand_clear_since = st.hand_clear_mono_since = st.hand_hold_static_since = st.hand_hold_static_mono_since = None
                    st.ref_depth, st.prev_proposals, just_cleared = dep_s.copy(), proposals, True
                else:
                    st.hand_hold_active, st.hand_clear_since, st.hand_clear_mono_since, st.old_spot_empty_frames, st.prev_depth = True, None, None, 0, dep_s.copy()
                    return TrackEvent("hand_hold", latency_ms=round((time.perf_counter() - t0) * 1000.0, 3), reason=hand_reason)

            if not just_cleared and st.hand_hold_active:
                st.hand_hold_static_since = st.hand_hold_static_mono_since = None
                if st.hand_clear_since is None or now < st.hand_clear_since or _moved_px() >= int(round(300 * rs_scale)):
                    st.hand_clear_since, st.hand_clear_mono_since = now, mono_now
                stable_ms = max(now - st.hand_clear_since, mono_now - (st.hand_clear_mono_since or mono_now)) * 1000.0
                if stable_ms < self.hand_clear_stable_ms:
                    bp_w, sc_w, mg_w, sh_w = self._match_target(proposals, target, st)
                    if bp_w is not None and sh_w > self.shift_threshold_m and ((sc_w >= self.retarget_conf_min and mg_w >= self.retarget_margin_min) or (sc_w >= min(self.retarget_conf_min, 0.58) and mg_w >= max(self.retarget_margin_min, 0.14))):
                        st.hand_hold_active = False; st.hand_clear_since = st.hand_clear_mono_since = st.hand_hold_static_since = st.hand_hold_static_mono_since = None; st.old_spot_empty_frames = 0
                        st.cached_hist = st.cached_hist if st.cached_hist is not None else bp_w.hsv_hist.copy()
                        st.cached_area_px, st.prev_proposals, st.prev_depth, st.ref_depth = bp_w.area_px, proposals, dep_s.copy(), dep_s.copy()
                        return TrackEvent("retarget", bp_w.center_xyz.copy(), list(bp_w.box_1000), int(bp_w.som_id), round(sh_w, 4), round(sc_w, 4), round((time.perf_counter() - t0) * 1000.0, 3), f"hand_clear_retarget_fast(shift={sh_w*100:.1f}cm)")
                    st.prev_depth = dep_s.copy()
                    return TrackEvent("hand_hold", latency_ms=round((time.perf_counter() - t0) * 1000.0, 3), reason=f"hand_withdrawing({stable_ms:.0f}ms)")
                st.hand_hold_active, st.hand_clear_since, st.hand_clear_mono_since, just_cleared = False, None, None, True

            best_prop, best_score, margin, shift_m = self._match_target(proposals, target, st)
            st.prev_depth = dep_s.copy()
            if st.ref_depth is None or just_cleared:
                st.ref_depth = dep_s.copy()
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            if best_prop is not None and shift_m <= self.shift_threshold_m and best_score >= 0.45:
                st.old_spot_empty_frames = 0
                st.cached_hist = st.cached_hist if st.cached_hist is not None else best_prop.hsv_hist.copy()
                st.cached_area_px, st.prev_proposals, st.ref_depth = best_prop.area_px, proposals, dep_s.copy()
                st.baseline_distractors = [pp for pp in proposals if float(np.linalg.norm(pp.center_xyz[:2] - tgt_xyz[:2])) > 0.04]
                return TrackEvent("hand_clear" if just_cleared else "ok", best_prop.center_xyz.copy(), list(best_prop.box_1000), int(best_prop.som_id), round(shift_m, 4), round(best_score, 4), dt_ms, "hand_clear_target_intact" if just_cleared else "target_stable")

            if best_prop is not None and ((best_score >= self.retarget_conf_min and margin >= self.retarget_margin_min) or (best_score >= min(self.retarget_conf_min, 0.58) and margin >= max(self.retarget_margin_min, 0.14))):
                st.old_spot_empty_frames = 0
                st.cached_hist = st.cached_hist if st.cached_hist is not None else best_prop.hsv_hist.copy()
                st.cached_area_px, st.prev_proposals, st.ref_depth = best_prop.area_px, proposals, dep_s.copy()
                if st.baseline_distractors is None:
                    st.baseline_distractors = [pp for pp in proposals if pp is not best_prop and float(np.linalg.norm(pp.center_xyz[:2] - tgt_xyz[:2])) > 0.04]
                return TrackEvent("retarget", best_prop.center_xyz.copy(), list(best_prop.box_1000), int(best_prop.som_id), round(shift_m, 4), round(best_score, 4), dt_ms, f"retarget_matched(shift={shift_m*100:.1f}cm,conf={best_score:.2f})")

            st.prev_proposals = proposals
            old_empty, info = self._is_old_spot_unoccluded_empty(cam, dep_s, h_above_s, proposals, target, self._arm_mask_working(arm_exclude_mask, hs_d, ws_d, stride), stride)
            if old_empty:
                st.old_spot_empty_frames += 1
                if st.old_spot_empty_frames >= 3:
                    return TrackEvent("target_vanished", shift_m=round(shift_m, 4) if np.isfinite(shift_m) else -1.0, confidence=round(best_score, 4), latency_ms=dt_ms, reason=f"old_spot_empty({info})")
            else:
                st.old_spot_empty_frames = 0
            why = "no_proposals_visible" if best_prop is None else (f"low_confidence({best_score:.2f})" if best_score < self.retarget_conf_min else f"ambiguous_match(margin={margin:.2f})")
            return TrackEvent("need_vlm_reground", shift_m=round(shift_m, 4) if np.isfinite(shift_m) else -1.0, confidence=round(best_score, 4), latency_ms=dt_ms, reason=f"hand_clear_{why}" if just_cleared else why)

    def proposal_summary_text(self, proposals: Sequence[Proposal]) -> str:
        if not proposals:
            return "Tabletop SoM proposals: (none detected)"
        lines = ["Tabletop SoM proposals (world xyz m; size WxDxH cm; box 0..1000):"]
        for p in proposals:
            cx, cy, cz = (float(v) for v in p.center_xyz)
            sx, sy, sz = (float(v) * 200.0 for v in p.half_xyz)
            x1, y1, x2, y2 = (int(v) for v in p.box_1000)
            col = f"{p.color_name} " if p.color_name else ""
            lines.append(f"[{p.som_id}] {col}pos=({cx:+.3f},{cy:+.3f},{cz:.3f}) size={sx:.0f}x{sy:.0f}x{sz:.0f}cm box=[{x1},{y1},{x2},{y2}]")
        return "\n".join(lines)


__all__ = [
    "CV2USD", "DEFAULT_TABLE_Z", "DEFAULT_WORKSPACE_XY", "Proposal", "SceneSnapshot",
    "SoMProposal", "SoMTracker", "TrackEvent", "TrackTarget", "annotate_som",
    "backproject_cam", "classify_color_name", "compute_hsv_hist",
    "fit_table_plane_points", "load_cell_config", "project_world_to_uv",
]
