"""Dynamic workspace obstacle decomposition, spherical CSG carving, and IK world sync."""
from __future__ import annotations

import contextlib
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

_sync_lock = threading.RLock()


def _clean_points(points_xyz: Any) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=float).reshape(-1, 3)
    return pts[np.all(np.isfinite(pts), axis=1)] if len(pts) else np.zeros((0, 3), dtype=float)


def _trim_radial_outliers_2d(xy: np.ndarray) -> np.ndarray:
    if len(xy) < 25:
        return xy
    d = np.linalg.norm(xy - np.median(xy, axis=0), axis=1)
    d_med = float(np.median(d))
    mad = float(np.median(np.abs(d - d_med)))
    if mad < 1e-6:
        return xy
    keep = d <= d_med + 4.5 * 1.4826 * mad
    return xy[keep] if int(keep.sum()) >= max(8, int(0.85 * len(xy))) else xy


def multi_slice_collision_boxes(
    points_xyz: Any, table_z: float, *, slice_height_m: float = 0.05, min_pts_per_slice: int = 4,
    pad_m: float = 0.005, max_boxes: int = 8, merge_xy_tol_m: float = 0.015,
) -> list[dict[str, Any]]:
    """Decompose a 3D object point cloud into tight stacked AABB collision boxes."""
    pts = _clean_points(points_xyz)
    tz = float(table_z)
    pts = pts[pts[:, 2] >= tz - 0.01] if len(pts) else pts
    if len(pts) == 0:
        return []
    z_min, z_max = float(max(tz, np.percentile(pts[:, 2], 1))), float(np.percentile(pts[:, 2], 99))
    span_z = max(0.005, z_max - z_min)
    n_sl = max(1, min(int(max_boxes), int(np.ceil(span_z / max(float(slice_height_m), span_z / max(1, int(max_boxes)))))))
    edges, pad = np.linspace(z_min, z_max, n_sl + 1), max(0.0, float(pad_m))

    raw_boxes: list[dict[str, Any]] = []
    for i in range(n_sl):
        za, zb = float(edges[i]), float(edges[i + 1])
        sub = pts[(pts[:, 2] >= za - 1e-6) & (pts[:, 2] <= zb + 1e-6)]
        if len(sub) < int(min_pts_per_slice):
            continue
        xy = _trim_radial_outliers_2d(sub[:, :2])
        xlo, ylo = (np.percentile(xy, 2, axis=0) if len(xy) >= 15 else xy.min(axis=0))
        xhi, yhi = (np.percentile(xy, 98, axis=0) if len(xy) >= 15 else xy.max(axis=0))
        raw_boxes.append({"lo": np.array([xlo - pad, ylo - pad, za]), "hi": np.array([xhi + pad, yhi + pad, zb]), "n_points": int(len(sub))})

    if not raw_boxes:
        xy = _trim_radial_outliers_2d(pts[:, :2])
        raw_boxes.append({"lo": np.array([xy[:, 0].min() - pad, xy[:, 1].min() - pad, z_min]), "hi": np.array([xy[:, 0].max() + pad, xy[:, 1].max() + pad, max(z_max, z_min + 0.005)]), "n_points": int(len(pts))})

    tol, merged = max(0.0, float(merge_xy_tol_m)), [raw_boxes[0]]
    for b in raw_boxes[1:]:
        p = merged[-1]
        if max(abs(b["lo"][0] - p["lo"][0]), abs(b["hi"][0] - p["hi"][0]), abs(b["lo"][1] - p["lo"][1]), abs(b["hi"][1] - p["hi"][1])) <= tol:
            p["lo"], p["hi"], p["n_points"] = np.minimum(p["lo"], b["lo"]), np.maximum(p["hi"], b["hi"]), p["n_points"] + b["n_points"]
        else:
            merged.append(b)
    return [{"min": b["lo"].tolist(), "max": b["hi"].tolist(), "center": (0.5 * (b["lo"] + b["hi"])).tolist(), "size": np.maximum(b["hi"] - b["lo"], 0.004).tolist(), "n_points": int(b["n_points"])} for b in merged]


def _normalize_exempt_spheres(exempt_spheres) -> list[tuple[np.ndarray, float]]:
    out = []
    for item in exempt_spheres or ():
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                c, r = np.asarray(item[0], np.float64).reshape(3), float(item[1])
                if np.all(np.isfinite(c)) and np.isfinite(r) and r > 0.0:
                    out.append((c, r))
            except (TypeError, ValueError):
                pass
    return out


def serialize_world_sync(boxes=None, ignore_ids=(), exempt_spheres=None) -> dict[str, Any]:
    ser_b = []
    for b in boxes or ():
        if not isinstance(b, dict) or b.get("center") is None or (b.get("dims") is None and b.get("size") is None):
            continue
        c = np.asarray(b["center"], np.float64).reshape(3)
        s = np.asarray(b["dims"] if b.get("dims") is not None else b["size"], np.float64).reshape(3)
        if np.all(np.isfinite(c)) and np.all(np.isfinite(s)):
            item: dict[str, Any] = {"id": str(b.get("id", "")), "center": [round(float(v), 4) for v in c], "size": [round(float(v), 4) for v in s]}
            if b.get("yaw") and abs(float(b["yaw"])) > 1e-4:
                item["yaw"] = round(float(b["yaw"]), 4)
            ser_b.append(item)
    ser_s = [{"center": [round(float(v), 4) for v in c], "radius": round(r, 4)} for c, r in _normalize_exempt_spheres(exempt_spheres)]
    return {"boxes": ser_b, "box_count": len(ser_b), "ignore_ids": sorted(str(x) for x in (ignore_ids or ()) if x), "exempt_spheres": ser_s}


def _carve_box_by_sphere(box: dict[str, Any], sp_c: np.ndarray, sp_r: float, *, min_thickness_m: float = 0.012) -> list[dict[str, Any]]:
    center = np.asarray(box["center"], np.float64).reshape(3)
    dims = np.asarray(box["dims"], np.float64).reshape(3)
    yaw, half = float(box.get("yaw", 0.0) or 0.0), 0.5 * dims
    rel = sp_c - center
    if abs(yaw) > 1e-9:
        cy, sy = float(np.cos(-yaw)), float(np.sin(-yaw))
        loc = np.array([cy * rel[0] - sy * rel[1], sy * rel[0] + cy * rel[1], rel[2]])
    else:
        loc = rel.copy()
    if float(np.linalg.norm(loc - np.clip(loc, -half, half))) >= sp_r:
        return [box]
    cut_lo, cut_hi = np.maximum(-half, loc - sp_r), np.minimum(half, loc + sp_r)
    if np.any(cut_lo >= cut_hi - 1e-9):
        return [box]
    axes = sorted((0, 1, 2), key=lambda ax: (max(0.0, cut_lo[ax] + half[ax]) + max(0.0, half[ax] - cut_hi[ax])) * float(np.prod([dims[o] for o in (0, 1, 2) if o != ax])), reverse=True)
    rem_lo, rem_hi, subs = -half.copy(), half.copy(), []
    for ax in axes:
        if cut_lo[ax] - rem_lo[ax] >= min_thickness_m:
            hi_s = rem_hi.copy()
            hi_s[ax] = cut_lo[ax]
            subs.append((rem_lo.copy(), hi_s))
            rem_lo[ax] = cut_lo[ax]
        if rem_hi[ax] - cut_hi[ax] >= min_thickness_m:
            lo_s = rem_lo.copy()
            lo_s[ax] = cut_hi[ax]
            subs.append((lo_s, rem_hi.copy()))
            rem_hi[ax] = cut_hi[ax]
    cy_w, sy_w = (float(np.cos(yaw)), float(np.sin(yaw))) if abs(yaw) > 1e-9 else (1.0, 0.0)
    out = []
    for idx, (s_lo, s_hi) in enumerate(subs):
        sd = s_hi - s_lo
        if np.any(sd < min_thickness_m - 1e-9):
            continue
        cl = 0.5 * (s_lo + s_hi)
        cw = center + (np.array([cy_w * cl[0] - sy_w * cl[1], sy_w * cl[0] + cy_w * cl[1], cl[2]]) if abs(yaw) > 1e-9 else cl)
        out.append({"id": f"{box.get('id', 'box')}_c{idx}", "center": cw, "dims": sd, "yaw": yaw})
    return out


class CollisionWorldManager:
    """Dynamic workspace obstacle builder, sphere carver, and IK-solver synchronizer."""

    def __init__(self, ik_solver: Any = None, table_z: float = 0.766, *, top_margin_m: float = 0.020, slice_height_m: float = 0.055, slice_pad_m: float = 0.008, tall_slice_threshold_m: float = 0.12):
        self.ik_solver, self.table_z = ik_solver, float(table_z)
        self.top_margin_m, self.slice_height_m = float(top_margin_m), float(slice_height_m)
        self.slice_pad_m, self.tall_slice_threshold_m = float(slice_pad_m), float(tall_slice_threshold_m)
        self.last_sync: dict[str, Any] = {}

    def carve_boxes_with_spheres(self, boxes: Sequence[dict], exempt_spheres, *, preserve_id_prefixes=("other_", "other_arm"), min_thickness_m: float = 0.012) -> list[dict]:
        spheres = _normalize_exempt_spheres(exempt_spheres)
        if not spheres:
            return list(boxes)
        cur = list(boxes)
        for sp_c, sp_r in spheres:
            nxt = []
            for b in cur:
                if preserve_id_prefixes and any(str(b.get("id", "")).startswith(p) for p in preserve_id_prefixes):
                    nxt.append(b)
                else:
                    nxt.extend(_carve_box_by_sphere(b, sp_c, sp_r, min_thickness_m=min_thickness_m))
            cur = nxt
        return cur

    def build_object_boxes(self, oid: str, obj: dict[str, Any], *, ignored_xys=(), extract_trunk_fn=None, exempt_spheres=None) -> list[dict[str, Any]]:
        tz = float(self.table_z)
        spheres = _normalize_exempt_spheres(exempt_spheres)
        c_m = np.asarray(obj["center"], np.float64).reshape(3)
        h_m = np.asarray(obj.get("half") or [0.04, 0.04, 0.04], np.float64).reshape(3)
        top_m, bot_m = float(obj.get("top_z", c_m[2] + h_m[2])), float(c_m[2] - h_m[2])
        height_m = max(0.0, top_m - tz)
        pts = None
        for k in ("points_xyz", "points", "pts_w"):
            if obj.get(k) is not None:
                p_arr = _clean_points(obj[k])
                if len(p_arr) >= 12:
                    pts = p_arr
                    break
        eff_bot = float(np.percentile(pts[:, 2], 5)) if pts is not None else bot_m
        if eff_bot > tz + 0.12 or (eff_bot > tz + 0.085 and top_m > tz + 0.22):
            return []
        if pts is not None and height_m >= self.tall_slice_threshold_m:
            pts_use = pts
            if spheres:
                keep = np.ones(len(pts_use), dtype=bool)
                for sp_c, sp_r in spheres:
                    keep &= np.linalg.norm(pts_use - sp_c[None, :], axis=1) > sp_r
                if int(keep.sum()) < 4:
                    return []
                pts_use = pts_use[keep]
            slices = multi_slice_collision_boxes(pts_use, tz, slice_height_m=self.slice_height_m, pad_m=self.slice_pad_m, max_boxes=6)
            if slices:
                out_s = []
                for i, sl in enumerate(slices):
                    ctr, sz = np.asarray(sl["center"], np.float64), np.asarray(sl["size"], np.float64)
                    if i == len(slices) - 1:
                        sz[2] += self.top_margin_m
                        ctr[2] += 0.5 * self.top_margin_m
                    out_s.append({"id": f"{oid}_sl{i}", "center": ctr, "dims": sz, "yaw": 0.0})
                return self.carve_boxes_with_spheres(out_s, spheres, preserve_id_prefixes=()) if spheres else out_s
        new_top = top_m + (self.top_margin_m if height_m >= 0.04 else 0.0)
        hz = max(0.010, 0.5 * (new_top - tz))
        box = [{"id": str(oid), "center": np.array([c_m[0], c_m[1], tz + hz]), "dims": np.array([max(0.02, 2.0 * h_m[0]), max(0.02, 2.0 * h_m[1]), max(0.02, 2.0 * hz)]), "yaw": float(np.radians(float(obj.get("yaw_deg", 0.0) or 0.0)))}]
        return self.carve_boxes_with_spheres(box, spheres, preserve_id_prefixes=()) if spheres else box

    def build_curobo_boxes(self, w_objs: dict[str, Any], ignore_ids: set[str], *, live_proposals=(), is_self_arm_fn=None, other_arm_boxes=(), extract_trunk_fn=None, exempt_spheres=None) -> list[dict[str, Any]]:
        spheres = _normalize_exempt_spheres(exempt_spheres)
        ign_xys = [np.asarray((w_objs or {})[i]["center"][:2], float) for i in ignore_ids if isinstance((w_objs or {}).get(i), dict) and (w_objs or {})[i].get("center") is not None]
        boxes, seen = [], []
        for oid, o in (w_objs or {}).items():
            if str(oid) in ignore_ids or not isinstance(o, dict) or o.get("stale") or o.get("center") is None:
                continue
            boxes.extend(self.build_object_boxes(str(oid), o, ignored_xys=ign_xys, extract_trunk_fn=extract_trunk_fn, exempt_spheres=spheres))
            seen.append(np.asarray(o["center"][:2], float))
        for pr in live_proposals or ():
            sid = f"live_snap_{int(pr.som_id)}"
            if sid in ignore_ids or f"obj{int(pr.som_id)}" in ignore_ids:
                continue
            pc, ph = np.asarray(pr.center_xyz, float).reshape(3), np.asarray(pr.half_xyz, float).reshape(3)
            if pc[2] - ph[2] > self.table_z + 0.085 or (callable(is_self_arm_fn) and is_self_arm_fn(pc, ph)):
                continue
            if any(np.linalg.norm(pc[:2] - s) < 0.055 for s in seen) or any(np.linalg.norm(pc[:2] - s) < 0.075 for s in ign_xys):
                continue
            boxes.extend(self.build_object_boxes(sid, {"center": pc, "half": ph, "top_z": pc[2] + ph[2], "points_xyz": getattr(pr, "points_xyz", None)}, ignored_xys=ign_xys, exempt_spheres=spheres))
            seen.append(pc[:2])
        boxes.extend(other_arm_boxes or ())
        return boxes

    def sync(self, boxes_env: Sequence[dict], ignore_ids=(), arms: tuple[str, ...] = ("left", "right")) -> bool:
        ign = {str(x) for x in (ignore_ids or ())}
        self.last_sync = serialize_world_sync(boxes_env, ign)
        if self.ik_solver is not None and hasattr(self.ik_solver, "set_world_obstacles"):
            return bool(self.ik_solver.set_world_obstacles(list(boxes_env), ignore_ids=ign, arms=arms))
        return False

    @contextlib.contextmanager
    def obstacle_scope(self, *, arm: str, world_objs=None, active_ids=(), support_ids=(), exempt_ids=(), exempt_spheres=None, live_proposals=(), other_arm_boxes=(), on_sync=None):
        if not _sync_lock.acquire(blocking=False):
            raise RuntimeError("collision_world_busy")
        w_objs = world_objs or {}
        ign = {str(k) for k in (*active_ids, *support_ids) if k and not bool((w_objs.get(k) or {}).get("fixed", False))} | {str(k) for k in exempt_ids if k}
        try:
            boxes = self.build_curobo_boxes(w_objs, ign, live_proposals=live_proposals, other_arm_boxes=other_arm_boxes, exempt_spheres=exempt_spheres)
            t0 = time.perf_counter()
            changed = self.sync(boxes, ignore_ids=ign, arms=(arm,))
            if callable(on_sync):
                on_sync("enter", boxes, ign, exempt_spheres, changed, (time.perf_counter() - t0) * 1000.0)
            yield boxes
        finally:
            try:
                boxes_ex = self.build_curobo_boxes(w_objs, set(), live_proposals=live_proposals, other_arm_boxes=other_arm_boxes)
                t1 = time.perf_counter()
                ch_ex = self.sync(boxes_ex, ignore_ids=set(), arms=(arm,))
                if callable(on_sync):
                    on_sync("exit", boxes_ex, set(), None, ch_ex, (time.perf_counter() - t1) * 1000.0)
            finally:
                _sync_lock.release()

    guard_scope = obstacle_scope


__all__ = ["CollisionWorldManager", "multi_slice_collision_boxes", "serialize_world_sync"]
