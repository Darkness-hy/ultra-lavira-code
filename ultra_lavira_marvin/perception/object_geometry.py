"""Scale-invariant 3D object geometry, grasp-slice selection, and workspace configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np


def _point_in_polygon_2d(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(pt[0]), float(pt[1])
    xs, ys = poly[:, 0], poly[:, 1]
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        yi, yj = float(ys[i]), float(ys[j])
        if ((yi > y) != (yj > y)) and (x < (float(xs[j]) - float(xs[i])) * (y - yi) / (yj - yi + 1e-12) + float(xs[i])):
            inside = not inside
        j = i
    return inside


def _dist_to_polygon_edges_2d(pt: np.ndarray, poly: np.ndarray) -> float:
    best = float("inf")
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ab = b - a
        denom = float(np.dot(ab, ab))
        t = 0.0 if denom < 1e-12 else float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
        best = min(best, float(np.linalg.norm(pt - (a + t * ab))))
    return best


def _extract_obstacle_xy_footprint(obs: Any):
    if obs is None:
        return None
    if isinstance(obs, dict):
        box = obs.get("aabb") if isinstance(obs.get("aabb"), dict) else obs
        if "min" in box and "max" in box:
            lo, hi = np.asarray(box["min"], float)[:2], np.asarray(box["max"], float)[:2]
            return (np.minimum(lo, hi), np.maximum(lo, hi), True)
        if "center" in obs:
            c = np.asarray(obs["center"], float)[:2]
            h = obs.get("half")
            return (c, float(np.max(np.abs(np.asarray(h, float)[:2])))) if h is not None else (c, float(obs.get("radius", 0.05)))
        if "xy" in obs:
            return (np.asarray(obs["xy"], float)[:2], float(obs.get("radius", 0.05)))
        return None
    arr = np.asarray(obs, float).reshape(-1)
    if arr.size == 2:
        return (arr[:2], 0.05)
    if arr.size >= 3:
        return (arr[:2], float(arr[2]) if 0.0 < float(arr[2]) < 0.4 else 0.05)
    return None


@dataclass
class WorkspaceConfig:
    """Configurable tabletop & per-arm reachable workspace geometry."""

    x_min: float = -0.65
    x_max: float = 0.65
    y_min: float = -0.45
    y_max: float = 0.45
    table_z: float = 0.755
    min_tcp_z: float | None = None
    edge_margin_m: float = 0.06
    side_split_x: float = 0.0
    side_overlap_m: float = 0.06
    carry_z_margin_m: float = 0.10
    arm_names: tuple[str, ...] = ("left", "right")
    bases: dict[str, np.ndarray] = field(default_factory=dict)
    reachable_aabb: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    table_polygon: np.ndarray | None = None
    dead_zones: tuple[dict[str, list[float]], ...] = ()

    def __post_init__(self) -> None:
        self.x_min, self.x_max = sorted((float(self.x_min), float(self.x_max)))
        self.y_min, self.y_max = sorted((float(self.y_min), float(self.y_max)))
        self.table_z = float(self.table_z)
        self.min_tcp_z = float(self.min_tcp_z) if self.min_tcp_z is not None else float(self.table_z + 0.015)
        self.edge_margin_m = max(0.0, float(self.edge_margin_m))
        self.side_split_x = float(self.side_split_x)
        self.side_overlap_m = max(0.0, float(self.side_overlap_m))
        self.carry_z_margin_m = max(0.0, float(self.carry_z_margin_m))
        if self.table_polygon is not None:
            poly = np.asarray(self.table_polygon, dtype=float).reshape(-1, 2)
            self.table_polygon = poly if len(poly) >= 3 else None
        self.bases = {str(k): np.asarray(v, dtype=float).reshape(3).copy() for k, v in (self.bases or {}).items()}
        if self.reachable_aabb:
            self.arm_names = tuple(self.reachable_aabb.keys())
        elif self.bases:
            self.arm_names = tuple(self.bases.keys())
        else:
            self.arm_names = tuple(str(a) for a in self.arm_names)
        if not self.reachable_aabb:
            tlo, thi = np.array([self.x_min, self.y_min], float), np.array([self.x_max, self.y_max], float)
            for arm in self.arm_names:
                b = self.bases.get(arm)
                lo_xy, hi_xy = tlo.copy(), thi.copy()
                z_hi = self.table_z + 0.50
                if b is not None:
                    z_hi = float(b[2] + 0.45)
                    if len(self.arm_names) > 1:
                        if b[0] < self.side_split_x:
                            hi_xy[0] = min(hi_xy[0], self.side_split_x + self.side_overlap_m)
                        elif b[0] > self.side_split_x:
                            lo_xy[0] = max(lo_xy[0], self.side_split_x - self.side_overlap_m)
                self.reachable_aabb[arm] = {"min": [float(lo_xy[0]), float(lo_xy[1]), float(self.min_tcp_z)], "max": [float(hi_xy[0]), float(hi_xy[1]), z_hi]}

    @classmethod
    def from_cell(cls, cell: dict[str, Any] | None) -> "WorkspaceConfig":
        data = cell if isinstance(cell, dict) else {}
        ws = data.get("workspace") if isinstance(data.get("workspace"), dict) else {}
        tz = float(ws.get("table_z", data.get("table_z", 0.755)))
        x_min, x_max, y_min, y_max = -0.65, 0.65, -0.45, 0.45
        taabb = ws.get("table_aabb") or data.get("table_aabb")
        ws_xy = ws.get("workspace_xy") or data.get("workspace_xy")
        if isinstance(taabb, dict) and "min" in taabb and "max" in taabb:
            x_min, y_min, x_max, y_max = float(taabb["min"][0]), float(taabb["min"][1]), float(taabb["max"][0]), float(taabb["max"][1])
        elif isinstance(ws_xy, (list, tuple)) and len(ws_xy) == 2:
            x_min, x_max, y_min, y_max = float(ws_xy[0][0]), float(ws_xy[0][1]), float(ws_xy[1][0]), float(ws_xy[1][1])
        else:
            x_min = float(ws.get("x_min", data.get("x_min", x_min)))
            x_max = float(ws.get("x_max", data.get("x_max", x_max)))
            y_min = float(ws.get("y_min", data.get("y_min", y_min)))
            y_max = float(ws.get("y_max", data.get("y_max", y_max)))
        bases_raw = ws.get("bases") or data.get("bases") or {}
        bases = {str(k): np.asarray(v[:3], float) for k, v in bases_raw.items() if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 3} if isinstance(bases_raw, dict) else {}
        for arm in ("left", "right"):
            if arm not in bases:
                for key in (f"T_world_base_{arm}", f"{arm}_base_xyz", f"base_{arm}"):
                    val = data.get(key)
                    if val is not None:
                        arr = np.asarray(val, float)
                        if arr.shape == (4, 4):
                            bases[arm] = arr[:3, 3].copy(); break
                        if arr.size >= 3:
                            bases[arm] = arr.reshape(-1)[:3].copy(); break
        split_x = float(ws.get("side_split_x", float(np.mean([b[0] for b in bases.values()])) if len(bases) >= 2 else 0.0))
        ra = ws.get("reachable_aabb") or data.get("reachable_aabb") or {}
        min_tcp_z = ws.get("min_tcp_z", data.get("min_tcp_z"))
        return cls(
            x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, table_z=tz,
            min_tcp_z=float(min_tcp_z) if min_tcp_z is not None else None,
            edge_margin_m=float(ws.get("edge_margin_m", data.get("edge_margin_m", 0.06))),
            side_split_x=split_x,
            side_overlap_m=float(ws.get("side_overlap_m", data.get("side_overlap_m", 0.06))),
            bases=bases,
            reachable_aabb={str(k): {"min": list(v["min"]), "max": list(v["max"])} for k, v in ra.items() if isinstance(v, dict) and "min" in v and "max" in v},
        )

    @classmethod
    def from_cell_path(cls, path: str | Path) -> "WorkspaceConfig":
        p = Path(path)
        return cls.from_cell(json.loads(p.read_text(encoding="utf-8"))) if p.is_file() else cls()

    @property
    def workspace_xy(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return ((self.x_min, self.x_max), (self.y_min, self.y_max))

    @property
    def table_aabb(self) -> dict[str, list[float]]:
        return {"min": [self.x_min, self.y_min, self.table_z - 0.002], "max": [self.x_max, self.y_max, self.table_z + 0.002]}

    @property
    def table_lo_xy(self) -> np.ndarray:
        return np.array([self.x_min, self.y_min], dtype=float)

    @property
    def table_hi_xy(self) -> np.ndarray:
        return np.array([self.x_max, self.y_max], dtype=float)

    @property
    def union_reach_xy(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.reachable_aabb:
            return self.table_lo_xy, self.table_hi_xy
        los = np.array([b["min"][:2] for b in self.reachable_aabb.values()], float)
        his = np.array([b["max"][:2] for b in self.reachable_aabb.values()], float)
        lo, hi = np.maximum(self.table_lo_xy, los.min(0)), np.minimum(self.table_hi_xy, his.max(0))
        return np.minimum(lo, hi), np.maximum(lo, hi)

    @property
    def safe_aabb_xy(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.union_reach_xy
        eff_m = np.minimum(self.edge_margin_m, np.maximum(0.0, 0.45 * (hi - lo)))
        return lo + eff_m, hi - eff_m

    @property
    def center_xy(self) -> np.ndarray:
        if self.table_polygon is not None and len(self.table_polygon) >= 3:
            return self.clamp_xy(self.table_polygon.mean(0), margin=0.0)
        lo, hi = self.safe_aabb_xy
        return 0.5 * (lo + hi)

    def contains_xy(self, xy: Sequence[float] | np.ndarray, margin: float = 0.0) -> bool:
        return self.in_table_xy(xy, margin=margin)

    def in_table_xy(self, xy: Sequence[float] | np.ndarray, margin: float = 0.0) -> bool:
        p = np.asarray(xy, float).reshape(-1)[:2]
        if self.table_polygon is not None:
            return _point_in_polygon_2d(p, self.table_polygon) and (margin <= 0.0 or _dist_to_polygon_edges_2d(p, self.table_polygon) >= float(margin))
        return bool(np.all(p >= self.table_lo_xy + float(margin) - 1e-9) and np.all(p <= self.table_hi_xy - float(margin) + 1e-9))

    def in_arm_reach(self, arm: str, xy_or_xyz: Sequence[float] | np.ndarray, margin: float = 0.0) -> bool:
        box = self.reachable_aabb.get(str(arm))
        if box is None:
            return False
        p = np.asarray(xy_or_xyz, float).reshape(-1)
        d = min(len(p), 3)
        return bool(np.all(p[:d] >= np.asarray(box["min"][:d], float) - float(margin) - 1e-9) and np.all(p[:d] <= np.asarray(box["max"][:d], float) + float(margin) + 1e-9))

    def in_dead_zone(self, xy: Sequence[float] | np.ndarray) -> bool:
        p = np.asarray(xy, float).reshape(-1)[:2]
        if not self.in_table_xy(p, 0.0):
            return True
        if any(np.all(p >= np.asarray(dz["min"][:2], float)) and np.all(p <= np.asarray(dz["max"][:2], float)) for dz in self.dead_zones):
            return True
        return bool(self.reachable_aabb and not any(self.in_arm_reach(a, p, 0.0) for a in self.reachable_aabb))

    def edge_penalty(self, xy: Sequence[float] | np.ndarray) -> float:
        p = np.asarray(xy, float).reshape(-1)[:2]
        safe_lo, safe_hi = self.safe_aabb_xy
        pen = float(np.linalg.norm(np.maximum(0.0, np.maximum(safe_lo - p, p - safe_hi))))
        if self.table_polygon is not None:
            ed = _dist_to_polygon_edges_2d(p, self.table_polygon)
            if not _point_in_polygon_2d(p, self.table_polygon):
                pen += 2.0 * (ed + self.edge_margin_m)
            elif ed < self.edge_margin_m:
                pen = max(pen, float(self.edge_margin_m - ed))
        return float(pen + (0.50 if self.in_dead_zone(p) else 0.0))

    def clamp_xy(self, xy: Sequence[float] | np.ndarray, *, margin: float | None = None, arm: str | None = None) -> np.ndarray:
        p = np.asarray(xy, float).reshape(-1)[:2].copy()
        m = self.edge_margin_m if margin is None else max(0.0, float(margin))
        lo, hi = self.union_reach_xy
        if arm is not None and arm in self.reachable_aabb:
            lo = np.maximum(lo, np.asarray(self.reachable_aabb[arm]["min"][:2], float))
            hi = np.minimum(hi, np.asarray(self.reachable_aabb[arm]["max"][:2], float))
        eff_m = np.minimum(m, 0.45 * np.maximum(0.0, hi - lo))
        clamped = np.clip(p, lo + eff_m, hi - eff_m)
        if self.table_polygon is not None and not _point_in_polygon_2d(clamped, self.table_polygon):
            poly_c = self.table_polygon.mean(0)
            t_lo, t_hi = 0.0, 1.0
            for _ in range(16):
                tm = 0.5 * (t_lo + t_hi)
                if _point_in_polygon_2d(poly_c + tm * (clamped - poly_c), self.table_polygon):
                    t_lo = tm
                else:
                    t_hi = tm
            clamped = poly_c + max(0.0, t_lo - 0.02) * (clamped - poly_c)
        return clamped

    def named_spots(self) -> dict[str, np.ndarray]:
        lo, hi = self.safe_aabb_xy
        cx, cy = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
        dx, dy = 0.30 * (hi[0] - lo[0]), 0.28 * (hi[1] - lo[1])
        raw = {"center": [cx, cy], "left": [cx - dx, cy], "right": [cx + dx, cy], "front": [cx, cy - dy], "back": [cx, cy + dy], "front_left": [cx - dx, cy - dy], "front_right": [cx + dx, cy - dy], "back_left": [cx - dx, cy + dy], "back_right": [cx + dx, cy + dy]}
        return {k: self.clamp_xy(np.array(v, float)) for k, v in raw.items()}

    def sample_stage_spots(self, near_xy: Sequence[float] | np.ndarray | None = None, obstacles: Iterable[Any] = (), *, clearance_m: float = 0.08, n_spots: int = 8, arm: str | None = None, grid_step_m: float = 0.04, footprint_m: float = 0.0) -> list[np.ndarray]:
        anchor = self.center_xy if near_xy is None else np.asarray(near_xy, float).reshape(-1)[:2]
        lo, hi = self.safe_aabb_xy
        if arm is not None and arm in self.reachable_aabb:
            lo = np.maximum(lo, np.asarray(self.reachable_aabb[arm]["min"][:2], float))
            hi = np.minimum(hi, np.asarray(self.reachable_aabb[arm]["max"][:2], float))
        if np.any(lo > hi):
            return []
        obs_parsed = [p for p in (_extract_obstacle_xy_footprint(o) for o in (obstacles or ())) if p is not None]
        step = max(0.015, float(grid_step_m))
        xs = np.arange(float(lo[0]), float(hi[0]) + 1e-9, step)
        ys = np.arange(float(lo[1]), float(hi[1]) + 1e-9, step)
        if xs.size == 0:
            xs = np.array([0.5 * (lo[0] + hi[0])])
        if ys.size == 0:
            ys = np.array([0.5 * (lo[1] + hi[1])])
        clr = float(clearance_m)
        scored: list[tuple[float, np.ndarray]] = []
        for x in xs:
            for y in ys:
                pt = np.array([float(x), float(y)], float)
                if (footprint_m > 0 and not self.in_table_xy(pt, footprint_m)) or self.in_dead_zone(pt) or (arm is not None and not self.in_arm_reach(arm, pt)):
                    continue
                blocked = False
                for item in obs_parsed:
                    if len(item) == 3:
                        if float(np.linalg.norm(np.maximum(0.0, np.maximum(item[0] - pt, pt - item[1])))) < clr:
                            blocked = True; break
                    elif float(np.linalg.norm(pt - item[0])) < (item[1] + clr):
                        blocked = True; break
                if not blocked:
                    scored.append((float(np.linalg.norm(pt - anchor)) + 1.5 * self.edge_penalty(pt), pt))
        scored.sort(key=lambda pair: pair[0])
        selected: list[np.ndarray] = []
        min_sep = max(step * 0.9, 0.03)
        for _, pt in scored:
            if all(float(np.linalg.norm(pt - prev)) >= min_sep for prev in selected):
                selected.append(pt)
                if len(selected) >= int(n_spots):
                    break
        return selected

    def choose_arm(self, xy: Sequence[float] | np.ndarray, dest_xy: Sequence[float] | np.ndarray | None = None, locked_arms: Iterable[str] = ()) -> str | None:
        locked = {str(a) for a in (locked_arms or ())}
        cands = [a for a in self.arm_names if a not in locked]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        p_src = np.asarray(xy, float).reshape(-1)[:2]
        p_dst = None if dest_xy is None else np.asarray(dest_xy, float).reshape(-1)[:2]
        scored = []
        for arm in cands:
            r_src = self.in_arm_reach(arm, p_src, 0.01)
            r_dst = True if p_dst is None else self.in_arm_reach(arm, p_dst, 0.01)
            rank = 0 if (r_src and r_dst) else (1 if r_src else 2)
            if arm in self.bases:
                ref_xy = self.bases[arm][:2]
            elif arm in self.reachable_aabb:
                b = self.reachable_aabb[arm]
                ref_xy = 0.5 * (np.asarray(b["min"][:2], float) + np.asarray(b["max"][:2], float))
            else:
                ref_xy = np.zeros(2)
            dist = float(np.linalg.norm(p_src - ref_xy)) + (0.5 * float(np.linalg.norm(p_dst - ref_xy)) if p_dst is not None else 0.0)
            side_pen = int(arm in self.bases and ((self.bases[arm][0] < self.side_split_x and p_src[0] > self.side_split_x + self.side_overlap_m) or (self.bases[arm][0] > self.side_split_x and p_src[0] < self.side_split_x - self.side_overlap_m)))
            scored.append(((rank, side_pen, dist), arm))
        scored.sort(key=lambda item: item[0])
        return scored[0][1]

    def to_dict(self) -> dict[str, Any]:
        return {"x_min": self.x_min, "x_max": self.x_max, "y_min": self.y_min, "y_max": self.y_max, "table_z": self.table_z, "min_tcp_z": self.min_tcp_z, "edge_margin_m": self.edge_margin_m, "side_split_x": self.side_split_x, "side_overlap_m": self.side_overlap_m, "carry_z_min": self.table_z + self.carry_z_margin_m, "table_aabb": self.table_aabb, "reachable_aabb": {k: {"min": list(v["min"]), "max": list(v["max"])} for k, v in self.reachable_aabb.items()}, "bases": {a: [float(x) for x in v] for a, v in self.bases.items()}}


@dataclass(frozen=True)
class Affordance:
    """Physical affordance descriptor (zero object-noun assumptions)."""

    is_fixed: bool = False
    is_fragile: bool = False
    is_hollow_container: bool = False
    is_asymmetric: bool = False
    compliance: str = "rigid"

    def to_dict(self) -> dict[str, Any]:
        return {"is_fixed": bool(self.is_fixed), "is_fragile": bool(self.is_fragile), "is_hollow_container": bool(self.is_hollow_container), "is_asymmetric": bool(self.is_asymmetric), "compliance": str(self.compliance)}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Affordance":
        if not isinstance(data, dict):
            return cls()
        comp = str(data.get("compliance") or ("fragile" if data.get("is_fragile") else "rigid")).strip().lower()
        return cls(is_fixed=bool(data.get("is_fixed", False)), is_fragile=bool(data.get("is_fragile", False)), is_hollow_container=bool(data.get("is_hollow_container", False)), is_asymmetric=bool(data.get("is_asymmetric", False)), compliance=comp)


def _clean_points(points_xyz: Any) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=float).reshape(-1, 3)
    return np.zeros((0, 3), dtype=float) if len(pts) == 0 else pts[np.all(np.isfinite(pts), axis=1)]


def _resolve_cam_origin(T_wc: Any = None, cam_origin_world: Sequence[float] | np.ndarray | None = None) -> np.ndarray | None:
    if cam_origin_world is not None:
        arr = np.asarray(cam_origin_world, dtype=float).reshape(-1)
        if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
            return arr[:3].copy()
    if T_wc is None:
        return None
    arr = np.asarray(T_wc, dtype=float)
    if arr.shape == (4, 4) and np.all(np.isfinite(arr[:3, 3])):
        return arr[:3, 3].copy()
    if arr.size == 3 and np.all(np.isfinite(arr)):
        return arr.reshape(3).copy()
    return None


def _trim_radial_outliers_2d(xy: np.ndarray) -> np.ndarray:
    if len(xy) < 25:
        return xy
    dists = np.linalg.norm(xy - np.median(xy, axis=0), axis=1)
    d_med = float(np.median(dists))
    mad = float(np.median(np.abs(dists - d_med)))
    if mad < 1e-6:
        return xy
    keep = dists <= d_med + 4.5 * 1.4826 * mad
    return xy[keep] if int(keep.sum()) >= max(8, int(0.85 * len(xy))) else xy


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    pts = np.unique(np.round(points, 6), axis=0)
    if len(pts) <= 2:
        return pts
    def _cross(o, a, b):
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=float) if hull else pts


def _min_area_obb_2d(xy: np.ndarray) -> dict[str, Any]:
    xy_clean = _trim_radial_outliers_2d(np.asarray(xy, dtype=float).reshape(-1, 2))
    if len(xy_clean) == 0:
        return {"center_xy": np.zeros(2), "extent_major": 0.0, "extent_minor": 0.0, "yaw_rad": 0.0, "aspect_xy": 1.0, "is_round": False}
    if len(xy_clean) < 3:
        lo, hi = xy_clean.min(0), xy_clean.max(0)
        d = hi - lo
        maj, mn = (float(d[0]), float(d[1])) if d[0] >= d[1] else (float(d[1]), float(d[0]))
        return {"center_xy": 0.5 * (lo + hi), "extent_major": maj, "extent_minor": mn, "yaw_rad": 0.0 if d[0] >= d[1] else -np.pi / 2.0, "aspect_xy": maj / max(mn, 1e-4), "is_round": False}
    hull = _convex_hull_2d(xy_clean)
    cand_angles: list[float] = []
    if len(hull) >= 2:
        edges = np.roll(hull, -1, axis=0) - hull
        for e, ln in zip(edges, np.linalg.norm(edges, axis=1)):
            if ln > 1e-9:
                cand_angles.append(float(np.arctan2(e[1], e[0])) % (np.pi / 2.0))
    cov = np.cov((xy_clean - xy_clean.mean(0)).T)
    if cov.shape == (2, 2) and np.all(np.isfinite(cov)):
        w, V = np.linalg.eigh(cov)
        v_maj = V[:, int(np.argmax(w))]
        cand_angles.append(float(np.arctan2(v_maj[1], v_maj[0])) % (np.pi / 2.0))
    angles = np.unique(np.round(np.asarray(cand_angles or [0.0], float), 3))
    eval_pts = hull if len(hull) >= 3 else xy_clean
    best_area, best_tuple = float("inf"), None
    for theta in angles:
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        u, v = np.array([ct, st]), np.array([-st, ct])
        pu, pv = eval_pts @ u, eval_pts @ v
        u_min, u_max, v_min, v_max = float(pu.min()), float(pu.max()), float(pv.min()), float(pv.max())
        du, dv = u_max - u_min, v_max - v_min
        if du * dv < best_area - 1e-12:
            best_area = du * dv
            c_world = 0.5 * (u_min + u_max) * u + 0.5 * (v_min + v_max) * v
            yaw, ext_maj, ext_min = (float(theta), du, dv) if du >= dv else (float(theta + np.pi / 2.0), dv, du)
            yaw = float((yaw + np.pi / 2.0) % np.pi - np.pi / 2.0)
            best_tuple = (ext_maj, ext_min, yaw, c_world)
    assert best_tuple is not None
    ext_maj, ext_min, yaw, c_world = best_tuple
    aspect = float(ext_maj / max(ext_min, 1e-4))
    is_round = False
    if aspect < 1.18 and ext_min > 1e-4 and len(hull) >= 6:
        hull_area = 0.5 * abs(float(np.dot(hull[:, 0], np.roll(hull[:, 1], -1)) - np.dot(hull[:, 1], np.roll(hull[:, 0], -1))))
        is_round = 0.68 <= (hull_area / max(ext_maj * ext_min, 1e-9)) <= 0.86
    return {"center_xy": c_world, "extent_major": float(ext_maj), "extent_minor": float(ext_min), "yaw_rad": float(yaw), "aspect_xy": aspect, "is_round": bool(is_round)}


def _vertical_cross_section_profile(pts: np.ndarray, z_lo: float, z_hi: float, n_slices: int = 8) -> list[dict[str, Any]]:
    if len(pts) < 4:
        return []
    z_span = max(1e-4, float(z_hi) - float(z_lo))
    n_sl = 1 if z_span < 0.015 else max(3, min(int(n_slices), max(3, int(round(z_span / 0.012)))))
    edges = np.linspace(z_lo, z_hi, n_sl + 1)
    profile: list[dict[str, Any]] = []
    for i in range(n_sl):
        za, zb = float(edges[i]), float(edges[i + 1])
        pad = 0.25 * (zb - za)
        sub = pts[(pts[:, 2] >= za - pad) & (pts[:, 2] <= zb + pad)]
        if len(sub) < 3:
            continue
        sobb = _min_area_obb_2d(sub[:, :2])
        z_mid = float(0.5 * (za + zb))
        profile.append({"z_m": z_mid, "rel_h": float((z_mid - z_lo) / z_span), "width_m": float(sobb["extent_minor"]), "width_major_m": float(sobb["extent_major"]), "center_xy": [float(sobb["center_xy"][0]), float(sobb["center_xy"][1])], "n_pts": int(len(sub))})
    return profile


@dataclass
class GraspSlice:
    """Optimal cross-section grasp candidate derived purely from 3D width profile."""

    ok: bool
    center_xyz: np.ndarray
    z_m: float
    width_m: float
    grasp_yaw_rad: float
    approach: str = "top"
    score: float = 0.0
    reason: str = ""
    profile: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": bool(self.ok), "center_xyz": [float(v) for v in self.center_xyz], "z_m": float(self.z_m), "width_m": float(self.width_m), "grasp_yaw_rad": float(self.grasp_yaw_rad), "grasp_yaw_deg": float(np.degrees(self.grasp_yaw_rad)), "approach": str(self.approach), "score": float(self.score), "reason": str(self.reason)}


def select_grasp_slice(
    pts: Any,
    table_z: float,
    max_grip_w: float = 0.072,
    *,
    orientation: str = "auto",
    margin_m: float = 0.010,
    min_clearance_above_table_m: float = 0.008,
    n_slices: int = 10,
    gripper_max_m: float | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> GraspSlice:
    """Select an optimal grasp slice from the 3D cross-section width profile (zero noun branches)."""
    cloud = _clean_points(pts)
    tz = float(table_z)
    gmax = float(gripper_max_m if gripper_max_m is not None else max_grip_w)
    max_grasp_w = max(0.005, gmax - float(margin_m))
    if len(cloud) < 4:
        return GraspSlice(False, np.array([0.0, 0.0, tz]), tz, 0.0, 0.0, reason="too_few_points")
    if checkpoint is not None:
        checkpoint()
    obb_all = _min_area_obb_2d(cloud[:, :2])
    z_lo, z_hi = float(np.percentile(cloud[:, 2], 1)), float(np.percentile(cloud[:, 2], 99))
    height_m = max(0.002, z_hi - max(tz, z_lo - 0.005))
    ext_maj, ext_min, aspect_xy = float(obb_all["extent_major"]), float(obb_all["extent_minor"]), float(obb_all["aspect_xy"])
    ori = str(orientation or "auto").strip().lower()
    use_horizontal = (aspect_xy >= 1.65 and height_m < 0.70 * ext_maj and ext_min <= max_grasp_w * 1.25) if ori == "auto" else (ori in ("horizontal", "lying", "along_major"))

    profile: list[dict[str, Any]] = []
    candidates: list[GraspSlice] = []
    min_z_safe = tz + float(min_clearance_above_table_m)

    if use_horizontal:
        c_xy, yaw = obb_all["center_xy"], float(obb_all["yaw_rad"])
        u_maj, u_min = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
        rel = cloud[:, :2] - c_xy
        s_proj, t_proj = rel @ u_maj, rel @ u_min
        s_min, s_max = float(s_proj.min()), float(s_proj.max())
        s_span = max(1e-4, s_max - s_min)
        n_sl = max(3, min(int(n_slices), max(3, int(round(s_span / 0.015)))))
        edges = np.linspace(s_min, s_max, n_sl + 1)
        s_mid_all = 0.5 * (s_min + s_max)
        grasp_yaw = float((yaw + np.pi) % np.pi - np.pi / 2.0)
        max_w_h = max(max_grasp_w, gmax - 0.004)
        for i in range(n_sl):
            if checkpoint is not None:
                checkpoint()
            a, b = float(edges[i]), float(edges[i + 1])
            sel = (s_proj >= a - 0.25 * (b - a)) & (s_proj <= b + 0.25 * (b - a))
            if int(sel.sum()) < 3:
                continue
            sub, ts = cloud[sel], t_proj[sel]
            w_s = float(np.percentile(ts, 92) - np.percentile(ts, 8)) if len(ts) >= 12 else float(ts.max() - ts.min())
            s_c, t_c = 0.5 * (a + b), float(0.5 * (ts.min() + ts.max()))
            xy_c = c_xy + s_c * u_maj + t_c * u_min
            slice_top = float(np.percentile(sub[:, 2], 95)) if len(sub) >= 10 else float(sub[:, 2].max())
            z_c = float(max(min_z_safe, min(slice_top - 0.005, tz + 0.42 * max(0.008, slice_top - tz))))
            profile.append({"axis": "horizontal", "s_m": s_c, "width_m": w_s, "z_m": z_c, "n_pts": int(len(sub)), "feasible": w_s <= max_w_h})
            if w_s <= max_w_h:
                com_pen = abs(s_c - s_mid_all) / max(0.5 * s_span, 1e-4)
                score = 2.0 + (0.65 if com_pen <= 0.35 else 0.0) - 2.4 * com_pen + 0.30 * (max_w_h - w_s) / max(gmax, 1e-4) + 0.25 * min(1.0, len(sub) / max(10.0, len(cloud) / n_sl))
                candidates.append(GraspSlice(True, np.array([float(xy_c[0]), float(xy_c[1]), z_c]), z_c, w_s, grasp_yaw, "top", float(score), "horizontal_cross_section"))
    else:
        z_span = max(1e-4, z_hi - z_lo)
        n_sl = 1 if z_span < 0.015 else max(3, min(int(n_slices), max(3, int(round(z_span / 0.012)))))
        edges = np.linspace(z_lo, z_hi, n_sl + 1)
        for i in range(n_sl):
            if checkpoint is not None:
                checkpoint()
            za, zb = float(edges[i]), float(edges[i + 1])
            sub = cloud[(cloud[:, 2] >= za - 0.25 * (zb - za)) & (cloud[:, 2] <= zb + 0.25 * (zb - za))]
            if len(sub) < 3:
                continue
            sobb = _min_area_obb_2d(sub[:, :2])
            w_s = float(sobb["extent_minor"])
            if w_s < 0.003 and ext_min >= 0.012:
                continue
            z_mid = float(0.5 * (za + zb))
            z_clamped = float(max(min_z_safe, z_mid))
            grasp_yaw = float((float(sobb["yaw_rad"]) + np.pi) % np.pi - np.pi / 2.0)
            rel_h = (z_mid - z_lo) / z_span
            profile.append({"axis": "vertical", "z_m": z_clamped, "rel_h": float(rel_h), "width_m": w_s, "width_major_m": float(sobb["extent_major"]), "n_pts": int(len(sub)), "feasible": w_s <= max_grasp_w})
            if w_s <= max_grasp_w:
                approach = "side" if (height_m > 1.2 * gmax and rel_h < 0.72) else "top"
                score = 2.0 - 0.9 * abs(rel_h - 0.55) - (0.5 if z_mid < min_z_safe else 0.0) + 0.8 * (max_grasp_w - w_s) / max(gmax, 1e-4) + 0.3 * min(1.0, len(sub) / max(8.0, len(cloud) / max(1, n_sl)))
                candidates.append(GraspSlice(True, np.array([float(sobb["center_xy"][0]), float(sobb["center_xy"][1]), z_clamped]), z_clamped, w_s, grasp_yaw, approach, float(score), "vertical_cross_section"))

    if candidates:
        best = max(candidates, key=lambda c: c.score)
        best.profile = profile
        return best

    top_band = cloud[cloud[:, 2] >= z_hi - max(0.010, 0.15 * height_m)]
    if len(top_band) >= 12:
        c_xy = obb_all["center_xy"]
        radii = np.linalg.norm(top_band[:, :2] - c_xy, axis=1)
        r_outer = float(np.percentile(radii, 92))
        if r_outer > 0.35 * gmax and float(np.mean(radii < 0.55 * max(r_outer, 1e-4))) < 0.20:
            rim_z = float(max(min_z_safe, z_hi - min(0.008, 0.15 * height_m)))
            yaw = float(obb_all["yaw_rad"])
            return GraspSlice(True, np.array([float(c_xy[0] + r_outer * np.cos(yaw)), float(c_xy[1] + r_outer * np.sin(yaw)), rim_z]), rim_z, min(0.015, max_grasp_w), yaw, "rim", 0.8, "hollow_rim_pinch_fallback", profile)

    best_w = min((p["width_m"] for p in profile), default=ext_min)
    z_fb = float(max(min_z_safe, 0.5 * (z_lo + z_hi)))
    return GraspSlice(False, np.array([float(obb_all["center_xy"][0]), float(obb_all["center_xy"][1]), z_fb]), z_fb, float(best_w), float(obb_all["yaw_rad"]), "top", 0.0, f"exceeds_gripper_max_width:{best_w:.4f}>{max_grasp_w:.4f}", profile)


def classify_vertical_hollow_3d(pts: Any, table_z: float, T_wc: Any = None, *, cam_origin_world: Sequence[float] | np.ndarray | None = None) -> dict[str, Any]:
    """Scale-invariant 3D rim/cavity/taper topology classifier using real camera extrinsics."""
    cloud = _clean_points(pts)
    tz = float(table_z)
    if len(cloud) < 12:
        return {"pose": "unknown", "orientation": "unknown", "is_hollow": False, "open_top_ring": False, "is_round": False, "confidence": 0.0, "taper_ratio": 0.0, "monotonic_neg_taper": False, "top_fill_ratio": 0.0, "interior_drop_ratio": 0.0, "top_width_m": 0.0, "bot_width_m": 0.0, "height_m": 0.0, "cam_elevation_deg": None, "reason": "too_few_points"}

    obb = _min_area_obb_2d(cloud[:, :2])
    z_lo, z_hi = float(np.percentile(cloud[:, 2], 2)), float(np.percentile(cloud[:, 2], 98))
    z_span = max(1e-4, z_hi - z_lo)
    height_m = max(1e-4, z_hi - min(tz, z_lo))
    ext_maj, ext_min, aspect_xy = float(obb["extent_major"]), float(obb["extent_minor"]), float(obb["aspect_xy"])
    c_xy = obb["center_xy"]
    center_xyz = np.array([float(c_xy[0]), float(c_xy[1]), 0.5 * (z_lo + z_hi)], float)

    cam_origin = _resolve_cam_origin(T_wc, cam_origin_world=cam_origin_world)
    cam_elev_deg, cam_dir_xy = None, None
    if cam_origin is not None:
        v_cam = cam_origin - center_xyz
        horiz = float(np.linalg.norm(v_cam[:2]))
        cam_elev_deg = float(np.degrees(np.arctan2(v_cam[2], max(horiz, 1e-6))))
        if horiz > 1e-5:
            cam_dir_xy = v_cam[:2] / horiz

    top_band = cloud[cloud[:, 2] >= z_hi - 0.16 * z_span]
    top_disc_is_round = False
    if len(top_band) >= 4:
        top_obb = _min_area_obb_2d(top_band[:, :2])
        c_top = top_obb["center_xy"]
        top_disc_is_round = bool(len(top_band) >= 12 and top_obb.get("is_round", False))
        r_top = np.linalg.norm(top_band[:, :2] - c_top, axis=1)
        r_outer = max(1e-4, float(np.percentile(r_top, 90)))
        top_fill_ratio = float(np.mean(r_top < 0.55 * r_outer))
    else:
        c_top, r_outer, top_fill_ratio = c_xy, max(1e-4, 0.5 * ext_maj), 0.0

    inner_pts = cloud[np.linalg.norm(cloud[:, :2] - c_top, axis=1) < 0.55 * r_outer]
    interior_drop_ratio = float(np.clip((z_hi - float(np.median(inner_pts[:, 2]))) / z_span, 0.0, 1.0)) if len(inner_pts) >= 3 else (1.0 if len(top_band) >= 6 else 0.0)
    open_top_ring = (top_fill_ratio < 0.22 and interior_drop_ratio >= 0.20) or (top_fill_ratio < 0.14 and len(top_band) >= 8)
    closed_top_disc = (top_fill_ratio >= 0.24 and interior_drop_ratio < 0.18) or (top_fill_ratio >= 0.19 and interior_drop_ratio < 0.10 and len(top_band) >= 12)
    is_round_eff = bool(obb.get("is_round", False) or (closed_top_disc and top_disc_is_round))

    if (not open_top_ring) and aspect_xy >= 1.38 and height_m < 0.68 * ext_maj:
        cov3 = np.cov((cloud - cloud.mean(0)).T)
        if cov3.shape == (3, 3) and np.all(np.isfinite(cov3)):
            w3, V3 = np.linalg.eigh(cov3)
            tilt = float(np.degrees(np.arccos(np.clip(abs(float(V3[2, int(np.argmax(w3))])), 0.0, 1.0))))
            if tilt >= 58.0:
                return {"pose": "lying", "orientation": "lying", "is_hollow": False, "open_top_ring": False, "is_round": False, "confidence": float(min(0.95, 0.60 + 0.008 * (tilt - 50.0))), "taper_ratio": 0.0, "monotonic_neg_taper": False, "top_fill_ratio": top_fill_ratio, "interior_drop_ratio": interior_drop_ratio, "top_width_m": ext_min, "bot_width_m": ext_min, "height_m": height_m, "cam_elevation_deg": cam_elev_deg, "reason": f"elongated_horizontal_tilt_{tilt:.1f}deg"}

    if len(cloud) >= 36:
        z_p82 = float(np.percentile(cloud[:, 2], 82))
        if (z_hi - z_p82) > 0.18 * z_span:
            tip_pts = cloud[cloud[:, 2] >= z_hi - 0.14 * z_span]
            body_pts = cloud[(cloud[:, 2] >= z_lo + 0.10 * z_span) & (cloud[:, 2] <= z_p82 + 0.04 * z_span)]
            if len(tip_pts) >= 4 and len(body_pts) >= 20:
                tip_w = float(_min_area_obb_2d(tip_pts[:, :2])["extent_major"])
                body_w = float(_min_area_obb_2d(body_pts[:, :2])["extent_major"])
                if body_w > 1e-4 and tip_w < 0.60 * body_w and (z_p82 - z_lo) >= 0.45 * z_span:
                    return {"pose": "upright", "orientation": "open_up", "is_hollow": True, "open_top_ring": True, "is_round": bool(obb["is_round"]), "confidence": 0.88, "taper_ratio": 0.0, "monotonic_neg_taper": False, "top_fill_ratio": top_fill_ratio, "interior_drop_ratio": max(interior_drop_ratio, 0.5), "top_width_m": body_w, "bot_width_m": body_w, "height_m": height_m, "cam_elevation_deg": cam_elev_deg, "reason": "protruding_content_above_rim"}

    top_slab = cloud[cloud[:, 2] >= z_lo + 0.70 * z_span]
    mid_slab = cloud[(cloud[:, 2] >= z_lo + 0.42 * z_span) & (cloud[:, 2] <= z_lo + 0.66 * z_span)]
    bot_slab = cloud[(cloud[:, 2] >= z_lo + 0.12 * z_span) & (cloud[:, 2] <= z_lo + 0.40 * z_span)]
    if len(bot_slab) < 4:
        bot_slab = cloud[cloud[:, 2] <= z_lo + 0.38 * z_span]

    def _slab_w(slab: np.ndarray) -> float:
        if len(slab) < 4:
            return float(ext_maj)
        if cam_dir_xy is not None:
            proj = (slab[:, :2] - c_xy) @ np.array([-cam_dir_xy[1], cam_dir_xy[0]])
            w_p = float(np.percentile(proj, 97) - np.percentile(proj, 3)) if len(proj) >= 12 else float(proj.max() - proj.min())
            if w_p > 1e-4:
                return w_p
        return float(_min_area_obb_2d(slab[:, :2])["extent_major"])

    top_w, bot_w = _slab_w(top_slab), _slab_w(bot_slab)
    mid_w = _slab_w(mid_slab) if len(mid_slab) >= 4 else 0.5 * (top_w + bot_w)
    mean_w = max(1e-4, 0.5 * (top_w + bot_w))
    taper_ratio = float((top_w - bot_w) / mean_w)
    monotonic_neg_taper = bool(len(mid_slab) >= 4 and taper_ratio <= -0.14 and bot_w >= mid_w + 0.02 * mean_w and mid_w >= top_w + 0.02 * mean_w)

    score_upright, reasons = 0.0, []
    if open_top_ring:
        score_upright += 1.6
        reasons.append(f"open_top_ring(fill={top_fill_ratio:.2f},drop={interior_drop_ratio:.2f})")
    elif closed_top_disc:
        if taper_ratio <= -0.06 or is_round_eff:
            score_upright -= 1.6
            reasons.append(f"closed_top_disc(fill={top_fill_ratio:.2f},drop={interior_drop_ratio:.2f})")
        else:
            reasons.append(f"closed_flat_solid(fill={top_fill_ratio:.2f},drop={interior_drop_ratio:.2f})")
    if taper_ratio > 0.04:
        tp = min(1.5, 4.0 * taper_ratio)
        score_upright += min(tp, 0.75) if (closed_top_disc and is_round_eff) else tp
        reasons.append(f"positive_taper({taper_ratio:+.3f})")
    elif taper_ratio < -0.04:
        tn = max(-1.5, 4.0 * taper_ratio)
        score_upright += max(tn, -0.75) if open_top_ring else tn
        reasons.append(f"negative_taper({taper_ratio:+.3f})")

    is_hollow = bool(open_top_ring or (closed_top_disc and ((is_round_eff and (taper_ratio <= -0.04 or height_m >= 0.70 * mean_w)) or (taper_ratio <= -0.10 and monotonic_neg_taper))))
    thr = 0.25 if (open_top_ring or (closed_top_disc and (taper_ratio <= -0.06 or is_round_eff))) else 0.50
    if score_upright >= thr:
        pose, conf = "upright", float(min(0.98, 0.55 + 0.25 * score_upright))
    elif score_upright <= -thr:
        pose, conf = "upside_down", float(min(0.98, 0.55 + 0.25 * abs(score_upright)))
    else:
        pose, conf = "upright", 0.45
        reasons.append("neutral_vertical")

    return {"pose": pose, "orientation": pose, "is_hollow": is_hollow, "open_top_ring": bool(open_top_ring), "is_round": is_round_eff, "confidence": conf, "taper_ratio": taper_ratio, "monotonic_neg_taper": monotonic_neg_taper, "top_fill_ratio": top_fill_ratio, "interior_drop_ratio": interior_drop_ratio, "top_width_m": float(top_w), "mid_width_m": float(mid_w), "bot_width_m": float(bot_w), "height_m": float(height_m), "cam_elevation_deg": cam_elev_deg, "reason": "; ".join(reasons) if reasons else "vertical_geom"}


def estimate_thin_object_on_table(mask: Any, depth: Any, K: Any, T_wc: Any, table_z: float, *, min_elongation: float = 2.5, max_valid_depth_ratio: float = 0.35, min_mask_pixels: int = 12, default_radius_m: float = 0.006) -> dict[str, Any]:
    """Pure geometric ray-table intersection for slender/low-depth objects (zero keyword gating)."""
    mask_2d = np.asarray(mask, dtype=bool)
    if mask_2d.ndim != 2:
        return {"ok": False, "triggered": False, "reason": "invalid_mask_shape"}
    ys, xs = np.nonzero(mask_2d)
    n_px = int(len(xs))
    if n_px < int(min_mask_pixels):
        return {"ok": False, "triggered": False, "reason": f"too_few_mask_pixels:{n_px}"}

    K_inv = np.linalg.inv(np.asarray(K, float).reshape(3, 3))
    T_mat = np.asarray(T_wc, float).reshape(4, 4)
    R_wc, cam_origin, tz = T_mat[:3, :3], T_mat[:3, 3], float(table_z)
    uv_all = np.column_stack([xs.astype(float), ys.astype(float)])
    elongation_2d = float(_min_area_obb_2d(uv_all)["aspect_xy"])

    valid_depth_ratio, z_above_samples = 0.0, []
    if depth is not None:
        dep_raw = np.asarray(depth)
        dep = dep_raw.astype(float) * 0.001 if dep_raw.dtype == np.uint16 else dep_raw.astype(float)
        if dep.ndim == 3 and dep.shape[-1] == 1:
            dep = dep[..., 0]
        if dep.shape[:2] == mask_2d.shape:
            d_vals = dep[ys, xs]
            fin = np.isfinite(d_vals) & (d_vals > 0.05) & (d_vals < 5.0)
            if np.any(fin):
                u_v, v_v, d_v = xs[fin].astype(float), ys[fin].astype(float), d_vals[fin]
                pts_w = (R_wc @ ((K_inv @ np.vstack([u_v, v_v, np.ones_like(u_v)])) * d_v[None, :])).T + cam_origin[None, :]
                above = (pts_w[:, 2] >= tz + 0.003) & (pts_w[:, 2] <= tz + 0.50)
                valid_depth_ratio = float(np.sum(above) / max(1, n_px))
                if np.any(above):
                    z_above_samples = (pts_w[above, 2] - tz).tolist()

    triggered = bool(valid_depth_ratio <= float(max_valid_depth_ratio) or elongation_2d >= float(min_elongation))
    uv_sub = uv_all[np.linspace(0, n_px - 1, 400, dtype=int)] if n_px > 400 else uv_all
    dirs_w = (R_wc @ (K_inv @ np.vstack([uv_sub[:, 0], uv_sub[:, 1], np.ones(len(uv_sub))]))).T
    dirs_v = dirs_w[dirs_w[:, 2] < -1e-4]
    if len(dirs_v) < 4:
        return {"ok": False, "triggered": triggered, "elongation_2d": elongation_2d, "valid_depth_ratio": valid_depth_ratio, "reason": "no_downward_rays"}

    t0 = (tz - cam_origin[2]) / dirs_v[:, 2]
    t0_ok = t0 > 0.02
    if int(t0_ok.sum()) < 4:
        return {"ok": False, "triggered": triggered, "elongation_2d": elongation_2d, "valid_depth_ratio": valid_depth_ratio, "reason": "table_plane_behind_camera"}
    dirs_v = dirs_v[t0_ok]
    obb_tbl = _min_area_obb_2d((cam_origin[None, :] + t0[t0_ok, None] * dirs_v)[:, :2])
    est_h = float(np.clip(np.percentile(z_above_samples, 75), 0.004, 0.08)) if len(z_above_samples) >= 5 else float(np.clip(obb_tbl["extent_minor"], 0.004, max(0.03, 2.0 * float(default_radius_m))))
    z_plane = tz + 0.5 * est_h
    pts_3d = cam_origin[None, :] + ((z_plane - cam_origin[2]) / dirs_v[:, 2])[:, None] * dirs_v
    obb_3d = _min_area_obb_2d(pts_3d[:, :2])
    c_xy, yaw_rad, length_m, width_m = obb_3d["center_xy"], float(obb_3d["yaw_rad"]), float(obb_3d["extent_major"]), float(obb_3d["extent_minor"])
    u_maj = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])
    p0 = np.array([float(c_xy[0] - 0.5 * length_m * u_maj[0]), float(c_xy[1] - 0.5 * length_m * u_maj[1]), z_plane])
    p1 = np.array([float(c_xy[0] + 0.5 * length_m * u_maj[0]), float(c_xy[1] + 0.5 * length_m * u_maj[1]), z_plane])
    reasons = ([f"depth_sparse({valid_depth_ratio:.2f})"] if valid_depth_ratio <= float(max_valid_depth_ratio) else []) + ([f"elongated_2d({elongation_2d:.2f})"] if elongation_2d >= float(min_elongation) else [])
    return {"ok": True, "triggered": triggered, "reason": "+".join(reasons) or "geometric_ray_plane", "center_xyz": np.array([float(c_xy[0]), float(c_xy[1]), z_plane]), "endpoints_xyz": (p0, p1), "length_m": length_m, "width_m": width_m, "height_m": est_h, "yaw_rad": yaw_rad, "yaw_deg": float(np.degrees(yaw_rad)), "elongation_2d": elongation_2d, "valid_depth_ratio": valid_depth_ratio, "aabb": {"min": [float(pts_3d[:, 0].min()), float(pts_3d[:, 1].min()), tz], "max": [float(pts_3d[:, 0].max()), float(pts_3d[:, 1].max()), tz + est_h]}, "points_xyz": pts_3d}


def multi_slice_collision_boxes(points_xyz: Any, table_z: float, *, slice_height_m: float = 0.05, min_pts_per_slice: int = 4, pad_m: float = 0.005, max_boxes: int = 8, merge_xy_tol_m: float = 0.015) -> list[dict[str, Any]]:
    """Decompose an arbitrary 3D point cloud into tight stacked AABB collision boxes."""
    pts = _clean_points(points_xyz)
    tz = float(table_z)
    pts = pts[pts[:, 2] >= tz - 0.01] if len(pts) else pts
    if len(pts) == 0:
        return []
    z_min, z_max = float(max(tz, np.percentile(pts[:, 2], 1))), float(np.percentile(pts[:, 2], 99))
    span_z = max(0.005, z_max - z_min)
    step = max(float(slice_height_m), span_z / max(1, int(max_boxes)))
    n_sl = max(1, min(int(max_boxes), int(np.ceil(span_z / step))))
    edges = np.linspace(z_min, z_max, n_sl + 1)
    pad = max(0.0, float(pad_m))
    raw_boxes = []
    for i in range(n_sl):
        za, zb = float(edges[i]), float(edges[i + 1])
        sub = pts[(pts[:, 2] >= za - 1e-6) & (pts[:, 2] <= zb + 1e-6)]
        if len(sub) < int(min_pts_per_slice):
            continue
        xy_c = _trim_radial_outliers_2d(sub[:, :2])
        (xlo, ylo), (xhi, yhi) = (np.percentile(xy_c, 2, axis=0), np.percentile(xy_c, 98, axis=0)) if len(xy_c) >= 15 else (xy_c.min(0), xy_c.max(0))
        raw_boxes.append({"lo": np.array([float(xlo) - pad, float(ylo) - pad, za]), "hi": np.array([float(xhi) + pad, float(yhi) + pad, zb]), "n_points": int(len(sub))})
    if not raw_boxes:
        xy_c = _trim_radial_outliers_2d(pts[:, :2])
        raw_boxes.append({"lo": np.array([float(xy_c[:, 0].min()) - pad, float(xy_c[:, 1].min()) - pad, z_min]), "hi": np.array([float(xy_c[:, 0].max()) + pad, float(xy_c[:, 1].max()) + pad, max(z_max, z_min + 0.005)]), "n_points": int(len(pts))})
    tol = max(0.0, float(merge_xy_tol_m))
    merged = [raw_boxes[0]]
    for b in raw_boxes[1:]:
        p = merged[-1]
        if all(abs(float(b["lo"][k]) - float(p["lo"][k])) <= tol and abs(float(b["hi"][k]) - float(p["hi"][k])) <= tol for k in (0, 1)):
            p["lo"], p["hi"], p["n_points"] = np.minimum(p["lo"], b["lo"]), np.maximum(p["hi"], b["hi"]), p["n_points"] + b["n_points"]
        else:
            merged.append(b)
    return [{"min": b["lo"].tolist(), "max": b["hi"].tolist(), "center": (0.5 * (b["lo"] + b["hi"])).tolist(), "size": np.maximum(b["hi"] - b["lo"], 0.004).tolist(), "n_points": int(b["n_points"])} for b in merged]


@dataclass
class ObjectGeometry:
    """Purely 3D-derived geometric representation of an arbitrary tabletop object."""

    center: np.ndarray
    size: np.ndarray
    obb_axes: np.ndarray
    obb_extents: np.ndarray
    obb_yaw_rad: float
    top_z: float
    bottom_z: float
    height_m: float
    aspect_ratio: float
    cross_section_profile: list[dict[str, Any]] = field(default_factory=list)
    hollow_pose: str = "upright"
    is_hollow: bool = False
    is_round: bool = False
    taper_ratio: float = 0.0
    aabb_min: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    aabb_max: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    n_points: int = 0
    affordance: Affordance = field(default_factory=Affordance)

    @property
    def center_xyz(self) -> np.ndarray: return self.center
    @property
    def obb_dims_xyz(self) -> tuple[float, float, float]: return (float(self.obb_extents[0]), float(self.obb_extents[1]), float(self.obb_extents[2]))
    @property
    def obb_yaw_deg(self) -> float: return float(np.degrees(self.obb_yaw_rad))
    @property
    def aspect_xy(self) -> float: return float(self.aspect_ratio)
    @property
    def pose_class(self) -> str: return str(self.hollow_pose)
    @property
    def max_width_m(self) -> float: return float(self.obb_extents[0])
    @property
    def min_width_m(self) -> float: return float(self.obb_extents[1])
    @property
    def half_xyz(self) -> tuple[float, float, float]: return (0.5 * float(self.obb_extents[0]), 0.5 * float(self.obb_extents[1]), 0.5 * float(self.obb_extents[2]))

    def to_dict(self) -> dict[str, Any]:
        return {"center": self.center.tolist(), "center_xyz": self.center.tolist(), "size": self.size.tolist(), "aabb": {"min": self.aabb_min.tolist(), "max": self.aabb_max.tolist()}, "obb_axes": self.obb_axes.tolist(), "obb_extents": self.obb_extents.tolist(), "obb_dims_xyz": list(self.obb_dims_xyz), "obb_yaw_rad": float(self.obb_yaw_rad), "obb_yaw_deg": self.obb_yaw_deg, "aspect_ratio": float(self.aspect_ratio), "height_m": float(self.height_m), "top_z": float(self.top_z), "bottom_z": float(self.bottom_z), "min_width_m": self.min_width_m, "max_width_m": self.max_width_m, "n_points": int(self.n_points), "hollow_pose": str(self.hollow_pose), "is_hollow": bool(self.is_hollow), "is_round": bool(self.is_round), "taper_ratio": float(self.taper_ratio), "cross_section_profile": [dict(p) for p in self.cross_section_profile], "affordance": self.affordance.to_dict()}

    @classmethod
    def from_points(cls, pts: Any, table_z: float, T_wc: Any = None, *, cam_origin_world: Sequence[float] | np.ndarray | None = None, affordance: Affordance | None = None, n_profile_slices: int = 8) -> "ObjectGeometry":
        return extract_object_geometry(pts, table_z, T_wc=T_wc, cam_origin_world=cam_origin_world, affordance=affordance, n_profile_slices=n_profile_slices)

    @classmethod
    def from_voxel(cls, vg: Any, table_z: float, T_wc: Any = None, *, cam_origin_world: Sequence[float] | np.ndarray | None = None, affordance: Affordance | None = None) -> "ObjectGeometry":
        pts = getattr(vg, "xyz", np.zeros((0, 3))) if vg is not None else np.zeros((0, 3))
        return extract_object_geometry(pts, table_z, T_wc=T_wc, cam_origin_world=cam_origin_world, affordance=affordance)


def extract_object_geometry(pts: Any, table_z: float, T_wc: Any = None, *, cam_origin_world: Sequence[float] | np.ndarray | None = None, affordance: Affordance | None = None, n_profile_slices: int = 8) -> ObjectGeometry:
    """Compute complete scale-invariant `ObjectGeometry` purely from a 3D point cloud."""
    cloud = _clean_points(pts)
    tz = float(table_z)
    aff = affordance if affordance is not None else Affordance()
    if len(cloud) == 0:
        z0 = np.array([0.0, 0.0, tz])
        return ObjectGeometry(z0, np.zeros(3), np.eye(3), np.zeros(3), 0.0, tz, tz, 0.0, 1.0, [], "unknown", False, False, 0.0, z0.copy(), z0.copy(), 0, aff)
    obb = _min_area_obb_2d(cloud[:, :2])
    if len(cloud) >= 20:
        z_lo, z_hi = float(np.percentile(cloud[:, 2], 1)), float(np.percentile(cloud[:, 2], 99))
        aabb_min, aabb_max = np.percentile(cloud, 1, axis=0), np.percentile(cloud, 99, axis=0)
    else:
        z_lo, z_hi = float(cloud[:, 2].min()), float(cloud[:, 2].max())
        aabb_min, aabb_max = cloud.min(0), cloud.max(0)
    bot_z, top_z = min(z_lo, z_hi), max(z_lo, z_hi)
    height_m, z_ext = max(0.0, top_z - min(tz, bot_z)), max(0.0, top_z - bot_z)
    c_xy, yaw = obb["center_xy"], float(obb["yaw_rad"])
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    obb_axes = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    extents = np.array([float(obb["extent_major"]), float(obb["extent_minor"]), float(max(z_ext, height_m))])
    size_aabb = np.maximum(np.asarray(aabb_max, float) - np.asarray(aabb_min, float), 0.0)
    size_aabb[2] = max(float(size_aabb[2]), height_m)
    vc = classify_vertical_hollow_3d(cloud, tz, T_wc=T_wc, cam_origin_world=cam_origin_world)
    is_hollow = bool(vc.get("open_top_ring", False)) if (affordance is not None and not aff.is_hollow_container) else bool(vc["is_hollow"] or aff.is_hollow_container)
    if is_hollow and not aff.is_hollow_container:
        aff = Affordance(aff.is_fixed, aff.is_fragile, True, aff.is_asymmetric, aff.compliance)
    return ObjectGeometry(
        center=np.array([float(c_xy[0]), float(c_xy[1]), 0.5 * (bot_z + top_z)]),
        size=size_aabb, obb_axes=obb_axes, obb_extents=extents, obb_yaw_rad=yaw,
        top_z=top_z, bottom_z=bot_z, height_m=height_m, aspect_ratio=float(obb["aspect_xy"]),
        cross_section_profile=_vertical_cross_section_profile(cloud, bot_z, top_z, n_profile_slices),
        hollow_pose=str(vc["pose"]), is_hollow=is_hollow, is_round=bool(vc.get("is_round", obb["is_round"])),
        taper_ratio=float(vc["taper_ratio"]), aabb_min=np.asarray(aabb_min, float), aabb_max=np.asarray(aabb_max, float),
        n_points=int(len(cloud)), affordance=aff,
    )


__all__ = [
    "Affordance", "GraspSlice", "ObjectGeometry", "WorkspaceConfig",
    "classify_vertical_hollow_3d", "estimate_thin_object_on_table",
    "extract_object_geometry", "multi_slice_collision_boxes", "select_grasp_slice",
]
