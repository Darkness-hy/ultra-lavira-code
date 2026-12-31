"""Pure-NumPy 3D sparse voxel geometry engine (slabs, openings, cavities, PCA, clearance)."""
from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

FRAME_ID = "world"
FRAME_IDS = ("world", "robot_base_t0")
OBSERVED_KINDS = ("observed_surface", "observed_surface_fused")
_CACHE: dict[tuple[str, Any], "VoxelGeom"] = {}
STATS: dict[str, Any] = {"loads": 0, "cache_hits": 0, "errors": []}


class VoxelError(RuntimeError):
    """Raised when a voxel entry or externalized .npy payload fails validation."""


def contract_path(ctx: dict | None) -> Path:
    p = (ctx or {}).get("contract_path")
    if p:
        return Path(p)
    paths = json.loads(os.environ.get("ULTRA_UNIT_PREFIX") or "[]") + [os.environ.get("ULTRA_SUBTASK_PLAN") or ""]
    k = int((ctx or {}).get("index", len(paths) - 1))
    if not paths[k]:
        raise VoxelError("no contract path (ctx['contract_path'] / ULTRA_SUBTASK_PLAN)")
    return Path(paths[k])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load_counts(target: dict, vox: dict, cpath: str | Path, n: int, verify: bool = True) -> np.ndarray | None:
    if "counts" in vox:
        c = np.asarray(vox["counts"], np.int32).reshape(-1)
    else:
        ref = vox.get("counts_ref")
        if not ref:
            return None
        rel = Path(str(ref.get("path") or ""))
        if not ref.get("path") or rel.is_absolute() or ".." in rel.parts:
            raise VoxelError(f"{target.get('id')}: unsafe counts_ref.path {ref.get('path')!r}")
        path = Path(cpath).parent / rel
        if not path.is_file():
            raise VoxelError(f"{target.get('id')}: missing {path}")
        if verify and (path.stat().st_size != int(ref.get("bytes", -1)) or _sha256(path) != ref.get("sha256")):
            raise VoxelError(f"{target.get('id')}: counts bytes / sha256 mismatch {path}")
        c = np.load(path, allow_pickle=False)
        if c.dtype != np.int32 or c.ndim != 1:
            raise VoxelError(f"{target.get('id')}: bad counts array {c.dtype} {c.shape}")
    if len(c) != n or np.any(c < 1):
        raise VoxelError(f"{target.get('id')}: counts {len(c)} for {n} voxels")
    return c


def _load_voxel_entry(vox: Any, tid: Any, cpath: str | Path, verify: bool = True) -> "VoxelGeom":
    if not isinstance(vox, dict):
        raise VoxelError(f"{tid}: no voxel")
    if vox.get("encoding", "sparse_ijk") != "sparse_ijk":
        raise VoxelError(f"{tid}: encoding {vox.get('encoding')}")
    if vox.get("frame_id") not in FRAME_IDS or vox.get("units", "m") != "m":
        raise VoxelError(f"{tid}: frame {vox.get('frame_id')} / units {vox.get('units')}")
    if "points" in vox:
        ijk, src = np.asarray(vox["points"], np.int32).reshape(-1, 3), "inline"
    else:
        ref = vox.get("voxel_ref") or {}
        rel = Path(str(ref.get("path") or ""))
        if not ref.get("path") or rel.is_absolute() or ".." in rel.parts:
            raise VoxelError(f"{tid}: unsafe voxel_ref.path {ref.get('path')!r}")
        if ref.get("format") != "npy" or ref.get("dtype") != "int32":
            raise VoxelError(f"{tid}: voxel_ref format {ref.get('format')}/{ref.get('dtype')}")
        path = Path(cpath).parent / rel
        key = (str(path), ref.get("sha256"))
        if key in _CACHE:
            STATS["cache_hits"] += 1
            return _CACHE[key]
        if not path.is_file():
            raise VoxelError(f"{tid}: missing {path}")
        if verify and (path.stat().st_size != int(ref.get("bytes", -1)) or _sha256(path) != ref.get("sha256")):
            raise VoxelError(f"{tid}: bytes/sha256 mismatch {path}")
        ijk, src = np.load(path, allow_pickle=False), str(path)
        if ijk.dtype != np.int32 or ijk.ndim != 2 or ijk.shape[1] != 3:
            raise VoxelError(f"{tid}: bad array {ijk.dtype} {ijk.shape}")
    shape = np.asarray(vox["shape"], np.int64)
    if len(ijk) == 0 or np.any(ijk < 0) or np.any(ijk >= shape):
        raise VoxelError(f"{tid}: voxel indices out of shape {shape.tolist()}")
    if "num_points" in vox and int(vox["num_points"]) != len(ijk):
        raise VoxelError(f"{tid}: num_points {vox['num_points']} != {len(ijk)}")
    vg = VoxelGeom(tid, ijk, vox, src)
    vg.counts = _load_counts({"id": tid}, vox, cpath, len(ijk), verify)
    STATS["loads"] += 1
    if src != "inline":
        _CACHE[(src, (vox.get("voxel_ref") or {}).get("sha256"))] = vg
    return vg


def load_target(target: dict, cpath: str | Path, verify: bool = True) -> "VoxelGeom":
    return _load_voxel_entry(target.get("voxel"), target.get("id"), cpath, verify=verify)


def load_shell_target(target: dict, cpath: str | Path, verify: bool = True) -> "VoxelGeom | None":
    if not isinstance(target.get("shell_voxel"), dict):
        return None
    return _load_voxel_entry(target.get("shell_voxel"), target.get("id"), cpath, verify=verify)


def load(ctx: dict, target_id: str, verify: bool = True, strict: bool = False) -> "VoxelGeom | None":
    try:
        t = next((x for x in ctx["contract"].get("targets") or [] if x.get("id") == target_id or x.get("label") == target_id), None)
        if t is None:
            raise VoxelError(f"no target {target_id!r} in contract")
        return load_target(t, contract_path(ctx), verify)
    except (VoxelError, OSError, ValueError, KeyError) as e:
        STATS["errors"].append(f"{target_id}:{e}")
        if strict:
            raise
        return None


def load_contract(contract_path_in: str | Path, verify: bool = True) -> dict[str, "VoxelGeom"]:
    contract = json.loads(Path(contract_path_in).read_text(encoding="utf-8"))
    return load_all({"contract": contract, "contract_path": str(contract_path_in)}, verify)


def load_all(ctx: dict, verify: bool = True) -> dict[str, "VoxelGeom"]:
    out: dict[str, VoxelGeom] = {}
    for t in ctx["contract"].get("targets") or []:
        vg = load(ctx, t.get("id"), verify)
        if vg is not None:
            out[t["id"]] = vg
    return out


def _bbox_shell_count(shape: tuple[int, int, int]) -> int:
    a, b, c = (int(v) for v in shape)
    return a * b * c if min(a, b, c) <= 2 else a * b * c - (a - 2) * (b - 2) * (c - 2)


def _label2d(mask: np.ndarray) -> tuple[np.ndarray, int]:
    try:
        from scipy import ndimage  # noqa: PLC0415
        lab, n = ndimage.label(mask)
        return lab.astype(np.int32), int(n)
    except ImportError:
        pass
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    for s in zip(*np.nonzero(mask)):
        if lab[s]:
            continue
        n += 1
        stack = [s]
        lab[s] = n
        while stack:
            i, j = stack.pop()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                u, v = i + di, j + dj
                if 0 <= u < mask.shape[0] and 0 <= v < mask.shape[1] and mask[u, v] and not lab[u, v]:
                    lab[u, v] = n
                    stack.append((u, v))
    return lab, n


def _pca_2d(xy: np.ndarray, pitch: float) -> tuple[float, float, float]:
    if len(xy) < 3:
        return 0.0, pitch, pitch
    c = xy.mean(0)
    ev, V = np.linalg.eigh(np.cov((xy - c).T) + 1e-12 * np.eye(2))
    a = V[:, int(np.argmax(ev))]
    yaw = (float(np.degrees(np.arctan2(a[1], a[0]))) + 90.0) % 180.0 - 90.0
    rad = np.radians(yaw)
    R = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
    q = (xy - c) @ R
    ext = q.max(0) - q.min(0) + pitch
    return yaw, float(ext[0]), float(ext[1])


def _memo(fn):
    @functools.wraps(fn)
    def w(self, *a, **k):
        key = (fn.__name__, a, tuple(sorted(k.items())))
        if key not in self._memo:
            self._memo[key] = fn(self, *a, **k)
        return [dict(o) for o in self._memo[key]]
    return w


class VoxelGeom:
    """Sparse centred voxel representation with slab, PCA, opening/cavity, and clearance queries."""

    def __init__(self, tid: Any, ijk: Any, vox: dict, src: str = "inline"):
        self.id = tid
        self.ijk = np.asarray(ijk, np.int32)
        self.pitch = float(vox["pitch"])
        self.origin = np.asarray(vox["origin"], float)
        self.shape = tuple(int(v) for v in vox["shape"])
        self.kind = vox.get("kind")
        self.fidelity = vox.get("geometry_fidelity")
        self.solid = bool(vox.get("solid"))
        self.partial = bool(vox.get("partial", self.kind in OBSERVED_KINDS))
        self.src = src
        self.xyz = (self.ijk.astype(float) + self.origin) * self.pitch
        self.lo, self.hi = self.xyz.min(0), self.xyz.max(0)
        full = (self.ijk.min(0) == 0).all() and (self.ijk.max(0) == np.asarray(self.shape) - 1).all()
        hi = np.asarray(self.shape) - 1
        on_faces = bool(np.all(((self.ijk == 0) | (self.ijk == hi)).any(1)))
        self.bbox_shell = bool(full and len(self.ijk) == _bbox_shell_count(self.shape) and on_faces)
        self.informative = (not self.bbox_shell) and self.kind != "gt_aligned_bbox_surface"
        self.trust_features = self.informative and not self.partial
        self.counts: np.ndarray | None = None
        self._grid: np.ndarray | None = None
        self._tree: Any = None
        self._memo: dict[Any, Any] = {}

    @classmethod
    def from_points(cls, points_xyz: Any, *, pitch: float = 0.005, target_id: Any = "object", kind: str = "observed_surface") -> "VoxelGeom":
        pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) == 0:
            raise VoxelError(f"{target_id}: cannot build VoxelGeom from empty point cloud")
        p = max(1e-4, float(pitch))
        q = np.rint(pts / p).astype(np.int64)
        q_min = q.min(axis=0)
        ijk, counts = np.unique(q - q_min, axis=0, return_counts=True)
        vox = {"pitch": p, "origin": q_min.astype(float).tolist(), "shape": (ijk.max(axis=0) + 1).astype(int).tolist(), "kind": kind, "frame_id": FRAME_ID, "units": "m"}
        vg = cls(target_id, ijk.astype(np.int32), vox, src="points")
        vg.counts = counts.astype(np.int32)
        return vg

    def grid(self) -> np.ndarray:
        if self._grid is None:
            g = np.zeros(self.shape, bool)
            g[tuple(self.ijk.T)] = True
            self._grid = g
        return self._grid

    def to_ijk(self, xyz: Any) -> np.ndarray:
        return np.rint(np.asarray(xyz, float) / self.pitch - self.origin).astype(int)

    def to_xyz(self, ijk: Any) -> np.ndarray:
        return (np.asarray(ijk, float) + self.origin) * self.pitch

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "fidelity": self.fidelity, "n": int(len(self.ijk)), "shape": list(self.shape), "pitch": self.pitch, "lo": np.round(self.lo, 4).tolist(), "hi": np.round(self.hi, 4).tolist(), "bbox_shell": self.bbox_shell, "informative": self.informative, "partial": self.partial}

    def object_geometry(self, table_z: float, T_wc: Any = None, affordance: Any = None):
        from ultra_lavira_marvin.perception.object_geometry import extract_object_geometry  # noqa: PLC0415
        return extract_object_geometry(self.xyz, table_z=table_z, T_wc=T_wc, affordance=affordance)

    def height_map(self) -> tuple[np.ndarray, np.ndarray]:
        g = self.grid()
        occ = g.any(2)
        k = np.arange(self.shape[2])
        zmax = np.where(occ, (np.where(g, k, -1).max(2) + self.origin[2]) * self.pitch, np.nan)
        zmin = np.where(occ, (np.where(g, k, 1 << 30).min(2) + self.origin[2]) * self.pitch, np.nan)
        return zmax, zmin

    def footprint(self, z0: float | None = None, z1: float | None = None) -> np.ndarray:
        g = self.grid()
        k = (np.arange(self.shape[2]) + self.origin[2]) * self.pitch
        sel = np.ones(self.shape[2], bool)
        if z0 is not None:
            sel &= k >= z0 - 1e-9
        if z1 is not None:
            sel &= k <= z1 + 1e-9
        return g[:, :, sel].any(2)

    def top_z(self, xy: Any = None, r: float | None = None) -> float | None:
        P = self.xyz
        if xy is not None:
            d = np.linalg.norm(P[:, :2] - np.asarray(xy, float)[:2], axis=1)
            P = P[d <= (r if r is not None else self.pitch)]
        return float(P[:, 2].max()) if len(P) else None

    def slab(self, z0: float, z1: float) -> np.ndarray:
        return self.xyz[(self.xyz[:, 2] >= z0 - 1e-9) & (self.xyz[:, 2] <= z1 + 1e-9)]

    def principal_axes(self, z0: float | None = None, z1: float | None = None) -> dict[str, Any] | None:
        P = self.xyz if z0 is None and z1 is None else self.slab(z0 if z0 is not None else -1e9, z1 if z1 is not None else 1e9)
        if len(P) < 3:
            return None
        xy = P[:, :2]
        c = xy.mean(0)
        w, _ = np.linalg.eigh(np.cov((xy - c).T))
        yaw, emaj, emin = _pca_2d(xy, self.pitch)
        return {"center_xy": c.tolist(), "yaw_deg": yaw, "extent_major": emaj, "extent_minor": emin, "eig": w[::-1].tolist()}

    @_memo
    def openings(self, band: float | None = None, min_cells: int = 1) -> list[dict[str, Any]]:
        band = 3 * self.pitch if band is None else band
        z1 = self.hi[2]
        ring = self.footprint(z1 - band, z1)
        lab, n = _label2d(~ring)
        border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())
        zmax, _ = self.height_map()
        g = self.grid()
        kz = (np.arange(self.shape[2]) + self.origin[2]) * self.pitch
        out = []
        for m in range(1, n + 1):
            if m in border:
                continue
            ij = np.argwhere(lab == m)
            if len(ij) < min_cells:
                continue
            xy = (ij + self.origin[:2]) * self.pitch
            below = g[ij[:, 0], ij[:, 1]][:, kz < z1 - band - 1e-9]
            floor = None
            if below.any():
                kk = np.where(below, np.arange(below.shape[1]), -1).max(1)
                kk = kk[kk >= 0]
                floor = float((kk.max() + self.origin[2]) * self.pitch)
            M = lab == m
            dil = np.zeros_like(M)
            dil[1:] |= M[:-1]; dil[:-1] |= M[1:]; dil[:, 1:] |= M[:, :-1]; dil[:, :-1] |= M[:, 1:]
            dil &= ring
            rim = float(np.nanmax(zmax[dil])) if dil.any() else float(z1)
            yaw, emaj, emin = _pca_2d(xy, self.pitch)
            area = len(ij) * self.pitch ** 2
            out.append({"xy": xy.mean(0).tolist(), "cells": int(len(ij)), "area": area, "bbox_xy": [xy.min(0).tolist(), (xy.max(0) + self.pitch).tolist()], "r_eq": float(np.sqrt(area / np.pi)), "rim_z": rim, "floor_z": floor, "yaw_deg": yaw, "extent_major": emaj, "extent_minor": emin})
        out.sort(key=lambda o: -o["cells"])
        return out

    @_memo
    def recesses(self, width: float = 0.02, min_depth: float = 0.008, min_cells: int = 1) -> list[dict[str, Any]]:
        zmax, _ = self.height_map()
        occ = ~np.isnan(zmax)
        low = self.lo[2] - self.pitch
        hm = np.where(occ, zmax, low)
        r = max(1, int(round(width / self.pitch))) // 2

        def _filt(a, fn, pad):
            for ax in (0, 1):
                p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(2)], constant_values=pad)
                a = fn(np.stack([np.take(p, range(k, k + a.shape[ax]), axis=ax) for k in range(2 * r + 1)]), axis=0)
            return a

        closed = _filt(_filt(hm, np.max, low), np.min, np.inf)
        lab_free, _ = _label2d(~occ)
        border = set(np.unique(np.r_[lab_free[0], lab_free[-1], lab_free[:, 0], lab_free[:, -1]]).tolist())
        enclosed = (~occ) & ~np.isin(lab_free, list(border) + [0])
        lab, n = _label2d((closed - hm > min_depth) & (occ | enclosed))
        out = []
        for m in range(1, n + 1):
            ij = np.argwhere(lab == m)
            if len(ij) < min_cells:
                continue
            xy = (ij + self.origin[:2]) * self.pitch
            inner = zmax[ij[:, 0], ij[:, 1]]
            floor = float(np.nanmin(inner)) if np.any(~np.isnan(inner)) else None
            rim = float(np.max(closed[ij[:, 0], ij[:, 1]]))
            yaw, emaj, emin = _pca_2d(xy, self.pitch)
            area = len(ij) * self.pitch ** 2
            out.append({"xy": xy.mean(0).tolist(), "cells": int(len(ij)), "area": area, "r_eq": float(np.sqrt(area / np.pi)), "bbox_xy": [xy.min(0).tolist(), (xy.max(0) + self.pitch).tolist()], "yaw_deg": yaw, "extent_major": emaj, "extent_minor": emin, "rim_z": rim, "floor_z": floor, "depth": (rim - floor) if floor is not None else None})
        out.sort(key=lambda o: -o["cells"])
        return out

    @_memo
    def cavities(self, min_depth: float = 0.01, step: float | None = None, min_cells: int = 4) -> list[dict[str, Any]]:
        zmax, _ = self.height_map()
        occ = ~np.isnan(zmax)
        step = step or 2 * self.pitch
        out, seen = [], np.zeros(zmax.shape, bool)
        hm = np.where(occ, zmax, -np.inf)
        for z in np.arange(self.hi[2], self.lo[2] + min_depth, -step):
            lab, n = _label2d(hm < z - min_depth)
            if n == 0:
                continue
            border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
            for m in range(1, n + 1):
                if m in border:
                    continue
                M = lab == m
                k = int(M.sum())
                if k < min_cells or seen[M].mean() > 0.5:
                    continue
                seen |= M
                ij = np.argwhere(M)
                xy = (ij + self.origin[:2]) * self.pitch
                inner = zmax[M]
                floor = float(np.nanmin(inner)) if np.any(~np.isnan(inner)) else None
                yaw, emaj, emin = _pca_2d(xy, self.pitch)
                area = k * self.pitch ** 2
                out.append({"xy": xy.mean(0).tolist(), "cells": k, "area": area, "r_eq": float(np.sqrt(area / np.pi)), "bbox_xy": [xy.min(0).tolist(), (xy.max(0) + self.pitch).tolist()], "yaw_deg": yaw, "extent_major": emaj, "extent_minor": emin, "rim_z": float(z), "floor_z": floor, "depth": (float(z) - floor) if floor is not None else None})
        out.sort(key=lambda o: -o["cells"])
        return out

    @_memo
    def features(self, **kw) -> list[dict[str, Any]]:
        f = [dict(o, type="opening") for o in self.openings()]
        def _inside(o):
            x, y = o["xy"]
            return any(g["bbox_xy"][0][0] <= x <= g["bbox_xy"][1][0] and g["bbox_xy"][0][1] <= y <= g["bbox_xy"][1][1] for g in f)
        for o in self.recesses(**kw):
            if not _inside(o):
                f.append(dict(o, type="recess"))
        for o in self.cavities():
            if not _inside(o):
                f.append(dict(o, type="cavity"))
        return f

    def feature_at(self, xy: Any, margin: float | None = None, **kw) -> dict[str, Any] | None:
        m = self.pitch if margin is None else margin
        x, y = float(xy[0]), float(xy[1])
        for o in sorted(self.features(**kw), key=lambda o: o["cells"]):
            (x0, y0), (x1, y1) = o["bbox_xy"]
            if x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m:
                return o
        return None

    def nearest_feature(self, xy: Any, max_dist: float | None = None, **kw) -> dict[str, Any] | None:
        best = None
        for o in self.features(**kw):
            d = float(np.hypot(*(np.asarray(o["xy"]) - np.asarray(xy, float)[:2])))
            if (max_dist is None or d <= max_dist) and (best is None or d < best["dist"]):
                best = dict(o, dist=d)
        return best

    def occupied(self, xyz: Any, dilate: int = 0) -> np.ndarray:
        q = np.atleast_2d(np.asarray(xyz, float))
        g = self.grid()
        out = np.zeros(len(q), bool)
        ijk = self.to_ijk(q)
        rng = range(-dilate, dilate + 1)
        shape = np.asarray(self.shape)
        for di in rng:
            for dj in rng:
                for dk in rng:
                    p = ijk + (di, dj, dk)
                    ok = np.all((p >= 0) & (p < shape), 1)
                    out[ok] |= g[tuple(p[ok].T)]
        return out

    def clearance(self, xyz: Any, chunk: int = 2048) -> np.ndarray:
        q = np.atleast_2d(np.asarray(xyz, float))
        if self._tree is None:
            try:
                from scipy.spatial import cKDTree  # noqa: PLC0415
                self._tree = cKDTree(self.xyz)
            except ImportError:
                self._tree = False
        if self._tree is not False:
            return np.asarray(self._tree.query(q, k=1)[0], float)
        out = np.empty(len(q))
        for s in range(0, len(q), chunk):
            out[s : s + chunk] = np.linalg.norm(q[s : s + chunk, None, :] - self.xyz[None, :, :], axis=2).min(1)
        return out

    def segment_clearance(self, a: Any, b: Any, step: float | None = None) -> float:
        a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
        step = step or self.pitch / 2
        n = max(2, int(np.ceil(np.linalg.norm(b_arr - a_arr) / step)) + 1)
        return float(self.clearance(a_arr + (b_arr - a_arr) * np.linspace(0, 1, n)[:, None]).min())


__all__ = [
    "FRAME_ID", "FRAME_IDS", "OBSERVED_KINDS", "STATS", "VoxelError", "VoxelGeom",
    "contract_path", "load", "load_all", "load_contract", "load_shell_target", "load_target",
]
