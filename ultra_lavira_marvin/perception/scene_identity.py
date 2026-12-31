"""Persistent short-term object identity tracking and 3D spatial relation checks."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class AssociationLimits:
    max_gap_s: float = 1.0
    noise_m: float = 0.006
    reuse_cap_m: float = 0.025
    separation: float = 0.25

    def reuse_radius(self, half: Sequence[float] | np.ndarray) -> float:
        h = np.asarray(half, dtype=float).reshape(-1)
        return float(np.clip(0.5 * min(float(h[0]), float(h[1])), self.noise_m, self.reuse_cap_m))


LIMITS = AssociationLimits()
ACHROMATIC_COLORS = frozenset({"black", "gray", "grey", "silver", "white"})


def colors_compatible(c1: str | None, c2: str | None) -> bool:
    a, b = str(c1 or "").strip().lower(), str(c2 or "").strip().lower()
    return (not a or not b or a == b) or (a in ACHROMATIC_COLORS and b in ACHROMATIC_COLORS)


@dataclass
class SceneRelation:
    """Verified 3D spatial relation between two tracked scene objects."""

    relation: str
    subject_track_id: int | None
    object_track_id: int | None
    verified: bool
    confidence: float = 1.0
    delta_xyz: tuple[float, float, float] | None = None
    reason: str = ""
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"relation": self.relation, "subject_track_id": self.subject_track_id, "object_track_id": self.object_track_id, "verified": bool(self.verified), "confidence": round(float(self.confidence), 4), "delta_xyz": list(self.delta_xyz) if self.delta_xyz is not None else None, "reason": self.reason, "timestamp": round(float(self.timestamp), 4)}


def check_spatial_relation(subject_prop: Any, object_prop: Any, relation: str, *, tol_xy_m: float | None = None, min_dz_m: float = 0.015, min_sep_m: float = 0.015, timestamp: float | None = None) -> SceneRelation:
    """Evaluate a 3D spatial relation (`on`, `inside`, `covered_by`, `left_of`, `right_of`, `front_of`, `back_of`, `beside`)."""
    rel = str(relation or "").strip().lower().replace("-", "_").replace(" ", "_")
    c_a, h_a = np.asarray(subject_prop.center_xyz, float).reshape(3), np.asarray(subject_prop.half_xyz, float).reshape(3)
    c_b, h_b = np.asarray(object_prop.center_xyz, float).reshape(3), np.asarray(object_prop.half_xyz, float).reshape(3)
    top_a, top_b = float(getattr(subject_prop, "top_z", c_a[2] + h_a[2])), float(getattr(object_prop, "top_z", c_b[2] + h_b[2]))
    tid_a, tid_b = getattr(subject_prop, "track_id", None), getattr(object_prop, "track_id", None)
    d = c_a - c_b
    d_xy = float(np.linalg.norm(d[:2]))
    ts = float(time.monotonic() if timestamp is None else timestamp)
    dt = (round(float(d[0]), 4), round(float(d[1]), 4), round(float(d[2]), 4))

    if rel in ("on", "on_top_of", "stacked_on"):
        max_xy = float(tol_xy_m) if tol_xy_m is not None else float(max(h_b[0], h_b[1]) + 0.025)
        ok = d_xy <= max_xy and top_a >= top_b + float(min_dz_m) and float(c_a[2] - h_a[2]) >= c_b[2] - 0.015
        conf = float(np.clip(1.0 - d_xy / max(max_xy * 2.0, 1e-4), 0.0, 1.0)) if ok else 0.0
        return SceneRelation("on", tid_a, tid_b, ok, conf, dt, f"d_xy={d_xy*100:.1f}cm,d_top={(top_a-top_b)*100:+.1f}cm", ts)
    if rel in ("inside", "covered_by", "under"):
        max_xy = float(tol_xy_m) if tol_xy_m is not None else float(max(h_b[0], h_b[1]) + 0.020)
        ok = d_xy <= max_xy and ((top_b >= top_a) if rel == "covered_by" else (top_b >= c_a[2]))
        conf = float(np.clip(1.0 - d_xy / max(max_xy * 2.0, 1e-4), 0.0, 1.0)) if ok else 0.0
        return SceneRelation(rel, tid_a, tid_b, ok, conf, dt, f"d_xy={d_xy*100:.1f}cm,top_b={top_b:.3f}m", ts)

    sep = float(min_sep_m)
    if rel == "left_of":
        ok = d[0] <= -sep and abs(d[1]) <= max(0.08, float(h_a[1] + h_b[1] + 0.05))
    elif rel == "right_of":
        ok = d[0] >= sep and abs(d[1]) <= max(0.08, float(h_a[1] + h_b[1] + 0.05))
    elif rel == "front_of":
        ok = d[1] <= -sep and abs(d[0]) <= max(0.08, float(h_a[0] + h_b[0] + 0.05))
    elif rel == "back_of":
        ok = d[1] >= sep and abs(d[0]) <= max(0.08, float(h_a[0] + h_b[0] + 0.05))
    elif rel == "beside":
        ok = sep <= d_xy <= float(h_a[0] + h_b[0] + h_a[1] + h_b[1] + 0.12)
    else:
        return SceneRelation(rel, tid_a, tid_b, False, 0.0, dt, f"unknown_relation:{rel}", ts)
    return SceneRelation(rel, tid_a, tid_b, bool(ok), 0.9 if ok else 0.0, dt, f"dx={d[0]*100:+.1f}cm,dy={d[1]*100:+.1f}cm", ts)


class SceneIdentityTracker:
    """Conservative one-to-one mutual track association across RGB-D frames."""

    def __init__(self, limits: AssociationLimits = LIMITS) -> None:
        self.limits = limits
        self.previous: tuple[Any, ...] = ()
        self.stamp: float | None = None
        self.serial: int = 0
        self._by_track_id: dict[int, Any] = {}

    def reset(self) -> None:
        self.previous, self.stamp = (), None
        self._by_track_id.clear()

    def observe(self, proposals: Sequence[Any], stamp: float | None = None) -> bool:
        """Assign persistent `track_id`s to `proposals` via mutual unambiguous matching."""
        ts = float(time.monotonic() if stamp is None else stamp)
        if self.stamp is not None and ts <= self.stamp:
            return False
        old = () if (self.stamp is None or ts - self.stamp > self.limits.max_gap_s) else self.previous
        self.stamp, self.previous = ts, tuple(proposals)
        matches: dict[int, int] = {}
        if old and proposals:
            x, h = np.array([p.center_xyz for p in old], float), np.array([p.half_xyz for p in old], float)
            y, k = np.array([p.center_xyz for p in proposals], float), np.array([p.half_xyz for p in proposals], float)
            c = np.array([getattr(p, "color_name", "") or "" for p in old])
            d = np.array([getattr(p, "color_name", "") or "" for p in proposals])
            floor = self.limits.noise_m
            size = np.minimum(h[:, None], k)
            radius = np.clip(size[:, :, :2].min(2), 2 * floor, 2 * self.limits.reuse_cap_m)
            shift = np.linalg.norm(x[:, None] - y, axis=2) / radius
            shape = (np.abs(h[:, None] - k) / np.maximum(size, floor)).max(2)
            c_ach = np.array([str(v).strip().lower() in ACHROMATIC_COLORS for v in c], bool)
            d_ach = np.array([str(v).strip().lower() in ACHROMATIC_COLORS for v in d], bool)
            compat = (c[:, None] == d) | (c[:, None] == "") | (d == "") | (c_ach[:, None] & d_ach)
            cost = np.where((size.min(2) > 0) & (shift <= 1.0) & (shape <= 0.65) & compat, shift + 0.5 * shape, np.inf)
            def _unamb(mat):
                if mat.shape[1] == 1:
                    return np.isfinite(mat[:, 0])
                f1, f2 = np.partition(mat, 1, axis=1)[:, :2].T
                return f1 + self.limits.separation < f2
            fwd, bwd, rows, cols = cost.argmin(1), cost.argmin(0), _unamb(cost), _unamb(cost.T)
            for i, j in enumerate(fwd):
                if rows[i] and cols[j] and bwd[j] == i:
                    matches[int(j)] = int(old[i].track_id)
        self._by_track_id.clear()
        for j, p in enumerate(proposals):
            if j not in matches:
                self.serial += 1
                matches[j] = self.serial
            p.track_id = matches[j]
            self._by_track_id[matches[j]] = p
        return True

    def update(self, proposals: Sequence[Any], stamp: float | None = None) -> list[Any]:
        """Update track IDs for `proposals` and return the tracked proposal list."""
        self.observe(proposals, stamp=stamp)
        return list(proposals)

    def get_track(self, track_id: int) -> Any | None:
        return self._by_track_id.get(int(track_id))

    def find_by_som_id(self, som_id: int) -> Any | None:
        return next((p for p in self.previous if getattr(p, "som_id", None) == int(som_id)), None)

    def check_relation(self, relation: str, subject_track_id: int, object_track_id: int, *, proposals: Sequence[Any] | None = None, tol_xy_m: float | None = None) -> SceneRelation:
        by_id = {int(p.track_id): p for p in (proposals if proposals is not None else self.previous) if getattr(p, "track_id", None) is not None}
        pa, pb = by_id.get(int(subject_track_id)), by_id.get(int(object_track_id))
        if pa is None or pb is None:
            return SceneRelation(str(relation), int(subject_track_id), int(object_track_id), False, 0.0, None, "missing_track", float(self.stamp or time.monotonic()))
        return check_spatial_relation(pa, pb, relation, tol_xy_m=tol_xy_m, timestamp=self.stamp)


SceneIdentity = SceneIdentityTracker


def unique_proposal(target: dict[str, Any], proposals: Sequence[Any]) -> Any | None:
    sid = target.get("som_id")
    if sid is not None:
        found = [p for p in proposals if getattr(p, "som_id", None) == sid]
    else:
        box = target.get("box_2d")
        if not box or len(box) != 4:
            return None
        x, y, u, v = map(float, box)
        found = [p for p in proposals if x <= (p.box_1000[0] + p.box_1000[2]) / 2.0 <= u and y <= (p.box_1000[1] + p.box_1000[3]) / 2.0 <= v]
    return found[0] if len(found) == 1 else None


def bindings(targets: Sequence[dict[str, Any]], snapshot: Any) -> list[dict[str, Any]]:
    return [{"role": t.get("role"), "track_id": p.track_id} for t in targets if getattr((p := unique_proposal(t, snapshot.proposals)), "track_id", None) is not None]


def verified_relation(evidence: dict[str, Any], snapshot: Any) -> dict[str, Any]:
    receipt = {k: evidence.get(k) for k in ("action_id", "skill", "dest_xy", "base_top_z", "expected_obj_height_cm")}
    if snapshot is None or receipt["dest_xy"] is None or snapshot.captured_mono < evidence["ts"]:
        return receipt
    xy = np.asarray(receipt["dest_xy"], float)
    nearby = [p for p in snapshot.proposals if getattr(p, "track_id", None) is not None and np.linalg.norm(p.center_xyz[:2] - xy) <= 2.0 * LIMITS.reuse_radius(p.half_xyz)]
    if len(nearby) == 1:
        p = nearby[0]
        receipt.update(result_track=p.track_id, top_z=float(p.top_z), observed_at=snapshot.captured_mono)
    return receipt


def matches_result(receipt: dict[str, Any], target: dict[str, Any], snapshot: Any) -> bool:
    p = unique_proposal(target, snapshot.proposals)
    if not receipt.get("result_track") or receipt["result_track"] != getattr(p, "track_id", None) or snapshot.captured_mono < receipt["observed_at"]:
        return False
    r = LIMITS.reuse_radius(p.half_xyz)
    if np.linalg.norm(p.center_xyz[:2] - receipt["dest_xy"]) > 2.0 * r:
        return False
    h = float(receipt.get("expected_obj_height_cm") or 0.0) * 0.01
    if abs(p.top_z - receipt["top_z"]) > np.clip(0.3 * h, LIMITS.noise_m, r):
        return False
    return (h > 0 and p.top_z >= float(receipt["base_top_z"]) + 0.5 * h) if receipt.get("skill") == "stack" else True


def replacement(obj: dict[str, Any], snap: Any, now: float, prior: tuple[Any, ...] | None = None) -> tuple[tuple[Any, ...] | None, Any | None]:
    stamp, color = snap.captured_mono, obj.get("track_color")
    if not color or color in ("unknown", "other") or obj.get("edge_clipped") or obj.get("merged_split") or obj.get("cam", "cam_head") != "cam_head" or not (0 <= now - stamp <= 0.35) or not (0 < stamp - obj.get("track_stamp", stamp) <= 30):
        return None, None
    center, half = np.array(obj["track_xyz"]), np.array(obj["track_half"])
    r = LIMITS.reuse_radius(half)
    cands = []
    for p in snap.proposals:
        if p.track_id == obj["track_id"]:
            return None, None
        delta = p.center_xyz - center
        if np.linalg.norm(delta[:2]) <= 2.0 * r and abs(delta[2]) <= r:
            cands.append(p)
    if len(cands) != 1:
        return None, None
    p = cands[0]
    if p.track_id is None or p.color_name != color or not np.all(half > 0) or not np.all(np.abs(p.half_xyz - half) <= np.maximum(0.004, 0.35 * half)) or abs(p.top_z - (center[2] + half[2])) > 0.006:
        return None, None
    ev = (stamp, p.track_id, p.center_xyz.copy())
    if prior and 0.04 <= stamp - prior[0] <= 0.35 and p.track_id == prior[1] and np.linalg.norm(p.center_xyz - prior[2]) <= r and np.linalg.norm(p.center_xyz - center) <= 0.005 and np.linalg.norm(p.center_xyz[:2] - np.asarray(obj["center"])[:2]) <= r:
        return ev, p
    return ev, None


__all__ = [
    "ACHROMATIC_COLORS", "AssociationLimits", "LIMITS", "SceneIdentity",
    "SceneIdentityTracker", "SceneRelation", "bindings", "check_spatial_relation",
    "colors_compatible", "matches_result", "replacement", "unique_proposal", "verified_relation",
]
