"""Structured multimodal scene-state contract (`SceneStateContract`, `ObjectRecord`, `HandState`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
import math
import time
from typing import Any, Sequence

import numpy as np

from ultra_lavira_marvin.vlm.client import JPEG_QUALITY, MAX_IMG_H, MAX_IMG_W, encode_rgb_jpeg
from ultra_lavira_marvin.vlm.ledger import TaskLedger


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _ser(val: Any) -> Any:
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, dict):
        return {str(k): _ser(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_ser(v) for v in val]
    if hasattr(val, "to_dict") and callable(val.to_dict):
        try: return val.to_dict()
        except Exception: pass
    if is_dataclass(val) and not isinstance(val, type):
        try: return asdict(val)
        except Exception: pass
    return val.tolist() if isinstance(val, np.ndarray) else str(val)


def compute_height_above_table_cm(top_z: float | None, points_xyz: Any, local_table_z: float) -> float | None:
    """Compute calibrated height above table in cm: `max(top_z, p98(pts[:, 2])) - local_table_z`."""
    cands: list[float] = []
    if top_z is not None:
        try:
            v = float(top_z)
            if math.isfinite(v):
                cands.append(v)
        except (TypeError, ValueError):
            pass
    if points_xyz is not None:
        try:
            arr = np.asarray(points_xyz, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0:
                z = arr[:, 2][np.isfinite(arr[:, 2])]
                if z.size > 0:
                    cands.append(float(np.percentile(z, 98.0)))
        except Exception:
            pass
    return round(max(0.0, (max(cands) - float(local_table_z)) * 100.0), 2) if cands else None


@dataclass
class ObjectRecord:
    som_id: int | str | None = None
    track_id: int | None = None
    name: str = ""
    color: str = ""
    xy: tuple[float, float] | None = None
    z: float | None = None
    top_z: float | None = None
    size_cm: tuple[float, float, float] | None = None
    height_above_table_cm: float | None = None
    dist_to_target_cm: float | None = None
    box_2d: list[int] | None = None
    pose: str = ""
    cue_3d: str = ""
    is_merged: bool = False
    geometry: dict[str, Any] | None = None
    affordance: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_raw(cls, raw: Any, *, local_table_z: float | None = None, target_xy: tuple[float, float] | None = None) -> "ObjectRecord":
        if isinstance(raw, ObjectRecord):
            rec = ObjectRecord(raw.som_id, raw.track_id, raw.name, raw.color, raw.xy, raw.z, raw.top_z, raw.size_cm, raw.height_above_table_cm, raw.dist_to_target_cm, list(raw.box_2d) if raw.box_2d is not None else None, raw.pose, raw.cue_3d, raw.is_merged, dict(raw.geometry) if isinstance(raw.geometry, dict) else None, dict(raw.affordance) if isinstance(raw.affordance, dict) else None, dict(raw.extra))
            if rec.dist_to_target_cm is None and rec.xy is not None and target_xy is not None:
                rec.dist_to_target_cm = round(math.hypot(rec.xy[0] - float(target_xy[0]), rec.xy[1] - float(target_xy[1])) * 100.0, 2)
            return rec

        som_id = _get_field(raw, "som_id", None)
        if som_id is None: som_id = _get_field(raw, "id", None)
        tid = _get_field(raw, "track_id", None)
        try: tid = int(tid) if tid is not None else None
        except (TypeError, ValueError): tid = None
        name = str(_get_field(raw, "name", "") or _get_field(raw, "desc", "") or "").strip()
        color = str(_get_field(raw, "color", "") or _get_field(raw, "color_name", "") or "").strip()

        xy, z_val = None, None
        raw_xy = _get_field(raw, "xy", None)
        center = _get_field(raw, "center_xyz", None)
        if center is None: center = _get_field(raw, "center", None)
        if raw_xy is not None and len(raw_xy) >= 2:
            xy = (float(raw_xy[0]), float(raw_xy[1]))
        elif center is not None and len(center) >= 2:
            xy = (float(center[0]), float(center[1]))
            if len(center) >= 3: z_val = float(center[2])

        top_z = _get_field(raw, "top_z", None)
        half = _get_field(raw, "half_xyz", None)
        if half is None: half = _get_field(raw, "half", None)
        size_cm = None
        raw_size = _get_field(raw, "size_cm", None)
        if raw_size is not None and len(raw_size) >= 3:
            size_cm = (round(float(raw_size[0]), 2), round(float(raw_size[1]), 2), round(float(raw_size[2]), 2))
        elif half is not None and len(half) >= 3:
            size_cm = (round(200.0 * float(half[0]), 2), round(200.0 * float(half[1]), 2), round(200.0 * float(half[2]), 2))
            if top_z is None and z_val is not None: top_z = z_val + float(half[2])

        pts = _get_field(raw, "points_xyz", None)
        if pts is None: pts = _get_field(raw, "points", None)
        h_cm = _get_field(raw, "height_above_table_cm", None)
        if h_cm is not None: h_cm = round(float(h_cm), 2)
        elif local_table_z is not None: h_cm = compute_height_above_table_cm(top_z, pts, float(local_table_z))
        elif size_cm is not None: h_cm = size_cm[2]

        d_cm = _get_field(raw, "dist_to_target_cm", None)
        if d_cm is not None: d_cm = round(float(d_cm), 2)
        elif xy is not None and target_xy is not None:
            d_cm = round(math.hypot(xy[0] - float(target_xy[0]), xy[1] - float(target_xy[1])) * 100.0, 2)

        raw_box = _get_field(raw, "box_2d", None) or _get_field(raw, "box_1000", None) or _get_field(raw, "box", None)
        box_2d = None
        if raw_box is not None and len(raw_box) >= 4:
            try: box_2d = [int(round(float(raw_box[i]))) for i in range(4)]
            except (TypeError, ValueError): box_2d = None

        raw_g = _get_field(raw, "geometry", None) or _get_field(raw, "object_geometry", None)
        geom_d = _ser(raw_g) if raw_g is not None else None
        if geom_d is not None and not isinstance(geom_d, dict): geom_d = {"summary": geom_d}
        raw_a = _get_field(raw, "affordance", None) or _get_field(raw, "affordances", None)
        aff_d = _ser(raw_a) if raw_a is not None else None
        if aff_d is not None and not isinstance(aff_d, dict): aff_d = {"tags": aff_d}

        return cls(som_id, tid, name, color, xy, z_val, float(top_z) if top_z is not None else None, size_cm, h_cm, d_cm, box_2d, str(_get_field(raw, "pose", "") or "").strip(), str(_get_field(raw, "cue_3d", "") or _get_field(raw, "3d_cue", "") or "").strip(), bool(_get_field(raw, "is_merged", False)), geom_d, aff_d)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"som_id": self.som_id, "track_id": self.track_id, "name": self.name, "color": self.color, "xy": [round(self.xy[0], 4), round(self.xy[1], 4)] if self.xy is not None else None, "height_above_table_cm": self.height_above_table_cm, "dist_to_target_cm": self.dist_to_target_cm, "size_cm": list(self.size_cm) if self.size_cm is not None else None, "box_2d": list(self.box_2d) if self.box_2d is not None else None, "pose": self.pose, "cue_3d": self.cue_3d, "is_merged": self.is_merged}
        if self.geometry is not None: d["geometry"] = dict(self.geometry)
        if self.affordance is not None: d["affordance"] = dict(self.affordance)
        if self.extra: d["extra"] = dict(self.extra)
        return d

    def to_prompt_line(self) -> str:
        parts = []
        if self.som_id is not None: parts.append(f"[{self.som_id}]")
        if self.color: parts.append(self.color)
        if self.name and self.name.lower() != self.color.lower(): parts.append(self.name)
        if self.xy is not None: parts.append(f"xy=({self.xy[0]:+.3f},{self.xy[1]:+.3f})m")
        if self.height_above_table_cm is not None: parts.append(f"h={self.height_above_table_cm:.1f}cm")
        if self.size_cm is not None: parts.append(f"size=({self.size_cm[0]:.0f}x{self.size_cm[1]:.0f}x{self.size_cm[2]:.0f})cm")
        if self.dist_to_target_cm is not None: parts.append(f"dist_to_target={self.dist_to_target_cm:.1f}cm")
        if self.box_2d is not None: parts.append(f"box=[{self.box_2d[0]},{self.box_2d[1]},{self.box_2d[2]},{self.box_2d[3]}]")
        if self.pose: parts.append(f"pose={self.pose}")
        if self.cue_3d: parts.append(f"3D_cue={self.cue_3d}")
        if self.affordance:
            flags = [k for k, v in self.affordance.items() if v is True]
            if flags: parts.append("aff=" + ",".join(flags))
        if self.is_merged: parts.append("(merged)")
        return " ".join(parts)


@dataclass
class HandState:
    arm: str
    holding: str = ""
    gripper_open: bool | None = None
    gripper_width_m: float | None = None
    gripper_torque: float | None = None
    wrist_cam_available: bool = False
    wrist_cam_note: str = ""
    ee_xy: tuple[float, float] | None = None

    @property
    def is_holding(self) -> bool:
        h = str(self.holding or "").strip().lower()
        return bool(h) and h not in ("empty", "none", "open", "free")

    def status_text(self) -> str:
        base = f"holding {self.holding}" if self.is_holding else "empty"
        det = ([f"w={self.gripper_width_m*100:.1f}cm"] if self.gripper_width_m is not None else []) + ([f"tau={self.gripper_torque:.2f}"] if self.gripper_torque is not None else []) + (["wrist_cam=ready"] if self.wrist_cam_available else []) + ([self.wrist_cam_note] if self.wrist_cam_note else [])
        return f"{self.arm}={base} ({', '.join(det)})" if det else f"{self.arm}={base}"

    def to_dict(self) -> dict[str, Any]:
        return {"arm": self.arm, "holding": self.holding or "empty", "is_holding": self.is_holding, "gripper_open": self.gripper_open, "gripper_width_m": self.gripper_width_m, "gripper_torque": self.gripper_torque, "wrist_cam_available": self.wrist_cam_available, "wrist_cam_note": self.wrist_cam_note, "ee_xy": list(self.ee_xy) if self.ee_xy is not None else None}


@dataclass
class SceneStateContract:
    head_rgb: np.ndarray | bytes | None = None
    wrist_rgb: dict[str, np.ndarray | bytes] = field(default_factory=dict)
    objects: list[ObjectRecord] = field(default_factory=list)
    local_table_z: float = 0.0
    target_xy: tuple[float, float] | None = None
    hands: dict[str, HandState] = field(default_factory=dict)
    active_task: str = ""
    ledger_summary: dict[str, Any] | str = field(default_factory=dict)
    history_summary: str = ""
    extra_facts: dict[str, Any] = field(default_factory=dict)
    depth_uncertainty_mm: float | None = None
    timestamp: float = field(default_factory=time.time)

    @property
    def proposals(self) -> list[ObjectRecord]: return self.objects
    @property
    def arms(self) -> dict[str, HandState]: return self.hands

    @classmethod
    def build(cls, *, head_rgb=None, wrist_rgb=None, objects=None, proposals=None, local_table_z: float = 0.0, target_xy=None, hands=None, robot_hands=None, arms=None, active_task: str = "", ledger=None, history_summary: str = "", extra_facts=None, depth_uncertainty_mm=None) -> "SceneStateContract":
        parsed_objs = [ObjectRecord.from_raw(p, local_table_z=local_table_z, target_xy=target_xy) for p in (objects if objects is not None else (proposals or ()))]
        parsed_hands: dict[str, HandState] = {}
        hand_src = hands if hands is not None else (arms if arms is not None else robot_hands)
        if isinstance(hand_src, dict):
            for k, v in hand_src.items():
                ak = str(k).strip()
                if not ak: continue
                if isinstance(v, HandState): parsed_hands[ak] = v
                elif isinstance(v, dict): parsed_hands[ak] = HandState(ak, str(v.get("holding") or ""), v.get("gripper_open"), v.get("gripper_width_m"), v.get("gripper_torque"), bool(v.get("wrist_cam_available", False)), str(v.get("wrist_cam_note") or ""), tuple(v["ee_xy"][:2]) if v.get("ee_xy") else None)
                else:
                    vs = str(v or "").strip()
                    vs = vs[8:].strip() if vs.lower().startswith("holding ") else ("" if vs.lower() in ("empty", "none") else vs)
                    parsed_hands[ak] = HandState(ak, vs)
        elif isinstance(hand_src, str) and hand_src.strip():
            for seg in hand_src.split(","):
                if "=" in seg:
                    ak, av = (x.strip() for x in seg.split("=", 1))
                    if ak:
                        av = av[8:].strip() if av.lower().startswith("holding ") else ("" if av.lower() in ("empty", "none") else av)
                        parsed_hands[ak] = HandState(ak, av)
        for wa in (wrist_rgb or {}):
            ak = str(wa).strip()
            if ak:
                if ak not in parsed_hands: parsed_hands[ak] = HandState(ak, wrist_cam_available=True)
                else: parsed_hands[ak].wrist_cam_available = True
        if isinstance(ledger, TaskLedger):
            led_sum: dict[str, Any] | str = ledger.summary_dict()
            if not active_task and ledger.instruction: active_task = ledger.instruction
        else:
            led_sum = ledger if ledger is not None else {}
        unc = None
        if depth_uncertainty_mm is not None:
            try:
                uv = float(depth_uncertainty_mm)
                if math.isfinite(uv) and uv >= 0.0: unc = uv
            except (TypeError, ValueError): pass
        return cls(head_rgb, dict(wrist_rgb or {}), parsed_objs, float(local_table_z), tuple(target_xy) if target_xy is not None else None, parsed_hands, str(active_task or ""), led_sum, str(history_summary or ""), dict(extra_facts or {}), unc)

    def hands_summary_str(self) -> str:
        if not self.hands: return "none"
        order = [k for k in ("left", "right") if k in self.hands] + [k for k in self.hands if k not in ("left", "right")]
        return ", ".join(self.hands[k].status_text() for k in order)

    def any_hand_holding(self) -> bool: return any(h.is_holding for h in self.hands.values())
    any_arm_holding = any_hand_holding

    def objects_summary_text(self) -> str:
        return "\n".join(p.to_prompt_line() for p in self.objects) if self.objects else "None (no 3D proposals available)."
    proposals_summary_text = objects_summary_text

    def head_jpeg(self, max_w: int = MAX_IMG_W, max_h: int = MAX_IMG_H, quality: int = JPEG_QUALITY) -> bytes | None:
        return None if self.head_rgb is None else encode_rgb_jpeg(self.head_rgb, max_w=max_w, max_h=max_h, quality=quality)

    def wrist_jpegs(self, max_w: int = MAX_IMG_W, max_h: int = MAX_IMG_H, quality: int = JPEG_QUALITY) -> dict[str, bytes]:
        return {str(k).strip(): encode_rgb_jpeg(img, max_w=max_w, max_h=max_h, quality=quality) for k, img in (self.wrist_rgb or {}).items() if img is not None and str(k).strip()}

    def to_prompt_text(self, *, include_ledger: bool = True, include_hands: bool = True, include_objects: bool = True) -> str:
        lines: list[str] = []
        if self.active_task: lines.append(f"Active task: {self.active_task}")
        if include_hands and self.hands: lines.append(f"Robot hands: {self.hands_summary_str()}")
        if include_ledger and self.ledger_summary:
            if isinstance(self.ledger_summary, str): lines.append(f"Task ledger: {self.ledger_summary}")
            else:
                steps = self.ledger_summary.get("steps") or []
                blk = self.ledger_summary.get("blocked_skills") or []
                st = "; ".join(f"{s.get('step_id')}:{s.get('skill')}={s.get('status')}" + (f"[{s.get('verify_reason')}]" if s.get("verify_reason") else "") for s in steps) or "none"
                lines.append(f"Task ledger: {st}" + (f" | blocked={','.join(blk)}" if blk else ""))
        if self.history_summary: lines.append(f"History: {self.history_summary}")
        for k, v in self.extra_facts.items(): lines.append(f"{k}: {v}")
        if include_objects:
            unc = f" (~{self.depth_uncertainty_mm:g} mm uncertainty)" if self.depth_uncertainty_mm is not None else ""
            lines.append(f"Calibrated 3D proposals{unc}:"); lines.append(self.objects_summary_text())
        return "\n".join(lines)

    def to_dict(self, *, include_images: bool = False) -> dict[str, Any]:
        out = {"timestamp": round(float(self.timestamp), 3), "local_table_z": round(float(self.local_table_z), 4), "target_xy": list(self.target_xy) if self.target_xy is not None else None, "depth_uncertainty_mm": self.depth_uncertainty_mm, "active_task": self.active_task, "hands": {k: v.to_dict() for k, v in self.hands.items()}, "objects": [p.to_dict() for p in self.objects], "ledger_summary": self.ledger_summary, "history_summary": self.history_summary, "extra_facts": dict(self.extra_facts), "has_head_rgb": self.head_rgb is not None, "wrist_cams_present": sorted(self.wrist_rgb.keys())}
        if include_images:
            out["head_rgb_bytes_len"] = len(self.head_rgb) if isinstance(self.head_rgb, (bytes, bytearray)) else None
        return out


__all__ = ["HandState", "ObjectRecord", "SceneStateContract", "compute_height_above_table_cm"]
