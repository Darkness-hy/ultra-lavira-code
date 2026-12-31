"""Unified single-call LA+VA tabletop planner (`UnifiedVLMPlanner`) and `Decision`."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from ultra_lavira_marvin.perception.object_geometry import (
    Affordance,
    classify_vertical_hollow_3d,
    estimate_thin_object_on_table,
    extract_object_geometry,
)
from ultra_lavira_marvin.perception.som_tracker import CV2USD, backproject_cam
from ultra_lavira_marvin.vlm.client import (
    JPEG_QUALITY,
    OpenAIVLMClient,
    encode_rgb_jpeg,
    image_to_data_uri,
)
from ultra_lavira_marvin.vlm.contract import SceneStateContract
from ultra_lavira_marvin.vlm.gate import DEFAULT_SKILL_SPECS, OutputGate, SkillSpec
from ultra_lavira_marvin.vlm.ledger import TaskLedger

DEFAULT_TABLE_Z, REASON_MAX_WORDS = 0.755, 30
ALLOWED_INTENTS: tuple[str, ...] = ("execute", "done", "chat", "stop", "home")
GENERIC_SKILLS: tuple[str, ...] = ("pick_and_place", "stack", "cover", "insert_upright", "place_at", "flip_upside_down", "set_upright", "look_at", "done")
ALLOWED_ROLES: tuple[str, ...] = ("object", "support", "container", "holder", "slot")
ALLOWED_POSES: tuple[str, ...] = ("upright", "lying", "upside_down")
ALLOWED_WHERE: tuple[str, ...] = ("left", "right", "front", "middle", "back", "center")
ALLOWED_RELATIONS: tuple[str, ...] = ("left_of", "right_of", "front_of", "back_of", "in_place")

_INTENT_ALIASES = {"steer_dest": "execute", "steer_target": "execute", "finish": "done", "complete": "done", "talk": "chat", "question": "chat", "qa": "chat", "halt": "stop", "abort": "stop", "pause": "stop"}
_SKILL_ALIASES = {"place_on": "pick_and_place", "place_in": "pick_and_place", "place_into": "pick_and_place", "put_in": "pick_and_place", "put_on": "pick_and_place", "move_to": "pick_and_place", "nest": "stack", "invert": "flip_upside_down", "flip": "flip_upside_down", "turn_upside_down": "flip_upside_down", "stand_up": "set_upright", "stand_upright": "set_upright", "upright": "set_upright", "inspect": "look_at", "look": "look_at", "search": "look_at", "finish": "done", "none": "done"}
_ROLE_ALIASES = {"target": "object", "item": "object", "pick": "object", "source": "object", "base": "support", "bottom": "support", "onto": "support", "destination": "support", "dest": "support", "bin": "container", "basket": "container", "box": "container", "stand": "holder", "rack": "holder"}
_STOP_RE = re.compile(r"^(?:stop|halt|freeze|abort|停|停一下|停止|别动)[!！。.\s]*$", re.IGNORECASE)
_HOME_RE = re.compile(r"^(?:go\s+home|home|return\s+home|回原点|归位|复位)[!！。.\s]*$", re.IGNORECASE)

MaskFn = Callable[[np.ndarray, list[int]], tuple[np.ndarray | None, float]]


@dataclass
class Decision:
    intent: str
    skill: str = "done"
    target_id: int | None = None
    dest_id: int | None = None
    dest_xy: tuple[float, float] | None = None
    dest_yaw_deg: float | None = None
    reply: str = ""
    reasoning: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    normalized_instruction: str = ""
    subtask: str = ""
    targets: list[dict[str, Any]] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    done: bool = False
    latency_ms: float = 0.0
    tokens: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"intent": self.intent, "skill": self.skill, "target_id": self.target_id, "dest_id": self.dest_id, "dest_xy": list(self.dest_xy) if self.dest_xy is not None else None, "dest_yaw_deg": self.dest_yaw_deg, "reply": self.reply, "reasoning": self.reasoning, "normalized_instruction": self.normalized_instruction, "subtask": self.subtask, "targets": list(self.targets), "params": dict(self.params), "done": bool(self.done), "latency_ms": round(float(self.latency_ms), 1), "tokens": dict(self.tokens)}


def build_system_prompt(skill_specs: Mapping[str, SkillSpec] | None = None) -> str:
    specs = skill_specs or DEFAULT_SKILL_SPECS
    order = [n for n in GENERIC_SKILLS if n in specs] + [n for n in specs if n not in GENERIC_SKILLS]
    skills_block = "\n".join(f"- `{specs[n].name}` (roles: {', '.join(specs[n].roles) or 'none'}): {specs[n].description}" for n in order)
    return f"""You are the unified Language+Vision Agent (LA+VA) for a dual-arm 7-DoF tabletop robot.
Given the live head camera image with Set-of-Mark badges [1], [2], ..., calibrated 3D proposals, robot hand state, and user instruction, output ONE JSON object choosing ONLY the next atomic action.

JSON schema (write "reasoning" first, <=25 words):
{{
  "reasoning": "<=25 words describing live scene state and why this next step is needed",
  "intent": "execute" | "done" | "chat" | "stop",
  "reply": "<concise 1-sentence response in the user's language, defaulting to English>",
  "normalized_instruction": "<concise summary of the FULL end-to-end user goal>",
  "skill": "<one registered skill from AVAILABLE SKILLS>",
  "subtask": "<short description of this single step>",
  "target_id": <int SoM badge id of source object or null>,
  "dest_id": <int SoM badge id of destination support/holder or null>,
  "dest_xy": [<x_m>, <y_m>] or null,
  "dest_yaw_deg": <float degrees -180..180 or null>,
  "targets": [{{"role": "object"|"support"|"container"|"holder"|"slot", "som_id": <int|null>, "box_2d": [<x1>,<y1>,<x2>,<y2>]|null, "name": "<str>", "pose": "upright"|"lying"|"upside_down", "open_container": <bool>}}],
  "params": {{"where": "left"|"right"|"front"|"back"|"center", "relation": "left_of"|"right_of"|"front_of"|"back_of"|"in_place", "rotate_deg": <float>, "hold_only": <bool>, "arm": "left"|"right"|"auto", "query": "<str>"}},
  "done": <true|false>
}}

AVAILABLE SKILLS:
{skills_block}

CORE PLANNING & GROUNDING RULES:
1. Closed-loop visual grounding: Judge task progress strictly from the CURRENT live image and 3D cues. Skip already-satisfied subgoals, and emit `intent="done", skill="done", done=true` only when the entire user goal is visually verified complete.
2. Multi-step preconditions: Execute one atomic skill per step (`done=false`). Move blocking upper objects aside with `place_at` before grasping buried items; stand containers mouth-up with `set_upright` before `insert_upright`; invert vessels mouth-down with `flip_upside_down` before `cover` (or call `cover` directly if already `upside_down`).
3. Mid-execution goal refinement: When an Active task is running and the user adds a preference or order change without cancelling/replacing the overall goal, MERGE the adjustment into `normalized_instruction` and continue until both are complete. If explicitly cancelled/replaced, switch immediately or emit `intent="stop"`.
4. Distinct roles & 3D cues: Assign distinct `som_id`s (and non-overlapping `box_2d` in 0..1000) to source (`object`) and destination (`support`/`holder`). When a hand already holds the source item, ground only the destination. Combine `3D_cue=UPRIGHT/UPSIDE_DOWN/LYING` with RGB.
5. Active inspection & bilingual replies: Use `skill="look_at"` to inspect occluded/off-screen regions; use `intent="chat"` only for pure questions. Reply concisely in the user's language (English by default, Chinese when the user speaks Chinese)."""


UNIFIED_SYSTEM_PROMPT: str = build_system_prompt()
REGROUND_SYSTEM_PROMPT = 'You are a fast single-object visual grounder. Return JSON ONLY: {"found": true|false, "som_id": <int|null>, "box_2d": [<x1>,<y1>,<x2>,<y2>]|null, "confidence": <0.0..1.0>, "reason": "<=12 words>"}. Coordinates are 0..1000. Ignore robot arms.'


def _cap_reasoning(text: Any, max_words: int = REASON_MAX_WORDS) -> str:
    w = str(text or "").strip().split()
    return " ".join(w) if len(w) <= max_words else (" ".join(w[:max_words]) + "...")


def _clean_box_2d(raw_box: Any) -> list[int] | None:
    if raw_box is None: return None
    if isinstance(raw_box, str):
        nums = re.findall(r"-?\d+(?:\.\d+)?", raw_box)
        if len(nums) < 4: return None
        vals = [float(x) for x in nums[:4]]
    elif isinstance(raw_box, (list, tuple, np.ndarray)) and len(raw_box) >= 4:
        try: vals = [float(raw_box[i]) for i in range(4)]
        except (TypeError, ValueError): return None
    else:
        return None
    if not np.isfinite(vals).all() or min(vals) < 0 or max(vals) > 1000 or vals[0] == vals[2] or vals[1] == vals[3]:
        return None
    if all(0.0 <= v <= 1.0 for v in vals) and max(vals) > 0.0:
        vals = [v * 1000.0 for v in vals]
    x1, x2, y1, y2 = min(vals[0], vals[2]), max(vals[0], vals[2]), min(vals[1], vals[3]), max(vals[1], vals[3])
    ix1, iy1 = int(max(0, min(999, round(x1)))), int(max(0, min(999, round(y1))))
    ix2, iy2 = int(max(ix1 + 1, min(1000, round(x2)))), int(max(iy1 + 1, min(1000, round(y2))))
    return [ix1, iy1, ix2, iy2] if (ix2 - ix1) >= 3 and (iy2 - iy1) >= 3 else None


def _get_f(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _prop_map(proposals: Sequence[Any] | None) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for p in proposals or ():
        sid = _get_f(p, "som_id", None)
        if sid is None: sid = _get_f(p, "id", None)
        if sid is not None:
            try: out[int(sid)] = p
            except (TypeError, ValueError): pass
    return out


def _cam_T_cv(cam: Mapping[str, Any] | None) -> np.ndarray | None:
    if not isinstance(cam, Mapping): return None
    for k in ("T_world_cam_cv", "T_cam2world_cv", "T_world_cam"):
        if cam.get(k) is not None:
            try: return np.asarray(cam[k], float).reshape(4, 4)
            except Exception: pass
    if cam.get("extrinsic_matrix") is not None:
        try: return np.asarray(cam["extrinsic_matrix"], float).reshape(4, 4) @ CV2USD
        except Exception: pass
    return None


def _format_cue_3d(pts_xyz: Any, table_z: float | None, T_wc: Any = None) -> tuple[str, str]:
    if pts_xyz is None: return "", ""
    try:
        pts = np.asarray(pts_xyz, float).reshape(-1, 3)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) < 20: return "", ""
        res = classify_vertical_hollow_3d(pts, float(table_z) if table_z is not None else float(np.percentile(pts[:, 2], 1.0)), T_wc=T_wc)
        pose, conf = str(res.get("pose") or ""), float(res.get("confidence", 0.0))
        if conf < 0.55 or pose not in ("upright", "upside_down", "lying"): return "", ""
        tc, bc, rsn = float(res.get("top_width_m", 0.0)) * 100.0, float(res.get("bot_width_m", 0.0)) * 100.0, str(res.get("reason") or "")
        return pose, (f"UPRIGHT(top={tc:.1f}cm,bot={bc:.1f}cm,{rsn})" if pose == "upright" else f"UPSIDE_DOWN(top={tc:.1f}cm,bot={bc:.1f}cm,{rsn})" if pose == "upside_down" else f"LYING({rsn})")
    except Exception:
        return "", ""


def _format_proposals(proposals: Sequence[Any] | None, *, table_z: float | None = None, T_wc: Any = None) -> str:
    if not proposals:
        return "None (no SoM overlays; set som_id=null and provide box_2d in 0..1000)."
    lines = []
    for p in proposals:
        sid = _get_f(p, "som_id", None)
        if sid is None: continue
        parts = [f"[{int(sid)}]"]
        col = _get_f(p, "color_name", "") or _get_f(p, "color", "")
        if col: parts.append(str(col).strip())
        c, h = _get_f(p, "center_xyz", None), _get_f(p, "half_xyz", None)
        if c is not None and len(c) >= 3: parts.append(f"xyz=({float(c[0]):+.2f},{float(c[1]):+.2f},{float(c[2]):.2f})m")
        if h is not None and len(h) >= 3: parts.append(f"size=({200*float(h[0]):.0f}x{200*float(h[1]):.0f}x{200*float(h[2]):.0f})cm")
        b = _get_f(p, "box_1000", None) or _get_f(p, "box_2d", None)
        if b is not None and len(b) == 4: parts.append(f"box=[{int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])}]")
        _, cue = _format_cue_3d(_get_f(p, "points_xyz", None), table_z=table_z, T_wc=T_wc)
        if cue: parts.append(f"3D_cue={cue}")
        lines.append(" ".join(parts))
    return "\n".join(lines) or "None (no SoM overlays)."


def _clean_int_id(val: Any, pmap: dict[int, Any]) -> int | None:
    if val is None: return None
    s = str(val).strip().strip("[]").lower()
    if s in ("", "null", "none"): return None
    try: cand = int(float(s))
    except (TypeError, ValueError): return None
    return None if (pmap and cand not in pmap) else cand


def _largest_depth_blob(pw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if ys.size == 0: return np.zeros((0, 3), float)
    sub, ms = pw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8)
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(ms, connectivity=4)
    if n_lab <= 2:
        pts = sub[ms > 0]
        return np.asarray(pts[np.all(np.isfinite(pts), axis=1)], float).reshape(-1, 3)
    keep = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    kpts = sub[labels == keep]
    kpts = kpts[np.all(np.isfinite(kpts), axis=1)]
    if len(kpts) == 0: return np.zeros((0, 3), float)
    cen, ok = kpts.mean(0), labels == keep
    for cid in range(1, n_lab):
        if cid != keep and int(stats[cid, cv2.CC_STAT_AREA]) > 10:
            pi = sub[labels == cid]
            pi = pi[np.all(np.isfinite(pi), axis=1)]
            if len(pi) > 0 and float(np.linalg.norm(pi.mean(0) - cen)) < 0.03:
                ok |= labels == cid
    pts = sub[ok]
    return np.asarray(pts[np.all(np.isfinite(pts), axis=1)], float).reshape(-1, 3)


def _pts_to_target_3d(pts: np.ndarray, table_z: float, box_2d: list[int] | None, target_dict: Mapping[str, Any], som_id: int | None, source: str, resolve_ms: float, T_wc: Any = None) -> dict[str, Any]:
    aff = Affordance.from_dict(target_dict.get("affordance"))
    if bool(target_dict.get("open_container", False)) and not aff.is_hollow_container:
        aff = Affordance(aff.is_fixed, aff.is_fragile, True, aff.is_asymmetric, aff.compliance)
    geom = extract_object_geometry(pts, float(table_z), T_wc=T_wc, affordance=aff)
    ah = np.maximum(0.5 * (geom.aabb_max - geom.aabb_min), np.array([0.005, 0.005, 0.004]))
    top_z, h_z = float(geom.top_z), max(0.004, float(geom.top_z) - float(table_z))
    h_arr = np.array([float(ah[0]), float(ah[1]), float(0.5 * h_z)], float)
    c_tbl = np.array([float(geom.center[0]), float(geom.center[1]), float(table_z + 0.5 * h_z)], float)
    return {"name": str(target_dict.get("name") or "object"), "role": str(target_dict.get("role") or "object"), "pose": str(target_dict.get("pose") or geom.hollow_pose or "upright"), "open_container": bool(target_dict.get("open_container", geom.is_hollow)), "affordance": geom.affordance.to_dict(), "geometry": geom, "som_id": som_id, "box_2d": box_2d, "center": c_tbl.tolist(), "half": h_arr.tolist(), "center_xyz": c_tbl, "half_xyz": h_arr, "top_z": top_z, "yaw_deg": float(geom.obb_yaw_deg), "hollow": bool(geom.is_hollow), "round": bool(geom.is_round), "n": int(geom.n_points), "points_xyz": np.asarray(pts, float), "source": source, "resolve_ms": round(float(resolve_ms), 2)}


def resolve_target_3d(obs: dict[str, Any] | None, target_dict: Mapping[str, Any], proposals: Sequence[Any] | None = None, *, table_z: float = DEFAULT_TABLE_Z, cam_name: str = "cam_head", mask_fn: MaskFn | None = None) -> dict[str, Any] | None:
    """Resolve a target dict to calibrated 3D geometry (SoM fast path, pluggable `mask_fn`, box depth, or thin ray-plane)."""
    t0 = time.perf_counter()
    pmap = _prop_map(proposals)
    som_id = _clean_int_id(target_dict.get("som_id"), pmap)
    tz = float(table_z)
    cam = (obs.get("vision") or {}).get(cam_name) if isinstance(obs, dict) else None
    if cam is None and isinstance(obs, dict) and ("depth" in obs or "color" in obs or "rgb" in obs):
        cam = obs
    T_wc = _cam_T_cv(cam)

    if som_id is not None and som_id in pmap:
        prop = pmap[som_id]
        pts, b2 = _get_f(prop, "points_xyz", None), _clean_box_2d(target_dict.get("box_2d")) or _clean_box_2d(_get_f(prop, "box_1000"))
        if pts is not None and len(np.asarray(pts).reshape(-1, 3)) >= 12:
            return _pts_to_target_3d(np.asarray(pts, float).reshape(-1, 3), tz, b2, target_dict, som_id, "som", (time.perf_counter() - t0) * 1000.0, T_wc)
        c_xyz, h_xyz = _get_f(prop, "center_xyz", None), _get_f(prop, "half_xyz", None)
        if c_xyz is not None and h_xyz is not None:
            ca, ha = np.asarray(c_xyz, float).reshape(3), np.asarray(h_xyz, float).reshape(3)
            return {"name": str(target_dict.get("name") or "object"), "role": str(target_dict.get("role") or "object"), "pose": str(target_dict.get("pose") or "upright"), "open_container": bool(target_dict.get("open_container", False)), "som_id": som_id, "box_2d": b2, "center": ca.tolist(), "half": ha.tolist(), "center_xyz": ca, "half_xyz": ha, "top_z": float(ca[2] + ha[2]), "yaw_deg": 0.0, "points_xyz": np.zeros((0, 3)), "source": "som_box", "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    box_2d = _clean_box_2d(target_dict.get("box_2d"))
    if box_2d is None or not isinstance(cam, Mapping) or "depth" not in cam:
        return None
    pw = np.asarray(backproject_cam(dict(cam)), float)
    H, W = pw.shape[:2]
    z_ok = np.isfinite(pw[..., 2]) & (pw[..., 2] > tz + 0.004) & (pw[..., 2] < tz + 0.45)
    dep_raw = np.asarray(cam["depth"])
    if dep_raw.ndim == 3 and dep_raw.shape[-1] == 1: dep_raw = dep_raw[..., 0]
    if dep_raw.shape[:2] != (H, W): dep_raw = cv2.resize(dep_raw, (W, H), interpolation=cv2.INTER_NEAREST)
    depth_m = dep_raw.astype(float) * 0.001 if dep_raw.dtype == np.uint16 else dep_raw.astype(float)
    rgb = cam.get("color") if cam.get("color") is not None else cam.get("rgb")
    mask_2d, source = None, "box_depth"
    if mask_fn is not None and rgb is not None:
        try:
            m_out, score = mask_fn(np.asarray(rgb, np.uint8), box_2d)
            if m_out is not None and float(score) > 0.0 and int(np.count_nonzero(m_out)) >= 12:
                mb = np.asarray(m_out, bool)
                mask_2d = (cv2.resize(mb.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0) if mb.shape != (H, W) else mb
                source = "mask_fn"
        except Exception:
            pass
    if mask_2d is None:
        mask_2d = np.zeros((H, W), bool)
        mask_2d[int(max(0, round(box_2d[1] / 1000.0 * H))) : int(min(H, round(box_2d[3] / 1000.0 * H))), int(max(0, round(box_2d[0] / 1000.0 * W))) : int(min(W, round(box_2d[2] / 1000.0 * W)))] = True

    pts_out = _largest_depth_blob(pw, mask_2d & z_ok)
    if len(pts_out) < 12 or (float(np.percentile(pts_out[:, 2], 95)) - tz) < 0.015:
        K_mat = cam.get("intrinsic_matrix") if cam.get("intrinsic_matrix") is not None else cam.get("K")
        if K_mat is not None and T_wc is not None:
            thin = estimate_thin_object_on_table(mask_2d, depth_m, K_mat, T_wc, tz)
            if thin.get("ok") and thin.get("triggered") and len(thin["points_xyz"]) >= 4:
                ca = np.asarray(thin["center_xyz"], float).reshape(3)
                ha = np.array([max(0.005, 0.5 * float(thin["length_m"])), max(0.005, 0.5 * float(thin["width_m"])), max(0.004, 0.5 * float(thin["height_m"]))], float)
                return {"name": str(target_dict.get("name") or "object"), "role": str(target_dict.get("role") or "object"), "pose": "lying", "open_container": False, "som_id": som_id, "box_2d": box_2d, "center": ca.tolist(), "half": ha.tolist(), "center_xyz": ca, "half_xyz": ha, "top_z": float(tz + float(thin["height_m"])), "yaw_deg": float(thin["yaw_deg"]), "thin_ray_plane": True, "n": int(len(thin["points_xyz"])), "points_xyz": np.asarray(thin["points_xyz"], float), "source": "thin_ray_plane", "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    return None if len(pts_out) < 12 else _pts_to_target_3d(pts_out, tz, box_2d, target_dict, som_id, source, (time.perf_counter() - t0) * 1000.0, T_wc)


class UnifiedVLMPlanner:
    """Single-call multimodal LA+VA planner backed by `OpenAIVLMClient` & structural `OutputGate`."""

    def __init__(self, client: OpenAIVLMClient | None = None, skill_specs: Mapping[str, Any] | None = None, *, gate: OutputGate | None = None, ledger: TaskLedger | None = None, mask_fn: MaskFn | None = None, max_tokens: int = 380, jpeg_quality: int = JPEG_QUALITY, enable_gate: bool = True, enable_self_correct: bool = True) -> None:
        self.client = client if client is not None else OpenAIVLMClient(max_tokens=max_tokens)
        self.gate = gate if gate is not None else OutputGate(skill_specs=skill_specs)
        self.ledger = ledger if ledger is not None else TaskLedger()
        self.mask_fn, self.max_tokens, self.jpeg_quality = mask_fn, int(max_tokens), int(jpeg_quality)
        self.enable_gate, self.enable_self_correct = bool(enable_gate), bool(enable_self_correct)
        self.system_prompt = build_system_prompt(self.gate.skill_specs)
        self._lock = threading.Lock()
        self.stats: dict[str, Any] = {"calls": 0, "reground_calls": 0, "local_shortcuts": 0, "self_corrections": 0, "last_latency_ms": 0.0}

    def reset_task(self, instruction: str = "", task_id: str = "", *, clear_prerequisites: bool = True) -> None:
        self.ledger.reset(instruction=instruction, task_id=task_id, clear_prerequisites=clear_prerequisites)

    def close(self) -> None:
        self.client.close()

    def _match_local_shortcut(self, utterance: str) -> Decision | None:
        utt = str(utterance or "").strip()
        if not utt: return None
        is_cn = bool(re.search(r"[\u4e00-\u9fff]", utt))
        if _STOP_RE.match(utt):
            return Decision("stop", "done", reply="已停止运动。" if is_cn else "Stopped.", reasoning="Direct stop command matched locally.", normalized_instruction="Stop immediately.", subtask="Stop motion.", raw={"local_shortcut": True, "intent": "stop"})
        if _HOME_RE.match(utt):
            return Decision("home", "done", reply="正在返回初始位置。" if is_cn else "Returning arms home.", reasoning="Direct home command matched locally.", normalized_instruction="Return arms home.", subtask="Return arms home.", raw={"local_shortcut": True, "intent": "home"})
        return None

    def parse_decision(self, raw: Mapping[str, Any], proposals: Sequence[Any] | None = None, *, utterance: str = "", hands_holding: bool = False, latency_ms: float = 0.0, tokens: dict[str, Any] | None = None) -> Decision:
        raw_d = dict(raw) if isinstance(raw, Mapping) else {}
        pmap = _prop_map(proposals)
        intent = _INTENT_ALIASES.get(str(raw_d.get("intent") or "").strip().lower().replace("-", "_").replace(" ", "_"), str(raw_d.get("intent") or "").strip().lower().replace("-", "_").replace(" ", "_"))
        if intent not in ALLOWED_INTENTS: intent = "chat"
        done_raw = raw_d.get("done", False)
        done_flag = (done_raw if isinstance(done_raw, bool) else str(done_raw).strip().lower() == "true") or (intent in ("done", "chat"))
        sk_raw = str(raw_d.get("skill") or "").strip().lower().replace("-", "_").replace(" ", "_")
        skill = "done" if (intent in ("stop", "home", "done", "chat") or done_flag) else _SKILL_ALIASES.get(sk_raw, sk_raw)

        targets: list[dict[str, Any]] = []
        if isinstance(raw_d.get("targets"), list):
            for item in raw_d["targets"]:
                if not isinstance(item, Mapping): continue
                role = _ROLE_ALIASES.get(str(item.get("role") or "object").strip().lower().replace("-", "_"), str(item.get("role") or "object").strip().lower().replace("-", "_"))
                if role not in ALLOWED_ROLES: continue
                sid = _clean_int_id(item.get("som_id", item.get("id")), pmap)
                b2 = _clean_box_2d(item.get("box_2d", item.get("box"))) or (_clean_box_2d(_get_f(pmap[sid], "box_1000")) if sid in pmap else None)
                pose = str(item.get("pose") or "upright").strip().lower().replace("-", "_")
                targets.append({"role": role, "som_id": sid, "box_2d": b2, "name": str(item.get("name") or "object").strip()[:80], "pose": pose if pose in ALLOWED_POSES else "upright", "open_container": bool(item.get("open_container", False))})

        target_id = _clean_int_id(raw_d.get("target_id"), pmap)
        dest_id = _clean_int_id(raw_d.get("dest_id"), pmap)
        if target_id is None:
            target_id = next((int(t["som_id"]) for t in targets if t["role"] == "object" and t["som_id"] is not None), None)
        elif intent == "execute" and not any(t["role"] == "object" for t in targets):
            targets.insert(0, {"role": "object", "som_id": target_id, "box_2d": _clean_box_2d(_get_f(pmap[target_id], "box_1000")) if target_id in pmap else None, "name": "object", "pose": "upright", "open_container": False})
        if dest_id is None:
            dest_id = next((int(t["som_id"]) for t in targets if t["role"] in ("support", "container", "holder", "slot") and t["som_id"] is not None), None)
        elif intent == "execute" and not any(t["role"] in ("support", "container", "holder", "slot") for t in targets):
            dr = "holder" if skill == "insert_upright" else "support"
            targets.append({"role": dr, "som_id": dest_id, "box_2d": _clean_box_2d(_get_f(pmap[dest_id], "box_1000")) if dest_id in pmap else None, "name": dr, "pose": "upright", "open_container": dr in ("holder", "container")})

        if hands_holding and intent == "execute" and skill in ("pick_and_place", "stack", "cover", "insert_upright", "place_at"):
            dt = [t for t in targets if t["role"] in ("support", "container", "holder", "slot")]
            if dt: targets = [dt[0]]
        if intent in ("stop", "home", "done", "chat"):
            targets, target_id, dest_id = [], None, None

        raw_params = raw_d.get("params") if isinstance(raw_d.get("params"), Mapping) else {}
        dest_xy = None
        raw_dxy = raw_d.get("dest_xy", raw_params.get("dest_xy"))
        if isinstance(raw_dxy, (list, tuple, np.ndarray)) and len(raw_dxy) >= 2:
            try:
                fx, fy = float(raw_dxy[0]), float(raw_dxy[1])
                if np.isfinite(fx) and np.isfinite(fy): dest_xy = (round(fx, 4), round(fy, 4))
            except (TypeError, ValueError): pass

        params: dict[str, Any] = {}
        if isinstance(raw_params.get("where"), str) and raw_params["where"].strip().lower() in ALLOWED_WHERE:
            w = raw_params["where"].strip().lower()
            params["where"] = "middle" if w == "center" else w
        if isinstance(raw_params.get("relation"), str) and raw_params["relation"].strip().lower().replace("-", "_") in ALLOWED_RELATIONS:
            params["relation"] = raw_params["relation"].strip().lower().replace("-", "_")
        if raw_params.get("hold_only") is True: params["hold_only"] = True
        if isinstance(raw_params.get("arm"), str) and raw_params["arm"].strip().lower() in ("left", "right", "auto"):
            params["arm"] = raw_params["arm"].strip().lower()
        if isinstance(raw_params.get("query"), str) and raw_params["query"].strip():
            params["query"] = raw_params["query"].strip()[:80]

        dest_yaw_deg = None
        raw_yaw = raw_d.get("dest_yaw_deg", raw_params.get("dest_yaw_deg", raw_params.get("rotate_deg")))
        if raw_yaw is not None and not isinstance(raw_yaw, bool):
            try:
                yf = float(raw_yaw)
                if np.isfinite(yf):
                    yf = ((yf + 180.0) % 360.0) - 180.0
                    dest_yaw_deg = round(yf, 1)
                    params["rotate_deg"] = dest_yaw_deg
            except (TypeError, ValueError): pass

        return Decision(intent, skill, target_id, dest_id, dest_xy, dest_yaw_deg, re.sub(r"\s+", " ", str(raw_d.get("reply") or "").strip()), _cap_reasoning(raw_d.get("reasoning")), raw_d, str(raw_d.get("normalized_instruction") or utterance or "").strip(), str(raw_d.get("subtask") or skill).strip()[:180], targets, params, done_flag, round(float(latency_ms), 1), dict(tokens or {}))

    def plan(self, utterance: str, snapshot: Any, *, hands: dict[str, Any] | str | None = None, active_task: str = "", history_summary: str = "", extra_context: str = "", table_z: float | None = None, T_wc: Any = None, wrist_rgb: dict[str, np.ndarray | bytes] | None = None, allow_local_shortcut: bool = True) -> Decision:
        utt = str(utterance or "").strip()
        if allow_local_shortcut:
            sc = self._match_local_shortcut(utt)
            if sc is not None:
                with self._lock: self.stats["local_shortcuts"] += 1
                return sc

        if isinstance(snapshot, SceneStateContract):
            img_in, proposals, tz_eff, wrist_map = snapshot.head_rgb, list(snapshot.objects), float(table_z if table_z is not None else snapshot.local_table_z), {**snapshot.wrist_rgb, **(wrist_rgb or {})}
        elif isinstance(snapshot, np.ndarray):
            img_in, proposals, tz_eff, wrist_map = snapshot, [], float(table_z if table_z is not None else DEFAULT_TABLE_Z), dict(wrist_rgb or {})
        elif isinstance(snapshot, Mapping):
            img_in = snapshot.get("som_rgb") if snapshot.get("som_rgb") is not None else snapshot.get("rgb")
            proposals = list(snapshot.get("proposals") or [])
            tz_eff = float(table_z if table_z is not None else snapshot.get("table_z", DEFAULT_TABLE_Z))
            T_wc = T_wc if T_wc is not None else _cam_T_cv(snapshot)
            wrist_map = dict(wrist_rgb or {})
        else:
            img_in = getattr(snapshot, "som_rgb", None)
            if img_in is None: img_in = getattr(snapshot, "rgb", None)
            proposals = list(getattr(snapshot, "proposals", None) or [])
            tz_eff = float(table_z if table_z is not None else getattr(snapshot, "table_z", DEFAULT_TABLE_Z))
            if T_wc is None:
                T_wc = getattr(snapshot, "T_world_cam_cv", None)
                if T_wc is None:
                    T_wc = getattr(snapshot, "cam_origin_world", None)
            wrist_map = dict(wrist_rgb or {})
        if img_in is None:
            raise ValueError("snapshot must provide som_rgb or rgb image")

        hands_str = ", ".join(f"{k}={v}" for k, v in hands.items()) if isinstance(hands, Mapping) else (str(hands) if hands else "left=empty, right=empty")
        hands_holding = "holding" in hands_str.lower()
        ulines = [f"User command: {utt}", f"Robot hands: {hands_str}"]
        if active_task: ulines.append(f"Active task: {active_task}")
        if self.ledger.steps: ulines.append(f"Task ledger: {self.ledger.summary_text()}")
        if history_summary: ulines.append(f"History: {history_summary}")
        if extra_context: ulines.append(f"Context: {str(extra_context).strip()[:1000]}")
        ulines += ["SoM proposals:", _format_proposals(proposals, table_z=tz_eff, T_wc=T_wc)]

        parts: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(ulines)}, {"type": "image_url", "image_url": {"url": image_to_data_uri(encode_rgb_jpeg(img_in, quality=self.jpeg_quality))}}]
        for wn, wi in wrist_map.items():
            if wi is not None:
                parts += [{"type": "text", "text": f"Wrist camera ({wn}):"}, {"type": "image_url", "image_url": {"url": image_to_data_uri(encode_rgb_jpeg(wi, quality=self.jpeg_quality))}}]

        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": parts}]
        t0 = time.perf_counter()
        with self._lock: self.stats["calls"] += 1
        resp = self.client.chat_json(messages, max_tokens=self.max_tokens, temperature=0.0, response_format_json=True)
        raw_out, tokens = dict(resp.parsed), dict(resp.tokens)
        dec = self.parse_decision(raw_out, proposals, utterance=utt, hands_holding=hands_holding, latency_ms=resp.latency_ms, tokens=tokens)

        if self.enable_gate:
            gres = self.gate.check(dec, ledger=self.ledger, hands_holding=hands_holding)
            if not gres.ok and self.enable_self_correct:
                raw_out, gres, cresp = self.gate.self_correct(self.client, messages, raw_out, gres, max_tokens=self.max_tokens, parse_fn=lambda d: self.parse_decision(d, proposals, utterance=utt, hands_holding=hands_holding), check_kwargs={"ledger": self.ledger, "hands_holding": hands_holding})
                with self._lock: self.stats["self_corrections"] += 1
                if cresp is not None: tokens = dict(cresp.tokens)
                dec = self.parse_decision(raw_out, proposals, utterance=utt, hands_holding=hands_holding, latency_ms=(time.perf_counter() - t0) * 1000.0, tokens=tokens)
            dec.raw["_gate"] = gres.to_dict()
            if not gres.ok and dec.intent == "execute":
                dec = Decision("chat", "done", reply="Could not validate action targets; please clarify your instruction.", reasoning=f"gate_rejected: {'; '.join(gres.codes())}", raw={**dec.raw, "_rejected": True}, normalized_instruction=dec.normalized_instruction, subtask="proposal_rejected", done=True, latency_ms=(time.perf_counter() - t0) * 1000.0, tokens=tokens)

        dec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        with self._lock: self.stats["last_latency_ms"] = dec.latency_ms
        return dec

    plan_and_ground = plan
    decide = plan

    def resolve_target_3d(self, obs: dict[str, Any] | None, target_dict: Mapping[str, Any], proposals: Sequence[Any] | None = None, *, table_z: float = DEFAULT_TABLE_Z, cam_name: str = "cam_head", mask_fn: MaskFn | None = None) -> dict[str, Any] | None:
        return resolve_target_3d(obs=obs, target_dict=target_dict, proposals=proposals, table_z=table_z, cam_name=cam_name, mask_fn=mask_fn if mask_fn is not None else self.mask_fn)

    def reground_single_object(self, rgb: np.ndarray | bytes, proposals: Sequence[Any] | None, object_desc: str, *, table_z: float | None = None, T_wc: Any = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        pmap = _prop_map(proposals)
        with self._lock: self.stats["reground_calls"] += 1
        messages = [{"role": "system", "content": REGROUND_SYSTEM_PROMPT}, {"role": "user", "content": [{"type": "text", "text": f"Find object: {object_desc}\nSoM proposals:\n" + _format_proposals(proposals, table_z=table_z, T_wc=T_wc)}, {"type": "image_url", "image_url": {"url": image_to_data_uri(encode_rgb_jpeg(rgb, quality=self.jpeg_quality))}}]}]
        resp = self.client.chat_json(messages, max_tokens=120, temperature=0.0, response_format_json=True)
        raw = dict(resp.parsed)
        found = raw.get("found") is True or str(raw.get("found")).strip().lower() == "true"
        sid = _clean_int_id(raw.get("som_id"), pmap) if found else None
        b2 = _clean_box_2d(raw.get("box_2d", raw.get("box"))) if found else None
        c_xyz, h_xyz = None, None
        if sid is not None and sid in pmap:
            prop = pmap[sid]
            b2 = b2 or _clean_box_2d(_get_f(prop, "box_1000"))
            c, h = _get_f(prop, "center_xyz"), _get_f(prop, "half_xyz")
            if c is not None: c_xyz = np.asarray(c, float).reshape(3)
            if h is not None: h_xyz = np.asarray(h, float).reshape(3)
        try: conf = max(0.0, min(1.0, float(raw.get("confidence", 0.8 if found else 0.0))))
        except (TypeError, ValueError): conf = 0.8 if found else 0.0
        return {"found": bool(found and (sid is not None or b2 is not None)), "som_id": sid, "box_2d": b2, "center_xyz": c_xyz, "half_xyz": h_xyz, "confidence": conf, "reason": _cap_reasoning(raw.get("reason"), 15), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), "tokens": dict(resp.tokens), "raw": raw}


__all__ = [
    "ALLOWED_INTENTS", "ALLOWED_POSES", "ALLOWED_RELATIONS", "ALLOWED_ROLES",
    "ALLOWED_WHERE", "DEFAULT_TABLE_Z", "Decision", "GENERIC_SKILLS", "MaskFn",
    "REGROUND_SYSTEM_PROMPT", "UNIFIED_SYSTEM_PROMPT", "UnifiedVLMPlanner",
    "build_system_prompt", "resolve_target_3d",
]
