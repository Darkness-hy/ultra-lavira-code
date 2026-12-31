"""Generic geometry-driven bimanual manipulation skills for Tianji Marvin Pro."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from ultra_lavira_marvin.hw import ARMS, Chain, DlsIK, SafetyLayer, tool_R, wrist_coupled_deg
from ultra_lavira_marvin.perception import (
    Affordance, Proposal, SceneSnapshot, SoMTracker, TrackTarget, VoxelGeom, WorkspaceConfig,
    classify_vertical_hollow_3d, estimate_thin_object_on_table, extract_object_geometry, select_grasp_slice,
)
from ultra_lavira_marvin.planning import (
    CollisionWorldManager, ForceProfile, PROFILE_COMPLIANT, PROFILE_INSERTION, VerticalLowerResult,
    execute_compliant_vertical_lower, resample_trajectory, select_force_profile, solve_vertical_dls_chain,
)
from ultra_lavira_marvin.runtime.preempt import NullTelemetryHooks, PreemptOutcome, PreemptReason, PreemptToken
from ultra_lavira_marvin.vlm.unified_vlm import resolve_target_3d


@dataclass
class SkillContext:
    """Shared execution context passed into `ManipSkillExecutor`."""

    env: Any
    preempt: PreemptToken = field(default_factory=PreemptToken)
    hooks: NullTelemetryHooks = field(default_factory=NullTelemetryHooks)
    tracker: SoMTracker | None = None
    ik_solver: Any = None
    collision_world: CollisionWorldManager | None = None
    workspace: WorkspaceConfig | None = None
    robot_hands: dict[str, str] = field(default_factory=lambda: {"left": "empty", "right": "empty"})
    held_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    wrist_memory: dict[str, dict[str, Any]] = field(default_factory=dict)
    locked_arms: tuple[str, ...] = ()
    latest_obs_fn: Callable[[], dict[str, Any] | None] | None = None
    latest_snapshot_fn: Callable[[], SceneSnapshot | None] | None = None
    set_active_target_fn: Callable[[TrackTarget | None], None] | None = None
    emit_event_fn: Callable[[str, str, dict[str, Any] | None], None] | None = None
    reground_fn: Callable[[np.ndarray, Sequence[Any], str], dict[str, Any]] | None = None
    step_sleep_s: float = 0.0
    max_retargets: int = 4

    def __post_init__(self) -> None:
        tz = float(getattr(self.env, "table_z", 0.766))
        if self.workspace is None:
            self.workspace = WorkspaceConfig(table_z=tz)
        if self.collision_world is None:
            self.collision_world = CollisionWorldManager(self.ik_solver, table_z=tz)


@dataclass
class SkillResult:
    ok: bool
    status: str
    skill: str
    arm: str | None = None
    reason: str = ""
    preempt_reason: PreemptReason = PreemptReason.NONE
    relayed: bool = False
    retargets: int = 0
    hand_holds: int = 0
    details: dict[str, Any] = field(default_factory=dict)


def _tool_yaw_deg(R: np.ndarray) -> float:
    return float(np.degrees(math.atan2(-float(R[0, 1]), float(R[1, 1]))))


def _normalize_obj_dict(obj: Mapping[str, Any] | Proposal | None, table_z: float) -> dict[str, Any] | None:
    if obj is None:
        return None
    if isinstance(obj, Proposal):
        return {
            "id": f"som_{obj.som_id}", "som_id": int(obj.som_id),
            "name": f"{obj.color_name} object".strip() if obj.color_name else f"object_{obj.som_id}",
            "center": np.asarray(obj.center_xyz, dtype=np.float64).reshape(3).copy(),
            "half": np.asarray(obj.half_xyz, dtype=np.float64).reshape(3).copy(),
            "top_z": float(obj.top_z), "box_2d": list(obj.box_1000),
            "points_xyz": obj.points_xyz, "hsv_hist": obj.hsv_hist, "color_name": obj.color_name, "pose": "upright",
        }
    d = dict(obj)
    c_raw = d.get("center") if d.get("center") is not None else d.get("center_xyz", d.get("xyz"))
    if c_raw is None:
        return None
    c = np.asarray(c_raw, dtype=np.float64).reshape(3)
    h = np.asarray(d.get("half") if d.get("half") is not None else d.get("half_xyz", [0.028, 0.028, 0.028]), dtype=np.float64).reshape(3)
    d["center"], d["half"] = c, h
    d["top_z"] = max(float(d.get("top_z", float(c[2] + h[2]))), float(table_z) + 0.005)
    d.setdefault("id", f"som_{d['som_id']}" if d.get("som_id") is not None else str(d.get("name") or "object"))
    d.setdefault("name", str(d["id"]))
    return d


def _align_axis_rotations(local_axis: Sequence[float], world_axis: Sequence[float], *, n_yaws: int = 6, tilt_degs: Sequence[float] = (0.0, 12.0)) -> list[np.ndarray]:
    u = np.asarray(local_axis, dtype=np.float64).reshape(3)
    u /= max(float(np.linalg.norm(u)), 1e-9)
    w0 = np.asarray(world_axis, dtype=np.float64).reshape(3)
    w0 /= max(float(np.linalg.norm(w0)), 1e-9)
    out: list[np.ndarray] = []
    ny = max(1, int(n_yaws))
    for tilt in tilt_degs:
        w = Ro.from_euler("y", float(tilt), degrees=True).as_matrix() @ w0
        w /= max(float(np.linalg.norm(w)), 1e-9)
        dot = float(np.clip(float(u @ w), -1.0, 1.0))
        if dot > 1.0 - 1e-7:
            R0 = np.eye(3, dtype=np.float64)
        elif dot < -1.0 + 1e-7:
            ax = np.cross(u, np.array([1.0, 0.0, 0.0]) if abs(float(u[0])) < 0.9 else np.array([0.0, 1.0, 0.0]))
            R0 = Ro.from_rotvec((ax / max(float(np.linalg.norm(ax)), 1e-9)) * math.pi).as_matrix()
        else:
            ax = np.cross(u, w)
            R0 = Ro.from_rotvec((ax / max(float(np.linalg.norm(ax)), 1e-9)) * math.acos(dot)).as_matrix()
        for k in range(ny):
            out.append(Ro.from_euler("z", 360.0 * k / ny, degrees=True).as_matrix() @ R0)
    return out


class ManipSkillExecutor:
    """Geometry-driven bimanual manipulation skill executor."""

    def __init__(self, ctx: SkillContext) -> None:
        self.ctx, self.env, self.spec = ctx, ctx.env, ctx.env.spec
        self.chain: Chain = getattr(self.env, "chain", None) or Chain(self.spec)
        self.table_z = float(getattr(self.env, "table_z", self.spec.table_z))
        self.safety: SafetyLayer = getattr(self.env, "safety", None) or SafetyLayer(self.spec, table_z=self.table_z)
        self.max_grip_w = float(2.0 * getattr(self.spec, "grip_half_max_hw", 0.036))
        self._cpu_ik = DlsIK(self.spec, n_random=2)
        self._hand_hold_count = 0

    def _emit(self, event_type: str, message: str, extra: dict[str, Any] | None = None) -> None:
        self.ctx.hooks.on_event(event_type, {"message": message, **(extra or {})})
        if callable(self.ctx.emit_event_fn):
            try:
                self.ctx.emit_event_fn(event_type, message, extra)
            except Exception:
                pass

    def _read_q(self, arm: str) -> np.ndarray:
        q = self.env.read_q(arm) if hasattr(self.env, "read_q") else self.env.arms[arm].read_q()
        return np.asarray(q, dtype=np.float64).reshape(7)

    def _tcp_pose(self, arm: str, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        pos, R = self.chain.tcp_pose(arm, self._read_q(arm) if q is None else np.asarray(q, dtype=np.float64).reshape(7))
        return np.asarray(pos, dtype=np.float64).reshape(3), np.asarray(R, dtype=np.float64).reshape(3, 3)

    def _is_holding(self, arm: str) -> bool:
        return str(self.ctx.robot_hands.get(arm, "empty")).startswith("holding")

    def _holding_arm(self) -> str | None:
        return next((a for a in ARMS if self._is_holding(a)), None)

    def _other_arm(self, arm: str) -> str:
        return "right" if arm == "left" else "left"

    def _available_arms(self) -> list[str]:
        locked = set(self.ctx.locked_arms) | set(getattr(self.env, "locked", ()))
        return [a for a in ARMS if a not in locked]

    def _choose_arm(self, src_xy: Sequence[float], dest_xy: Sequence[float] | None = None) -> str:
        avail = self._available_arms()
        if not avail:
            return "left"
        assert self.ctx.workspace is not None
        c = self.ctx.workspace.choose_arm(src_xy, dest_xy, locked_arms=tuple(a for a in ARMS if a not in avail))
        return c if c in avail else avail[0]

    def _needs_relay(self, arm: str, dest_xy: Sequence[float]) -> bool:
        other = self._other_arm(arm)
        if other not in self._available_arms() or self._is_holding(other):
            return False
        ws = self.ctx.workspace
        assert ws is not None
        thr, x = float(ws.side_overlap_m) + 0.06, float(dest_xy[0])
        return (arm == "left" and x > float(ws.side_split_x) + thr) or (arm == "right" and x < float(ws.side_split_x) - thr)

    def _check_preempt(self, *, allow_retarget: bool = False) -> PreemptOutcome | None:
        tok = self.ctx.preempt
        if tok.is_hand_hold():
            self._hand_hold_count += 1
            self._emit("hand_hold", "Motion paused for human hand in workspace.")
            after = tok.wait_while_hand_hold(poll_s=0.015)
            if after == PreemptReason.NONE:
                self._emit("hand_clear", "Human hand cleared; resuming motion.")
            else:
                r = after
                if r != PreemptReason.RETARGET or allow_retarget:
                    return PreemptOutcome(r.value if r != PreemptReason.STEER else "steered", r.value, preempt_reason=r)
        r = tok.check(include_hand_hold=False)
        if r == PreemptReason.STOP:
            return PreemptOutcome("stopped", tok.stop_reason or "stop", preempt_reason=PreemptReason.STOP)
        if r == PreemptReason.HOME:
            return PreemptOutcome("home", "home_requested", preempt_reason=PreemptReason.HOME)
        if r == PreemptReason.STEER:
            return PreemptOutcome("steered", "steer_requested", preempt_reason=PreemptReason.STEER)
        if r == PreemptReason.RETARGET and allow_retarget:
            return PreemptOutcome("retarget", "target_moved", preempt_reason=PreemptReason.RETARGET)
        if hasattr(self.env, "is_stopped") and self.env.is_stopped():
            return PreemptOutcome("stopped", "env_stopped", preempt_reason=PreemptReason.STOP)
        return None

    def _safe_z(self, z: float) -> float:
        return max(float(z), float(getattr(self.spec, "min_tcp_z", self.table_z + 0.017)))

    def _carry_z(self, obj_h: float = 0.06, sup_z: float | None = None) -> float:
        margin = float(self.ctx.workspace.carry_z_margin_m) if self.ctx.workspace is not None else 0.10
        base = max(self.table_z, float(sup_z) if sup_z is not None else self.table_z)
        return float(np.clip(base + max(0.05, obj_h) + margin, self.table_z + 0.14, self.table_z + 0.34))

    def _filter_q(self, arm: str, q_cmd: np.ndarray, q_cur: np.ndarray) -> np.ndarray:
        qs = self.safety.filter(arm, q_cmd, q_cur)
        qs = qs[0] if isinstance(qs, tuple) else qs
        return np.asarray(qs[arm] if isinstance(qs, dict) else qs, dtype=np.float64).reshape(7)

    # ------------------------------------------------------------------ IK & Trajectory
    def _solve_single_ik(self, arm: str, tcp_pos: np.ndarray, R_tgt: np.ndarray, q_seed: np.ndarray, *, slow_fb: bool = False) -> np.ndarray | None:
        pos = np.asarray(tcp_pos, dtype=np.float64).reshape(3).copy()
        pos[2] = self._safe_z(pos[2])
        R = np.asarray(R_tgt, dtype=np.float64).reshape(3, 3)
        seed = np.asarray(q_seed, dtype=np.float64).reshape(7)
        T_v6 = self.chain.tcp_to_vlink6(pos, R)
        q_c = None

        if self.ctx.ik_solver is not None and getattr(self.ctx.ik_solver, "available", True):
            try:
                q_c = self.ctx.ik_solver.solve_tcp(arm, pos, R, seed) if hasattr(self.ctx.ik_solver, "solve_tcp") else self.ctx.ik_solver.solve(arm, T_v6, seed)
            except Exception:
                q_c = None
        if q_c is None:
            try:
                qd, err = self.chain.dls_ik(arm, pos, R, seed, iters=65, tol_p=0.003, tol_r=0.03, seeds=1)
                if qd is not None and err < 0.03:
                    q_c = qd
            except Exception:
                q_c = None
        if q_c is None and slow_fb:
            try:
                q_c = self._cpu_ik.solve(arm, T_v6, seed)
            except Exception:
                q_c = None
        if q_c is None:
            return None
        qa = np.asarray(q_c, dtype=np.float64).reshape(7)
        if not np.all(np.isfinite(qa)) or wrist_coupled_deg(qa) > 107.0:
            return None
        if not self.chain.in_limits(qa, margin=float(getattr(self.spec, "ik_margin", np.radians(4.0)))):
            return None
        return qa if self.safety.check_pose(arm, qa)[0] else None

    def _solve_topdown_ik(
        self, arm: str, tcp_pos: Sequence[float], *, yaw_deg: float = 0.0, q_seed: np.ndarray | None = None,
        exact_yaw: bool = False, pitches: Sequence[float] = (84.0, 76.0, 68.0),
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        pos = np.asarray(tcp_pos, dtype=np.float64).reshape(3).copy()
        pos[2] = self._safe_z(pos[2])
        q_ref = self._read_q(arm) if q_seed is None else np.asarray(q_seed, dtype=np.float64).reshape(7)
        seeds = [q_ref]
        qh = (getattr(self.spec, "q_home_default", None) or {}).get(arm)
        if qh is not None and float(np.max(np.abs(np.asarray(qh) - q_ref))) > 0.15:
            seeds.append(np.asarray(qh, dtype=np.float64).reshape(7))
        yaws = [float(yaw_deg)] if exact_yaw else [-90.0, float(yaw_deg), 180.0, 0.0, 90.0]
        for p in pitches:
            for y in yaws:
                Rt = tool_R(float(p), y)
                for s in seeds:
                    qs = self._solve_single_ik(arm, pos, Rt, s, slow_fb=False)
                    if qs is not None:
                        return qs, Rt
        R_fb = tool_R(float(pitches[0]), yaws[0])
        q_fb = self._solve_single_ik(arm, pos, R_fb, seeds[0], slow_fb=True)
        return (q_fb, R_fb) if q_fb is not None else (None, None)

    def _solve_best_rot_ik(self, arm: str, tcp_pos: Sequence[float], rots: Sequence[np.ndarray], *, q_seed: np.ndarray | None = None) -> tuple[np.ndarray | None, np.ndarray | None]:
        pos = np.asarray(tcp_pos, dtype=np.float64).reshape(3).copy()
        pos[2] = self._safe_z(pos[2])
        q_ref = self._read_q(arm) if q_seed is None else np.asarray(q_seed, dtype=np.float64).reshape(7)
        bq, bR, bc, n = None, None, float("inf"), 0
        for Rt in rots:
            qs = self._solve_single_ik(arm, pos, Rt, q_ref)
            if qs is None:
                continue
            c = float(np.linalg.norm(qs - q_ref)) + 0.01 * max(0.0, wrist_coupled_deg(qs) - 85.0)
            if c < bc:
                bc, bq, bR = c, qs, Rt
            n += 1
            if n >= 3 and wrist_coupled_deg(qs) <= 95.0:
                break
        return bq, bR

    def _drive_wps(self, arm: str, wps: Sequence[np.ndarray], *, max_dq: float = 0.10, allow_retarget: bool = False) -> PreemptOutcome:
        if not wps:
            return PreemptOutcome("completed")
        tick_lim = float(getattr(getattr(self.safety, "cfg", None), "max_dq_tick", 0.026))
        samples = resample_trajectory(
            [self._read_q(arm)] + [np.asarray(w, dtype=np.float64).reshape(7) for w in wps],
            max_dq=min(float(max_dq), max(0.008, 0.92 * tick_lim)),
            velocity_ramp=False,
        )
        for qw in samples:
            hit = self._check_preempt(allow_retarget=allow_retarget)
            if hit is not None:
                return hit
            self.env.step_joints(arm, self._filter_q(arm, qw, self._read_q(arm)), block=True)
            if self.ctx.step_sleep_s > 0.0:
                time.sleep(self.ctx.step_sleep_s)
        return self._check_preempt(allow_retarget=allow_retarget) or PreemptOutcome("completed")

    def _drive_q(self, arm: str, q_goal: np.ndarray, *, max_dq: float = 0.10, allow_retarget: bool = False) -> PreemptOutcome:
        return self._drive_wps(arm, [q_goal], max_dq=max_dq, allow_retarget=allow_retarget)

    def _vertical_lift(self, arm: str, target_z: float, R_keep: np.ndarray | None = None, *, step_dz: float = 0.02) -> PreemptOutcome:
        qc = self._read_q(arm)
        tc, Rc = self._tcp_pose(arm, qc)
        Ru = Rc if R_keep is None else np.asarray(R_keep, dtype=np.float64).reshape(3, 3)
        zg = max(float(target_z), float(tc[2]))
        if zg - float(tc[2]) <= 0.003:
            return PreemptOutcome("completed")
        pg = np.array([tc[0], tc[1], zg], dtype=np.float64)
        _, wps = solve_vertical_dls_chain(self.chain, arm, tc, pg, Ru, qc, spec=self.spec, safety=self.safety, ik_solver=self.ctx.ik_solver, max_seg_dz=step_dz, allow_partial=True)
        if wps is not None and len(wps) >= 2:
            out = self._drive_wps(arm, wps[1:], max_dq=0.08)
            if out.status != "completed" or float(self._tcp_pose(arm)[0][2]) >= zg - 0.015:
                return out
        qh, _ = self._solve_topdown_ik(arm, pg, yaw_deg=_tool_yaw_deg(Ru), q_seed=self._read_q(arm))
        return self._drive_q(arm, qh, max_dq=0.08) if qh is not None else PreemptOutcome("error", f"ik_unreachable_lift:{arm}")

    def _vertical_lower(
        self, arm: str, target_xyz: Sequence[float], R_tgt: np.ndarray, *,
        profile: ForceProfile = PROFILE_COMPLIANT, touch_zone_m: float = 0.035, step_dz: float = 0.005, exact_yaw: bool = False,
    ) -> tuple[PreemptOutcome, VerticalLowerResult | None]:
        qc = self._read_q(arm)
        tc, _ = self._tcp_pose(arm, qc)
        tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3).copy()
        tgt[2] = self._safe_z(tgt[2])
        hits: list[PreemptOutcome] = []
        sub_dq = max(0.008, 0.92 * float(getattr(getattr(self.safety, "cfg", None), "max_dq_tick", 0.026)))

        def _step(q_cmd: np.ndarray) -> None:
            qt, qn = np.asarray(q_cmd, dtype=np.float64).reshape(7), self._read_q(arm)
            subs = [qt] if float(np.max(np.abs(qt - qn))) <= sub_dq else resample_trajectory([qn, qt], max_dq=sub_dq, velocity_ramp=False)
            for qs in subs:
                h = self._check_preempt(allow_retarget=False)
                if h is not None:
                    hits.append(h)
                    return
                self.env.step_joints(arm, self._filter_q(arm, qs, self._read_q(arm)), block=True)
                if self.ctx.step_sleep_s > 0.0:
                    time.sleep(self.ctx.step_sleep_s)

        res = execute_compliant_vertical_lower(
            self.env, arm, tc, tgt, R_tgt, qc, profile=profile, touch_zone_m=touch_zone_m, step_dz=step_dz,
            step_fn=_step, should_abort=lambda: bool(hits) or self.ctx.preempt.should_interrupt(),
            ik_solver=self.ctx.ik_solver, on_event=lambda tag, d: self.ctx.hooks.on_event(tag, d),
        )
        if hits:
            return hits[0], res
        if not res.ok:
            if res.reason == "aborted":
                h = self._check_preempt(allow_retarget=False)
                if h is not None:
                    return h, res
            if res.reason == "vertical_ik_failed":
                yaw = _tool_yaw_deg(R_tgt)
                qd, _ = self._solve_topdown_ik(arm, tgt, yaw_deg=yaw, q_seed=qc, exact_yaw=exact_yaw)
                if qd is None and exact_yaw:
                    qd, _ = self._solve_topdown_ik(arm, tgt, yaw_deg=yaw, q_seed=qc, exact_yaw=False)
                if qd is not None:
                    return self._drive_q(arm, qd, max_dq=0.06), res
            return PreemptOutcome("error", res.reason), res
        return PreemptOutcome("completed"), res

    def _set_gripper(self, arm: str, width_m: float, *, hint: float | None = None, profile: ForceProfile | None = None) -> None:
        w = float(np.clip(width_m, 0.0, self.max_grip_w))
        if hasattr(self.env, "set_grip"):
            try:
                self.env.set_grip(arm, w, hint=hint, contact_profile=profile, block=True)
            except TypeError:
                self.env.set_grip(arm, w)
        else:
            self.env.step_joints(arm, self._read_q(arm), grip=0.0 if w < 0.025 else 1.0, block=True)
        if self.ctx.tracker is not None and hasattr(self.ctx.tracker, "reset_track"):
            try:
                self.ctx.tracker.reset_track()
            except Exception:
                pass

    def _refresh_scene(self) -> tuple[dict[str, Any] | None, SceneSnapshot | None]:
        obs = self.env.get_obs() if hasattr(self.env, "get_obs") else (self.ctx.latest_obs_fn() if callable(self.ctx.latest_obs_fn) else None)
        snap = None
        if obs is not None and self.ctx.tracker is not None:
            try:
                snap = self.ctx.tracker.extract(obs, render=False)
            except Exception:
                snap = None
        return obs, snap or (self.ctx.latest_snapshot_fn() if callable(self.ctx.latest_snapshot_fn) else None)

    def _update_held(self, arm: str, obj: dict[str, Any] | None, width_m: float = 0.03) -> None:
        if obj is None:
            self.ctx.robot_hands[arm] = "empty"
            self.ctx.held_meta.pop(arm, None)
            return
        self.ctx.robot_hands[arm] = f"holding {obj.get('name') or obj.get('id') or 'object'}"
        meta = dict(obj)
        meta["grasp_width_m"] = float(width_m)
        meta["height_m"] = float(max(0.02, 2.0 * float(np.asarray(obj.get("half", [0.025, 0.025, 0.025]))[2]), float(obj.get("top_z", self.table_z + 0.04)) - self.table_z))
        self.ctx.held_meta[arm] = meta

    # ------------------------------------------------------------------ Pick, Place & Relay
    def _plan_grasp(self, src: dict[str, Any]) -> tuple[np.ndarray, float, float, ForceProfile]:
        c, h, pts = np.asarray(src["center"], dtype=np.float64).reshape(3), np.asarray(src["half"], dtype=np.float64).reshape(3), src.get("points_xyz")
        aff = Affordance.from_dict(src.get("affordance")) if isinstance(src.get("affordance"), dict) else Affordance()
        gxy, gz, gyaw = c[:2].copy(), self._safe_z(float(c[2])), float(src.get("yaw_deg", 0.0) or 0.0)
        gw = float(min(self.max_grip_w * 0.9, max(0.014, 2.0 * min(float(h[0]), float(h[1])))))
        if pts is not None and len(np.asarray(pts).reshape(-1, 3)) >= 12:
            pa = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
            sl = select_grasp_slice(pa, self.table_z, max_grip_w=self.max_grip_w)
            if sl.ok:
                gxy, gz, gyaw, gw = np.asarray(sl.center_xyz[:2], dtype=np.float64), self._safe_z(float(sl.z_m)), float(np.degrees(sl.grasp_yaw_rad)), float(np.clip(sl.width_m, 0.010, self.max_grip_w))
            aff = extract_object_geometry(pa, self.table_z).affordance
        return np.array([float(gxy[0]), float(gxy[1]), float(gz)], dtype=np.float64), gyaw, gw, select_force_profile(aff)

    def _set_track(self, obj: dict[str, Any] | None) -> None:
        if not callable(self.ctx.set_active_target_fn):
            return
        if obj is None:
            self.ctx.set_active_target_fn(None)
            return
        c = np.asarray(obj["center"], dtype=np.float64).reshape(3)
        self.ctx.set_active_target_fn(TrackTarget(
            target_id=str(obj.get("id") or "pick_target"), role="pick", desc=str(obj.get("name") or "object"),
            xyz=c.copy(), half_xyz=np.asarray(obj["half"], dtype=np.float64).reshape(3).copy(),
            box_1000=list(obj.get("box_2d") or [0, 0, 0, 0]), hsv_hist=obj.get("hsv_hist"), som_id=obj.get("som_id"), raw_track_xy=c[:2].copy(),
        ))

    def _pick_object(self, arm: str, src: dict[str, Any], *, profile: ForceProfile | None = None, yaw_override: float | None = None, allow_retarget: bool = True) -> tuple[PreemptOutcome, int]:
        retargets, cur = 0, dict(src)
        gxyz, gyaw, gw, auto_p = self._plan_grasp(cur)
        gyaw = float(yaw_override) if yaw_override is not None else gyaw
        prof = profile or auto_p
        self._set_track(cur)
        try:
            self._set_gripper(arm, self.max_grip_w)
            top_z = float(cur.get("top_z", float(cur["center"][2] + cur["half"][2])))
            pre_z = self._carry_z(max(0.04, top_z - self.table_z))
            while True:
                q_pre, R_pre = self._solve_topdown_ik(arm, [gxyz[0], gxyz[1], pre_z], yaw_deg=gyaw, exact_yaw=(yaw_override is not None))
                if q_pre is None or R_pre is None:
                    return PreemptOutcome("error", f"ik_unreachable_pick_pre:{arm}"), retargets
                out = self._drive_q(arm, q_pre, max_dq=0.09, allow_retarget=allow_retarget)
                if out.status == "retarget":
                    upd = self.ctx.preempt.consume_retarget()
                    retargets += 1
                    if retargets > self.ctx.max_retargets:
                        return PreemptOutcome("error", "retarget_exhausted"), retargets
                    if upd and upd.get("new_xyz") is not None:
                        nxyz = np.asarray(upd["new_xyz"], dtype=np.float64).reshape(3)
                        if self.ctx.workspace is not None:
                            cl = self.ctx.workspace.clamp_xy(nxyz[:2])
                            nxyz[0], nxyz[1] = float(cl[0]), float(cl[1])
                        cur["center"], gxyz[0], gxyz[1] = nxyz.copy(), float(nxyz[0]), float(nxyz[1])
                        if upd.get("som_id") is not None:
                            cur["som_id"] = upd["som_id"]
                        self._emit("retarget", f"Dynamic retarget #{retargets} to ({gxyz[0]:+.3f}, {gxyz[1]:+.3f})", {"retarget_count": retargets})
                        self._set_track(cur)
                    continue
                if out.status != "completed":
                    return out, retargets
                break
            out_dn, _ = self._vertical_lower(arm, gxyz, R_pre, profile=prof, touch_zone_m=0.025, step_dz=0.008)
            if out_dn.status != "completed":
                return out_dn, retargets
            self._set_gripper(arm, 0.0, hint=gw, profile=prof)
            self._update_held(arm, cur, width_m=gw)
            return self._vertical_lift(arm, self._carry_z(max(0.05, top_z - self.table_z)), R_keep=R_pre), retargets
        finally:
            self._set_track(None)

    def _ensure_holding(
        self, skill: str, src: dict[str, Any] | None, dest_xy: Sequence[float] | None, t0: float, *,
        profile: ForceProfile | None = None, yaw_override: float | None = None, missing_tag: str = "object",
    ) -> tuple[str | None, int, SkillResult | None]:
        held = self._holding_arm()
        if held is not None:
            return held, 0, None
        if src is None:
            return None, 0, self._finish(skill, False, "error", None, f"missing_target:{missing_tag}", t0)
        arm = self._choose_arm(src["center"][:2], dest_xy)
        out, retargets = self._pick_object(arm, src, profile=profile, yaw_override=yaw_override, allow_retarget=True)
        if out.status != "completed":
            return None, retargets, self._from_outcome(skill, out, arm, t0, retargets=retargets)
        return arm, retargets, None

    def _place_direct(
        self, arm: str, dest_xyz: Sequence[float], *, yaw_delta: float | None = None, exact_yaw: bool = False,
        profile: ForceProfile = PROFILE_COMPLIANT, touch_zone_m: float = 0.035, sup_z: float | None = None,
    ) -> PreemptOutcome:
        held_h = float((self.ctx.held_meta.get(arm) or {}).get("height_m", 0.05))
        dst = np.asarray(dest_xyz, dtype=np.float64).reshape(3)
        sz = float(sup_z) if sup_z is not None else float(dst[2])
        rel_z, abv_z = self._safe_z(sz + 0.5 * held_h), self._carry_z(held_h, sz)
        cur_yaw = _tool_yaw_deg(self._tcp_pose(arm)[1])
        use_yaw = cur_yaw if yaw_delta is None else (cur_yaw + float(yaw_delta))
        want_ex = bool(exact_yaw or (yaw_delta is not None))
        qa, Ra = self._solve_topdown_ik(arm, [dst[0], dst[1], abv_z], yaw_deg=use_yaw, exact_yaw=want_ex)
        if qa is None or Ra is None:
            return PreemptOutcome("error", f"ik_infeasible_place:{arm}")
        out_mv = self._drive_q(arm, qa, max_dq=0.09)
        if out_mv.status != "completed":
            return out_mv
        out_dn, _ = self._vertical_lower(arm, [dst[0], dst[1], rel_z], Ra, profile=profile, touch_zone_m=touch_zone_m, step_dz=0.005, exact_yaw=want_ex)
        if out_dn.status != "completed":
            return out_dn
        self._set_gripper(arm, self.max_grip_w)
        self._update_held(arm, None)
        return self._vertical_lift(arm, abv_z, R_keep=Ra)

    def relay_across_arms(
        self, from_arm: str, dest_xyz: Sequence[float], *, yaw_delta_deg: float | None = None,
        exact_yaw: bool = False, profile: ForceProfile = PROFILE_COMPLIANT, support_top_z: float | None = None,
    ) -> tuple[PreemptOutcome, str]:
        """Transfer a held object across the central shared strip to the partner arm."""
        to_arm = self._other_arm(from_arm)
        if to_arm not in self._available_arms() or self._is_holding(to_arm):
            return PreemptOutcome("error", f"relay_partner_unavailable:{to_arm}"), from_arm
        ws, meta = self.ctx.workspace, dict(self.ctx.held_meta.get(from_arm) or {})
        assert ws is not None
        _, snap = self._refresh_scene()
        spots = ws.sample_stage_spots(
            near_xy=np.array([ws.side_split_x, -0.20]),
            obstacles=[{"center": p.center_xyz, "half": p.half_xyz} for p in (snap.proposals if snap else ())],
            clearance_m=0.075, n_spots=6,
        )
        sxy = np.asarray(spots[0], dtype=np.float64) if spots else np.array([ws.side_split_x, -0.20])
        self._emit("relay", f"Relaying {from_arm} -> {to_arm} via ({sxy[0]:+.2f}, {sxy[1]:+.2f}).")

        out_st = self._place_direct(from_arm, [sxy[0], sxy[1], self.table_z], yaw_delta=0.0 if yaw_delta_deg is not None else None, exact_yaw=(yaw_delta_deg is not None), profile=profile, sup_z=self.table_z)
        if out_st.status != "completed":
            return out_st, from_arm
        out_h = self._retract_arm_home(from_arm)
        if out_h.status != "completed":
            return out_h, from_arm
        hh = float(meta.get("height_m", 0.05))
        r_obj = {"id": str(meta.get("id") or "relay_obj"), "name": str(meta.get("name") or "object"), "center": np.array([sxy[0], sxy[1], self.table_z + 0.5 * hh]), "half": np.asarray(meta.get("half", [0.028, 0.028, 0.5 * hh]), dtype=np.float64).reshape(3), "top_z": self.table_z + hh, "pose": str(meta.get("pose") or "upright"), "hollow": bool(meta.get("hollow", False))}
        out_pk, _ = self._pick_object(to_arm, r_obj, profile=profile, allow_retarget=False)
        if out_pk.status != "completed":
            return out_pk, to_arm
        return self._place_direct(to_arm, dest_xyz, yaw_delta=yaw_delta_deg, exact_yaw=exact_yaw, profile=profile, sup_z=support_top_z), to_arm

    def _place_auto_relay(
        self, arm: str, dest_xyz: Sequence[float], *, yaw_delta: float | None = None,
        exact_yaw: bool = False, profile: ForceProfile = PROFILE_COMPLIANT, sup_z: float | None = None,
    ) -> tuple[PreemptOutcome, str, bool]:
        dst = np.asarray(dest_xyz, dtype=np.float64).reshape(3)
        if self._needs_relay(arm, dst[:2]):
            out_r, fa = self.relay_across_arms(arm, dst, yaw_delta_deg=yaw_delta, exact_yaw=exact_yaw, profile=profile, support_top_z=sup_z)
            return out_r, fa, True
        out = self._place_direct(arm, dst, yaw_delta=yaw_delta, exact_yaw=exact_yaw, profile=profile, sup_z=sup_z)
        if out.status == "error" and "ik_infeasible_place" in out.reason and self._is_holding(arm):
            out_r, fa = self.relay_across_arms(arm, dst, yaw_delta_deg=yaw_delta, exact_yaw=exact_yaw, profile=profile, support_top_z=sup_z)
            return out_r, fa, True
        return out, arm, False

    # ------------------------------------------------------------------ Public Skills
    def execute_pick_and_place(self, src_obj: Mapping[str, Any] | Proposal | None, dest_obj: Mapping[str, Any] | Proposal | None = None, *, hold_only: bool = False, yaw_deg: float | None = None) -> SkillResult:
        t0 = time.perf_counter()
        self._hand_hold_count = 0
        self.ctx.hooks.on_skill_start("pick_and_place")
        src, dst = _normalize_obj_dict(src_obj, self.table_z), _normalize_obj_dict(dest_obj, self.table_z)
        arm, retargets, err = self._ensure_holding("pick_and_place", src, dst["center"][:2] if dst else None, t0, missing_tag="source")
        if err is not None:
            return err
        assert arm is not None
        if hold_only or dst is None:
            return self._finish("pick_and_place", True, "completed", arm, "holding_target", t0, retargets=retargets)
        out, fa, rel = self._place_auto_relay(arm, [dst["center"][0], dst["center"][1], dst["top_z"]], yaw_delta=yaw_deg, exact_yaw=(yaw_deg is not None), sup_z=float(dst["top_z"]))
        return self._from_outcome("pick_and_place", out, fa, t0, relayed=rel, retargets=retargets)

    def execute_stack(self, src_obj: Mapping[str, Any] | Proposal | None, dest_obj: Mapping[str, Any] | Proposal | None) -> SkillResult:
        t0 = time.perf_counter()
        self._hand_hold_count = 0
        self.ctx.hooks.on_skill_start("stack")
        src, dst = _normalize_obj_dict(src_obj, self.table_z), _normalize_obj_dict(dest_obj, self.table_z)
        if dst is None:
            return self._finish("stack", False, "error", self._holding_arm(), "missing_target:support", t0)
        sup_z = float(dst["top_z"])
        if dst.get("points_xyz") is not None and len(np.asarray(dst["points_xyz"]).reshape(-1, 3)) >= 12:
            sup_z = max(sup_z, float(extract_object_geometry(dst["points_xyz"], self.table_z).top_z))
        arm, retargets, err = self._ensure_holding("stack", src, dst["center"][:2], t0, profile=PROFILE_COMPLIANT)
        if err is not None:
            return err
        assert arm is not None
        out, fa, rel = self._place_auto_relay(arm, [dst["center"][0], dst["center"][1], sup_z], profile=PROFILE_COMPLIANT, sup_z=sup_z)
        return self._from_outcome("stack", out, fa, t0, relayed=rel, retargets=retargets, details={"support_top_z": round(sup_z, 4)})

    def execute_cover(self, src_obj: Mapping[str, Any] | Proposal | None, dest_obj: Mapping[str, Any] | Proposal | None, *, T_wc: np.ndarray | None = None) -> SkillResult:
        t0 = time.perf_counter()
        self._hand_hold_count = 0
        self.ctx.hooks.on_skill_start("cover")
        src, dst = _normalize_obj_dict(src_obj, self.table_z), _normalize_obj_dict(dest_obj, self.table_z)
        if dst is None:
            return self._finish("cover", False, "error", self._holding_arm(), "missing_target:cover_target", t0)

        flipped = False
        if self._holding_arm() is None:
            if src is None:
                return self._finish("cover", False, "error", None, "missing_target:vessel", t0)
            pose = str(src.get("pose") or "upright").strip().lower()
            if src.get("points_xyz") is not None and len(np.asarray(src["points_xyz"]).reshape(-1, 3)) >= 20:
                c3 = classify_vertical_hollow_3d(src["points_xyz"], self.table_z, T_wc=T_wc)
                if float(c3.get("confidence", 0.0)) >= 0.50 and c3.get("pose") in ("upright", "upside_down", "lying"):
                    pose = str(c3["pose"])
            if pose != "upside_down":
                self._emit("reorient", f"Vessel '{src['name']}' is {pose}; flipping mouth-down before cover.")
                fr = self.execute_flip_upside_down(src)
                if not fr.ok:
                    return self._finish("cover", False, fr.status, fr.arm, fr.reason, t0, preempt_reason=fr.preempt_reason)
                flipped = True
                _, snap_p = self._refresh_scene()
                if snap_p and snap_p.proposals:
                    near = min(snap_p.proposals, key=lambda p: float(np.linalg.norm(p.center_xyz[:2] - src["center"][:2])))
                    if float(np.linalg.norm(near.center_xyz[:2] - src["center"][:2])) <= 0.14:
                        src = _normalize_obj_dict(near, self.table_z) or src
                src["pose"] = "upside_down"

        arm, retargets, err = self._ensure_holding("cover", src, dst["center"][:2], t0, profile=PROFILE_COMPLIANT, missing_tag="vessel")
        if err is not None:
            return err
        assert arm is not None

        vh = float((self.ctx.held_meta.get(arm) or {}).get("height_m", 0.085))
        dst_tz = float(dst["top_z"])
        cov_dst = np.array([dst["center"][0], dst["center"][1], self.table_z], dtype=np.float64)
        if self._needs_relay(arm, cov_dst[:2]):
            out_c, fa = self.relay_across_arms(arm, cov_dst, profile=PROFILE_COMPLIANT, support_top_z=self.table_z)
            rel = True
        else:
            out_l = self._vertical_lift(arm, float(np.clip(max(dst_tz + vh + 0.06, self.table_z + 0.22), self.table_z + 0.18, self.table_z + 0.35)))
            if out_l.status != "completed":
                return self._from_outcome("cover", out_l, arm, t0, retargets=retargets)
            out_c, fa, rel = self._place_auto_relay(arm, cov_dst, profile=PROFILE_COMPLIANT, sup_z=self.table_z)
        return self._from_outcome("cover", out_c, fa, t0, relayed=rel, retargets=retargets, details={"flipped_first": flipped, "target_top_z": round(dst_tz, 4)})

    def execute_insert_upright(
        self, src_obj: Mapping[str, Any] | Proposal | None, dest_obj: Mapping[str, Any] | Proposal | None,
        *, obs: dict[str, Any] | None = None, T_wc: np.ndarray | None = None,
    ) -> SkillResult:
        t0 = time.perf_counter()
        self._hand_hold_count = 0
        self.ctx.hooks.on_skill_start("insert_upright")
        src, dst = _normalize_obj_dict(src_obj, self.table_z), _normalize_obj_dict(dest_obj, self.table_z)
        if dst is None:
            return self._finish("insert_upright", False, "error", self._holding_arm(), "missing_target:holder", t0)

        if self._holding_arm() is None and dst.get("points_xyz") is not None and len(np.asarray(dst["points_xyz"]).reshape(-1, 3)) >= 20:
            cd = classify_vertical_hollow_3d(dst["points_xyz"], self.table_z, T_wc=T_wc)
            if float(cd.get("confidence", 0.0)) >= 0.60 and cd.get("pose") in ("upside_down", "lying"):
                ur = self.execute_set_upright(dst)
                if not ur.ok:
                    return self._finish("insert_upright", False, ur.status, ur.arm, ur.reason, t0, preempt_reason=ur.preempt_reason)

        rod_yaw, rod_len = 0.0, 0.11
        if src is not None:
            if obs is not None and src.get("box_2d") is not None:
                cam = (obs.get("vision") or {}).get("cam_head") if isinstance(obs.get("vision"), dict) else None
                if isinstance(cam, dict) and cam.get("depth") is not None and cam.get("intrinsic_matrix") is not None:
                    hi, wi = np.asarray(cam["depth"]).shape[:2]
                    bx = src["box_2d"]
                    m = np.zeros((hi, wi), dtype=bool)
                    x0, y0 = int(np.clip(round(bx[0] * wi / 1000.0), 0, wi - 1)), int(np.clip(round(bx[1] * hi / 1000.0), 0, hi - 1))
                    m[y0:int(np.clip(round(bx[3] * hi / 1000.0), y0 + 1, hi)), x0:int(np.clip(round(bx[2] * wi / 1000.0), x0 + 1, wi))] = True
                    Tu = T_wc if T_wc is not None else (np.asarray(cam["extrinsic_matrix"], dtype=np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0]) if cam.get("extrinsic_matrix") is not None else None)
                    if Tu is not None:
                        te = estimate_thin_object_on_table(m, cam["depth"], cam["intrinsic_matrix"], Tu, self.table_z)
                        if isinstance(te, dict) and te.get("ok"):
                            src = dict(src)
                            ct = te.get("center_xyz") if te.get("center_xyz") is not None else te.get("center")
                            if ct is not None:
                                src["center"] = np.asarray(ct, dtype=np.float64).reshape(3)
                            if te.get("obb_yaw_rad", te.get("yaw_rad")) is not None:
                                rod_yaw = float(te.get("obb_yaw_rad", te.get("yaw_rad")))
                            if te.get("length_m") is not None:
                                rod_len = float(max(float(te["length_m"]), 0.06))
            if src.get("points_xyz") is not None and len(np.asarray(src["points_xyz"]).reshape(-1, 3)) >= 12:
                gs = extract_object_geometry(src["points_xyz"], self.table_z)
                rod_yaw, rod_len = float(gs.obb_yaw_rad), float(max(gs.obb_extents[0], gs.obb_extents[1], 0.06))
            else:
                hs = np.asarray(src["half"], dtype=np.float64).reshape(3)
                rod_yaw, rod_len = (0.0 if hs[0] >= hs[1] else 0.5 * math.pi), float(max(2.0 * hs[0], 2.0 * hs[1], 0.06))

        cav_xy, cav_tz = np.asarray(dst["center"][:2], dtype=np.float64).copy(), float(dst["top_z"])
        if dst.get("points_xyz") is not None and len(np.asarray(dst["points_xyz"]).reshape(-1, 3)) >= 30:
            try:
                vg = VoxelGeom.from_points(dst["points_xyz"])
                ops = vg.openings()
                if ops:
                    op0 = ops[0]
                    ox = op0.get("xy") if isinstance(op0, Mapping) else getattr(op0, "center", None)
                    if ox is not None:
                        oa = np.asarray(ox, dtype=np.float64).reshape(-1)[:2]
                        if float(np.linalg.norm(oa - cav_xy)) <= max(float(dst["half"][0]), float(dst["half"][1]), 0.05):
                            cav_xy = oa
                    if isinstance(op0, Mapping) and op0.get("rim_z") is not None:
                        cav_tz = max(cav_tz, float(op0["rim_z"]))
                cav_tz = max(cav_tz, float(vg.top_z()))
            except Exception:
                pass

        arm, retargets, err = self._ensure_holding("insert_upright", src, cav_xy, t0, profile=PROFILE_INSERTION, yaw_override=float(np.degrees(rod_yaw + 0.5 * math.pi)), missing_tag="slender_object")
        if err is not None:
            return err
        assert arm is not None

        if self._needs_relay(arm, cav_xy):
            out_r, fa = self.relay_across_arms(arm, [cav_xy[0], cav_xy[1], cav_tz], profile=PROFILE_INSERTION, support_top_z=cav_tz)
            return self._from_outcome("insert_upright", out_r, fa, t0, relayed=True, retargets=retargets, details={"cavity_xy": [round(float(v), 4) for v in cav_xy]})

        abv_z = float(np.clip(cav_tz + 0.5 * rod_len + 0.08, self.table_z + 0.20, self.table_z + 0.36))
        abv = np.array([cav_xy[0], cav_xy[1], abv_z], dtype=np.float64)
        qa, Ri = self._solve_best_rot_ik(arm, abv, _align_axis_rotations([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]))
        if qa is None or Ri is None:
            qa, Ri = self._solve_topdown_ik(arm, abv)
        if qa is None or Ri is None:
            return self._finish("insert_upright", False, "error", arm, f"ik_infeasible_place:{arm}", t0, retargets=retargets)
        out_m = self._drive_q(arm, qa, max_dq=0.08)
        if out_m.status != "completed":
            return self._from_outcome("insert_upright", out_m, arm, t0, retargets=retargets)
        out_d, _ = self._vertical_lower(arm, [cav_xy[0], cav_xy[1], self._safe_z(cav_tz + 0.035)], Ri, profile=PROFILE_INSERTION, touch_zone_m=0.04, step_dz=0.005)
        if out_d.status != "completed":
            return self._from_outcome("insert_upright", out_d, arm, t0, retargets=retargets)
        self._set_gripper(arm, self.max_grip_w)
        self._update_held(arm, None)
        return self._from_outcome("insert_upright", self._vertical_lift(arm, abv_z, R_keep=Ri), arm, t0, retargets=retargets, details={"cavity_xy": [round(float(v), 4) for v in cav_xy], "cavity_top_z": round(cav_tz, 4)})

    def execute_place_at(
        self, src_obj: Mapping[str, Any] | Proposal | None, *, dest_xy: Sequence[float] | None = None,
        where: str | None = None, relation: str | None = None, ref_obj: Mapping[str, Any] | Proposal | None = None, yaw_deg: float | None = None,
    ) -> SkillResult:
        t0 = time.perf_counter()
        self._hand_hold_count = 0
        self.ctx.hooks.on_skill_start("place_at")
        ws = self.ctx.workspace
        assert ws is not None
        src, ref = _normalize_obj_dict(src_obj, self.table_z), _normalize_obj_dict(ref_obj, self.table_z)

        if dest_xy is not None and len(dest_xy) >= 2:
            txy = np.array([float(dest_xy[0]), float(dest_xy[1])], dtype=np.float64)
        elif relation and ref is not None:
            st = float(max(ref["half"][0], ref["half"][1], 0.04)) + 0.065
            dx, dy = {"left_of": (-st, 0.0), "right_of": (st, 0.0), "front_of": (0.0, -st), "back_of": (0.0, st)}.get(str(relation).strip().lower(), (0.0, 0.0))
            txy = np.asarray(ref["center"][:2], dtype=np.float64) + np.array([dx, dy])
        elif relation == "in_place" and src is not None:
            txy = np.asarray(src["center"][:2], dtype=np.float64).copy()
        elif where:
            txy = np.array({"left": (-0.18, -0.22), "right": (0.18, -0.22), "center": (0.0, -0.20), "middle": (0.0, -0.20), "front": (0.0, -0.28), "back": (0.0, -0.10)}.get(str(where).strip().lower(), (0.0, -0.20)), dtype=np.float64)
        else:
            _, snap = self._refresh_scene()
            spots = ws.sample_stage_spots(near_xy=np.array([0.0, -0.20]), obstacles=[{"center": p.center_xyz, "half": p.half_xyz} for p in (snap.proposals if snap else ())], n_spots=4)
            txy = np.asarray(spots[0], dtype=np.float64) if spots else np.array([0.0, -0.20])

        cl = ws.clamp_xy(txy)
        txy = np.array([float(cl[0]), float(cl[1])], dtype=np.float64)
        arm, retargets, err = self._ensure_holding("place_at", src, txy, t0, profile=PROFILE_COMPLIANT)
        if err is not None:
            return err
        assert arm is not None
        out, fa, rel = self._place_auto_relay(arm, [txy[0], txy[1], self.table_z], yaw_delta=yaw_deg, exact_yaw=(yaw_deg is not None), profile=PROFILE_COMPLIANT, sup_z=self.table_z)
        return self._from_outcome("place_at", out, fa, t0, relayed=rel, retargets=retargets, details={"dest_xy": [round(float(v), 4) for v in txy], "yaw_deg": None if yaw_deg is None else round(float(yaw_deg), 2)})

    def _execute_reorient(self, skill: str, src_obj: Mapping[str, Any] | Proposal | None, *, target_pose: str) -> SkillResult:
        t0 = time.perf_counter()
        self._hand_hold_count = 0
        self.ctx.hooks.on_skill_start(skill)
        src = _normalize_obj_dict(src_obj, self.table_z)
        arm, retargets, err = self._ensure_holding(skill, src, None, t0, profile=PROFILE_COMPLIANT)
        if err is not None:
            return err
        assert arm is not None
        meta = self.ctx.held_meta.get(arm) or {}
        dxy = np.asarray(meta.get("center", src["center"] if src else [0.0, -0.20, self.table_z])[:2], dtype=np.float64)
        oh = float(meta.get("height_m", 0.08))
        rz = float(np.clip(self.table_z + oh + 0.14, self.table_z + 0.20, self.table_z + 0.34))
        rxyz = np.array([dxy[0], dxy[1], rz], dtype=np.float64)
        qr, Rr = self._solve_best_rot_ik(arm, rxyz, _align_axis_rotations([0.0, 0.0, 1.0], [0.0, 0.0, -1.0 if target_pose == "upside_down" else 1.0]))
        if qr is not None and Rr is not None:
            out_r = self._drive_q(arm, qr, max_dq=0.09)
            if out_r.status != "completed":
                return self._from_outcome(skill, out_r, arm, t0, retargets=retargets)
        else:
            Rc = self._tcp_pose(arm)[1]
            Rr = Rc @ Ro.from_euler("x", 180.0, degrees=True).as_matrix()
            qt = self._solve_single_ik(arm, rxyz, Rr, self._read_q(arm))
            if qt is not None:
                out_r = self._drive_q(arm, qt, max_dq=0.09)
                if out_r.status != "completed":
                    return self._from_outcome(skill, out_r, arm, t0, retargets=retargets)
            else:
                Rr = Rc
        if arm in self.ctx.held_meta:
            self.ctx.held_meta[arm]["pose"] = target_pose
        if hasattr(self.env, "set_held_pose"):
            try:
                self.env.set_held_pose(arm, target_pose)
            except Exception:
                pass
        out_d, _ = self._vertical_lower(arm, [dxy[0], dxy[1], self._safe_z(self.table_z + 0.5 * oh)], Rr, profile=PROFILE_COMPLIANT, touch_zone_m=0.035, step_dz=0.006)
        if out_d.status != "completed":
            return self._from_outcome(skill, out_d, arm, t0, retargets=retargets)
        self._set_gripper(arm, self.max_grip_w)
        self._update_held(arm, None)
        return self._from_outcome(skill, self._vertical_lift(arm, rz, R_keep=Rr), arm, t0, retargets=retargets, details={"target_pose": target_pose})

    def execute_flip_upside_down(self, src_obj: Mapping[str, Any] | Proposal | None) -> SkillResult:
        return self._execute_reorient("flip_upside_down", src_obj, target_pose="upside_down")

    def execute_set_upright(self, src_obj: Mapping[str, Any] | Proposal | None) -> SkillResult:
        return self._execute_reorient("set_upright", src_obj, target_pose="upright")

    def execute_look_at(self, *, target_obj: Mapping[str, Any] | Proposal | None = None, where: str | None = None, query: str = "", arm: str = "auto") -> SkillResult:
        t0 = time.perf_counter()
        self._hand_hold_count = 0
        self.ctx.hooks.on_skill_start("look_at")
        ws, tgt = self.ctx.workspace, _normalize_obj_dict(target_obj, self.table_z)
        assert ws is not None
        lxy = np.asarray(tgt["center"][:2], dtype=np.float64) if tgt else np.array({"left": (-0.24, -0.20), "right": (0.24, -0.20), "front": (0.0, -0.28), "back": (0.0, -0.10)}.get(str(where or "").strip().lower(), (0.0, -0.20)), dtype=np.float64)
        avail = self._available_arms()
        cands = [a for a in avail if not self._is_holding(a)] or avail
        if not cands:
            return self._finish("look_at", False, "error", None, "no_available_arm", t0)
        pref = "left" if float(lxy[0]) < 0.0 else "right"
        use_arm = arm if arm in cands else (pref if pref in cands else cands[0])

        vxy = ws.clamp_xy(lxy)
        qv, _ = self._solve_topdown_ik(use_arm, [float(vxy[0]), float(vxy[1]), self.table_z + 0.24], pitches=(78.0, 70.0, 62.0))
        if qv is not None:
            out_m = self._drive_q(use_arm, qv, max_dq=0.10)
            if out_m.status != "completed":
                return self._from_outcome("look_at", out_m, use_arm, t0)

        cam_name = f"cam_{use_arm}_wrist"
        obs, snap = self._refresh_scene()
        found: list[dict[str, Any]] = []
        wcam = ((obs or {}).get("vision") or {}).get(cam_name) if isinstance(obs, dict) else None
        if wcam is not None and self.ctx.tracker is not None:
            try:
                found = [d for p in self.ctx.tracker.extract(wcam, render=False).proposals if (d := _normalize_obj_dict(p, self.table_z)) is not None]
            except Exception:
                pass
        if not found and snap is not None:
            found = [d for p in snap.proposals if float(np.linalg.norm(p.center_xyz[:2] - lxy)) <= 0.22 and (d := _normalize_obj_dict(p, self.table_z)) is not None]
        now_m = time.monotonic()
        for item in found:
            key = str(query or item.get("name") or item.get("id") or "object").strip().lower()
            self.ctx.wrist_memory[key] = {"ts": now_m, "query": str(query or ""), "name": str(item.get("name") or key), "center": [float(v) for v in np.asarray(item["center"]).reshape(3)], "half": [float(v) for v in np.asarray(item["half"]).reshape(3)], "top_z": float(item["top_z"]), "cam": cam_name}
        return self._finish("look_at", True, "completed", use_arm, f"inspected:{cam_name}", t0, details={"cam": cam_name, "found_count": len(found), "wrist_memory_keys": sorted(self.ctx.wrist_memory.keys())})

    def _retract_arm_home(self, arm: str) -> PreemptOutcome:
        tcp, Rc = self._tcp_pose(arm)
        if float(tcp[2]) < self.table_z + 0.14:
            out_u = self._vertical_lift(arm, self.table_z + 0.18, R_keep=Rc)
            if out_u.status != "completed":
                return out_u
        return self._drive_q(arm, np.asarray((self.spec.q_home_default or {}).get(arm, np.zeros(7)), dtype=np.float64).reshape(7), max_dq=0.12)

    def execute_home(self, arms: Sequence[str] | None = None) -> SkillResult:
        t0 = time.perf_counter()
        self._hand_hold_count = 0
        self.ctx.hooks.on_skill_start("home")
        avail = self._available_arms()
        t_arms = [a for a in (arms or avail) if a in avail]
        for arm in t_arms:
            out = self._retract_arm_home(arm)
            if out.status != "completed":
                return self._from_outcome("home", out, arm, t0)
        return self._finish("home", True, "completed", None, "homed", t0, details={"arms": t_arms})

    # ------------------------------------------------------------------ Grounding & Dispatch
    def _match_wrist_memory(self, query: str, max_age_s: float = 60.0) -> dict[str, Any] | None:
        ql = str(query or "").strip().lower()
        if not ql:
            return None
        now = time.monotonic()
        for k, ent in self.ctx.wrist_memory.items():
            if (now - float(ent.get("ts", 0.0))) <= max_age_s and (ql in k or k in ql or ql in str(ent.get("name", "")).lower()):
                return _normalize_obj_dict(ent, self.table_z)
        return None

    def _resolve_targets(self, decision: Any, snap: SceneSnapshot | None, obs: dict[str, Any] | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        props = list(snap.proposals) if snap is not None else []
        by_id = {int(p.som_id): p for p in props}
        src, dst = None, None

        def _res(e: Mapping[str, Any]) -> dict[str, Any] | None:
            sid = e.get("som_id")
            if sid is not None:
                try:
                    p = by_id.get(int(sid))
                    if p is not None and (d := _normalize_obj_dict(p, self.table_z)) is not None:
                        if e.get("name"):
                            d["name"] = str(e["name"])
                        if e.get("pose"):
                            d["pose"] = str(e["pose"])
                        return d
                except (TypeError, ValueError):
                    pass
            r3 = resolve_target_3d(obs=obs, target_dict=e, proposals=props, table_z=self.table_z)
            if isinstance(r3, dict) and r3.get("center") is not None:
                return _normalize_obj_dict(r3, self.table_z)
            return self._match_wrist_memory(str(e["name"])) if e.get("name") else None

        for t in list(getattr(decision, "targets", ()) or ()):
            if not isinstance(t, Mapping):
                continue
            role = str(t.get("role") or "").strip().lower()
            if role in ("object", "item", "source", "pick") and src is None:
                src = _res(t)
            elif role in ("support", "container", "holder", "slot", "destination", "dest") and dst is None:
                dst = _res(t)
        if src is None and getattr(decision, "target_id", None) is not None and int(decision.target_id) in by_id:
            src = _normalize_obj_dict(by_id[int(decision.target_id)], self.table_z)
        if dst is None and getattr(decision, "dest_id", None) is not None and int(decision.dest_id) in by_id:
            dst = _normalize_obj_dict(by_id[int(decision.dest_id)], self.table_z)
        return src, dst

    def dispatch(self, decision: Any, snapshot: SceneSnapshot | None, obs: dict[str, Any] | None) -> SkillResult:
        sk = str(getattr(decision, "skill", "") or "").strip().lower()
        params = dict(getattr(decision, "params", None) or {})
        src, dst = self._resolve_targets(decision, snapshot, obs)
        T_wc = snapshot.T_world_cam_cv if snapshot is not None else None
        dxy = getattr(decision, "dest_xy", None) or params.get("dest_xy")
        dyaw = getattr(decision, "dest_yaw_deg", None)
        if dyaw is None and params.get("dest_yaw_deg") is not None:
            dyaw = float(params["dest_yaw_deg"])
        if dyaw is None and params.get("rotate_deg") is not None:
            dyaw = float(params["rotate_deg"])

        if sk == "done":
            return SkillResult(True, "completed", "done", reason="done")
        if sk == "pick_and_place":
            return self.execute_pick_and_place(src, dst, hold_only=bool(params.get("hold_only", False)), yaw_deg=dyaw)
        if sk == "stack":
            return self.execute_stack(src, dst)
        if sk == "cover":
            return self.execute_cover(src, dst, T_wc=T_wc)
        if sk == "insert_upright":
            return self.execute_insert_upright(src, dst, obs=obs, T_wc=T_wc)
        if sk == "place_at":
            return self.execute_place_at(src, dest_xy=dxy, where=params.get("where"), relation=params.get("relation"), ref_obj=dst, yaw_deg=dyaw)
        if sk == "flip_upside_down":
            return self.execute_flip_upside_down(src)
        if sk == "set_upright":
            return self.execute_set_upright(src)
        if sk == "look_at":
            return self.execute_look_at(target_obj=src, where=params.get("where"), query=str(params.get("query") or getattr(decision, "subtask", "") or ""), arm=str(params.get("arm") or "auto"))
        return SkillResult(False, "error", sk, reason=f"unknown_skill:{sk}")

    def _from_outcome(self, skill: str, out: PreemptOutcome, arm: str | None, t0: float, *, relayed: bool = False, retargets: int = 0, details: dict[str, Any] | None = None) -> SkillResult:
        return self._finish(skill, out.status == "completed", out.status, arm, out.reason, t0, preempt_reason=out.preempt_reason, relayed=relayed, retargets=retargets, details=details)

    def _finish(self, skill: str, ok: bool, status: str, arm: str | None, reason: str, t0: float, *, preempt_reason: PreemptReason = PreemptReason.NONE, relayed: bool = False, retargets: int = 0, details: dict[str, Any] | None = None) -> SkillResult:
        self.ctx.hooks.on_skill_end(skill, ok, reason, time.perf_counter() - t0, details)
        return SkillResult(ok, status, skill, arm, reason, preempt_reason, relayed, retargets, self._hand_hold_count, dict(details or {}))


__all__ = ["ManipSkillExecutor", "SkillContext", "SkillResult"]
