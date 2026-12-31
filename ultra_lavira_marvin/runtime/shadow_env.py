"""Offline dual-arm 7-DoF shadow simulator (`ShadowMarvinEnv`) and bilingual `StubVLMPlanner`."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import threading
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from ultra_lavira_marvin.hw import (
    ARMS, CV2USD, MARVIN_M6_CCS_40, SIM_HZ,
    Chain, FakeMarvinArm, FakeMarvinGripper, RobotSpec, SafetyLayer, T_to_pose, from_cell,
)
from ultra_lavira_marvin.perception import Proposal, SceneSnapshot, classify_color_name
from ultra_lavira_marvin.runtime.preempt import is_stop_command, parse_home_command
from ultra_lavira_marvin.vlm.unified_vlm import Decision, resolve_target_3d

DEFAULT_HEAD_T_CV = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -0.906307787036682, 0.4226182617406309, -0.516605041240057],
        [0.0, -0.4226182617406309, -0.906307787036682, 1.24613640461494],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass
class ShadowObject:
    obj_id: str
    name: str
    category: str
    xyz: np.ndarray
    half: np.ndarray
    rgb: tuple[int, int, int]
    shape: str = "box"  # "box" | "cylinder" | "hollow_cylinder" | "rod"
    hollow: bool = False
    fixed: bool = False
    pose: str = "upright"  # "upright" | "upside_down" | "lying"
    yaw_rad: float = 0.0
    held_by: str | None = None
    contained_in: str | None = None

    @property
    def top_z(self) -> float:
        return float(self.xyz[2] + self.half[2])

    def to_dict(self) -> dict[str, Any]:
        return {
            "obj_id": self.obj_id, "name": self.name, "category": self.category,
            "xyz": [round(float(v), 4) for v in self.xyz], "half": [round(float(v), 4) for v in self.half],
            "top_z": round(self.top_z, 4), "shape": self.shape, "hollow": bool(self.hollow),
            "pose": self.pose, "yaw_deg": round(float(np.degrees(self.yaw_rad)), 1),
            "held_by": self.held_by, "contained_in": self.contained_in,
        }


class DynamicShadowCam:
    """Thread-safe synthetic RGB-D camera compatible with `SoMTracker` and `RealMarvinEnv.cams`."""

    def __init__(
        self, cam_name: str, *, width: int = 640, height: int = 480,
        K: np.ndarray | None = None, T_world_cam_cv: np.ndarray | None = None, table_z: float = 0.766,
    ) -> None:
        self.cam_name, self.width, self.height, self.table_z = str(cam_name), int(width), int(height), float(table_z)
        self._lock = threading.RLock()
        f = 520.0 * (float(self.width) / 640.0)
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3) if K is not None else np.array(
            [[f, 0.0, self.width * 0.5], [0.0, f, self.height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        self.T_cv = np.asarray(T_world_cam_cv, dtype=np.float64).reshape(4, 4) if T_world_cam_cv is not None else DEFAULT_HEAD_T_CV.copy()
        self.T_usd = self.T_cv @ CV2USD
        self._init_table_background()
        self._color, self._depth = self._base_rgb.copy(), self._base_depth.copy()

    def set_pose_cv(self, T_world_cam_cv: np.ndarray) -> None:
        with self._lock:
            self.T_cv = np.asarray(T_world_cam_cv, dtype=np.float64).reshape(4, 4)
            self.T_usd = self.T_cv @ CV2USD

    def _init_table_background(self) -> None:
        h, w = self.height, self.width
        v, u = np.mgrid[0:h, 0:w].astype(np.float64)
        rx, ry = (u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]
        R, t = self.T_cv[:3, :3], self.T_cv[:3, 3]
        ray_z = rx * R[2, 0] + ry * R[2, 1] + R[2, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            d_table = (self.table_z - t[2]) / ray_z
        valid = np.isfinite(d_table) & (d_table > 0.12) & (d_table < 2.5)
        d_table = np.where(valid, d_table, 2.0).astype(np.float32)
        wx = t[0] + d_table * (rx * R[0, 0] + ry * R[0, 1] + R[0, 2])
        wy = t[1] + d_table * (rx * R[1, 0] + ry * R[1, 1] + R[1, 2])

        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        in_tbl = valid & (np.abs(wx) <= 0.65) & (wy >= -0.45) & (wy <= 0.45)
        grad = np.clip((wy + 0.45) / 0.90, 0.0, 1.0)
        rgb[..., 0] = np.where(in_tbl, (212 - 20 * grad).astype(np.uint8), 34)
        rgb[..., 1] = np.where(in_tbl, (210 - 18 * grad).astype(np.uint8), 38)
        rgb[..., 2] = np.where(in_tbl, (205 - 16 * grad).astype(np.uint8), 46)
        grid = in_tbl & ((np.abs(((wx + 1.0) % 0.10) - 0.05) > 0.0485) | (np.abs(((wy + 1.0) % 0.10) - 0.05) > 0.0485))
        rgb[grid] = np.clip(rgb[grid].astype(np.int16) - 12, 0, 255).astype(np.uint8)
        self._base_rgb, self._base_depth = np.ascontiguousarray(rgb, dtype=np.uint8), np.ascontiguousarray(d_table, dtype=np.float32)

    def project(self, xyz: Sequence[float] | np.ndarray) -> tuple[float, float, float] | None:
        pc = self.T_cv[:3, :3].T @ (np.asarray(xyz, dtype=np.float64).reshape(3) - self.T_cv[:3, 3])
        if pc[2] <= 0.05:
            return None
        return float(self.K[0, 0] * pc[0] / pc[2] + self.K[0, 2]), float(self.K[1, 1] * pc[1] / pc[2] + self.K[1, 2]), float(pc[2])

    def render_scene(
        self, objects: Sequence[ShadowObject], *, hand_active: bool = False,
        hand_target_xyz: np.ndarray | None = None, hand_phase: float = 0.0,
    ) -> None:
        rgb, depth = self._base_rgb.copy(), self._base_depth.copy()
        h, w = self.height, self.width
        draw = []
        for obj in objects:
            if obj.held_by is not None:
                continue
            pr = self.project(obj.xyz)
            if pr is not None:
                draw.append((round(float(pr[2]), 3), -float(obj.xyz[2]), obj))
        draw.sort(key=lambda item: (item[0], item[1]), reverse=True)
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])

        for _, _, obj in draw:
            cx, cy, cz = float(obj.xyz[0]), float(obj.xyz[1]), float(obj.xyz[2])
            hx, hy, hz = float(obj.half[0]), float(obj.half[1]), float(obj.half[2])
            top_z, bot_z = cz + hz, max(self.table_z, cz - hz)
            p_top, p_bot = self.project([cx, cy, top_z]), self.project([cx, cy, bot_z])
            if p_top is None or p_bot is None:
                continue
            u_top, v_top, d_top = p_top
            u_bot, v_bot, d_bot = p_bot
            col_top = tuple(int(c) for c in obj.rgb)
            col_side = tuple(int(max(0, c * 0.78)) for c in obj.rgb)
            col_rim = tuple(int(min(255, c * 1.12 + 12)) for c in obj.rgb)
            col_inner = tuple(int(max(0, c * 0.44)) for c in obj.rgb)
            d_mid = float(0.5 * (d_top + d_bot))
            obj_mask = np.zeros((h, w), dtype=np.uint8)

            if obj.shape in ("box", "rod"):
                ca, sa = math.cos(obj.yaw_rad), math.sin(obj.yaw_rad)
                top_pts, bot_pts = [], []
                for sx, sy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
                    px, py = cx + ca * sx - sa * sy, cy + sa * sx + ca * sy
                    pt, pb = self.project([px, py, top_z]), self.project([px, py, bot_z])
                    if pt is not None and pb is not None:
                        top_pts.append([int(round(pt[0])), int(round(pt[1]))])
                        bot_pts.append([int(round(pb[0])), int(round(pb[1]))])
                if len(top_pts) == 4 and len(bot_pts) == 4:
                    top_poly = np.array(top_pts, dtype=np.int32)
                    hull = cv2.convexHull(np.array(top_pts + bot_pts, dtype=np.int32))
                    cv2.fillConvexPoly(rgb, hull, col_side)
                    cv2.fillConvexPoly(rgb, top_poly, col_top)
                    cv2.polylines(rgb, [top_poly], True, col_rim, 1)
                    cv2.fillConvexPoly(obj_mask, hull, 255)
                    yy, xx = np.nonzero(obj_mask)
                    if len(yy):
                        top_m = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillConvexPoly(top_m, top_poly, 255)
                        depth[yy, xx] = np.minimum(depth[yy, xx], np.where(top_m[yy, xx] > 0, d_top, d_mid).astype(np.float32))
            else:
                rx_px = max(6, int(round(fx * hx / max(d_top, 0.2))))
                ry_px = max(5, int(round(fy * hy * 0.72 / max(d_top, 0.2))))
                u0, v0, u1, v1 = int(round(u_top)), int(round(v_top)), int(round(u_bot)), int(round(v_bot))
                pts_poly = np.array([[u0 - rx_px, v0], [u0 + rx_px, v0], [u1 + rx_px, v1], [u1 - rx_px, v1]], dtype=np.int32)
                is_open_up = obj.hollow and obj.pose == "upright"
                cv2.fillConvexPoly(rgb, pts_poly, col_side)
                cv2.ellipse(rgb, (u1, v1), (rx_px, ry_px), 0, 0, 180, col_side, -1)
                cv2.ellipse(rgb, (u0, v0), (rx_px, ry_px), 0, 0, 360, col_top, -1)
                if is_open_up and rx_px >= 9 and ry_px >= 6:
                    cv2.ellipse(rgb, (u0, v0), (int(rx_px * 0.70), int(ry_px * 0.70)), 0, 0, 360, col_inner, -1)
                cv2.ellipse(rgb, (u0, v0), (rx_px, ry_px), 0, 0, 360, col_rim, 1)
                cv2.fillConvexPoly(obj_mask, pts_poly, 255)
                cv2.ellipse(obj_mask, (u1, v1), (rx_px, ry_px), 0, 0, 180, 255, -1)
                cv2.ellipse(obj_mask, (u0, v0), (rx_px, ry_px), 0, 0, 360, 255, -1)
                yy, xx = np.nonzero(obj_mask)
                if len(yy):
                    top_m = np.zeros((h, w), dtype=np.uint8)
                    cv2.ellipse(top_m, (u0, v0), (rx_px, ry_px), 0, 0, 360, 255, -1)
                    d_vals = np.where(top_m[yy, xx] > 0, d_top, d_mid).astype(np.float32)
                    if is_open_up and rx_px >= 9 and ry_px >= 6:
                        in_m = np.zeros((h, w), dtype=np.uint8)
                        cv2.ellipse(in_m, (u0, v0), (int(rx_px * 0.62), int(ry_px * 0.62)), 0, 0, 360, 255, -1)
                        d_vals = np.where(in_m[yy, xx] > 0, d_top + min(0.030, hz * 0.80), d_vals).astype(np.float32)
                    depth[yy, xx] = np.minimum(depth[yy, xx], d_vals)

        if hand_active and self.cam_name == "cam_head":
            tgt = np.asarray(hand_target_xyz, dtype=np.float64).reshape(3) if hand_target_xyz is not None else np.array([0.0, -0.20, self.table_z + 0.04])
            p_h = self.project([tgt[0] + 0.012 * math.sin(hand_phase), tgt[1], max(float(tgt[2]) + 0.16, self.table_z + 0.21)])
            uh, vh, dh = (int(round(p_h[0])), int(round(p_h[1])), float(p_h[2])) if p_h is not None else (int(w * 0.55), int(h * 0.45), 0.40)
            uh, vh = int(np.clip(uh, 45, w - 45)), int(np.clip(vh, 45, h - 45))
            hm = np.zeros((h, w), dtype=np.uint8)
            arm_pts = np.array([[w - 1, min(h - 1, vh + 70)], [w - 1, max(0, vh - 10)], [uh + 28, vh - 28], [uh - 32, vh - 18], [uh - 26, vh + 28], [uh + 32, vh + 34]], dtype=np.int32)
            cv2.fillConvexPoly(hm, arm_pts, 255)
            cv2.circle(hm, (uh, vh), 36, 255, -1)
            for dy_f in (-18, -6, 6, 18):
                cv2.line(hm, (uh - 10, vh + dy_f), (uh - 52, vh + dy_f - 4), 255, 11)
            m_b = hm > 0
            rgb[m_b] = np.array([224, 178, 148], dtype=np.uint8)
            cnts, _ = cv2.findContours(hm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, cnts, -1, (186, 138, 108), 2)
            depth[m_b] = np.minimum(depth[m_b], np.float32(max(0.20, dh)))

        with self._lock:
            self._color, self._depth = np.ascontiguousarray(rgb, dtype=np.uint8), np.ascontiguousarray(depth, dtype=np.float32)

    def read(self) -> dict[str, Any]:
        with self._lock:
            return {
                "color": self._color.copy(), "depth": self._depth.copy(),
                "intrinsic_matrix": self.K.copy(), "extrinsic_matrix": self.T_usd.copy(),
                "T_world_cam_cv": self.T_cv.copy(), "shape": [self.height, self.width, 3],
            }


class ShadowMarvinEnv:
    """Offline dual-arm 7-DoF simulator implementing the full `RealMarvinEnv` interface."""

    def __init__(
        self, *, spec: RobotSpec | None = None, table_z: float | None = None,
        cell: dict[str, Any] | None = None, objects: Sequence[ShadowObject] | None = None,
        locked_arms: Sequence[str] = (), instruction: str = "",
    ) -> None:
        self.fake = True
        self.cell = dict(cell or {})
        self.spec = spec if spec is not None else (from_cell(MARVIN_M6_CCS_40, self.cell) if self.cell else MARVIN_M6_CCS_40)
        self.table_z = float(table_z if table_z is not None else getattr(self.spec, "table_z", 0.766))
        self.chain = Chain(self.spec)
        self.safety = SafetyLayer(self.spec, table_z=self.table_z)
        self.locked = tuple(a for a in ARMS if a in set(locked_arms or ()))
        self.instruction = str(instruction)

        self._lock = threading.RLock()
        self._stopped = False
        self._hand_active = False
        self._hand_target_xyz: np.ndarray | None = None
        self._hand_phase = 0.0
        self._send_seq = 0
        self._held_pose_override: dict[str, str] = {}
        self._held_grasp_yaw: dict[str, float] = {}

        q0 = {a: np.asarray((self.spec.q_home_default or {}).get(a, np.zeros(7)), dtype=np.float64).copy() for a in ARMS}
        self.arms = {a: FakeMarvinArm(q0[a], arm=a) for a in ARMS}
        max_w = float(2.0 * getattr(self.spec, "grip_half_max_hw", 0.036))
        self.grippers = {a: FakeMarvinGripper(a, held_width=0.036, max_width=max_w) for a in ARMS}
        self.grip = {a: 1.0 for a in ARMS}
        self.q_safe = {a: q0[a].copy() for a in ARMS}

        T_head_cv = np.asarray(self.cell["head_T_cam2world_cv"], dtype=np.float64) if "head_T_cam2world_cv" in self.cell else DEFAULT_HEAD_T_CV.copy()
        self.head_cam = DynamicShadowCam("cam_head", width=640, height=480, T_world_cam_cv=T_head_cv, table_z=self.table_z)
        self.cams = {
            "cam_head": self.head_cam,
            "cam_left_wrist": DynamicShadowCam("cam_left_wrist", width=320, height=240, table_z=self.table_z),
            "cam_right_wrist": DynamicShadowCam("cam_right_wrist", width=320, height=240, table_z=self.table_z),
        }
        self.objects: list[ShadowObject] = list(objects) if objects is not None else self._default_objects()
        self._render_locked()

    def _default_objects(self) -> list[ShadowObject]:
        tz = self.table_z
        return [
            ShadowObject("red_block", "red block", "block", np.array([-0.14, -0.24, tz + 0.022]), np.array([0.022, 0.022, 0.022]), (215, 42, 48), "box"),
            ShadowObject("blue_block", "blue block", "block", np.array([-0.02, -0.24, tz + 0.022]), np.array([0.022, 0.022, 0.022]), (38, 102, 224), "box"),
            ShadowObject("green_cup", "green cup", "cup", np.array([0.14, -0.22, tz + 0.048]), np.array([0.036, 0.036, 0.048]), (42, 182, 82), "hollow_cylinder", hollow=True),
            ShadowObject("yellow_pen", "yellow pen", "pen", np.array([-0.18, -0.11, tz + 0.009]), np.array([0.056, 0.009, 0.009]), (235, 198, 28), "rod", pose="lying", yaw_rad=0.25),
            ShadowObject("orange_holder", "orange holder", "holder", np.array([0.18, -0.12, tz + 0.044]), np.array([0.034, 0.034, 0.044]), (238, 128, 32), "hollow_cylinder", hollow=True),
        ]

    def _render_locked(self) -> None:
        self.head_cam.render_scene(self.objects, hand_active=self._hand_active, hand_target_xyz=self._hand_target_xyz, hand_phase=self._hand_phase)
        for arm in ARMS:
            wcam = self.cams.get(f"cam_{arm}_wrist")
            if wcam is not None:
                try:
                    wcam.set_pose_cv(self.chain.fk(arm, self.arms[arm].read_q()) @ self.spec.wrist_cam(arm))
                except Exception:
                    pass
                wcam.render_scene(self.objects, hand_active=False)

    def start(self) -> None:
        return None

    def close(self) -> None:
        return None

    @property
    def stopped(self) -> bool:
        return self._stopped

    def stop(self, hard: bool = False, why: str = "stop") -> None:
        with self._lock:
            self._stopped = True

    estop = stop

    def clear_stop(self) -> None:
        with self._lock:
            self._stopped = False

    resume = clear_stop

    def is_stopped(self) -> bool:
        return bool(self._stopped)

    def read_q(self, arm: str | None = None) -> Any:
        with self._lock:
            return {a: np.asarray(self.arms[a].read_q(), dtype=np.float64) for a in ARMS} if arm is None else np.asarray(self.arms[arm].read_q(), dtype=np.float64)

    def read_motion_sample(self, arm: str) -> tuple[np.ndarray, float, int]:
        with self._lock:
            self._send_seq += 1
            return np.asarray(self.arms[arm].read_q(), dtype=np.float64), time.monotonic(), self._send_seq

    def read_ext_torque(self, arm: str) -> np.ndarray:
        with self._lock:
            q = np.asarray(self.arms[arm].read_q(), dtype=np.float64)
            tcp, _ = self.chain.tcp_pose(arm, q)
            held = next((o for o in self.objects if o.held_by == arm), None)
            bottom_z = float(tcp[2]) - (float(held.half[2]) if held is not None else 0.015)
            support_z = self.table_z
            for o in self.objects:
                if o.held_by is not None or o is held:
                    continue
                if float(np.hypot(o.xyz[0] - tcp[0], o.xyz[1] - tcp[1])) <= float(max(o.half[:2])) + 0.018:
                    if not (held is not None and held.hollow and held.pose == "upside_down" and float(held.half[0]) > float(o.half[0])):
                        support_z = max(support_z, o.top_z)
            pen = support_z - bottom_z
            if pen <= 0.002:
                return np.zeros(7, dtype=np.float64)
            fz = float(min(10.0, 2.5 + 350.0 * pen))
            return np.asarray(self.chain.jacobian(arm, q, at_tcp=True)[:3, :].T @ np.array([0.0, 0.0, fz]), dtype=np.float64)

    def step_joints(self, arm: str | dict[str, Sequence[float]], q: Sequence[float] | None = None, grip: float | None = None, *, block: bool = True) -> None:
        if self._stopped:
            return
        with self._lock:
            if isinstance(arm, dict):
                for a, qa in arm.items():
                    if a not in self.locked:
                        arr = np.asarray(qa, dtype=np.float64).reshape(7)
                        self.arms[a].send_q(arr)
                        self.q_safe[a] = arr.copy()
            else:
                if q is not None and arm not in self.locked:
                    arr = np.asarray(q, dtype=np.float64).reshape(7)
                    self.arms[arm].send_q(arr)
                    self.q_safe[arm] = arr.copy()
                if grip is not None and arm not in self.locked:
                    self.set_grip(arm, float(grip) * float(2.0 * getattr(self.spec, "grip_half_max_hw", 0.036)), block=block)

    def take_action(self, act: dict[str, Any], block: bool = True) -> None:
        if self._stopped:
            return
        for a in ARMS:
            qv, gv = act.get(f"{a}_arm_joint_state"), act.get(f"{a}_ee_joint_state")
            gs = float(np.asarray(gv).reshape(-1)[0]) if gv is not None else None
            if qv is not None or gs is not None:
                self.step_joints(a, qv, grip=gs, block=block)

    def set_held_pose(self, arm: str, pose: str) -> None:
        with self._lock:
            self._held_pose_override[arm] = str(pose)
            for o in self.objects:
                if o.held_by == arm:
                    o.pose = str(pose)

    def set_grip(self, arm: str, width_m: float, *, hint: float | None = None, contact_profile: Any = None, block: bool = True) -> None:
        if arm in self.locked or self._stopped:
            return
        with self._lock:
            max_w = float(2.0 * getattr(self.spec, "grip_half_max_hw", 0.036))
            w = float(np.clip(width_m, 0.0, max_w))
            self.grippers[arm].send(w)
            self.grip[arm] = float(np.clip(w / max(max_w, 1e-6), 0.0, 1.0))
            tcp, R_tcp = self.chain.tcp_pose(arm, np.asarray(self.arms[arm].read_q(), dtype=np.float64))
            tool_yaw = float(math.atan2(-float(R_tcp[0, 1]), float(R_tcp[1, 1])))

            if w < 0.045:
                if not any(o.held_by == arm for o in self.objects):
                    cands = [o for o in self.objects if o.held_by is None and not o.fixed]
                    if cands:
                        best = min(cands, key=lambda o: float(np.linalg.norm(o.xyz[:2] - tcp[:2])))
                        if float(np.linalg.norm(best.xyz[:2] - tcp[:2])) <= 0.11:
                            best.held_by, best.contained_in = arm, None
                            self._held_grasp_yaw[arm] = tool_yaw
                            self._render_locked()
            else:
                for obj in self.objects:
                    if obj.held_by != arm:
                        continue
                    obj.held_by = None
                    nx, ny = float(np.clip(tcp[0], -0.40, 0.40)), float(np.clip(tcp[1], -0.38, 0.08))
                    dyaw = tool_yaw - self._held_grasp_yaw.pop(arm, tool_yaw)
                    obj.yaw_rad = float(((obj.yaw_rad + dyaw) + math.pi) % (2.0 * math.pi) - math.pi)
                    if arm in self._held_pose_override:
                        obj.pose = self._held_pose_override.pop(arm)
                    base_z = self.table_z
                    for other in self.objects:
                        if other is obj or other.held_by is not None:
                            continue
                        if float(np.hypot(other.xyz[0] - nx, other.xyz[1] - ny)) <= float(max(other.half[:2])) + 0.032:
                            if obj.shape == "rod" and other.hollow and other.pose == "upright":
                                obj.pose, obj.contained_in = "upright", other.obj_id
                                obj.half = np.array([float(min(obj.half)), float(min(obj.half)), float(max(obj.half))], dtype=np.float64)
                                base_z, nx, ny = self.table_z + 0.008, float(other.xyz[0]), float(other.xyz[1])
                                break
                            if obj.hollow and obj.pose == "upside_down" and float(obj.half[0]) >= float(other.half[0]):
                                base_z = self.table_z
                            else:
                                base_z = max(base_z, other.top_z)
                    obj.xyz[0], obj.xyz[1], obj.xyz[2] = nx, ny, base_z + float(obj.half[2])
                    self._render_locked()
                    break

    def adopt_grip_hold(self, arm: str, width_m: float, tau_nm: float = 0.0) -> None:
        with self._lock:
            self.grippers[arm].send(float(width_m))
            self.grip[arm] = 0.0

    def get_state_obs(self) -> dict[str, Any]:
        with self._lock:
            state: dict[str, Any] = {}
            for a in ARMS:
                qa = np.asarray(self.arms[a].read_q(), dtype=np.float64)
                state[f"{a}_arm_joint_state"] = qa
                state[f"{a}_ee_pose"] = T_to_pose(self.chain.fk(a, qa))
                state[f"{a}_ee_joint_state"] = np.array([self.grip[a]], dtype=np.float64)
            return {"vision": {}, "state": state, "instruction": self.instruction, "additional_info": {"frequency": SIM_HZ}}

    def get_obs(self) -> dict[str, Any]:
        with self._lock:
            obs = self.get_state_obs()
            obs["vision"] = {name: cam.read() for name, cam in self.cams.items()}
            obs["timestamp"] = time.time()
            return obs

    def get_object(self, key: str) -> ShadowObject | None:
        k = str(key or "").strip().lower()
        with self._lock:
            return next((o for o in self.objects if o.obj_id.lower() == k or o.name.lower() == k or k in o.name.lower()), None)

    def list_objects(self) -> list[dict[str, Any]]:
        with self._lock:
            return [o.to_dict() for o in self.objects]

    def move_object(
        self, target: str | int | None = None, dx: float = 0.08, dy: float = 0.0, *,
        new_xy: Sequence[float] | None = None, proposals: Sequence[Proposal] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            movable = [o for o in self.objects if o.held_by is None and not o.fixed]
            if not movable:
                return {"ok": False, "reason": "no_movable_object"}
            obj: ShadowObject | None = None
            if isinstance(target, str):
                obj = next((o for o in movable if o.obj_id == target or target.lower() in o.name.lower()), None)
            elif isinstance(target, int):
                if proposals:
                    m = next((p for p in proposals if int(p.som_id) == target), None)
                    if m is not None:
                        obj = min(movable, key=lambda o: float(np.linalg.norm(o.xyz[:2] - m.center_xyz[:2])))
                if obj is None and 1 <= target <= len(movable):
                    obj = movable[target - 1]
            obj = obj or movable[0]
            old_xy = obj.xyz[:2].copy()
            nx = float(np.clip(new_xy[0] if new_xy is not None else old_xy[0] + float(dx), -0.34, 0.34))
            ny = float(np.clip(new_xy[1] if new_xy is not None else old_xy[1] + float(dy), -0.34, -0.05))
            obj.xyz[0], obj.xyz[1] = nx, ny
            self._render_locked()
            return {"ok": True, "obj_id": obj.obj_id, "name": obj.name, "old_xy": [round(float(old_xy[0]), 4), round(float(old_xy[1]), 4)], "new_xy": [round(nx, 4), round(ny, 4)], "shift_m": round(float(np.hypot(nx - old_xy[0], ny - old_xy[1])), 4)}

    simulate_move_object = move_object

    def inject_hand_intrusion(self, active: bool, target_xyz: Sequence[float] | np.ndarray | None = None) -> dict[str, Any]:
        with self._lock:
            self._hand_active = bool(active)
            if target_xyz is not None:
                self._hand_target_xyz = np.asarray(target_xyz, dtype=np.float64).reshape(3).copy()
            elif self._hand_target_xyz is None and self.objects:
                self._hand_target_xyz = self.objects[0].xyz.copy()
            self._hand_phase += 0.5
            self._render_locked()
            return {"ok": True, "active": self._hand_active, "target_xyz": [round(float(v), 4) for v in self._hand_target_xyz] if self._hand_target_xyz is not None else None}

    simulate_hand_intrusion = inject_hand_intrusion

    def reset_scene(self, objects: Sequence[ShadowObject] | None = None) -> None:
        with self._lock:
            self._hand_active = self._stopped = False
            self._held_pose_override.clear()
            self._held_grasp_yaw.clear()
            self.objects = list(objects) if objects is not None else self._default_objects()
            for a in ARMS:
                qh = np.asarray((self.spec.q_home_default or {}).get(a, np.zeros(7)), dtype=np.float64)
                self.arms[a].send_q(qh)
                self.q_safe[a] = qh.copy()
                self.grip[a] = 1.0
            self._render_locked()


class StubVLMPlanner:
    """Offline bilingual (EN+CN) deterministic planner implementing `UnifiedVLMPlanner`."""

    _COLORS: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("red", ("red", "红", "红色")), ("orange", ("orange", "橙", "橘")), ("yellow", ("yellow", "黄", "黄色")),
        ("green", ("green", "绿", "绿色")), ("blue", ("blue", "蓝", "蓝色")), ("white", ("white", "白")), ("black", ("black", "黑")),
    )

    def reset_task(self, instruction: str = "", task_id: str = "", *, clear_prerequisites: bool = True) -> None:
        return None

    def close(self) -> None:
        return None

    @staticmethod
    def _is_cn(text: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fff]", str(text or "")))

    @staticmethod
    def _prop_color(rgb: np.ndarray, prop: Proposal) -> str:
        if prop.color_name:
            return str(prop.color_name).lower()
        x1, y1, x2, y2 = prop.box_px
        patch = rgb[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
        return classify_color_name(patch).lower() if patch.size else ""

    def _match(self, text: str, snap: SceneSnapshot, *, exclude: set[int] | None = None) -> Proposal | None:
        tl, excl = str(text or "").lower(), exclude or set()
        props = [p for p in (snap.proposals or ()) if int(p.som_id) not in excl]
        if not props:
            return None
        m = re.search(r"[\[#](\d+)\]?", tl)
        if m:
            hit = next((p for p in props if int(p.som_id) == int(m.group(1))), None)
            if hit is not None:
                return hit
        for cname, kws in self._COLORS:
            if any(k in tl for k in kws):
                hit = next((p for p in props if self._prop_color(snap.rgb, p) == cname), None)
                if hit is not None:
                    return hit
        if any(k in tl for k in ("pen", "rod", "marker", "stick", "笔")):
            return max(props, key=lambda p: float(max(p.half_xyz[0], p.half_xyz[1])) / max(0.005, float(min(p.half_xyz[0], p.half_xyz[1]))))
        if any(k in tl for k in ("holder", "container", "cup", "vessel", "杯", "筒", "容器")):
            return max(props, key=lambda p: float(p.half_xyz[2]))
        if any(k in tl for k in ("block", "cube", "方块", "积木")):
            return min(props, key=lambda p: float(abs(p.half_xyz[2] - 0.022)))
        if any(k in tl for k in ("left", "左边", "左侧")):
            return min(props, key=lambda p: float(p.center_xyz[0]))
        if any(k in tl for k in ("right", "右边", "右侧")):
            return max(props, key=lambda p: float(p.center_xyz[0]))
        return props[0]

    @staticmethod
    def _parse_xy(text: str) -> tuple[float, float] | None:
        m = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", text) or re.search(
            r"x\s*=\s*(-?\d+(?:\.\d+)?)[,\s]+y\s*=\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE
        )
        return (float(m.group(1)), float(m.group(2))) if m else None

    @staticmethod
    def _parse_yaw(text: str) -> float | None:
        m = re.search(r"(?:rotat\w*|yaw|turn|angle|旋转|转)\s*(?:by\s+)?(-?\d+(?:\.\d+)?)\s*(?:deg(?:rees?)?|°|度)?", text, re.IGNORECASE) or re.search(
            r"(-?\d+(?:\.\d+)?)\s*(?:deg(?:rees?)?|°|度)", text, re.IGNORECASE
        )
        return float(m.group(1)) if m else None

    @staticmethod
    def _parse_where(text: str) -> str | None:
        tl = text.lower()
        for region, kws in (("left", ("left", "左边", "左侧")), ("right", ("right", "右边", "右侧")), ("front", ("front", "前面")), ("back", ("back", "后面")), ("center", ("center", "middle", "中间", "中央"))):
            if any(k in tl for k in kws):
                return region
        return None

    def _tgt(self, p: Proposal, rgb: np.ndarray, role: str) -> dict[str, Any]:
        return {"role": role, "som_id": int(p.som_id), "box_2d": list(p.box_1000), "name": f"{self._prop_color(rgb, p)} {role}".strip(), "pose": "upright", "open_container": role in ("holder", "container")}

    def plan(
        self, utterance: str, snapshot: SceneSnapshot, *, hands: dict[str, Any] | str | None = None,
        active_task: str = "", history_summary: str = "", extra_context: str = "",
        table_z: float | None = None, T_wc: Any = None, wrist_rgb: dict[str, np.ndarray | bytes] | None = None,
        allow_local_shortcut: bool = True,
    ) -> Decision:
        t0, text = time.perf_counter(), str(utterance or "").strip()
        tl, cn = text.lower(), self._is_cn(text)
        ms = lambda: round((time.perf_counter() - t0) * 1000.0, 2)

        if allow_local_shortcut:
            if is_stop_command(text):
                return Decision("stop", "done", done=True, reply="已停止。" if cn else "Stopping immediately.", reasoning="Instant stop.", latency_ms=ms())
            ok_h, h_arms = parse_home_command(text)
            if ok_h:
                return Decision("home", "done", params={"arm": h_arms[0]} if h_arms and len(h_arms) == 1 else {}, done=True, reply="正在回原点。" if cn else "Returning to home pose.", reasoning="Instant home.", latency_ms=ms())

        chat_cues = ("hello", "hi", "what is on", "what's on", "how many", "status", "你好", "桌上有什么")
        act_cues = ("pick", "place", "put", "move", "stack", "cover", "insert", "flip", "invert", "upright", "stand", "look", "inspect", "rotate", "turn", "拿", "抓", "放", "移", "叠", "堆", "盖", "扣", "插", "翻", "倒扣", "立", "扶正", "看", "检查", "旋转")
        if any(k in tl for k in chat_cues) and not any(k in tl for k in act_cues):
            n = len(snapshot.proposals or ())
            return Decision("chat", "done", done=True, reply=f"桌上当前检测到 {n} 个物体。" if cn else f"Detected {n} tabletop objects. Ready.", reasoning="Conversational query.", latency_ms=ms())

        done_skills = set(re.findall(r"skill=([a-z_]+)\s+status=completed", str(history_summary or "").lower()))
        hands_d = hands if isinstance(hands, dict) else {"left": "empty", "right": "empty"}
        holding = next((a for a, v in hands_d.items() if str(v).startswith("holding")), None)

        m_adj = re.search(r"\(adjustment:\s*(.+?)\)\s*$", text, re.IGNORECASE)
        steer_clause = m_adj.group(1).strip() if m_adj else ""

        has_stack, has_cover = any(k in tl for k in ("stack", "叠", "堆")), any(k in tl for k in ("cover", "盖", "扣"))
        has_insert = any(k in tl for k in ("insert", "笔筒", "插进", "插入", "插到"))
        has_flip = any(k in tl for k in ("flip", "invert", "upside down", "翻转", "倒扣"))
        has_upright = any(k in tl for k in ("set upright", "stand up", "upright", "扶正", "立起")) and not has_insert
        has_look = any(k in tl for k in ("look at", "inspect", "search", "看一下", "查看", "检查"))

        if has_stack and has_cover:
            if "stack" not in done_skills:
                part = re.split(r"(?:and\s+cover|then\s+cover|再盖|并盖|然后盖|用.+?盖)", text, maxsplit=1, flags=re.IGNORECASE)[0]
                return self._plan_pair("stack", part, snapshot, holding, text, t0, cn)
            if "cover" not in done_skills:
                cpart = re.split(r"(?:cover|盖住|盖在|扣住)", text, maxsplit=1, flags=re.IGNORECASE)[-1]
                vh = re.search(r"(?:with|using|用)\s+([^,.;()]+)", text, re.IGNORECASE)
                return self._plan_cover(vh.group(1) if vh else ("cup " + cpart), steer_clause or cpart, snapshot, holding, text, t0, cn)
            return Decision("done", "done", done=True, reply="已完成堆叠并盖好。" if cn else "Stack and cover complete.", reasoning="Compound goal complete.", latency_ms=ms())

        if not holding and ((done_skills and not steer_clause) or (steer_clause and len(done_skills) >= 2)):
            return Decision("done", "done", done=True, reply="任务已完成。" if cn else "Task complete.", reasoning="Requested step completed.", latency_ms=ms())

        active = steer_clause if (steer_clause and done_skills) else text
        if has_look:
            w = self._parse_where(active) or "center"
            return Decision("execute", "look_at", params={"where": w, "query": active}, normalized_instruction=text, subtask=f"Inspect {w}", reply="正在使用腕部相机查看。" if cn else "Inspecting workspace with wrist camera.", reasoning="Look at requested.", latency_ms=ms())
        if has_insert:
            return self._plan_pair("insert_upright", active, snapshot, holding, text, t0, cn)
        if has_cover:
            vh = re.search(r"(?:with|using|用)\s+([^,.;()]+)", active, re.IGNORECASE)
            return self._plan_cover(vh.group(1) if vh else active, active, snapshot, holding, text, t0, cn)
        if has_stack:
            return self._plan_pair("stack", active, snapshot, holding, text, t0, cn)
        if has_flip or has_upright:
            sk = "flip_upside_down" if has_flip else "set_upright"
            sp = self._match(active, snapshot)
            return Decision("execute", sk, target_id=int(sp.som_id) if sp else None, targets=[self._tgt(sp, snapshot.rgb, "object")] if sp else [], normalized_instruction=text, subtask=sk, reply=("正在翻转物体。" if has_flip else "正在扶正物体。") if cn else f"Executing {sk}.", reasoning=f"{sk} requested.", latency_ms=ms())

        dest_xy, yaw_deg, where = self._parse_xy(active), self._parse_yaw(active), self._parse_where(active)
        if dest_xy is not None or yaw_deg is not None or (where is not None and not any(k in active.lower() for k in ("onto", "into", "on top of", "叠到", "放进"))):
            sp = None if holding else self._match(active, snapshot)
            params: dict[str, Any] = {}
            if where:
                params["where"] = where
            if dest_xy is not None:
                params["dest_xy"] = [dest_xy[0], dest_xy[1]]
            if yaw_deg is not None:
                params["dest_yaw_deg"] = yaw_deg
            return Decision("execute", "place_at", target_id=int(sp.som_id) if sp else None, dest_xy=dest_xy, dest_yaw_deg=yaw_deg, targets=[self._tgt(sp, snapshot.rgb, "object")] if sp else [], params=params, normalized_instruction=text, subtask=f"place_at {dest_xy or where or 'target'}", reply="正在移动到目标位置。" if cn else "Placing object at requested pose.", reasoning="Spatial placement requested.", latency_ms=ms())
        return self._plan_pair("pick_and_place", active, snapshot, holding, text, t0, cn)

    def _plan_cover(self, src_txt: str, dst_txt: str, snap: SceneSnapshot, holding: str | None, full: str, t0: float, cn: bool) -> Decision:
        used: set[int] = set()
        sp = None
        if holding is None:
            sp = self._match(src_txt, snap) or (max(snap.proposals, key=lambda p: float(p.half_xyz[2])) if snap.proposals else None)
            if sp is not None:
                used.add(int(sp.som_id))
        dp = self._match(dst_txt, snap, exclude=used) or next((p for p in snap.proposals if int(p.som_id) not in used), None)
        tgts = ([self._tgt(sp, snap.rgb, "object")] if sp else []) + ([self._tgt(dp, snap.rgb, "support")] if dp else [])
        return Decision("execute", "cover", target_id=int(sp.som_id) if sp else None, dest_id=int(dp.som_id) if dp else None, targets=tgts, normalized_instruction=full, subtask="Cover target with hollow vessel", reply="正在用容器盖住目标。" if cn else "Covering target with hollow vessel.", reasoning="Covering target.", latency_ms=round((time.perf_counter() - t0) * 1000.0, 2))

    def _plan_pair(self, skill: str, clause: str, snap: SceneSnapshot, holding: str | None, full: str, t0: float, cn: bool) -> Decision:
        parts = re.split(r"(?:\bonto\b|\bon\s+top\s+of\b|\bon\b|\binto\b|\bin\b|放到|放进|叠到|叠在|插进|插入|插到)", clause, maxsplit=1, flags=re.IGNORECASE)
        src_txt, dst_txt = parts[0].strip(), (parts[1].strip() if len(parts) > 1 else "")
        used: set[int] = set()
        sp = self._match(src_txt or clause, snap) if holding is None else None
        if sp is not None:
            used.add(int(sp.som_id))
        dp = self._match(dst_txt or clause, snap, exclude=used) or next((p for p in snap.proposals if int(p.som_id) not in used), None)
        d_role = "holder" if skill == "insert_upright" else "support"
        tgts = ([self._tgt(sp, snap.rgb, "object")] if sp else []) + ([self._tgt(dp, snap.rgb, d_role)] if dp else [])
        params = {}
        if dp is None and skill == "pick_and_place":
            skill, params = "place_at", {"where": self._parse_where(clause) or "center"}
        replies_en = {"stack": "Stacking object onto support.", "insert_upright": "Inserting object upright into container.", "pick_and_place": "Moving object to destination.", "place_at": "Placing object on tabletop."}
        replies_cn = {"stack": "正在叠放物体。", "insert_upright": "正在将物体竖直插入容器。", "pick_and_place": "正在搬运物体。", "place_at": "正在放置物体。"}
        return Decision("execute", skill, target_id=int(sp.som_id) if sp else None, dest_id=int(dp.som_id) if dp else None, targets=tgts, params=params, normalized_instruction=full, subtask=f"{skill}: {clause[:50]}", reply=(replies_cn if cn else replies_en).get(skill, f"Executing {skill}."), reasoning=f"Stub selected {skill}.", latency_ms=round((time.perf_counter() - t0) * 1000.0, 2))

    def resolve_target_3d(self, obs: dict[str, Any] | None, target_dict: Mapping[str, Any], proposals: Sequence[Any] | None = None, *, table_z: float = 0.766, cam_name: str = "cam_head", mask_fn: Any = None) -> dict[str, Any] | None:
        return resolve_target_3d(obs=obs, target_dict=target_dict, proposals=proposals, table_z=table_z, cam_name=cam_name, mask_fn=mask_fn)

    def reground_single_object(self, rgb: np.ndarray | bytes, proposals: Sequence[Any] | None, object_desc: str, *, table_z: float | None = None, T_wc: Any = None) -> dict[str, Any]:
        props = list(proposals or ())
        if not props:
            return {"found": False, "som_id": None, "box_2d": None, "confidence": 0.0, "reason": "no_proposals"}
        p = props[0]
        return {"found": True, "som_id": int(p.som_id), "box_2d": list(p.box_1000), "center_xyz": np.asarray(p.center_xyz, dtype=np.float64).copy(), "half_xyz": np.asarray(p.half_xyz, dtype=np.float64).copy(), "confidence": 0.85, "reason": f"stub_match:{object_desc}"}


__all__ = ["DEFAULT_HEAD_T_CV", "DynamicShadowCam", "ShadowMarvinEnv", "ShadowObject", "StubVLMPlanner"]
