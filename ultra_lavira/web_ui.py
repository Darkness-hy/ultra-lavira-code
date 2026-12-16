"""Ultra-LaViRA Web UI & Live SoM HMI (stdlib HTTP server).

Runs on `0.0.0.0:18880` (accessible directly from LAN or via SSH local port forwarding):
  - Idle mode: live Head D435i + read-only Franka FCI + VA (YOLOE + SAM 2.1) SoM preview (~1.5 Hz + on-demand Scan),
    visual click-on-image drop coordinate selection, top-down workspace map, and clickable object cards.
  - Active run mode: cleanly releases preview camera/FCI, launches isolated `ultra_lavira.run_tabletop --web`
    subprocess (Shadow or safety-gated Real), proxies live SoM frames & interactive `#mark` clicks, streams
    console logs, and provides one-click Emergency Stop (`/tmp/franka_stop` + SIGINT) and graceful stop
    (`/tmp/ultra_lavira_stop`).
  - Recorded clips: serves 30 FPS dual-camera H.264 MP4s with HTTP 206 Range support for in-browser playback
    and direct download.

Usage:
  python3 -u -m ultra_lavira.web_ui --port 18880
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import http.server
import json
import os
import platform
import re
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.request
from urllib.parse import urlparse

import cv2
import numpy as np

from ultra_lavira.core import ra, runner as R8
from ultra_lavira.detector import perceive_scene
from ultra_lavira.franka import env as FE, robot_spec as RS
from ultra_lavira.franka.kin_franka import Chain7, Q_READY, SafeHomePlanner
from ultra_lavira.grasp_geom import evaluate_and_rank
from ultra_lavira.som import render_som
from ultra_lavira.video_rec import REC_SIGNAL_FILE

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(HERE, "static")
VIDEO_DIR = os.path.join(RS.REPO, "logs", "videos")
RUN_LOG_ROOT = os.path.join(RS.REPO, "logs", "runs")


def _read_governor() -> str:
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def _wrist_d405_usb_present() -> bool:
    """Non-intrusive sysfs check for Intel RealSense D405 (8086:0b5b) without opening UVC streams."""
    root = "/sys/bus/usb/devices"
    try:
        for entry in os.listdir(root):
            p_vid = os.path.join(root, entry, "idVendor")
            p_pid = os.path.join(root, entry, "idProduct")
            if os.path.exists(p_vid) and os.path.exists(p_pid):
                with open(p_vid, encoding="utf-8") as fv, open(p_pid, encoding="utf-8") as fp:
                    if fv.read().strip().lower() == "8086" and fp.read().strip().lower() == "0b5b":
                        return True
    except OSError:
        pass
    return False


class UltraLaViRAWebController:
    """Owns idle D435i + read-only FCI preview, isolated Shadow/Real run subprocesses, and E-STOP."""

    def __init__(
        self,
        cell_path: str = FE.DEFAULT_CELL,
        internal_web_port: int = 18881,
        preview_hz: float = 1.5,
        *,
        ik: str = "curobo",
        enable_hw: bool = True,
        video_dir: str | None = None,
        run_log_root: str | None = None,
    ):
        self.cell_path = cell_path
        self.cell = RS.load_cell(RS.resolve(cell_path))
        self.stop_file = FE.configure_stop_file(self.cell)
        self.spec = replace(RS.spec_from_cell(self.cell), max_body_grasp=0.064)
        self.ik = str(ik)
        self.enable_hw = bool(enable_hw)
        self.video_dir = video_dir or VIDEO_DIR
        self.run_log_root = run_log_root or RUN_LOG_ROOT

        FE.install(self.spec, ik=self.ik, cell=self.cell)
        R8.install_policy_lock(ra, ("left",))
        self.ra = ra
        self.client = ra._IK if getattr(ra._IK, "has_yolo", False) or getattr(ra._IK, "has_sam", False) else None
        self.chain = Chain7(self.spec)
        self.ctl = ra.ArmCtl("right", ra.Lut())
        self.ctl.q_cmd = Q_READY.copy()
        self.ctl.q_home = Q_READY.copy()

        self.T_world_base = RS.T_world_base(self.cell)
        self.T_base_world = np.linalg.inv(self.T_world_base)
        self.T_base_cam = RS.T_base_cam(self.cell)
        self.T_usd = self.T_world_base @ self.T_base_cam @ np.diag([1.0, -1.0, -1.0, 1.0])

        self.internal_port = int(internal_web_port)
        self.preview_dt = 1.0 / max(0.2, float(preview_hz))

        self._lock = threading.RLock()
        self._hw_lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._scan_evt = threading.Event()

        self._cam = None
        self._wrist_cam = None
        self._last_wrist_try: float = 0.0
        self._last_fci_try: float = 0.0
        self._last_fci_log_sig: str = ""
        self._cam_K = None
        self._ro = None
        self._grip = None
        self._head_live_cache: tuple[float, bytes] = (0.0, b"")
        self._wrist_live_cache: tuple[float, bytes] = (0.0, b"")

        self.cfg = {
            "task_mode": "auto",
            "target": "",
            "place_x": 0.44,
            "place_y": -0.45,
            "place_z": 0.25,
            "drop_radius": 0.09,
            "max_picks": 3,
            "continuous": True,
            "time_scale": 3.2,
            "max_body_grasp": 0.064,
            "conf": 0.20,
            "video": True,
            "video_fps": 30.0,
        }

        self._last_jpg: bytes = b""
        self._last_objs: list[dict] = []
        self._last_timing: dict = {}
        self._last_table_z: float = RS.TABLE_Z
        self._last_frame_t: float = 0.0
        self._hw_state: dict = {
            "fci_connected": False,
            "fci_mode": "offline" if not self.enable_hw else "unknown",
            "has_errors": False,
            "errors": "",
            "q_deg": [round(float(v), 2) for v in np.degrees(Q_READY)],
            "tcp_base": [0.307, 0.0, 0.487],
            "gripper_mm": None,
            "camera_ok": False,
            "wrist_d405_usb": _wrist_d405_usb_present() if self.enable_hw else False,
            "wrist_cam_live": False,
            "curobo": bool(getattr(self.client, "has_curobo", False)),
            "sam": bool(getattr(self.client, "has_sam", False)),
            "yolo": bool(getattr(self.client, "has_yolo", False)),
            "yolo_text": bool(getattr(self.client, "has_yolo_text", False)),
            "kernel": platform.release(),
            "governor": _read_governor(),
        }

        self._proc: subprocess.Popen | None = None
        self._run_info: dict = {
            "running": False,
            "mode": None,
            "task_mode": None,
            "out_dir": None,
            "started_at": None,
        }
        self._logs: list[str] = []
        self._last_run_summary: dict | None = None
        self._last_run_dir: str | None = None
        self._preview_paused = not self.enable_hw

        os.makedirs(self.video_dir, exist_ok=True)
        self._preview_thr = threading.Thread(target=self._preview_loop, daemon=True, name="ul_preview")

    def start(self):
        if self.enable_hw:
            self._open_preview_hw()
            self._preview_thr.start()
        return self

    def stop(self):
        self._stop_evt.set()
        if self.enable_hw or self._proc is not None:
            self.emergency_stop()
        if self.enable_hw:
            self._close_preview_hw()

    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self._lock:
            self._logs.append(line)
            if len(self._logs) > 260:
                del self._logs[:-260]

    def _open_preview_hw(self):
        if not self.enable_hw:
            return
        with self._hw_lock:
            if self._cam is None:
                from ultra_lavira.franka.hw import AsyncCam, open_head_cam
                for attempt in range(3):
                    try:
                        cam = open_head_cam(self.cell, resample=True, async_read=False)
                        hr = getattr(cam, "health_report", None)
                        if isinstance(hr, dict):
                            vf = float(hr.get("valid_frac", 0.0)) * 100.0
                            zt = hr.get("table_z_in_base")
                            dz = hr.get("table_dz_m")
                            z_str = f"table_z_base={zt * 1000:+.1f}mm" if zt is not None else "table_z_base=N/A"
                            dz_str = f" (dz={dz * 1000:+.1f}mm)" if dz is not None else ""
                            if hr.get("reset_performed"):
                                st_tag = (
                                    "RECOVERED"
                                    if hr.get("ok")
                                    else f"STILL ANOMALOUS ({','.join(hr.get('reasons') or [])})"
                                )
                                self._log(f"Head D435i auto hardware_reset() -> {st_tag}: valid={vf:.1f}% {z_str}{dz_str}")
                            elif not hr.get("ok"):
                                self._log(f"WARNING Head D435i anomaly ({','.join(hr.get('reasons') or [])}): valid={vf:.1f}% {z_str}{dz_str}")
                            else:
                                self._log(f"Head D435i health OK: valid={vf:.1f}% {z_str}{dz_str}")
                        for _ in range(2):
                            fr = cam.read()
                        self._cam = AsyncCam(cam)
                        self._cam_K = np.asarray(fr["intrinsic_matrix"], float)
                        self._hw_state["camera_ok"] = True
                        break
                    except Exception as e:   # noqa: BLE001
                        self._hw_state["camera_ok"] = False
                        self._log(f"camera open retry {attempt + 1}: {type(e).__name__}: {e}")
                        time.sleep(0.5)
            now_m = time.monotonic()
            if self._wrist_cam is None and (now_m - self._last_wrist_try) >= 4.0:
                self._last_wrist_try = now_m
                has_usb = _wrist_d405_usb_present()
                self._hw_state["wrist_d405_usb"] = has_usb
                if has_usb:
                    from ultra_lavira.franka.hw import AsyncCam, close_cam, open_wrist_cam
                    wcam = None
                    try:
                        wcam = open_wrist_cam(self.cell, arm="right", resample=True, async_read=False)
                        if wcam is not None:
                            for _ in range(4):
                                wcam.read()
                            self._wrist_cam = AsyncCam(wcam)
                            self._hw_state["wrist_cam_live"] = True
                    except Exception as e:   # noqa: BLE001
                        if wcam is not None:
                            close_cam(wcam)
                        self._wrist_cam = None
                        self._hw_state["wrist_cam_live"] = False
                        self._log(f"wrist D405 preview skipped: {type(e).__name__}: {e}")
            if (self._ro is None or self._grip is None) and (now_m - self._last_fci_try) >= 4.0:
                self._last_fci_try = now_m
                if self._ro is None:
                    try:
                        from ultra_lavira.franka.hw import FrankyArm
                        self._ro = FrankyArm(self.cell["robot"]["ip"], control=False)
                        with self._lock:
                            self._hw_state["errors"] = ""
                        self._last_fci_log_sig = "connected"
                        self._log("FCI connected (read-only)")
                    except Exception as e:   # noqa: BLE001
                        self._ro = None
                        emsg = str(e).strip()
                        mode_tag = (
                            "offline (brakes/FCI?)"
                            if ("open the brakes" in emsg or '"Other"' in emsg or "current mode" in emsg)
                            else f"offline ({type(e).__name__})"
                        )
                        with self._lock:
                            self._hw_state["fci_connected"] = False
                            self._hw_state["fci_mode"] = mode_tag
                            self._hw_state["errors"] = emsg[:180]
                        sig = f"open:{type(e).__name__}:{emsg[:120]}"
                        if sig != self._last_fci_log_sig:
                            self._last_fci_log_sig = sig
                            self._log(f"FCI connect failed: {type(e).__name__}: {emsg[:180]}")
                if self._grip is None:
                    try:
                        import franky
                        self._grip = franky.Gripper(self.cell["robot"]["ip"])
                        self._log("Gripper FCI connected")
                    except Exception:   # noqa: BLE001
                        self._grip = None

    def _close_preview_hw(self):
        with self._hw_lock:
            from ultra_lavira.franka.hw import close_cam
            if self._wrist_cam is not None:
                close_cam(self._wrist_cam)
                self._wrist_cam = None
                self._hw_state["wrist_cam_live"] = False
            if self._cam is not None:
                close_cam(self._cam)
                self._cam = None
            self._ro = None
            self._grip = None
            time.sleep(0.35)

    def _read_robot_state(self) -> tuple[np.ndarray, float]:
        q_now = Q_READY.copy()
        grip_w = 0.08
        with self._hw_lock:
            if self._ro is not None:
                try:
                    st = self._ro.state()
                    q_now = np.asarray(st["q"], float)
                    T_vl = self.chain.fk("right", q_now)
                    p_tcp_w = T_vl[:3, 3] + T_vl[:3, 0] * float(self.spec.tcp_offset)
                    p_tcp_b = self.T_base_world[:3, :3] @ p_tcp_w + self.T_base_world[:3, 3]
                    with self._lock:
                        self._hw_state.update({
                            "fci_connected": True,
                            "fci_mode": str(st.get("robot_mode", "unknown")),
                            "has_errors": bool(st.get("has_errors", False)),
                            "errors": str(st.get("errors", "")),
                            "q_deg": [round(float(v), 2) for v in np.degrees(q_now)],
                            "tcp_base": [round(float(v), 4) for v in p_tcp_b],
                        })
                except Exception as e:   # noqa: BLE001
                    emsg = str(e).strip()
                    with self._lock:
                        self._hw_state["fci_connected"] = False
                        self._hw_state["fci_mode"] = f"read_err ({type(e).__name__})"
                        self._hw_state["errors"] = emsg[:180]
                    self._last_fci_log_sig = ""
                    self._log(f"FCI state read lost: {type(e).__name__}: {emsg[:180]}")
                    self._ro = None
            if self._grip is not None:
                try:
                    grip_w = float(self._grip.width)
                    with self._lock:
                        self._hw_state["gripper_mm"] = round(grip_w * 1000.0, 1)
                except Exception as e:   # noqa: BLE001
                    with self._lock:
                        self._hw_state["gripper_mm"] = None
                    self._log(f"Gripper FCI lost: {type(e).__name__}: {str(e).strip()[:160]}")
                    self._grip = None
        return q_now, grip_w

    def _place_world(self) -> tuple[np.ndarray, float]:
        with self._lock:
            px = float(self.cfg["place_x"])
            py = float(self.cfg["place_y"])
            pz_above = float(self.cfg["place_z"])
        z_base = float(self.cell.get("table_z_in_base", 0.0)) + pz_above
        pw = RS.base_to_world(self.cell, [px, py, z_base])
        return pw[:2].astype(float), float(pw[2])

    def _do_one_preview_scan(self):
        if not self.enable_hw:
            return
        with self._hw_lock:
            if self._preview_paused:
                return
            now_m = time.monotonic()
            if (
                self._cam is None
                or (self._wrist_cam is None and (now_m - self._last_wrist_try) >= 4.0)
                or ((self._ro is None or self._grip is None) and (now_m - self._last_fci_try) >= 4.0)
            ):
                self._open_preview_hw()
            if self._cam is None:
                return
            try:
                fr = self._cam.read()
                self._cam_K = np.asarray(fr["intrinsic_matrix"], float)
            except Exception as e:   # noqa: BLE001
                self._hw_state["camera_ok"] = False
                self._log(f"camera read err: {e}")
                return

        q_now, grip_w = self._read_robot_state()
        grip_frac = float(np.clip(grip_w / 0.08, 0.0, 1.0))
        obs = {
            "instruction": f"ultra_lavira:{self.cfg.get('task_mode', 'auto')}",
            "vision": {
                "cam_head": {
                    "color": fr["color"],
                    "depth": fr["depth"],
                    "intrinsic_matrix": fr["intrinsic_matrix"],
                    "extrinsic_matrix": self.T_usd,
                }
            },
            "state": {
                "right_arm_joint_state": q_now,
                "left_arm_joint_state": Q_READY,
                "right_ee_joint_state": [grip_frac],
            },
        }
        with self._lock:
            cfg = dict(self.cfg)
        prompts = cfg["target"].strip() if cfg["task_mode"] == "text" and cfg["target"].strip() else None
        self.ctl.obs = obs
        self.ctl.q_cmd = q_now.copy()
        self.ctl.q_home = Q_READY.copy()
        self.ra.MAX_BODY_GRASP = float(cfg["max_body_grasp"])

        res = perceive_scene(
            obs,
            self.client,
            cell=self.cell,
            prompts=prompts,
            conf=float(cfg["conf"]),
            use_depth_fallback=True,
            use_sam=True,
        )
        pxy_w, pz_w = self._place_world()
        objs, _ = evaluate_and_rank(
            res["objs"],
            self.ctl,
            pxy_w,
            pz_w,
            float(cfg["max_body_grasp"]),
            float(res["table_z"]),
            drop_radius=float(cfg["drop_radius"]),
        )

        tm = dict(res["timing_ms"])
        som_rgb = render_som(
            res["rgb"],
            objs,
            status_text=f"LIVE {cfg['task_mode']} | {tm['total_ms']:.0f}ms | LA->VA->RA",
            place_world=[float(pxy_w[0]), float(pxy_w[1]), pz_w],
            cam=obs["vision"]["cam_head"],
        )
        bgr = cv2.cvtColor(som_rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

        serialized = []
        for o in objs:
            c_b = self.T_base_world[:3, :3] @ np.asarray(o["center"], float)[:3] + self.T_base_world[:3, 3]
            serialized.append({
                "mark": int(o["mark"]),
                "id": str(o["id"]),
                "name": str(o["name"]),
                "color": str(o.get("color", "unknown")),
                "src": str(o.get("src", "")),
                "score": round(float(o.get("score", 0.0)), 3),
                "sam_score": round(float(o.get("sam_score", 0.0)), 3),
                "size_mm": [round(float(v) * 2000.0, 1) for v in o["half"]],
                "base_xy": [round(float(c_b[0]), 4), round(float(c_b[1]), 4)],
                "box": [round(float(v), 2) for v in o["box"]],
                "graspable": bool(o.get("graspable", False)),
                "grasp_mode": o.get("grasp_mode"),
                "skip_reason": o.get("skip_reason"),
            })

        has_wrist_usb = _wrist_d405_usb_present()
        wrist_consec = getattr(self._wrist_cam, "_consec_err", 0) if self._wrist_cam is not None else 0
        if (not has_wrist_usb or wrist_consec >= 5) and self._wrist_cam is not None:
            with self._hw_lock:
                if self._wrist_cam is not None:
                    from ultra_lavira.franka.hw import close_cam
                    close_cam(self._wrist_cam)
                    self._wrist_cam = None
                    self._last_wrist_try = time.monotonic()
                    self._log("wrist D405 disconnected/stalled; closed cleanly, will auto-reconnect")
        with self._lock:
            if ok:
                self._last_jpg = enc.tobytes()
            self._last_objs = serialized
            self._last_timing = tm
            self._last_table_z = float(res["table_z"])
            self._last_frame_t = time.time()
            self._hw_state["camera_ok"] = True
            self._hw_state["wrist_d405_usb"] = has_wrist_usb
            self._hw_state["wrist_cam_live"] = bool(self._wrist_cam is not None and has_wrist_usb)
            self._hw_state["governor"] = _read_governor()

    def _preview_loop(self):
        while not self._stop_evt.is_set():
            if self._preview_paused:
                self._stop_evt.wait(0.2)
                continue
            t0 = time.time()
            try:
                self._do_one_preview_scan()
            except Exception as e:   # noqa: BLE001
                self._log(f"preview error: {type(e).__name__}: {e}")
            rem = self.preview_dt - (time.time() - t0)
            if rem > 0:
                self._scan_evt.wait(timeout=rem)
            self._scan_evt.clear()

    def trigger_scan(self, updates: dict | None = None) -> dict:
        if updates:
            self.update_config(updates)
        with self._lock:
            running = self._run_info["running"]
        if running:
            return {"ok": True, "note": "run active; proxying live run frames"}
        self._do_one_preview_scan()
        return {"ok": True, "timing_ms": self._last_timing, "n_objs": len(self._last_objs)}

    def update_config(self, data: dict) -> dict:
        wb = self.cell.get("workspace_base") or {"x": [0.25, 0.80], "y": [-0.45, 0.45]}
        with self._lock:
            if "task_mode" in data and data["task_mode"] in ("auto", "text", "som"):
                self.cfg["task_mode"] = str(data["task_mode"])
            if "target" in data:
                self.cfg["target"] = str(data["target"] or "")
            if "place_x" in data:
                self.cfg["place_x"] = round(float(np.clip(float(data["place_x"]), wb["x"][0], wb["x"][1])), 4)
            if "place_y" in data:
                self.cfg["place_y"] = round(
                    float(np.clip(float(data["place_y"]), min(wb["y"][0], -0.58), max(wb["y"][1], 0.50))), 4
                )
            if "place_z" in data:
                self.cfg["place_z"] = round(float(np.clip(float(data["place_z"]), 0.0, 0.35)), 4)
            if "drop_radius" in data:
                self.cfg["drop_radius"] = round(float(np.clip(float(data["drop_radius"]), 0.03, 0.25)), 4)
            if "max_picks" in data:
                self.cfg["max_picks"] = int(np.clip(int(data["max_picks"]), 1, 30))
            if "continuous" in data:
                self.cfg["continuous"] = bool(data["continuous"])
            if "time_scale" in data:
                self.cfg["time_scale"] = round(float(np.clip(float(data["time_scale"]), 3.0, 10.0)), 2)
            if "max_body_grasp" in data:
                self.cfg["max_body_grasp"] = round(float(np.clip(float(data["max_body_grasp"]), 0.03, 0.078)), 4)
            if "conf" in data:
                self.cfg["conf"] = round(float(np.clip(float(data["conf"]), 0.05, 0.85)), 3)
            if "video" in data:
                self.cfg["video"] = bool(data["video"])
        self._scan_evt.set()
        return {"ok": True, "cfg": dict(self.cfg)}

    def set_drop_from_uv(self, u: float, v: float) -> dict:
        """Unproject image pixel `(u, v)` on the head camera image onto the table plane -> Franka base `(x, y)`."""
        K = self._cam_K if self._cam_K is not None else np.array(
            [[600.4572, 0.0, 320.0], [0.0, 600.4572, 240.0], [0.0, 0.0, 1.0]]
        )
        ray_c = np.array([(float(u) - K[0, 2]) / K[0, 0], (float(v) - K[1, 2]) / K[1, 1], 1.0], float)
        o_b = self.T_base_cam[:3, 3]
        d_b = self.T_base_cam[:3, :3] @ ray_c
        if abs(float(d_b[2])) < 1e-6:
            return {"ok": False, "error": "ray parallel to table"}
        tz_b = float(self.cell.get("table_z_in_base", 0.0))
        t = (tz_b - float(o_b[2])) / float(d_b[2])
        if t <= 0.05 or t > 4.0:
            return {"ok": False, "error": "clicked point not on table plane"}
        p_b = o_b + t * d_b
        wb = self.cell.get("workspace_base") or {"x": [0.25, 0.80], "y": [-0.45, 0.45]}
        y_lo = min(float(wb["y"][0]), -0.58)
        y_hi = max(float(wb["y"][1]), 0.50)
        in_ws = (wb["x"][0] <= p_b[0] <= wb["x"][1]) and (y_lo <= p_b[1] <= y_hi)
        x_clamped = round(float(np.clip(p_b[0], wb["x"][0], wb["x"][1])), 3)
        y_clamped = round(float(np.clip(p_b[1], y_lo, y_hi)), 3)
        self.update_config({"place_x": x_clamped, "place_y": y_clamped})
        if self.enable_hw and not self._run_info["running"]:
            try:
                self._do_one_preview_scan()
            except Exception:   # noqa: BLE001
                pass
        pxy_w, pz_w = self._place_world()
        self._log(f"Drop point set via click ({u:.0f},{v:.0f}) -> base=({x_clamped:.3f}, {y_clamped:.3f}) in_ws={in_ws}")
        return {
            "ok": True,
            "in_workspace": bool(in_ws),
            "place_base": [x_clamped, y_clamped],
            "place_world": [round(float(pxy_w[0]), 4), round(float(pxy_w[1]), 4), round(pz_w, 4)],
        }

    def start_run(self, req: dict) -> dict:
        with self._lock:
            if self._run_info["running"]:
                return {"ok": False, "error": "A run is already active"}
        self.update_config(req)
        mode = str(req.get("mode", "shadow")).lower()
        if mode not in ("shadow", "real"):
            return {"ok": False, "error": f"Invalid mode {mode!r}"}
        if mode == "real" and not bool(req.get("confirm_real")):
            return {"ok": False, "error": "Real-robot execution requires explicit confirm_real=true"}

        with self._lock:
            cfg = dict(self.cfg)
        if cfg["task_mode"] == "text" and not cfg["target"].strip():
            return {"ok": False, "error": "Text mode requires a target object phrase"}

        stop_file = os.environ.get("FRANKA_STOP_FILE", self.stop_file)
        graceful_stop_file = os.environ.get("ULTRA_LAVIRA_STOP_FILE", "/tmp/ultra_lavira_stop")
        for sf in (stop_file, graceful_stop_file):
            try:
                if sf and os.path.exists(sf):
                    os.remove(sf)
            except OSError:
                pass

        tag = time.strftime("%Y%m%d_%H%M%S") + f"_web_ul_{cfg['task_mode']}_{mode}"
        out_dir = os.path.join(self.run_log_root, tag)
        os.makedirs(out_dir, exist_ok=True)

        cmd = [
            sys.executable, "-u", "-m", "ultra_lavira.run_tabletop",
            f"--{mode}",
            "--cell", self.cell_path,
            "--ik", self.ik,
            "--mode", cfg["task_mode"],
            "--place", f"{cfg['place_x']},{cfg['place_y']}",
            "--place-z", str(cfg["place_z"]),
            "--drop-radius", str(cfg["drop_radius"]),
            "--max-picks", str(cfg["max_picks"]),
            "--time-scale", str(cfg["time_scale"]),
            "--max-body-grasp", str(cfg["max_body_grasp"]),
            "--conf", str(cfg["conf"]),
            "--web", "--web-port", str(self.internal_port),
            "--out", out_dir,
        ]
        if cfg.get("continuous"):
            cmd.append("--continuous")
        if cfg["task_mode"] == "text":
            cmd += ["--target", cfg["target"].strip()]
        cmd += ["--video-fps", str(cfg.get("video_fps", 30.0))]
        if cfg["video"]:
            cmd.append("--video")
        if mode == "real":
            cmd.append("--yes")
        if mode == "shadow" and not self._hw_state.get("fci_connected"):
            cmd.append("--no-robot")

        self._preview_paused = True
        if self.enable_hw:
            self._close_preview_hw()

        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "2")
        env["PYTHONPATH"] = RS.REPO
        env["FRANKA_STOP_FILE"] = stop_file
        env["ULTRA_LAVIRA_STOP_FILE"] = graceful_stop_file

        self._log(f"LAUNCH {mode.upper()} ({cfg['task_mode']}) -> {os.path.basename(out_dir)}")
        proc = subprocess.Popen(
            cmd,
            cwd=RS.REPO,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self._lock:
            self._proc = proc
            self._run_info = {
                "running": True,
                "mode": mode,
                "task_mode": cfg["task_mode"],
                "out_dir": out_dir,
                "started_at": time.time(),
                "recording": bool(cfg["video"]),
            }
        threading.Thread(target=self._watch_proc, args=(proc, out_dir), daemon=True, name="ul_run_watch").start()
        return {"ok": True, "out_dir": out_dir, "mode": mode, "task_mode": cfg["task_mode"]}

    def _watch_proc(self, proc: subprocess.Popen, out_dir: str):
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                txt = line.rstrip("\r\n")
                if txt:
                    self._log(txt)
            rc = proc.wait()
            self._log(f"RUN FINISHED exit_code={rc}")
        except Exception as e:   # noqa: BLE001
            self._log(f"run watcher err: {e}")
        finally:
            sp = os.path.join(out_dir, "summary.json")
            summary = None
            if os.path.exists(sp):
                try:
                    with open(sp, encoding="utf-8") as sf:
                        summary = json.load(sf)
                except Exception:   # noqa: BLE001
                    summary = None
            with self._lock:
                self._proc = None
                self._run_info["running"] = False
                self._run_info["recording"] = False
                self._last_run_dir = out_dir
                if summary is not None:
                    self._last_run_summary = {
                        "mode": summary.get("mode"),
                        "task_mode": summary.get("task_mode"),
                        "status": summary.get("status"),
                        "actions": summary.get("actions"),
                        "picks": len(summary.get("picks") or []),
                        "places_done": sum(1 for p in (summary.get("places") or []) if p.get("done")),
                        "clips": int((summary.get("safety") or {}).get("n_clip") or 0),
                        "rejects": int((summary.get("safety") or {}).get("n_reject") or 0),
                        "min_body_clear": ((summary.get("minima") or {}).get("right.body_clearance") or {}).get("value"),
                        "real_q_drift_deg": summary.get("real_q_drift_deg"),
                        "agent_error": summary.get("agent_error"),
                        "out_dir": out_dir,
                    }
            if self.enable_hw:
                time.sleep(0.4)
                self._preview_paused = False
                self._open_preview_hw()
                self._scan_evt.set()

    def toggle_record(self, enable=None) -> dict:
        """Toggle 30 FPS dual-camera (head + wrist) recording: pre-run config when idle, live start/stop mid-run."""
        sig_file = os.environ.get("ULTRA_LAVIRA_REC_SIGNAL_FILE", REC_SIGNAL_FILE)
        with self._lock:
            running = bool(self._run_info.get("running"))
            if running:
                cur = bool(self._run_info.get("recording"))
                nxt = (not cur) if enable is None else bool(enable)
                self._run_info["recording"] = nxt
                self.cfg["video"] = nxt
            else:
                cur = bool(self.cfg.get("video", True))
                nxt = (not cur) if enable is None else bool(enable)
                self.cfg["video"] = nxt
            fps = float(self.cfg.get("video_fps", 30.0))
        if running:
            try:
                with open(sig_file, "w", encoding="utf-8") as f:
                    f.write("on" if nxt else "off")
            except OSError as e:
                return {"ok": False, "error": str(e)}
            self._log(f"LIVE 30FPS DUAL-CAM RECORDING -> {'STARTED' if nxt else 'STOPPED (saving MP4s)'}")
        else:
            self._log(f"AUTO 30FPS DUAL-CAM RECORDING -> {'ON' if nxt else 'OFF'}")
        return {"ok": True, "running": running, "recording": nxt, "video": nxt, "video_fps": fps}

    def recover_and_home(self) -> dict:
        """One-click recovery from RobotMode.Reflex: recover_from_errors(), lift safely, and return to Q_READY."""
        with self._lock:
            if self._run_info["running"]:
                return {"ok": False, "error": "Please stop the active run before recovering to Q_READY"}
        self._preview_paused = True
        if self.enable_hw:
            self._close_preview_hw()
        err_msg = None
        try:
            from ultra_lavira.franka.hw import FrankaHand, FrankyArm

            arm = FrankyArm(self.cell["robot"]["ip"], control=True, dynamics=0.12, dynamics_max=0.8)
            arm.recover()
            q0 = arm.read_q()
            planner = SafeHomePlanner(self.cell, self.spec)
            tcp0 = planner.tcp_base(q0)
            wps = []
            if float(q0[3]) < np.radians(-152.0) or float(tcp0[0]) < 0.28:
                q_esc = q0.copy()
                q_esc[1] = max(float(q0[1]), np.radians(-30.0))
                q_esc[3] = np.radians(-120.0)
                q_esc[5] = np.radians(90.0)
                wps.append(q_esc)
            elif tcp0[2] < 0.25:
                q_up = planner.solve(np.r_[tcp0[:2], max(0.28, tcp0[2] + 0.14)], 0.0, q0)
                if q_up is not None:
                    wps.append(q_up)
            wps.append(Q_READY.copy())
            planner.check_path(wps, q0, "web_recover_to_ready", n=40)
            arm.move_joints(wps, dynamics=0.12)
            hand = FrankaHand(self.cell["robot"]["ip"], speed=0.15, force=40.0)
            hand.open()
            arm.stop()
            self._log("RECOVER & HOME completed: back at Q_READY, gripper open")
        except Exception as e:   # noqa: BLE001
            err_msg = f"{type(e).__name__}: {e}"
            self._log(f"RECOVER & HOME failed: {err_msg}")
        finally:
            if self.enable_hw:
                time.sleep(0.35)
                self._preview_paused = False
                self._open_preview_hw()
                self._scan_evt.set()
        return {"ok": err_msg is None, "error": err_msg}

    def graceful_stop(self) -> dict:
        """Cleanly stop continuous watching: finish current drop if in progress, park at Q_READY, and exit."""
        graceful_stop_file = os.environ.get("ULTRA_LAVIRA_STOP_FILE", "/tmp/ultra_lavira_stop")
        try:
            with open(graceful_stop_file, "w", encoding="utf-8") as f:
                f.write("stop\n")
        except OSError:
            pass
        self._log(f"GRACEFUL STOP requested ({graceful_stop_file} -> finish & return to Q_READY)")
        with self._lock:
            proc = self._proc

        def _reap_if_hung(p):
            if p is None:
                return
            for _ in range(180):
                if p.poll() is not None:
                    return
                time.sleep(0.1)
            if p.poll() is None:
                self._log("GRACEFUL STOP watchdog: subprocess hung >18s, sending SIGTERM...")
                try:
                    p.terminate()
                except Exception:   # noqa: BLE001
                    pass
                time.sleep(3.0)
                if p.poll() is None:
                    self._log("GRACEFUL STOP watchdog: forcing SIGKILL to release cameras & FCI")
                    try:
                        p.kill()
                    except Exception:   # noqa: BLE001
                        pass

        if proc is not None and proc.poll() is None:
            threading.Thread(target=_reap_if_hung, args=(proc,), daemon=True, name="ul_stop_watchdog").start()
        return {"ok": True}

    def emergency_stop(self) -> dict:
        stop_file = os.environ.get("FRANKA_STOP_FILE", self.stop_file)
        try:
            with open(stop_file, "w", encoding="utf-8") as f:
                f.write("stop\n")
        except OSError:
            pass
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
            except Exception:   # noqa: BLE001
                pass
        self._log(f"EMERGENCY STOP triggered ({stop_file} + SIGINT)")
        return {"ok": True, "stop_file": stop_file}

    def forward_select(self, mark: str) -> dict:
        with self._lock:
            running = self._run_info["running"]
        if not running:
            return {"ok": False, "error": "No active SoM run; click 'Run Shadow' or 'Run Real' in SoM mode first"}
        url = f"http://127.0.0.1:{self.internal_port}/select?mark={mark}"
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:   # noqa: BLE001
            return {"ok": False, "error": f"forward select failed: {e}"}

    def render_last_video(self) -> tuple[int, dict]:
        return 501, {
            "ok": False,
            "error": (
                "Offline AR shadow replay renderer is not included in this standalone release; "
                "use 30 FPS dual-camera MP4 recording (--video) instead."
            ),
        }

    def list_videos(self) -> list[dict]:
        out = []
        if not os.path.isdir(self.video_dir):
            return out
        for fn in sorted(os.listdir(self.video_dir), reverse=True):
            if not fn.endswith(".mp4"):
                continue
            p = os.path.join(self.video_dir, fn)
            try:
                st = os.stat(p)
                out.append({
                    "name": fn,
                    "url": f"/videos/{fn}",
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "mtime": int(st.st_mtime),
                })
            except OSError:
                continue
        return out

    @staticmethod
    def _encode_cam_jpg(cam, max_w: int = 960, quality: int = 80) -> bytes:
        if cam is None:
            return b""
        try:
            fr = cam.read()
            rgb = fr.get("color") if isinstance(fr, dict) else None
            if rgb is None:
                return b""
            arr = np.asarray(rgb, np.uint8)[..., :3]
            h, w = arr.shape[:2]
            if w > max_w:
                nh = max(1, int(round(h * max_w / float(w))))
                arr = cv2.resize(arr, (max_w, nh), interpolation=cv2.INTER_AREA)
            bgr = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            return enc.tobytes() if ok else b""
        except Exception:   # noqa: BLE001
            return b""

    def _proxy_internal_jpg(self, path: str, timeout: float = 0.4) -> bytes:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.internal_port}{path}", timeout=timeout) as r:
                if r.status == 200:
                    return r.read() or b""
        except Exception:   # noqa: BLE001
            pass
        return b""

    def get_frame_jpg(self) -> bytes:
        with self._lock:
            running = self._run_info["running"]
            fallback = self._last_jpg
        if running:
            data = self._proxy_internal_jpg("/som.jpg", timeout=0.5)
            if data:
                with self._lock:
                    self._last_jpg = data
                return data
        return fallback

    def get_head_live_jpg(self) -> bytes:
        now = time.monotonic()
        with self._lock:
            running = self._run_info["running"]
            ts, cached = self._head_live_cache
            fallback = self._last_jpg
        if cached and (now - ts) < 0.08:
            return cached
        data = b""
        if running:
            data = self._proxy_internal_jpg("/head_live.jpg", timeout=0.4)
        else:
            cam = self._cam
            if cam is not None:
                data = self._encode_cam_jpg(cam, max_w=960, quality=80)
        if data:
            with self._lock:
                self._head_live_cache = (now, data)
            return data
        return cached or fallback

    def get_wrist_jpg(self) -> bytes:
        now = time.monotonic()
        with self._lock:
            running = self._run_info["running"]
            ts, cached = self._wrist_live_cache
        if cached and (now - ts) < 0.08:
            return cached
        data = b""
        if running:
            data = self._proxy_internal_jpg("/wrist.jpg", timeout=0.4)
            if data:
                with self._lock:
                    self._wrist_live_cache = (now, data)
                    self._hw_state["wrist_cam_live"] = True
                return data
            return cached if (cached and (now - ts) < 2.0) else b""
        wcam = self._wrist_cam
        if wcam is not None:
            data = self._encode_cam_jpg(wcam, max_w=640, quality=80)
            if data:
                with self._lock:
                    self._wrist_live_cache = (now, data)
                    self._hw_state["wrist_cam_live"] = True
                return data
        return b""

    def get_status(self) -> dict:
        with self._lock:
            running = self._run_info["running"]
            run_info = dict(self._run_info)
            cfg = dict(self.cfg)
            hw = dict(self._hw_state)
            objs = list(self._last_objs)
            timing = dict(self._last_timing)
            logs = list(self._logs[-80:])
            last_sum = dict(self._last_run_summary) if self._last_run_summary else None
            frame_t = self._last_frame_t

        som_live = None
        if running:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.internal_port}/state", timeout=0.4) as r:
                    som_live = json.loads(r.read().decode("utf-8"))
                    if som_live.get("objs"):
                        objs = som_live["objs"]
            except Exception:   # noqa: BLE001
                pass

        wb = self.cell.get("workspace_base") or {"x": [0.25, 0.80], "y": [-0.45, 0.45]}
        cam_b = [round(float(v), 3) for v in self.T_base_cam[:2, 3]]
        return {
            "ok": True,
            "t": time.time(),
            "frame_age_s": round(max(0.0, time.time() - frame_t), 2) if frame_t else None,
            "hw": hw,
            "cfg": cfg,
            "workspace_base": wb,
            "cam_base_xy": cam_b,
            "run": run_info,
            "som_live": som_live,
            "objs": objs,
            "timing_ms": timing,
            "logs": logs,
            "last_summary": last_sum,
            "videos": self.list_videos(),
        }


class _ReuseServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(ctrl: UltraLaViRAWebController):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, ctype: str, body: bytes):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, obj: dict, code: int = 200):
            self._send(code, "application/json; charset=utf-8", json.dumps(obj, default=str).encode("utf-8"))

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            raw = self.rfile.read(n)
            try:
                return json.loads(raw.decode("utf-8")) or {}
            except Exception:   # noqa: BLE001
                return {}

        def _serve_video(self, fname: str):
            safe = os.path.basename(fname)
            path = os.path.join(ctrl.video_dir, safe)
            if not safe.endswith(".mp4") or not os.path.isfile(path):
                self._send(404, "text/plain", b"video not found")
                return
            size = os.path.getsize(path)
            rng = self.headers.get("Range")
            if rng:
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                    end = min(end, size - 1)
                    if start > end or start >= size:
                        self.send_error(416)
                        return
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    try:
                        with open(path, "rb") as f:
                            f.seek(start)
                            self.wfile.write(f.read(length))
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    return
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            try:
                with open(path, "rb") as f:
                    self.wfile.write(f.read())
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                idx = os.path.join(STATIC_DIR, "index.html")
                with open(idx, "rb") as f:
                    self._send(200, "text/html; charset=utf-8", f.read())
            elif u.path in ("/api/status", "/api/state"):
                self._send_json(ctrl.get_status())
            elif u.path == "/api/frame.jpg":
                data = ctrl.get_frame_jpg()
                if not data:
                    self._send(204, "image/jpeg", b"")
                else:
                    self._send(200, "image/jpeg", data)
            elif u.path == "/api/head_live.jpg":
                data = ctrl.get_head_live_jpg()
                if not data:
                    self._send(204, "image/jpeg", b"")
                else:
                    self._send(200, "image/jpeg", data)
            elif u.path == "/api/wrist.jpg":
                data = ctrl.get_wrist_jpg()
                if not data:
                    self._send(204, "image/jpeg", b"")
                else:
                    self._send(200, "image/jpeg", data)
            elif u.path.startswith("/videos/"):
                self._serve_video(u.path[len("/videos/"):])
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self):
            u = urlparse(self.path)
            body = self._read_json()
            if u.path == "/api/config":
                self._send_json(ctrl.update_config(body))
            elif u.path == "/api/scan":
                self._send_json(ctrl.trigger_scan(body))
            elif u.path == "/api/set_drop_uv":
                self._send_json(ctrl.set_drop_from_uv(float(body.get("u", 320)), float(body.get("v", 240))))
            elif u.path == "/api/run":
                self._send_json(ctrl.start_run(body))
            elif u.path == "/api/select":
                self._send_json(ctrl.forward_select(str(body.get("mark", ""))))
            elif u.path == "/api/recover":
                self._send_json(ctrl.recover_and_home())
            elif u.path == "/api/graceful_stop":
                self._send_json(ctrl.graceful_stop())
            elif u.path == "/api/stop":
                self._send_json(ctrl.emergency_stop())
            elif u.path == "/api/render_video":
                code, payload = ctrl.render_last_video()
                self._send_json(payload, code=code)
            elif u.path == "/api/record_toggle":
                en = body.get("enable") if "enable" in body else None
                self._send_json(ctrl.toggle_record(enable=en))
            else:
                self._send_json({"ok": False, "error": "unknown endpoint"}, code=404)

    return Handler


def main(argv=None):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    try:
        cv2.setNumThreads(2)
    except Exception:   # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18880)
    ap.add_argument("--internal-port", type=int, default=18881)
    ap.add_argument("--cell", default=FE.DEFAULT_CELL)
    ap.add_argument("--ik", default="curobo", choices=["curobo", "dls"])
    ap.add_argument("--hz", type=float, default=1.5, help="idle live preview refresh rate (Hz)")
    a = ap.parse_args(argv)

    ctrl = UltraLaViRAWebController(
        cell_path=a.cell,
        internal_web_port=a.internal_port,
        preview_hz=a.hz,
        ik=a.ik,
    ).start()
    srv = _ReuseServer((a.host, a.port), make_handler(ctrl))

    def _sig(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _sig)
    print(f"[ultra_lavira_web] Web UI listening on http://{a.host}:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        ctrl.stop()


if __name__ == "__main__":
    main()
