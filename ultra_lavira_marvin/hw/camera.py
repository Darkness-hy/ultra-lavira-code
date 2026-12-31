"""Self-contained camera client and offline camera adapters for Marvin Pro (never imports rclpy)."""
from __future__ import annotations

import atexit
import json
import os
import shlex
import socket
import struct
import subprocess
import threading
import time
import weakref
from typing import Any, Sequence

import numpy as np

from .ros2_cam_bridge import (
    DEFAULT_CAM_CONFIG,
    DEFAULT_RMW_IMPLEMENTATION,
    DEFAULT_ROS_DOMAIN_ID,
    DEFAULT_SOCK_PATH,
    decode_frame_packet,
    recv_frame_packet,
)

_BRIDGE_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ros2_cam_bridge.py")

SIM_K: dict[str, float] = {"cam_head": 288.13254097, "cam_left_wrist": 397.0, "cam_right_wrist": 397.0}
DEFAULT_PINHOLE_K: dict[str, np.ndarray] = {
    "cam_head": np.array([[606.0, 0.0, 320.0], [0.0, 606.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    "cam_left_wrist": np.array([[648.0, 0.0, 640.0], [0.0, 648.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    "cam_right_wrist": np.array([[648.0, 0.0, 640.0], [0.0, 648.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64),
}


class NpzCam:
    """Static RGB-D camera backed by an offline `.npz` dump."""

    def __init__(self, npz_path: str, cam: str):
        d = np.load(npz_path)
        self.name = str(cam)
        self.f = {k: d[f"{cam}__{k}"] for k in ("color", "depth", "intrinsic_matrix", "extrinsic_matrix") if f"{cam}__{k}" in d}
        self.K = np.asarray(self.f["intrinsic_matrix"], np.float64).reshape(3, 3) if "intrinsic_matrix" in self.f else DEFAULT_PINHOLE_K.get(self.name, DEFAULT_PINHOLE_K["cam_head"]).copy()
        self.dist = np.zeros(5, dtype=np.float64)

    def read(self) -> dict[str, Any]:
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.f.items()}


class SimIntrinsics:
    """Resample frames onto canonical undistorted pinhole `(W, H, fx=fy=SIM_K[name])`."""

    def __init__(self, cam, name: str, W: int = 640, H: int = 480):
        self.cam, self.name, self.W, self.H, self._map = cam, str(name), int(W), int(H), None
        f = float(SIM_K.get(self.name, SIM_K["cam_head"]))
        self.K = np.array([[f, 0.0, self.W / 2.0], [0.0, f, self.H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.dist = np.zeros(5, dtype=np.float64)

    def read(self) -> dict[str, Any]:
        import cv2
        fr = self.cam.read()
        K0 = np.asarray(fr["intrinsic_matrix"], dtype=np.float64).reshape(3, 3)
        if self._map is None or not np.allclose(self._map[0], K0):
            u, v = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
            x, y = (u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]
            dist = getattr(self.cam, "dist", None)
            if dist is not None and np.any(np.abs(dist) > 0):
                pix, _ = cv2.projectPoints(np.stack([x.ravel(), y.ravel(), np.ones(x.size)], 1).astype(np.float64), np.zeros(3), np.zeros(3), K0, np.asarray(dist, np.float64))
                mx, my = pix[:, 0, 0].reshape(self.H, self.W).astype(np.float32), pix[:, 0, 1].reshape(self.H, self.W).astype(np.float32)
            else:
                mx, my = (K0[0, 0] * x + K0[0, 2]).astype(np.float32), (K0[1, 1] * y + K0[1, 2]).astype(np.float32)
            self._map = (K0, mx, my)
        _, mx, my = self._map
        color = cv2.remap(np.asarray(fr["color"]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        depth = cv2.remap(np.asarray(fr["depth"], np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out: dict[str, Any] = {"color": color, "depth": depth, "intrinsic_matrix": self.K.copy()}
        if "extrinsic_matrix" in fr:
            out["extrinsic_matrix"] = fr["extrinsic_matrix"]
        return out


class Ros2CamBridgeClient:
    """Unix-socket client for `ros2_cam_bridge.py`, lazily spawning it under system Python."""

    def __init__(
        self, sock_path: str = DEFAULT_SOCK_PATH, auto_start: bool = True, cam_config: dict | None = None,
        ros_setup: str = "/opt/ros/humble/setup.bash", sys_python: str = "/usr/bin/python3",
        ros_domain_id: int = DEFAULT_ROS_DOMAIN_ID, rmw_implementation: str = DEFAULT_RMW_IMPLEMENTATION,
        timeout: float = 5.0, start_timeout: float = 10.0,
    ):
        self.sock_path, self.auto_start, self.cam_config = str(sock_path), bool(auto_start), cam_config
        self.ros_setup, self.sys_python = str(ros_setup), str(sys_python)
        self.ros_domain_id, self.rmw_implementation = int(ros_domain_id), str(rmw_implementation)
        self.timeout, self.start_timeout = float(timeout), float(start_timeout)
        self._lock, self._proc = threading.Lock(), None
        ref = weakref.ref(self)
        self._atexit_cb = lambda r=ref: r().close() if r() is not None else None
        atexit.register(self._atexit_cb)
        if self.auto_start and not self.ping(timeout=0.3):
            self._start_bridge()

    def _start_bridge(self) -> None:
        if not os.path.isfile(_BRIDGE_SCRIPT):
            raise FileNotFoundError(f"[camera] bridge script not found: {_BRIDGE_SCRIPT}")
        parts = [self.sys_python, _BRIDGE_SCRIPT, "--sock", self.sock_path]
        if self.cam_config is not None:
            parts += ["--config-json", json.dumps(self.cam_config, separators=(",", ":"))]
        cmd = f"source {shlex.quote(self.ros_setup)} && exec " + " ".join(shlex.quote(p) for p in parts)
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        env["ROS_DOMAIN_ID"], env["RMW_IMPLEMENTATION"] = str(self.ros_domain_id), self.rmw_implementation
        self._proc = subprocess.Popen(["/bin/bash", "-lc", cmd], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.start_timeout:
            if self._proc.poll() is not None:
                err = self._proc.stderr.read().decode("utf-8", "replace") if self._proc.stderr else ""
                raise RuntimeError(f"[camera] ros2_cam_bridge exited (rc={self._proc.returncode}): {err.strip()}")
            if self.ping(timeout=0.25):
                return
            time.sleep(0.1)
        self.close()
        raise RuntimeError(f"[camera] ros2_cam_bridge timeout opening {self.sock_path}")

    def _request(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        req = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        with self._lock:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.settimeout(self.timeout if timeout is None else float(timeout))
                sock.connect(self.sock_path)
                sock.sendall(struct.pack("!I", len(req)) + req)
                return recv_frame_packet(sock)
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

    def ping(self, timeout: float = 0.5) -> bool:
        try:
            r = self._request({"cmd": "ping"}, timeout=timeout)
            return bool(r.get("ok") and r.get("pong"))
        except Exception:
            return False

    def list_cams(self, timeout: float = 1.0) -> list[str]:
        return list(self._request({"cmd": "list"}, timeout=timeout).get("cams") or [])

    def get_frame(self, cam: str, timeout: float | None = None) -> dict[str, Any]:
        return self._request({"cam": str(cam)}, timeout=timeout)

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()


class Ros2MarvinCam:
    def __init__(self, client: Ros2CamBridgeClient, name: str, K_override=None, dist_override=None, depth_corr=None, default_K=None, retries: int = 25, retry_sleep: float = 0.20):
        self.client, self.name = client, str(name)
        self.K_override = None if K_override is None else np.asarray(K_override, np.float64).reshape(3, 3)
        self.dist_override = None if dist_override is None else np.asarray(dist_override, np.float64).reshape(-1)
        self.depth_corr = None if depth_corr is None else (float(depth_corr[0]), float(depth_corr[1]))
        self.default_K = DEFAULT_PINHOLE_K.get(self.name, DEFAULT_PINHOLE_K["cam_head"]).copy() if default_K is None else np.asarray(default_K, np.float64).reshape(3, 3)
        self.retries, self.retry_sleep = max(1, int(retries)), float(retry_sleep)
        self.K = self.K_override.copy() if self.K_override is not None else self.default_K.copy()
        self.dist = self.dist_override.copy() if self.dist_override is not None else np.zeros(5, np.float64)

    def read(self) -> dict[str, Any]:
        fr, last_err = None, None
        for i in range(self.retries):
            try:
                fr = self.client.get_frame(self.name)
                break
            except Exception as e:
                last_err = e
                if i + 1 < self.retries and self.retry_sleep > 0:
                    time.sleep(self.retry_sleep)
        if fr is None:
            raise RuntimeError(f"[camera] {self.name}: read failed: {last_err}")
        color, depth = np.ascontiguousarray(fr["color"], np.uint8), np.ascontiguousarray(fr["depth"], np.float32)
        ch, cw = color.shape[:2]
        if depth.shape != (ch, cw):
            import cv2
            depth = cv2.resize(depth, (cw, ch), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        if self.depth_corr is not None:
            a, b = self.depth_corr
            valid = np.isfinite(depth) & (depth > 0.0)
            depth = depth.copy()
            depth[valid] = depth[valid] / (1.0 + a + b * depth[valid])
        depth[~np.isfinite(depth) | (depth <= 0.0)] = 0.0
        K = self.K_override.copy() if self.K_override is not None else (np.asarray(fr["intrinsic_matrix"], np.float64).reshape(3, 3) if fr.get("intrinsic_matrix") is not None else self.default_K.copy())
        dist = self.dist_override.copy() if self.dist_override is not None else (np.asarray(fr["dist"], np.float64).reshape(-1) if fr.get("dist") is not None and len(fr["dist"]) else np.zeros(5, np.float64))
        self.K, self.dist = K, dist
        return {"color": color, "depth": depth, "intrinsic_matrix": K}


class NativeUndistortCam:
    """Native-aspect undistorting wrapper with optional even downscaling."""

    def __init__(self, cam, name: str = "", max_width=None, max_height=None):
        self.cam, self.name = cam, str(name or getattr(cam, "name", "") or "")
        self.max_width = int(max_width) if (max_width is not None and int(max_width) >= 2) else None
        self.max_height = int(max_height) if (max_height is not None and int(max_height) >= 2) else None
        self._maps: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self.K, self.dist = np.eye(3, np.float64), np.zeros(5, np.float64)

    def read(self) -> dict[str, Any]:
        import cv2
        fr = self.cam.read()
        color, depth = np.asarray(fr["color"]), np.asarray(fr["depth"], np.float32)
        H, W = color.shape[:2]
        K0 = np.asarray(fr["intrinsic_matrix"], np.float64).reshape(3, 3)
        scale = min(1.0, (self.max_width / W) if self.max_width else 1.0, (self.max_height / H) if self.max_height else 1.0)
        ow, oh = (W, H) if scale >= 1.0 else (max(2, int(round(W * scale)) & ~1), max(2, int(round(H * scale)) & ~1))
        K_out = K0.copy()
        if (ow, oh) != (W, H):
            K_out[0, [0, 2]] *= ow / W
            K_out[1, [1, 2]] *= oh / H
        dist = getattr(self.cam, "dist", None)
        if dist is not None and np.any(np.abs(dist) > 1e-12):
            m1, m2 = cv2.initUndistortRectifyMap(K0, np.asarray(dist, np.float64).reshape(1, -1), np.eye(3), K_out, (ow, oh), cv2.CV_32FC1)
            color = cv2.remap(color, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            depth = cv2.remap(depth, m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        elif (ow, oh) != (W, H):
            color = cv2.resize(color, (ow, oh), interpolation=cv2.INTER_AREA)
            depth = cv2.resize(depth, (ow, oh), interpolation=cv2.INTER_NEAREST)
        self.K = K_out.copy()
        out: dict[str, Any] = {"color": np.ascontiguousarray(color, np.uint8), "depth": np.ascontiguousarray(depth, np.float32), "intrinsic_matrix": K_out}
        if "extrinsic_matrix" in fr:
            out["extrinsic_matrix"] = fr["extrinsic_matrix"]
        return out


def make_real_cams(cell: dict[str, Any], client: Ros2CamBridgeClient | None = None, auto_start: bool = True, wrap_sim_intrinsics: bool | None = None) -> dict[str, Any]:
    cc, ros2 = cell.get("cameras") or {}, cell.get("ros2") or {}
    names = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    bridge_cfg = {n: {**DEFAULT_CAM_CONFIG[n], **{k: (cc.get(n) or {})[k] for k in ("color_topic", "depth_topic", "depth_fallback_topic", "info_topic", "depth_scale") if isinstance(cc.get(n), dict) and k in cc[n]}} for n in names}
    client = client or Ros2CamBridgeClient(sock_path=ros2.get("sock_path", DEFAULT_SOCK_PATH), auto_start=auto_start, cam_config=bridge_cfg, ros_domain_id=int(ros2.get("domain_id", DEFAULT_ROS_DOMAIN_ID)), rmw_implementation=str(ros2.get("rmw_implementation", DEFAULT_RMW_IMPLEMENTATION)))
    out = {}
    for n in names:
        src = cc.get(n) if isinstance(cc.get(n), dict) else {}
        raw = Ros2MarvinCam(client, n, src.get("K_override"), src.get("dist_override"), src.get("depth_corr"))
        wrap = wrap_sim_intrinsics if wrap_sim_intrinsics is not None else bool(src.get("wrap_sim_intrinsics", cc.get("wrap_sim_intrinsics", True)))
        out[n] = SimIntrinsics(raw, n) if wrap is True else (raw if wrap_sim_intrinsics is False else NativeUndistortCam(raw, n, src.get("max_width"), src.get("max_height")))
    return out


class MarvinCameras:
    """High-level multi-camera container supporting lazy ROS 2 bridge or offline `.npz` sources."""

    def __init__(self, cams: dict[str, Any] | None = None, client: Ros2CamBridgeClient | None = None):
        self.cams: dict[str, Any] = dict(cams or {})
        self.client = client

    @classmethod
    def from_cell(cls, cell: dict[str, Any], *, auto_start: bool = True, wrap_sim_intrinsics: bool | None = None) -> "MarvinCameras":
        ros2, cc = cell.get("ros2") or {}, cell.get("cameras") or {}
        names = ("cam_head", "cam_left_wrist", "cam_right_wrist")
        bcfg = {n: {**DEFAULT_CAM_CONFIG[n], **{k: (cc.get(n) or {})[k] for k in ("color_topic", "depth_topic", "depth_fallback_topic", "info_topic", "depth_scale") if isinstance(cc.get(n), dict) and k in cc[n]}} for n in names}
        cli = Ros2CamBridgeClient(sock_path=ros2.get("sock_path", DEFAULT_SOCK_PATH), auto_start=auto_start, cam_config=bcfg, ros_domain_id=int(ros2.get("domain_id", DEFAULT_ROS_DOMAIN_ID)), rmw_implementation=str(ros2.get("rmw_implementation", DEFAULT_RMW_IMPLEMENTATION)))
        return cls(cams=make_real_cams(cell, client=cli, auto_start=auto_start, wrap_sim_intrinsics=wrap_sim_intrinsics), client=cli)

    @classmethod
    def from_npz(cls, npz_path: str, cam_names: Sequence[str] = ("cam_head", "cam_left_wrist", "cam_right_wrist")) -> "MarvinCameras":
        return cls(cams={n: NpzCam(npz_path, n) for n in cam_names}, client=None)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.cams.keys())

    def __getitem__(self, name: str):
        return self.cams[name]

    def __contains__(self, name: str) -> bool:
        return name in self.cams

    def items(self):
        return self.cams.items()

    def read(self, name: str) -> dict[str, Any]:
        return self.cams[name].read()

    def read_all(self) -> dict[str, dict[str, Any]]:
        return {n: c.read() for n, c in self.cams.items()}

    def close(self) -> None:
        if self.client is not None:
            self.client.close()


__all__ = [
    "DEFAULT_PINHOLE_K", "DEFAULT_SOCK_PATH", "MarvinCameras", "NativeUndistortCam", "NpzCam",
    "Ros2CamBridgeClient", "Ros2MarvinCam", "SIM_K", "SimIntrinsics", "decode_frame_packet", "make_real_cams",
]
