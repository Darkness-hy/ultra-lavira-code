#!/usr/bin/env python3
"""Process-isolated ROS 2 Humble -> Unix socket RGB-D camera bridge (zero top-level rclpy/cv2)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import struct
import threading
import time
from typing import Any, Sequence

import numpy as np

DEFAULT_SOCK_PATH = "/tmp/marvin_cam_bridge.sock"
DEFAULT_ROS_DOMAIN_ID = 24
DEFAULT_RMW_IMPLEMENTATION = "rmw_fastrtps_cpp"

DEFAULT_CAM_CONFIG: dict[str, dict[str, Any]] = {
    "cam_head": {
        "color_topic": "/camera/d435/color/image_raw",
        "depth_topic": "/camera/d435/aligned_depth_to_color/image_raw",
        "depth_fallback_topic": None,
        "info_topic": "/camera/d435/color/camera_info",
        "depth_scale": 0.001,
    },
    "cam_left_wrist": {
        "color_topic": "/camera/left_wrist/image_nv12",
        "depth_topic": "/camera/left_wrist/depth/image_raw",
        "depth_fallback_topic": None,
        "info_topic": "/camera/left_wrist/camera_info",
        "depth_scale": 0.0001,
    },
    "cam_right_wrist": {
        "color_topic": "/camera/right_wrist/image_nv12",
        "depth_topic": "/camera/right_wrist/depth/image_raw",
        "depth_fallback_topic": None,
        "info_topic": "/camera/right_wrist/camera_info",
        "depth_scale": 0.0001,
    },
}


def nv12_to_rgb(nv12_bytes, width: int, height: int, step: int | None = None) -> np.ndarray:
    w, h = int(width), int(height)
    if w <= 0 or h <= 0 or (w % 2) or (h % 2):
        raise ValueError(f"NV12 requires positive even dimensions, got {w}x{h}")
    buf = np.frombuffer(nv12_bytes, np.uint8) if not isinstance(nv12_bytes, np.ndarray) else nv12_bytes.reshape(-1)
    stride = int(step) if (step is not None and int(step) >= w) else w
    uv_rows = h // 2
    if buf.size < stride * (h + uv_rows):
        stride = w if buf.size >= w * (h + uv_rows) else stride
    y = buf[: stride * h].reshape(h, stride)[:, :w].astype(np.float32)
    uv = buf[stride * h : stride * (h + uv_rows)].reshape(uv_rows, stride)[:, :w]
    u = np.repeat(np.repeat(uv[:, 0::2].astype(np.float32) - 128.0, 2, axis=0), 2, axis=1)
    v = np.repeat(np.repeat(uv[:, 1::2].astype(np.float32) - 128.0, 2, axis=0), 2, axis=1)
    r = np.clip(np.rint(y + 1.402 * v), 0, 255).astype(np.uint8)
    g = np.clip(np.rint(y - 0.344136 * u - 0.714136 * v), 0, 255).astype(np.uint8)
    b = np.clip(np.rint(y + 1.772 * u), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.stack((r, g, b), axis=-1))


def rgb_to_nv12(rgb: np.ndarray) -> bytes:
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = np.clip(np.rint(0.299 * r + 0.587 * g + 0.114 * b), 0, 255).astype(np.uint8)
    u = np.clip(np.rint((-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0).reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))), 0, 255).astype(np.uint8)
    v = np.clip(np.rint((0.5 * r - 0.418688 * g - 0.081312 * b + 128.0).reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))), 0, 255).astype(np.uint8)
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2], uv[:, 1::2] = u, v
    return y.tobytes() + uv.tobytes()


def yuv422_to_rgb(data, width: int, height: int, order: str = "yuyv", step: int | None = None) -> np.ndarray:
    w, h = int(width), int(height)
    row = w * 2
    stride = int(step) if (step is not None and int(step) >= row) else row
    pairs = np.frombuffer(data, np.uint8)[: stride * h].reshape(h, stride)[:, :row].reshape(h, w // 2, 4).astype(np.float32)
    if order.lower() in ("yuyv", "yuy2", "yuv422_yuy2"):
        y0, u, y1, v = pairs[..., 0], pairs[..., 1], pairs[..., 2], pairs[..., 3]
    else:
        u, y0, v, y1 = pairs[..., 0], pairs[..., 1], pairs[..., 2], pairs[..., 3]
    y = np.empty((h, w), dtype=np.float32)
    y[:, 0::2], y[:, 1::2] = y0, y1
    uf, vf = np.repeat(u - 128.0, 2, axis=1), np.repeat(v - 128.0, 2, axis=1)
    r = np.clip(np.rint(y + 1.402 * vf), 0, 255).astype(np.uint8)
    g = np.clip(np.rint(y - 0.344136 * uf - 0.714136 * vf), 0, 255).astype(np.uint8)
    b = np.clip(np.rint(y + 1.772 * uf), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.stack((r, g, b), axis=-1))


def decode_color_bytes(data, width: int, height: int, encoding: str, step: int | None = None) -> np.ndarray:
    enc, w, h = str(encoding or "").strip().lower(), int(width), int(height)
    if enc in ("nv12", "yuv420_nv12", "yuv420"):
        return nv12_to_rgb(data, w, h, step=step)
    if enc in ("yuyv", "yuy2", "yuv422_yuy2", "uyvy", "yuv422"):
        return yuv422_to_rgb(data, w, h, order=enc, step=step)
    buf = np.frombuffer(data, dtype=np.uint8)
    if enc in ("rgb8", "bgr8"):
        stride = int(step) if (step is not None and int(step) >= w * 3) else w * 3
        img = buf[: stride * h].reshape(h, stride)[:, : w * 3].reshape(h, w, 3)
        return np.ascontiguousarray(img[..., ::-1] if enc == "bgr8" else img.copy())
    if enc in ("rgba8", "bgra8"):
        stride = int(step) if (step is not None and int(step) >= w * 4) else w * 4
        img = buf[: stride * h].reshape(h, stride)[:, : w * 4].reshape(h, w, 4)[..., :3]
        return np.ascontiguousarray(img[..., ::-1] if enc == "bgra8" else img.copy())
    if enc in ("mono8", "8uc1"):
        stride = int(step) if (step is not None and int(step) >= w) else w
        return np.ascontiguousarray(np.repeat(buf[: stride * h].reshape(h, stride)[:, :w, None], 3, axis=-1))
    raise ValueError(f"Unsupported color encoding: {encoding!r}")


def decode_depth_bytes(data, width: int, height: int, encoding: str, depth_scale: float = 0.001, step: int | None = None) -> np.ndarray:
    enc, w, h = str(encoding or "").strip().lower(), int(width), int(height)
    if enc in ("16uc1", "mono16", "z16", "type_16uc1"):
        stride = int(step) if (step is not None and int(step) >= w * 2) else w * 2
        u16 = np.ascontiguousarray(np.frombuffer(data, np.uint8)[: stride * h].reshape(h, stride)[:, : w * 2]).view(np.uint16).reshape(h, w)
        depth = u16.astype(np.float32) * np.float32(depth_scale)
        depth[u16 == 65535] = 0.0
    elif enc in ("32fc1", "type_32fc1"):
        stride = int(step) if (step is not None and int(step) >= w * 4) else w * 4
        depth = np.ascontiguousarray(np.frombuffer(data, np.uint8)[: stride * h].reshape(h, stride)[:, : w * 4]).view(np.float32).reshape(h, w).copy()
    else:
        raise ValueError(f"Unsupported depth encoding: {encoding!r}")
    depth[~np.isfinite(depth) | (depth <= 0.0)] = 0.0
    return np.ascontiguousarray(depth, dtype=np.float32)


def encode_frame_packet(color: np.ndarray, depth: np.ndarray, K=None, dist=None, stamp: float = 0.0, cam: str = "", extra: dict | None = None) -> bytes:
    c_arr, d_arr = np.ascontiguousarray(color, np.uint8), np.ascontiguousarray(depth, np.float32)
    cb, db = c_arr.tobytes(), d_arr.tobytes()
    hdr: dict[str, Any] = {
        "ok": True, "cam": str(cam), "stamp": float(stamp),
        "color_shape": list(c_arr.shape), "color_dtype": "uint8", "color_nbytes": len(cb),
        "depth_shape": list(d_arr.shape), "depth_dtype": "float32", "depth_nbytes": len(db),
        "intrinsic_matrix": None if K is None else np.asarray(K, np.float64).reshape(3, 3).tolist(),
        "dist": [] if dist is None else np.asarray(dist, np.float64).reshape(-1).tolist(),
    }
    if extra:
        hdr.update({k: v for k, v in extra.items() if k not in hdr})
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    return struct.pack("!I", len(hb)) + hb + cb + db


def encode_error_packet(error_msg: str) -> bytes:
    return encode_json_packet({"ok": False, "error": str(error_msg)})


def encode_json_packet(payload: dict[str, Any]) -> bytes:
    hb = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return struct.pack("!I", len(hb)) + hb


def decode_frame_packet(pkt) -> dict[str, Any]:
    mv = memoryview(pkt)
    if len(mv) < 4:
        raise ValueError("Packet too short")
    hdr_len = struct.unpack("!I", mv[:4])[0]
    hdr_end = 4 + hdr_len
    hdr = json.loads(bytes(mv[4:hdr_end]).decode("utf-8"))
    if not hdr.get("ok", True):
        raise RuntimeError(hdr.get("error", "camera bridge error"))
    c_end = hdr_end + int(hdr["color_nbytes"])
    d_end = c_end + int(hdr["depth_nbytes"])
    color = np.frombuffer(mv[hdr_end:c_end], np.uint8).reshape(tuple(hdr["color_shape"])).copy()
    depth = np.frombuffer(mv[c_end:d_end], np.float32).reshape(tuple(hdr["depth_shape"])).copy()
    K = None if hdr.get("intrinsic_matrix") is None else np.asarray(hdr["intrinsic_matrix"], np.float64).reshape(3, 3)
    return {"color": color, "depth": depth, "intrinsic_matrix": K, "dist": np.asarray(hdr.get("dist") or [], np.float64), "stamp": float(hdr.get("stamp", 0.0)), "cam": str(hdr.get("cam", "")), "header": hdr}


def recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        c = sock.recv(n - got)
        if not c:
            raise ConnectionError(f"Socket closed early ({got}/{n})")
        chunks.append(c)
        got += len(c)
    return b"".join(chunks)


def recv_frame_packet(sock: socket.socket) -> dict[str, Any]:
    hdr_len_raw = recv_exact(sock, 4)
    hdr_bytes = recv_exact(sock, struct.unpack("!I", hdr_len_raw)[0])
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    if not hdr.get("ok", True):
        raise RuntimeError(hdr.get("error", "camera bridge error"))
    cn, dn = int(hdr.get("color_nbytes", 0)), int(hdr.get("depth_nbytes", 0))
    if cn == 0 and dn == 0 and "color_shape" not in hdr:
        return hdr
    return decode_frame_packet(hdr_len_raw + hdr_bytes + recv_exact(sock, cn + dn))


class FrameStore:
    def __init__(self, primary_stale_s: float = 2.0):
        self._lock = threading.Lock()
        self._frames: dict[str, dict[str, Any]] = {}
        self._primary_stale_s = float(primary_stale_s)

    def _entry(self, cam: str) -> dict[str, Any]:
        return self._frames.setdefault(cam, {"color": None, "color_t": 0.0, "depth_primary": None, "depth_primary_recv_t": 0.0, "depth_primary_seq": 0, "depth_fallback": None, "depth_fallback_recv_t": 0.0, "depth_fallback_seq": 0, "K": None, "dist": None})

    def update_color(self, cam: str, color: np.ndarray, stamp: float | None = None) -> None:
        with self._lock:
            e = self._entry(cam)
            e["color"], e["color_t"] = np.ascontiguousarray(color, np.uint8), (time.time() if stamp is None else float(stamp))

    def update_depth(self, cam: str, depth: np.ndarray, primary: bool = True, stamp: float | None = None) -> None:
        key = "depth_primary" if primary else "depth_fallback"
        with self._lock:
            e = self._entry(cam)
            e[key] = np.ascontiguousarray(depth, np.float32)
            e[f"{key}_recv_t"] = time.monotonic()
            e[f"{key}_seq"] = int(e.get(f"{key}_seq", 0)) + 1

    def update_info(self, cam: str, K: np.ndarray, dist: np.ndarray | None = None) -> None:
        with self._lock:
            e = self._entry(cam)
            e["K"] = np.asarray(K, np.float64).reshape(3, 3).copy()
            e["dist"] = None if dist is None else np.asarray(dist, np.float64).reshape(-1).copy()

    def update_frame(self, cam: str, color: np.ndarray, depth: np.ndarray, K=None, dist=None, stamp=None) -> None:
        self.update_color(cam, color, stamp=stamp)
        self.update_depth(cam, depth, primary=True, stamp=stamp)
        if K is not None:
            self.update_info(cam, K, dist)

    def list_cams(self) -> list[str]:
        with self._lock:
            return sorted(self._frames.keys())

    def get_snapshot(self, cam: str) -> dict[str, Any] | None:
        now_m = time.monotonic()
        with self._lock:
            e = self._frames.get(cam)
            if e is None or e["color"] is None:
                return None
            depth, src = e["depth_primary"], "primary"
            if depth is None or (e["depth_fallback"] is not None and (now_m - e["depth_primary_recv_t"]) > self._primary_stale_s and e["depth_fallback_recv_t"] > e["depth_primary_recv_t"]):
                if e["depth_fallback"] is not None:
                    depth, src = e["depth_fallback"], "fallback"
            if depth is None:
                return None
            rt = float(e[f"depth_{src}_recv_t"])
            return {
                "color": e["color"].copy(), "depth": depth.copy(),
                "K": None if e["K"] is None else e["K"].copy(),
                "dist": None if e["dist"] is None else e["dist"].copy(),
                "stamp": float(e["color_t"]), "depth_source": src,
                "depth_seq": int(e[f"depth_{src}_seq"]), "depth_age_s": max(0.0, now_m - rt) if rt > 0 else 0.0,
            }


class UnixCamServer:
    def __init__(self, store: FrameStore, sock_path: str = DEFAULT_SOCK_PATH):
        self.store, self.sock_path = store, str(sock_path)
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None

    def start(self) -> None:
        if os.path.exists(self.sock_path):
            try:
                os.unlink(self.sock_path)
            except OSError:
                pass
        os.makedirs(os.path.dirname(os.path.abspath(self.sock_path)), exist_ok=True)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(self.sock_path)
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self._stop.clear()
        self._thr = threading.Thread(target=self._serve_loop, name="marvin_cam_unix_srv", daemon=True)
        self._thr.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thr is not None and self._thr is not threading.current_thread():
            self._thr.join(timeout=2.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if os.path.exists(self.sock_path):
            try:
                os.unlink(self.sock_path)
            except OSError:
                pass

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            try:
                conn.settimeout(5.0)
                first = recv_exact(conn, 1)
                if first == b"{":
                    buf = bytearray(first)
                    while len(buf) < 65536:
                        b = conn.recv(1)
                        if not b or b == b"\n":
                            break
                        buf.extend(b)
                    req = json.loads(buf.decode("utf-8"))
                else:
                    req_len = struct.unpack("!I", first + recv_exact(conn, 3))[0]
                    req = json.loads(recv_exact(conn, req_len).decode("utf-8"))
                cmd = req.get("cmd")
                if cmd in ("ping", "list"):
                    conn.sendall(encode_json_packet({"ok": True, "pong": True, "cams": self.store.list_cams()}))
                elif not req.get("cam"):
                    conn.sendall(encode_error_packet("Missing 'cam'"))
                else:
                    snap = self.store.get_snapshot(str(req["cam"]))
                    if snap is None:
                        conn.sendall(encode_error_packet(f"No frame for {req['cam']!r}"))
                    else:
                        conn.sendall(encode_frame_packet(snap["color"], snap["depth"], snap["K"], snap["dist"], snap["stamp"], str(req["cam"]), {"depth_source": snap["depth_source"], "depth_seq": snap["depth_seq"], "depth_age_s": round(snap["depth_age_s"], 4)}))
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass


def run_ros2_bridge(sock_path: str = DEFAULT_SOCK_PATH, cam_config: dict | None = None) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image

    cfg = {k: dict(v) for k, v in DEFAULT_CAM_CONFIG.items()}
    for k, v in (cam_config or {}).items():
        if isinstance(v, dict):
            cfg.setdefault(k, {}).update(v)
    store = FrameStore()
    server = UnixCamServer(store, sock_path=sock_path)
    server.start()
    rclpy.init(args=None)
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)

    class _Node(Node):
        def __init__(self):
            super().__init__("marvin_ros2_cam_bridge")
            self._subs = []
            for name, c in cfg.items():
                sc = float(c.get("depth_scale", 0.001))
                if c.get("color_topic"):
                    self._subs.append(self.create_subscription(Image, c["color_topic"], lambda m, n=name: store.update_color(n, decode_color_bytes(m.data, m.width, m.height, m.encoding, m.step)), qos))
                if c.get("depth_topic"):
                    self._subs.append(self.create_subscription(Image, c["depth_topic"], lambda m, n=name, s=sc: store.update_depth(n, decode_depth_bytes(m.data, m.width, m.height, m.encoding, s, m.step), True), qos))
                if c.get("depth_fallback_topic"):
                    self._subs.append(self.create_subscription(Image, c["depth_fallback_topic"], lambda m, n=name, s=sc: store.update_depth(n, decode_depth_bytes(m.data, m.width, m.height, m.encoding, s, m.step), False), qos))
                if c.get("info_topic"):
                    self._subs.append(self.create_subscription(CameraInfo, c["info_topic"], lambda m, n=name: store.update_info(n, np.asarray(m.k, np.float64).reshape(3, 3), np.asarray(list(m.d), np.float64)), qos))

    node, stop_flag = _Node(), {"stop": False}
    signal.signal(signal.SIGTERM, lambda *_: stop_flag.__setitem__("stop", True))
    signal.signal(signal.SIGINT, lambda *_: stop_flag.__setitem__("stop", True))
    try:
        while rclpy.ok() and not stop_flag["stop"]:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        server.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description="Marvin ROS 2 Humble -> Unix socket camera bridge")
    ap.add_argument("--sock", default=DEFAULT_SOCK_PATH)
    ap.add_argument("--config-json", default="")
    ap.add_argument("--config-file", default="")
    args = ap.parse_args()
    cfg = None
    if args.config_file:
        with open(args.config_file, "r", encoding="utf-8") as f:
            raw = json.load(f)
        cfg = raw.get("cameras", raw)
    if args.config_json:
        cfg = json.loads(args.config_json)
    run_ros2_bridge(sock_path=args.sock, cam_config=cfg)


__all__ = [
    "DEFAULT_CAM_CONFIG", "DEFAULT_RMW_IMPLEMENTATION", "DEFAULT_ROS_DOMAIN_ID", "DEFAULT_SOCK_PATH",
    "FrameStore", "UnixCamServer", "decode_color_bytes", "decode_depth_bytes", "decode_frame_packet",
    "encode_error_packet", "encode_frame_packet", "encode_json_packet", "nv12_to_rgb",
    "recv_exact", "recv_frame_packet", "rgb_to_nv12", "run_ros2_bridge", "yuv422_to_rgb",
]

if __name__ == "__main__":
    main()
