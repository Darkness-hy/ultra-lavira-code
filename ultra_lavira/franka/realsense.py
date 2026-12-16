"""Intel RealSense RGB-D capture (`pyrealsense2`) and undistorted pinhole resampling wrapper."""
from __future__ import annotations

import time

import numpy as np

SIM_K = {"cam_head": 288.13254097, "cam_left_wrist": 397.0, "cam_right_wrist": 397.0}


class RealSenseCam:
    """`pyrealsense2` RGB-D camera with depth aligned to color (metres) and automatic pipeline recovery."""

    def __init__(self, serial: str, w: int = 1280, h: int = 720, fps: int = 30, depth_corr=None):
        import pyrealsense2 as rs   # lazy: only required on hardware host
        self.depth_corr = None if depth_corr is None else (float(depth_corr[0]), float(depth_corr[1]))
        self.rs = rs
        self._serial, self._w, self._h, self._fps = serial, w, h, fps
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        self._cfg = cfg
        prof = self.pipe.start(cfg)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]])
        self.dist = np.array(list(intr.coeffs)[:5], float)
        self.dist_model = str(intr.model)
        m = self.dist_model.lower().split(".")[-1]
        if np.any(np.abs(self.dist) > 0) and m not in ("brown_conrady", "inverse_brown_conrady"):
            print(
                f"[realsense] WARNING {serial}: distortion model {self.dist_model} with non-zero coeffs "
                f"{np.round(self.dist, 5).tolist()} is not Brown-Conrady"
            )

    def _restart(self, hw_reset: bool = False):
        try:
            self.pipe.stop()
        except Exception:   # noqa: BLE001
            pass
        if hw_reset:
            try:
                for d in self.rs.context().query_devices():
                    if d.get_info(self.rs.camera_info.serial_number) == self._serial:
                        print(f"[realsense] {self._serial} issuing hardware_reset()...", flush=True)
                        d.hardware_reset()
                        break
                time.sleep(4.0)
            except Exception as e:   # noqa: BLE001
                print(f"[realsense] {self._serial} hardware_reset failed: {e}", flush=True)
        else:
            time.sleep(0.5)
        self.pipe = self.rs.pipeline()
        cfg = self.rs.config()
        cfg.enable_device(self._serial)
        cfg.enable_stream(self.rs.stream.color, self._w, self._h, self.rs.format.rgb8, self._fps)
        cfg.enable_stream(self.rs.stream.depth, self._w, self._h, self.rs.format.z16, self._fps)
        self._cfg = cfg
        self.pipe.start(cfg)
        for _ in range(3):
            self.pipe.wait_for_frames(5000)

    def read(self) -> dict:
        try:
            fr = self.align.process(self.pipe.wait_for_frames())
        except RuntimeError as e:
            print(f"[realsense] {self._serial} read error ({e}), restarting pipeline...", flush=True)
            try:
                self._restart(hw_reset=False)
            except RuntimeError:
                self._restart(hw_reset=True)
            fr = self.align.process(self.pipe.wait_for_frames())
        color = np.asanyarray(fr.get_color_frame().get_data()).copy()
        depth = np.asanyarray(fr.get_depth_frame().get_data()).astype(np.float32) * self.scale
        if self.depth_corr is not None:
            depth = depth / (1.0 + self.depth_corr[0] + self.depth_corr[1] * depth)
        depth[depth <= 0] = np.inf
        return {"color": color, "depth": depth, "intrinsic_matrix": self.K}


class SimIntrinsics:
    """Undistort and resample RGB-D frames onto a centred ideal pinhole camera `(W x H, fx = fy = SIM_K[name])`."""

    def __init__(self, cam, name: str, W: int = 640, H: int = 480):
        self.cam, self.W, self.H = cam, W, H
        self._map = None
        f = SIM_K[name]
        self.K = np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]])

    def read(self) -> dict:
        import cv2
        fr = self.cam.read()
        K0 = np.asarray(fr["intrinsic_matrix"], float)
        if self._map is None or not np.allclose(self._map[0], K0):
            u, v = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
            x, y = (u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]
            dist = getattr(self.cam, "dist", None)
            if dist is not None and np.any(np.abs(dist) > 0):
                rays = np.stack([x.ravel(), y.ravel(), np.ones(x.size)], 1).astype(np.float64)
                pix, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K0, np.asarray(dist, float))
                mx, my = (pix[:, 0, i].reshape(self.H, self.W).astype(np.float32) for i in (0, 1))
            else:
                mx = (K0[0, 0] * x + K0[0, 2]).astype(np.float32)
                my = (K0[1, 1] * y + K0[1, 2]).astype(np.float32)
            self._map = (K0, mx, my)
        _, mx, my = self._map
        color = cv2.remap(
            np.asarray(fr["color"]), mx, my, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        depth = cv2.remap(
            np.asarray(fr["depth"], np.float32), mx, my, cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        out = {"color": color, "depth": depth, "intrinsic_matrix": self.K.copy()}
        if "extrinsic_matrix" in fr:
            out["extrinsic_matrix"] = fr["extrinsic_matrix"]
        return out
