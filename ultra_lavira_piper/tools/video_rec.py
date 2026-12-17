"""Thread-safe multi-camera MP4 recorder (head + dual wrists + stacked combined view)."""
from __future__ import annotations

import os
import threading
import time

import numpy as np


class _LockedCam:
    """Camera wrapper so policy reads and recorder reads share one lock without stealing frames."""

    def __init__(self, cam):
        self.cam, self.lock, self.last = cam, threading.Lock(), None

    def read(self):
        with self.lock:
            fr = self.cam.read()
            self.last = np.asarray(fr["color"], np.uint8)
            return fr

    def __getattr__(self, k):
        return getattr(self.cam, k)


class VideoRec:
    """Background thread recording each camera in `env.cams` plus a combined head+wrists MP4."""

    def __init__(self, env, out: str, fps: float = 10.0, live_dir=None):
        del live_dir   # kept for call-site signature compatibility
        self.env, self.out, self.fps = env, out, float(fps)
        for k in list(env.cams):
            env.cams[k] = _LockedCam(env.cams[k])
        self.names = list(env.cams)
        self.writers, self.n, self.t0 = {}, 0, None
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.t0 = time.time()
        self._thr.start()
        print(f"[video_rec] recording {self.names} at {self.fps} fps -> {self.out}/video_*.mp4", flush=True)

    def _write(self, name: str, img: np.ndarray):
        import cv2
        w = self.writers.get(name)
        if w is None:
            w = cv2.VideoWriter(
                os.path.join(self.out, f"video_{name}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (img.shape[1], img.shape[0]),
            )
            self.writers[name] = w
        w.write(img[:, :, ::-1])

    def _frame(self, name: str):
        c = self.env.cams[name]
        if c.lock.acquire(timeout=0.05):
            try:
                c.last = np.asarray(c.cam.read()["color"], np.uint8)
            except Exception:   # noqa: BLE001 - keep the last frame
                pass
            finally:
                c.lock.release()
        return c.last

    def _loop(self):
        import cv2
        dt = 1.0 / self.fps
        comb = None
        h = None
        wr = []
        while not self._stop.is_set():
            imgs = {k: self._frame(k) for k in self.names}
            if all(v is not None for v in imgs.values()):
                for k, v in imgs.items():
                    self._write(k, v)
                h = imgs.get("cam_head")
                wr = [imgs[k] for k in ("cam_left_wrist", "cam_right_wrist") if k in imgs]
                if h is not None and wr:
                    W = h.shape[1]
                    sm = [cv2.resize(x, (W // len(wr), int(x.shape[0] * W / len(wr) / x.shape[1]))) for x in wr]
                    hh = min(x.shape[0] for x in sm)
                    comb = np.vstack([h, np.hstack([x[:hh] for x in sm])])
                    cv2.putText(comb, f"t {time.time() - self.t0:6.1f} s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 2)
                    self._write("combined", comb)
                self.n += 1
            nxt = self.t0 + (self.n + 1) * dt
            while self.n > 0 and time.time() > nxt and not self._stop.is_set():
                for k, v in imgs.items():
                    if v is not None and k in self.writers:
                        self._write(k, v)
                if "combined" in self.writers and comb is not None:
                    self._write("combined", comb)
                self.n += 1
                nxt = self.t0 + (self.n + 1) * dt
            self._stop.wait(max(0.0, nxt - time.time()))

    def stop(self):
        self._stop.set()
        if self._thr.is_alive():
            self._thr.join(timeout=3.0)
        for w in self.writers.values():
            w.release()
        print(f"[video_rec] saved {self.n} frames ({self.n / self.fps:.1f} s) in {sorted(self.writers)}", flush=True)
