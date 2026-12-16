"""Zero-GIL 30 FPS multi-camera H.264 MP4 recorder for Ultra-LaViRA (head D435i + wrist D405).

Reads frames from `AsyncCam.read()` (non-blocking, <0.01 ms) and pipes raw RGB24 into dedicated
external `ffmpeg` (`libx264 -preset ultrafast`) subprocesses so Python GIL and real-time FCI
velocity control stay unaffected. Saves one 30 FPS MP4 per active camera (`cam_head`,
`cam_right_wrist`) and optionally publishes them for Web UI playback and download.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time

import numpy as np

REC_SIGNAL_FILE = "/tmp/ultra_lavira_rec_state"


class _SingleCamPipe:
    """One camera -> one external ffmpeg H.264 pipe at fixed target FPS."""

    def __init__(self, name: str, cam, out_path: str, fps: float = 30.0):
        self.name = str(name)
        self.cam = cam
        self.out_path = str(out_path)
        self.fps = max(1.0, float(fps))
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thr: threading.Thread | None = None
        self.frames = 0
        self.size = (0, 0)
        self.err: str | None = None

    def start(self):
        fr = self.cam.read()
        rgb = np.ascontiguousarray(np.asarray(fr["color"], np.uint8)[..., :3])
        h, w = rgb.shape[:2]
        self.size = (w, h)
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{self.fps:.3f}",
            "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            self.out_path,
        ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        self._thr = threading.Thread(target=self._loop, args=(rgb,), daemon=True, name=f"rec_{self.name}")
        self._thr.start()

    def _loop(self, first_rgb: np.ndarray):
        dt = 1.0 / self.fps
        t_next = time.monotonic()
        last_rgb = first_rgb
        w, h = self.size
        assert self._proc is not None and self._proc.stdin is not None
        stdin = self._proc.stdin
        while not self._stop.is_set():
            try:
                fr = self.cam.read()
                rgb = np.ascontiguousarray(np.asarray(fr["color"], np.uint8)[..., :3])
                if rgb.shape[1] == w and rgb.shape[0] == h:
                    last_rgb = rgb
            except Exception:   # noqa: BLE001
                pass
            try:
                stdin.write(memoryview(last_rgb))
                self.frames += 1
            except Exception as e:   # noqa: BLE001
                self.err = f"{type(e).__name__}: {e}"
                break
            t_next += dt
            rem = t_next - time.monotonic()
            if rem > 0.0005:
                self._stop.wait(rem)
            elif rem < -3.0 * dt:
                t_next = time.monotonic()

    def stop(self) -> str | None:
        self._stop.set()
        if self._thr is not None and self._thr.is_alive():
            self._thr.join(timeout=2.0)
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:   # noqa: BLE001
                pass
            try:
                self._proc.wait(timeout=8.0)
            except Exception:   # noqa: BLE001
                self._proc.kill()
            self._proc = None
        if os.path.exists(self.out_path) and os.path.getsize(self.out_path) > 1024:
            return self.out_path
        return None


class DualCamRecorder:
    """Simultaneous 30 FPS RGB recorder for `cam_head` and `cam_right_wrist` with live start/stop support."""

    def __init__(
        self,
        cams: dict,
        out_dir: str,
        fps: float = 30.0,
        publish_dir: str | None = None,
        run_tag: str | None = None,
    ):
        self.cams = dict(cams)
        self.out_dir = str(out_dir)
        self.fps = max(1.0, float(fps))
        self.publish_dir = publish_dir
        self.run_tag = run_tag or os.path.basename(os.path.abspath(out_dir))
        self._lock = threading.Lock()
        self._pipes: dict[str, _SingleCamPipe] = {}
        self._seg = 0
        self.saved_files: list[str] = []
        self._watch_stop = threading.Event()
        self._watch_thr: threading.Thread | None = None

    @property
    def recording(self) -> bool:
        with self._lock:
            return bool(self._pipes)

    def start(self) -> bool:
        with self._lock:
            if self._pipes:
                return False
            self._seg += 1
            suf = "" if self._seg == 1 else f"_seg{self._seg}"
            fps_i = int(round(self.fps))
            started = []
            for cname in ("cam_head", "cam_right_wrist"):
                cam = self.cams.get(cname)
                if cam is None:
                    continue
                out_p = os.path.join(self.out_dir, f"video_{cname}_{fps_i}fps{suf}.mp4")
                pipe = _SingleCamPipe(cname, cam, out_p, fps=self.fps)
                try:
                    pipe.start()
                    self._pipes[cname] = pipe
                    started.append(f"{cname}({pipe.size[0]}x{pipe.size[1]})")
                except Exception as e:   # noqa: BLE001
                    print(f"[ultra_lavira_rec] WARNING failed to start {cname}: {e}", flush=True)
            if started:
                print(
                    f"[ultra_lavira_rec] RECORDING STARTED @ {self.fps:.0f}fps: {', '.join(started)}",
                    flush=True,
                )
            return bool(started)

    def stop(self) -> list[str]:
        with self._lock:
            pipes = list(self._pipes.items())
            self._pipes.clear()
        if not pipes:
            return []
        fps_i = int(round(self.fps))
        suf = "" if self._seg == 1 else f"_seg{self._seg}"
        saved: list[str] = []
        for cname, pipe in pipes:
            path = pipe.stop()
            if path is not None:
                saved.append(path)
                self.saved_files.append(path)
                pub_msg = ""
                if self.publish_dir:
                    try:
                        os.makedirs(self.publish_dir, exist_ok=True)
                        pub_name = f"{self.run_tag}_{cname}_{fps_i}fps{suf}.mp4"
                        pub_path = os.path.join(self.publish_dir, pub_name)
                        shutil.copy2(path, pub_path)
                        pub_msg = f" -> published {pub_name}"
                    except Exception as e:   # noqa: BLE001
                        pub_msg = f" (publish err: {e})"
                sz_mb = os.path.getsize(path) / 1e6
                print(
                    f"[ultra_lavira_rec] SAVED {cname}: {pipe.frames} frames @ {self.fps:.0f}fps "
                    f"({sz_mb:.2f} MB) {path}{pub_msg}",
                    flush=True,
                )
        return saved

    def start_signal_watcher(self, signal_file: str = REC_SIGNAL_FILE):
        """Watch `signal_file` ('on'/'off') so the Web UI button can start/stop recording mid-run."""
        self._watch_stop.clear()

        def _watch():
            last_val = None
            while not self._watch_stop.is_set():
                try:
                    if os.path.exists(signal_file):
                        with open(signal_file, encoding="utf-8") as f:
                            val = f.read().strip().lower()
                        if val != last_val:
                            last_val = val
                            if val == "on" and not self.recording:
                                self.start()
                            elif val == "off" and self.recording:
                                self.stop()
                except Exception:   # noqa: BLE001
                    pass
                self._watch_stop.wait(0.25)

        self._watch_thr = threading.Thread(target=_watch, daemon=True, name="ul_rec_watch")
        self._watch_thr.start()

    def close(self):
        self._watch_stop.set()
        if self._watch_thr is not None and self._watch_thr.is_alive():
            self._watch_thr.join(timeout=1.5)
        self.stop()
