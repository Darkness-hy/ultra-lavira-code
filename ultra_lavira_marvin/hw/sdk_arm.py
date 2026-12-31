"""Tianji Marvin Pro 7-DoF arm hardware driver (`MarvinArmSession`, `SdkMarvinArm`) and `FakeMarvinArm`."""
from __future__ import annotations

import atexit
import importlib
import importlib.util
import os
import sys
import threading
import time
import weakref
from typing import Any, Callable, Sequence

import numpy as np

from .gripper_io import GripperIO, trim_485_hex

DEFAULT_MARVIN_IP = "6.6.7.190"
DEFAULT_MAX_VEL_RATIO = 30
DEFAULT_MAX_ACC_RATIO = 30
ARM_MAP: dict[str, tuple[str, int]] = {"left": ("A", 0), "right": ("B", 1)}
CH_ALIASES: dict[str, str] = {"A": "A", "a": "A", "left": "A", "B": "B", "b": "B", "right": "B"}

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SDK_DIR = os.path.abspath(os.path.join(_HERE, "..", "..", "third_party", "TJ_FX_ROBOT_CONTRL_SDK"))

ARM_STATE_IDLE, ARM_STATE_POSITION, ARM_STATE_PVT, ARM_STATE_TORQ, ARM_STATE_RELEASE, ARM_STATE_ERROR = 0, 1, 2, 3, 4, 100


def _resolve_sdk_python_dir(sdk_dir: str | None) -> str:
    raw = sdk_dir or os.environ.get("MARVIN_SDK_DIR", "").strip() or DEFAULT_SDK_DIR
    base = os.path.abspath(os.path.expanduser(raw))
    for cand in (os.path.join(base, "SDK_PYTHON"), base):
        if os.path.isfile(os.path.join(cand, "fx_robot.py")):
            return cand
    raise FileNotFoundError(
        f"[marvin] cannot locate SDK_PYTHON/fx_robot.py under {base!r}; pass --sdk-dir or set MARVIN_SDK_DIR"
    )


def _import_fx_robot(sdk_dir: str | None = None):
    sdk_py_dir = _resolve_sdk_python_dir(sdk_dir)
    sdk_parent = os.path.dirname(sdk_py_dir)
    if sdk_parent not in sys.path:
        sys.path.insert(0, sdk_parent)
    try:
        mod = importlib.import_module("SDK_PYTHON.fx_robot")
        if hasattr(mod, "Marvin_Robot") and hasattr(mod, "DCSS"):
            return mod
    except Exception:
        pass
    fx_path = os.path.join(sdk_py_dir, "fx_robot.py")
    spec = importlib.util.spec_from_file_location("_marvin_sdk_fx_robot", fx_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"[marvin] failed to load {fx_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm_ch(arm_ch: str) -> str:
    if arm_ch not in CH_ALIASES:
        raise ValueError(f"[marvin] invalid arm channel {arm_ch!r}")
    return CH_ALIASES[arm_ch]


class MarvinArmSession:
    """Thread-safe shared session for one Marvin dual-arm controller (lazy external SDK load)."""

    PRESEND_RETRIES = 3
    PRESEND_RETRY_GAP_S = 0.002

    def __init__(
        self,
        ip: str | None = None,
        sdk_dir: str | None = None,
        robot_factory: Callable[[], Any] | None = None,
        dcss_factory: Callable[[], Any] | None = None,
    ):
        self.ip = str(ip or os.environ.get("MARVIN_ROBOT_IP", DEFAULT_MARVIN_IP))
        self.sdk_dir = sdk_dir or os.environ.get("MARVIN_SDK_DIR") or None
        self._robot_factory, self._dcss_factory = robot_factory, dcss_factory
        self.lock = threading.RLock()
        self.gripper_io = GripperIO()
        self._robot: Any = None
        self._dcss: Any = None
        self.connected = self._released = False
        self._last_sub: dict | None = None
        self._last_sub_t = 0.0
        self._joint_io = threading.local()

        ref = weakref.ref(self)
        self._atexit_cb = lambda r=ref: r().release() if r() is not None else None
        atexit.register(self._atexit_cb)

    def _load_factories(self):
        if self._robot_factory is not None and self._dcss_factory is not None:
            return self._robot_factory, self._dcss_factory
        mod = _import_fx_robot(self.sdk_dir)
        return self._robot_factory or mod.Marvin_Robot, self._dcss_factory or mod.DCSS

    def connect(self, timeout: float = 3.0, poll_dt: float = 0.02) -> bool:
        with self.lock:
            if self.connected and self._robot is not None:
                return True
            rf, df = self._load_factories()
            robot, dcss = rf(), df()
            if not robot.connect(self.ip):
                try:
                    robot.release_robot()
                except Exception:
                    pass
                raise RuntimeError(f"[marvin] failed to connect to {self.ip}")
            self._robot, self._dcss, self._released = robot, dcss, False
            t0 = time.monotonic()
            s0 = self._extract_serials(self._robot.subscribe(self._dcss))
            while time.monotonic() - t0 <= float(timeout):
                sub = self._robot.subscribe(self._dcss)
                s1 = self._extract_serials(sub)
                if s1 != s0 and any(v > 0 for v in s1):
                    self._last_sub, self._last_sub_t, self.connected = sub, time.monotonic(), True
                    return True
                if poll_dt > 0:
                    time.sleep(poll_dt)
            self.release()
            raise RuntimeError(f"[marvin] controller {self.ip}: frame_serial stalled (initial={s0})")

    @staticmethod
    def _extract_serials(sub: dict | None) -> tuple[int, int]:
        outs = sub.get("outputs") if isinstance(sub, dict) else None
        if not outs or len(outs) < 2:
            return (0, 0)
        return int(outs[0].get("frame_serial", 0)), int(outs[1].get("frame_serial", 0))

    def _require_connected(self) -> None:
        if not self.connected or self._robot is None or self._dcss is None:
            raise RuntimeError("[marvin] session not connected")

    def subscribe(self) -> dict:
        with self.lock:
            self._require_connected()
            sub = self._robot.subscribe(self._dcss)
            self._last_sub, self._last_sub_t = sub, time.monotonic()
            return sub

    def send_can_frame(self, arm_ch: str, hex_str: str, com: int = 1) -> bool:
        ch = _norm_ch(arm_ch)
        with self.gripper_io.trace(self, ch, "tx", hex_str) as log:
            res = log["raw"] = self._robot.set_485_data(ch, hex_str, len(hex_str), int(com))
            if isinstance(res, tuple):
                st = (res[1] & 0xFF) if (isinstance(res[1], int) and ch == "B") else res[1]
                log["ok"] = bool(res[0]) and bool(st)
            else:
                log["ok"] = bool(res)
            return log["ok"]

    def recv_can_frame(self, arm_ch: str, com: int = 1) -> tuple[int, str]:
        ch = _norm_ch(arm_ch)
        with self.gripper_io.trace(self, ch, "rx") as log:
            res = self._robot.get_485_data(ch, int(com))
            if res is None:
                log["raw"] = None
                return -1, ""
            tag_i = int(res[0])
            out = (tag_i, trim_485_hex(tag_i, res[1]))
            log["raw"], log["ok"] = out, tag_i >= 0
            return out

    def clear_can_cache(self, arm_ch: str) -> bool:
        ch = _norm_ch(arm_ch)
        with self.gripper_io.trace(self, ch, "clear") as log:
            res = log["raw"] = self._robot.clear_485_cache(ch)
            log["ok"] = bool(res & 0xFF if isinstance(res, int) else res)
            return log["ok"]

    def sdk_version(self) -> Any:
        with self.lock:
            self._require_connected()
            return self._robot.SDK_version()

    def cmd_clear_error(self, arm_ch: str) -> bool:
        ch = _norm_ch(arm_ch)
        with self.lock:
            self._require_connected()
            self._robot.clear_set()
            self._robot.clear_error(ch)
            return bool(self._robot.send_cmd())

    def cmd_set_vel_acc(self, arm_ch: str, vel_ratio: int, acc_ratio: int) -> bool:
        return self.cmd_set_vel_acc_batch({arm_ch: (vel_ratio, acc_ratio)})

    def cmd_set_vel_acc_batch(self, ratios_by_ch: dict[str, tuple[int, int]]) -> bool:
        if not ratios_by_ch:
            return False
        norm = [(_norm_ch(k), int(v[0]), int(v[1])) for k, v in ratios_by_ch.items()]
        with self.lock:
            self._require_connected()
            self._robot.clear_set()
            for ch, vel, acc in norm:
                self._robot.set_vel_acc(ch, vel, acc)
            return bool(self._robot.send_cmd())

    def cmd_set_state(self, arm_ch: str, state: int) -> bool:
        ch = _norm_ch(arm_ch)
        with self.lock:
            self._require_connected()
            self._robot.clear_set()
            self._robot.set_state(ch, int(state))
            return bool(self._robot.send_cmd())

    def cmd_set_joint_pose_deg(self, arm_ch: str, joints_deg: Sequence[float]) -> bool:
        return self.cmd_set_joint_poses_deg({arm_ch: joints_deg})

    def cmd_set_joint_poses_deg(self, poses_by_ch: dict[str, Sequence[float]]) -> bool:
        if not poses_by_ch:
            return True
        norm = []
        for k, vals in poses_by_ch.items():
            ch, arr = _norm_ch(k), [float(v) for v in vals]
            if len(arr) != 7 or not all(np.isfinite(arr)):
                raise ValueError(f"[marvin] joints_deg for {ch} must be 7 finite floats")
            norm.append((ch, arr))
        with self.lock:
            self._require_connected()
            for attempt in range(self.PRESEND_RETRIES + 1):
                ok_stage = bool(self._robot.clear_set())
                if ok_stage:
                    for ch, arr in norm:
                        if not self._robot.set_joint_cmd_pose(ch, arr):
                            ok_stage = False
                            break
                if ok_stage:
                    return bool(self._robot.send_cmd())
                if attempt < self.PRESEND_RETRIES:
                    time.sleep(self.PRESEND_RETRY_GAP_S)
            return False

    def release(self) -> bool:
        with self.lock:
            if self._released and not self.connected:
                return True
            ok = True
            if self._robot is not None:
                try:
                    ok = bool(self._robot.release_robot())
                except Exception:
                    ok = False
            self.connected, self._released, self._robot, self._dcss = False, True, None, None
            return ok

    def __enter__(self) -> "MarvinArmSession":
        self.connect()
        return self

    def __exit__(self, *_args) -> None:
        self.release()


MarvinControllerSession = MarvinArmSession


class SdkMarvinArm:
    """7-DoF Marvin arm wrapper sharing a `MarvinArmSession`."""

    def __init__(
        self, session: MarvinArmSession, arm: str = "left", control: bool = False,
        vel_ratio: int = 10, acc_ratio: int = 10, max_vel_ratio: int = DEFAULT_MAX_VEL_RATIO,
        max_acc_ratio: int = DEFAULT_MAX_ACC_RATIO, sign: Sequence[float] | None = None,
        offset: Sequence[float] | None = None,
    ):
        if arm not in ARM_MAP:
            raise ValueError(f"[marvin] arm must be 'left' or 'right', got {arm!r}")
        self.session, self.arm = session, arm
        self.ch, self.idx = ARM_MAP[arm]
        self.control = bool(control)
        self.max_vel_ratio = int(np.clip(max_vel_ratio, 1, 100))
        self.max_acc_ratio = int(np.clip(max_acc_ratio, 1, 100))
        self.vel_ratio = int(np.clip(vel_ratio, 1, self.max_vel_ratio))
        self.acc_ratio = int(np.clip(acc_ratio, 1, self.max_acc_ratio))
        self.sign = np.ones(7, dtype=np.float64) if sign is None else np.asarray(sign, dtype=np.float64).reshape(7)
        self.offset = np.zeros(7, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64).reshape(7)
        self.enabled = self.estopped = self._hard_estopped = False
        self._q_hold_rad: np.ndarray | None = None
        self._last_cmd_rad: np.ndarray | None = None
        self._fb_serial: int | None = None
        self._fb_t = time.monotonic()

    def _touch(self, out: dict) -> None:
        serial = int(out.get("frame_serial", 0))
        if self._fb_serial is None or serial != self._fb_serial:
            self._fb_serial, self._fb_t = serial, time.monotonic()

    def read_q_deg(self) -> np.ndarray:
        out = self.session.subscribe()["outputs"][self.idx]
        self._touch(out)
        q_deg = np.asarray(out["fb_joint_pos"], dtype=np.float64)
        if q_deg.shape != (7,):
            raise RuntimeError(f"[marvin] {self.arm}: expected 7 joints, got {q_deg.shape}")
        return q_deg

    def read_q(self) -> np.ndarray:
        return (self.sign * (np.radians(self.read_q_deg()) - self.offset)).astype(np.float64)

    def read_ext_torque(self) -> np.ndarray | None:
        ext = self.session.subscribe()["outputs"][self.idx].get("est_joint_force")
        if ext is None:
            return None
        arr = np.asarray(ext, dtype=np.float64).reshape(-1)
        return arr if (arr.shape == (7,) and np.all(np.isfinite(arr))) else None

    def read_motion_sample(self) -> tuple[np.ndarray, float, int]:
        out = self.session.subscribe()["outputs"][self.idx]
        self._touch(out)
        q = self.sign * (np.radians(np.asarray(out["fb_joint_pos"], float)) - self.offset)
        return q, self._fb_t, int(out["frame_serial"])

    def read_guard_sample(self):
        if not self.session.lock.acquire(timeout=0.002):
            raise TimeoutError("guard_sdk_busy")
        try:
            out = self.session.subscribe()["outputs"][self.idx]
            if out.get("err_code", 0):
                raise RuntimeError("guard_controller_error")
            q = self.sign * (np.radians(np.asarray(out["fb_joint_pos"], float)) - self.offset)
            return time.monotonic(), int(out["frame_serial"]), q, np.array(out["est_joint_force"], float, copy=True)
        finally:
            self.session.lock.release()

    def feedback_age(self) -> float:
        self._touch(self.session.subscribe()["outputs"][self.idx])
        return float(max(0.0, time.monotonic() - self._fb_t))

    def enable(self, timeout: float = 5.0, poll_dt: float = 0.05) -> bool:
        if not self.control:
            raise RuntimeError(f"[marvin] {self.arm}: enable() refused when control=False")
        self._q_hold_rad = self.read_q()
        st = self.session.subscribe()["states"][self.idx]
        if int(st.get("cur_state", 0)) == ARM_STATE_ERROR or int(st.get("err_code", 0)) != 0:
            self.session.cmd_clear_error(self.ch)
            if poll_dt > 0:
                time.sleep(min(0.1, poll_dt))
        self.session.cmd_set_vel_acc(self.ch, self.vel_ratio, self.acc_ratio)
        if poll_dt > 0:
            time.sleep(min(0.15, 3.0 * poll_dt))
        self.session.cmd_set_state(self.ch, ARM_STATE_POSITION)
        t0 = time.monotonic()
        while int(self.session.subscribe()["states"][self.idx].get("cur_state", -1)) != ARM_STATE_POSITION:
            if time.monotonic() - t0 > float(timeout):
                raise RuntimeError(f"[marvin] {self.arm}: enable() timeout")
            if poll_dt > 0:
                time.sleep(poll_dt)
        self.enabled, self.estopped, self._hard_estopped = True, False, False
        self._q_hold_rad = self.read_q()
        self.send_q(self._q_hold_rad)
        return True

    def disable(self) -> bool:
        if not self.control:
            raise RuntimeError(f"[marvin] {self.arm}: disable() refused when control=False")
        ok = self.session.cmd_set_state(self.ch, ARM_STATE_IDLE)
        self.enabled = False
        return ok

    def prepare_send_q_deg(self, q_rad: Sequence[float]) -> list[float] | None:
        if not self.control or not self.enabled:
            raise RuntimeError(f"[marvin] {self.arm}: send_q() requires control=True and enabled=True")
        if self._hard_estopped:
            return None
        q_use = self._q_hold_rad if self.estopped else np.asarray(q_rad, dtype=np.float64)
        if q_use is None or q_use.shape != (7,) or not np.all(np.isfinite(q_use)):
            raise ValueError(f"[marvin] {self.arm}: invalid q_rad")
        self._last_cmd_rad = q_use.copy()
        return np.degrees(q_use * self.sign + self.offset).tolist()

    def send_q(self, q_rad: Sequence[float]) -> None:
        q_deg = self.prepare_send_q_deg(q_rad)
        if q_deg is not None and self.session.cmd_set_joint_pose_deg(self.ch, q_deg) is False:
            raise RuntimeError("joint_send_failed")

    def estop(self, hard: bool = False) -> None:
        self.estopped = True
        if hard:
            self._hard_estopped, self.enabled = True, False
            if self.control:
                self.session.cmd_set_state(self.ch, ARM_STATE_IDLE)
            return
        self._q_hold_rad = self._last_cmd_rad.copy() if self._last_cmd_rad is not None else self.read_q()
        if self.control and self.enabled:
            self.session.cmd_set_joint_pose_deg(self.ch, np.degrees(self._q_hold_rad * self.sign + self.offset).tolist())

    def resume(self, timeout: float = 5.0) -> None:
        was_hard = self._hard_estopped
        self.estopped = self._hard_estopped = False
        if was_hard and self.control:
            self.enable(timeout=timeout)

    def info(self) -> dict:
        sub = self.session.subscribe()
        st, out = sub["states"][self.idx], sub["outputs"][self.idx]
        return {
            "arm": self.arm, "ch": self.ch, "state": int(st.get("cur_state", -1)),
            "err": int(st.get("err_code", 0)), "frame_serial": int(out.get("frame_serial", 0)),
            "q_deg": [float(x) for x in out.get("fb_joint_pos", [0.0] * 7)],
            "control": self.control, "enabled": self.enabled, "estopped": self.estopped,
        }


class FakeMarvinArm:
    """7-DoF drop-in offline backend (perfect tracking, zero hardware dependencies)."""

    def __init__(self, q0: Sequence[float] | None = None, arm: str = "left"):
        arr = np.zeros(7, dtype=np.float64) if q0 is None else np.asarray(q0, dtype=np.float64).reshape(-1)
        if arr.shape != (7,):
            raise ValueError(f"[FakeMarvinArm] expected 7-DoF q0, got {arr.shape}")
        self.arm, self.q, self.width = arm, arr.copy(), 0.072
        self.ext_torque = np.zeros(7, dtype=np.float64)
        self.control = self.enabled = True
        self.estopped = self.hard_estopped = False
        self._serial = 0

    def read_q(self) -> np.ndarray:
        return self.q.copy()

    def read_motion_sample(self) -> tuple[np.ndarray, float, int]:
        self._serial += 1
        return self.q.copy(), time.monotonic(), self._serial

    def read_guard_sample(self):
        self._serial += 1
        return time.monotonic(), self._serial, self.q.copy(), self.ext_torque.copy()

    def read_ext_torque(self) -> np.ndarray:
        return self.ext_torque.copy()

    def send_q(self, q: Sequence[float]) -> None:
        arr = np.asarray(q, dtype=np.float64).reshape(-1)
        if arr.shape != (7,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"[FakeMarvinArm] invalid q: {q!r}")
        if not (self.estopped or self.hard_estopped or not self.enabled):
            self.q = arr.copy()

    def send_gripper(self, width_m: float, effort: float = 1.0) -> None:
        self.width = float(width_m)

    def enable(self, timeout: float = 5.0) -> bool:
        self.enabled, self.estopped, self.hard_estopped = True, False, False
        return True

    def disable(self) -> bool:
        self.enabled = False
        return True

    def estop(self, hard: bool = False) -> None:
        self.estopped = True
        if hard:
            self.hard_estopped, self.enabled = True, False

    def resume(self) -> None:
        self.estopped, self.hard_estopped, self.enabled = False, False, True

    def feedback_age(self) -> float:
        return 0.0

    def info(self) -> dict:
        st = ARM_STATE_POSITION if (self.enabled and not self.hard_estopped) else ARM_STATE_IDLE
        return {"arm": self.arm, "version": "fake", "state": st, "err": 0, "q_deg": np.degrees(self.q).tolist(), "enabled": self.enabled, "estopped": self.estopped}


__all__ = [
    "ARM_MAP", "ARM_STATE_ERROR", "ARM_STATE_IDLE", "ARM_STATE_POSITION", "ARM_STATE_PVT",
    "ARM_STATE_RELEASE", "ARM_STATE_TORQ", "CH_ALIASES", "DEFAULT_MARVIN_IP",
    "DEFAULT_MAX_ACC_RATIO", "DEFAULT_MAX_VEL_RATIO", "DEFAULT_SDK_DIR",
    "FakeMarvinArm", "MarvinArmSession", "MarvinControllerSession", "SdkMarvinArm",
]
