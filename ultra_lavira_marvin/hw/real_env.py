"""Dual-arm Tianji Marvin Pro hardware and offline-fake environment adapter."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
import os
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from .camera import MarvinCameras, NpzCam, SimIntrinsics, make_real_cams
from .gripper import (
    GRIP_CLOSE_BELOW,
    GRIP_DT,
    SLOW_CLOSE,
    SLOW_OPEN,
    SQUEEZE_FIRM,
    FakeMarvinGripper,
    GripperFeedbackError,
    OmniGripper,
    grip_close_slow,
    grip_open_slow,
    make_marvin_grippers,
)
from .kin_marvin import Chain
from .robot_spec import MARVIN_M6_CCS_40, RobotSpec, from_cell, load_cell
from . import safety as marvin_safety
from .safety import SafetyCfg, SafetyLayer
from .sdk_arm import FakeMarvinArm, MarvinArmSession, SdkMarvinArm

ARMS = ("left", "right")
CV2USD = np.diag([1.0, -1.0, -1.0, 1.0])
SIM_HZ = 25
STOP_FILE = os.environ.get("MARVIN_STOP_FILE", "/tmp/marvin_stop")
_ALLOWED_CAM_KEYS = ("color", "depth", "intrinsic_matrix", "extrinsic_matrix", "shape")

GRIP_FEEDBACK: dict[str, float] = {}
GRIP_HINT: dict[str, float] = {}
GRIP_CONTACT: dict[str, float] = {}
GRIP_FIRM: dict[str, bool] = {}
GRIP_FIRM_KP: dict[str, float] = {}
GRIP_CLOSE_REASON: dict[str, str] = {}
GRIP_TORQUE: dict[str, float] = {}
GRIP_HELD_CMD: dict[str, float] = {}
GRIP_CONTACT_PROFILE: dict[str, Any] = {}


def stop_requested() -> bool:
    return os.path.exists(os.environ.get("MARVIN_STOP_FILE", STOP_FILE))


def T_to_pose(T: np.ndarray) -> np.ndarray:
    x, y, z, w = Ro.from_matrix(T[:3, :3]).as_quat()
    return np.r_[T[:3, 3], w, x, y, z]


class _Revoked(Exception):
    pass


def _default_q0(spec: RobotSpec, q0: dict | None = None) -> dict[str, np.ndarray]:
    if q0 is not None:
        return {a: np.asarray(q0[a], dtype=float).copy() for a in ARMS}
    qh = getattr(spec, "q_home_default", None)
    if qh is not None and all(a in qh for a in ARMS):
        return {a: np.asarray(qh[a], dtype=float).copy() for a in ARMS}
    m = float(getattr(spec, "ik_margin", np.radians(5.0)))
    mid = np.clip(np.zeros(len(spec.q_lo), dtype=float), spec.q_lo + m, spec.q_hi - m)
    return {a: mid.copy() for a in ARMS}


def _safety_cfg_from_cell(cell: dict[str, Any]) -> SafetyCfg | None:
    sc = cell.get("safety") or {}
    if not sc:
        return None
    kw: dict[str, Any] = {}
    for src_k, dst_k, conv in (
        ("max_dq_tick_deg", "max_dq_tick", lambda v: float(np.radians(v))),
        ("joint_margin_deg", "joint_margin", lambda v: float(np.radians(v))),
        ("min_arm_dist", "min_arm_dist", float),
        ("pedestal_clear", "pedestal_clear", float),
        ("pedestal_center_xy", "pedestal_center_xy", lambda v: tuple(float(x) for x in v)),
        ("pedestal_half_xy", "pedestal_half_xy", lambda v: tuple(float(x) for x in v)),
        ("pedestal_z_max", "pedestal_z_max", float),
    ):
        if sc.get(src_k) is not None:
            kw[dst_k] = conv(sc[src_k])
    return SafetyCfg(**kw) if kw else None


def _apply_dual_vel_acc_batch(arms_map: dict, free_arms: Sequence[str], settle_s: float = 0.2) -> None:
    grouped: dict[int, tuple] = {}
    for name in free_arms:
        arm = arms_map.get(name) if hasattr(arms_map, "get") else None
        sess = getattr(arm, "session", None)
        if arm is None or sess is None or not callable(getattr(sess, "cmd_set_vel_acc_batch", None)):
            continue
        v = int(np.clip(int(arm.vel_ratio), 1, int(arm.max_vel_ratio)))
        a = int(np.clip(int(arm.acc_ratio), 1, int(arm.max_acc_ratio)))
        arm.vel_ratio, arm.acc_ratio = v, a
        ch = getattr(arm, "ch", None) or ("A" if name in ("left", "A") else "B")
        grouped.setdefault(id(sess), (sess, {}))[1][str(ch)] = (v, a)
    for sess, ratios in grouped.values():
        if ratios:
            sess.cmd_set_vel_acc_batch(ratios)
            if settle_s > 0:
                time.sleep(float(settle_s))


def make_grippers(session, cell: dict, arms: Sequence[str] = ARMS, control: bool = False) -> dict[str, OmniGripper]:
    out = make_marvin_grippers(session, cell, arms=arms, control=control)
    if control:
        for gr in out.values():
            if not gr.enable():
                raise RuntimeError(f"gripper_enable_failed:{gr.arm}")
    return out


class RealMarvinEnv:
    """Dual-arm 7-DoF Tianji Marvin Pro environment (live hardware or offline fake)."""

    def __init__(
        self,
        cell_path: str | None = None,
        cell: dict[str, Any] | None = None,
        fake: bool = False,
        *,
        spec: RobotSpec | None = None,
        arms: dict[str, Any] | None = None,
        cams: dict[str, Any] | MarvinCameras | None = None,
        grippers: dict[str, Any] | None = None,
        time_scale: float | None = None,
        tick_hz: int = 200,
        safety: SafetyCfg | SafetyLayer | None = None,
        instruction: str = "",
        locked_arms: Sequence[str] = (),
        allow_unaccepted: bool = False,
        defer_enable: bool = False,
        q0: dict[str, Sequence[float]] | None = None,
        held_width: float | None = None,
        ip: str | None = None,
        sdk_dir: str | None = None,
        event_cb: Callable[..., Any] | None = None,
    ):
        bad = set(locked_arms or ()) - set(ARMS)
        if bad:
            raise ValueError(f"[real_env] locked_arms {sorted(bad)} not in {ARMS}")
        self.locked = tuple(a for a in ARMS if a in set(locked_arms or ()))
        free = tuple(a for a in ARMS if a not in self.locked)

        cell_dict: dict[str, Any] = dict(cell) if cell is not None else (load_cell(cell_path) if cell_path else {})
        self.cell = cell_dict
        self.fake = bool(fake)
        if spec is None:
            spec = from_cell(MARVIN_M6_CCS_40, cell_dict, allow_unaccepted=allow_unaccepted) if cell_dict else MARVIN_M6_CCS_40
        elif cell_dict and not fake:
            from_cell(spec, cell_dict, allow_unaccepted=allow_unaccepted)
        self.spec = spec
        self.table_z = float(self.spec.table_z)
        self.chain = Chain(self.spec)

        self._session: MarvinArmSession | None = None
        self._cam_client = None
        self.deferred_enable: tuple[str, ...] = ()

        if arms is None:
            if fake:
                q_init = _default_q0(self.spec, q0)
                arms = {a: FakeMarvinArm(q_init[a], arm=a) for a in ARMS}
                if grippers is None:
                    grippers = {
                        a: FakeMarvinGripper(
                            a,
                            held_width=None if a in self.locked else held_width,
                            max_width=float(2.0 * self.spec.grip_half_max_hw),
                        )
                        for a in ARMS
                    }
                cams = {} if cams is None else cams
            else:
                mcfg = cell_dict.get("marvin") or (cell_dict.get("robot") or {}).get("arm") or {}
                session = MarvinArmSession(ip=ip or mcfg.get("ip"), sdk_dir=sdk_dir or mcfg.get("sdk_dir"))
                session.connect()
                self._session = session
                signs, offsets = cell_dict.get("joint_sign") or {}, cell_dict.get("joint_offset_rad") or {}
                arms = {
                    a: SdkMarvinArm(
                        session,
                        arm=a,
                        control=(a in free) and not defer_enable,
                        vel_ratio=int(mcfg.get("vel_ratio", 10)),
                        acc_ratio=int(mcfg.get("acc_ratio", 10)),
                        max_vel_ratio=int(mcfg.get("max_vel_ratio", 30)),
                        max_acc_ratio=int(mcfg.get("max_acc_ratio", 30)),
                        sign=signs.get(a),
                        offset=offsets.get(a),
                    )
                    for a in ARMS
                }
                if free and not defer_enable:
                    _apply_dual_vel_acc_batch(arms, free)
                    for a in free:
                        arms[a].enable()
                    _apply_dual_vel_acc_batch(arms, free)
                if grippers is None:
                    grippers = (
                        make_grippers(session, cell_dict, arms=free, control=True)
                        if (getattr(self.spec, "gripper", "") == "omni_dm" and not defer_enable and free)
                        else {}
                    )
                if cams is None:
                    mc = MarvinCameras.from_cell(cell_dict)
                    self._cam_client = mc.client
                    cams = mc.cams
                self.deferred_enable = tuple(free) if defer_enable else ()

        if isinstance(cams, MarvinCameras):
            self._cam_client = cams.client
            cams = cams.cams

        self.arms: dict[str, Any] = arms
        self.cams: dict[str, Any] = dict(cams or {})
        self.grippers: dict[str, Any] = dict(grippers or {})
        self.safety = (
            safety
            if isinstance(safety, SafetyLayer)
            else SafetyLayer(self.spec, safety if safety is not None else _safety_cfg_from_cell(cell_dict))
        )

        ts = float(cell_dict.get("time_scale", 4.0)) if time_scale is None else float(time_scale)
        self.dt_action = ts / SIM_HZ
        self.tick = 1.0 / float(tick_hz)
        self.instruction = instruction
        self.grip = {a: 1.0 for a in ARMS}
        self.q_safe = {a: np.asarray(self.arms[a].read_q(), float) for a in ARMS}
        self.q_goal = {a: self.q_safe[a].copy() for a in ARMS}
        self.q_from = {a: self.q_safe[a].copy() for a in ARMS}
        self.q_lock = {a: self.q_safe[a].copy() for a in self.locked}
        self.lock_drift_max = 0.05
        self.t_goal = time.time()
        self.last_action_t = self.t_goal
        self.events: list[tuple[float, list[str]]] = []
        self.stopped = False
        self.hard_stopped = False
        self.fb_max_age = 0.25
        self.track_err_max = 0.35
        self.wd_every = 20
        self._n_tick = 0
        self._lock = threading.RLock()
        self._grip_io = threading.RLock()
        self._grip_hold: dict[str, float] = {}
        self._grip_last: dict[str, float] = {}
        self._grip_last_tx: dict[str, tuple[float, float, float]] = {}
        self.load_watch_max_age = 3.0
        self._epoch = 0
        self._grip_epoch = dict.fromkeys(ARMS, 0)
        self._owner = ContextVar("marvin_action_epoch", default=None)
        self.control_fault: str | None = None
        self.load_watch = None
        self.load_issue: str | None = None
        self._support_contact: set[str] = set()
        self._last_tick = 0.0
        self._last_send = 0.0
        self._send_seq = 0
        self._sent_epoch = 0
        self._event_cb = event_cb
        self._descent_review = None
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None
        self._monitor: threading.Thread | None = None
        self._inline_t: float | None = None
        st = cell_dict.get("stream") or {}
        self.otg_vmax = float(st.get("otg_vmax", 0.0))
        self.otg_amax = float(st.get("otg_amax", 0.0))
        self.smooth_tau = float(st.get("smooth_tau", 0.0))
        self._otg = None
        self._q_sm = None

    # ---------------------------------------------------------------- Direct public API
    def read_q(self, arm: str | None = None):
        if arm is None:
            return {a: np.asarray(self.arms[a].read_q(), dtype=float) for a in ARMS}
        return np.asarray(self.arms[arm].read_q(), dtype=float)

    def read_motion_sample(self, arm: str) -> tuple[np.ndarray, float, int]:
        drv = self.arms[arm]
        if hasattr(drv, "read_motion_sample"):
            return drv.read_motion_sample()
        self._send_seq += 1
        return np.asarray(drv.read_q(), dtype=float), time.monotonic(), self._send_seq

    def read_ext_torque(self, arm: str) -> np.ndarray | None:
        drv = self.arms[arm]
        return drv.read_ext_torque() if hasattr(drv, "read_ext_torque") else None

    def step_joints(self, arm: str | dict[str, Sequence[float]], q=None, grip: float | None = None, *, block: bool = True) -> None:
        act: dict[str, Any] = {}
        if isinstance(arm, dict):
            for a, qa in arm.items():
                act[f"{a}_arm_joint_state"] = np.asarray(qa, dtype=float)
        else:
            if q is None:
                raise ValueError("step_joints(arm, q) requires q when arm is a string")
            act[f"{arm}_arm_joint_state"] = np.asarray(q, dtype=float)
            if grip is not None:
                act[f"{arm}_ee_joint_state"] = np.array([float(grip)], dtype=float)
        self.take_action(act, block=block)

    def set_grip(self, arm: str, width_m: float, *, hint: float | None = None, contact_profile: Any = None, block: bool = True) -> None:
        if arm not in ARMS:
            raise ValueError(f"[real_env] unknown arm {arm!r}")
        if arm in self.locked or self.is_stopped():
            return
        w = float(max(0.0, width_m))
        max_w = float(2.0 * self.spec.grip_half_max_hw)
        if w < GRIP_CLOSE_BELOW:
            g_norm = 0.0
        else:
            frac = (0.5 * min(w, max_w) - float(self.spec.grip_half_min)) / max(float(self.spec.grip_half_gain), 1e-6)
            g_norm = float(np.clip(frac, 0.26, 1.0))
        if hint is not None:
            GRIP_HINT[arm] = float(hint)
        if contact_profile is not None:
            GRIP_CONTACT_PROFILE[arm] = contact_profile
        self.take_action({f"{arm}_arm_joint_state": self.q_safe[arm].copy(), f"{arm}_ee_joint_state": np.array([g_norm])}, block=block)

    def adopt_grip_hold(self, arm: str, width_m: float, tau_nm: float = 0.0) -> None:
        if arm not in ARMS:
            raise ValueError(f"[real_env] unknown arm {arm!r}")
        w_in = float(width_m)
        if not np.isfinite(w_in):
            raise ValueError(f"[real_env] non-finite width_m={width_m!r}")
        gr = self.grippers.get(arm)
        max_w = float(getattr(gr, "max_width_m", getattr(gr, "max_width", 2.0 * self.spec.grip_half_open(1.0))))
        w_hold = float(np.clip(w_in, 0.0, max_w))
        with self._lock:
            self._grip_hold[arm] = w_hold
            self._grip_last[arm] = 0.0
            self._grip_last_tx[arm] = (w_hold, float(getattr(gr, "kp", 0.0)) if gr else 0.0, time.monotonic())
            self.grip[arm] = 0.0
        GRIP_HELD_CMD[arm] = GRIP_FEEDBACK[arm] = w_hold
        if np.isfinite(float(tau_nm)):
            GRIP_TORQUE[arm] = float(tau_nm)
        self._event("grip_hold_adopted", arm=arm, width_m=w_hold, tau_nm=float(tau_nm))

    def stop(self, hard: bool = False, why: str = "stop") -> None:
        self.estop(hard=hard, why=why)

    def clear_stop(self) -> None:
        self.resume()

    def is_stopped(self) -> bool:
        return bool(self.stopped or self.hard_stopped or self.control_fault or stop_requested())

    # ---------------------------------------------------------------- Control loop & supervision
    def margin_violations(self) -> dict:
        out = {}
        for a in ARMS:
            v = self.safety.margin_violations(a, np.asarray(self.arms[a].read_q(), float))
            if v:
                out[a] = v
        return out

    def start(self) -> None:
        if self.control_fault or (self._thr and self._thr.is_alive()):
            raise RuntimeError(self.control_fault or "control thread already running")
        bad = {a: v for a, v in self.margin_violations().items() if a not in self.locked}
        if bad:
            raise RuntimeError(f"[real_env] joints outside safety margin: {bad}")
        with self._lock:
            for a in ARMS:
                q = np.asarray(self.arms[a].read_q(), float)
                self.q_safe[a], self.q_goal[a], self.q_from[a] = q, q.copy(), q.copy()
                if a in self.locked:
                    self.q_lock[a] = q.copy()
            self.t_goal = time.time()
            self._otg = self._q_sm = None
        self._start_threads()

    def _start_threads(self) -> None:
        self._stop.clear()
        self._last_tick = time.monotonic()
        self._thr = threading.Thread(target=self._loop, daemon=True, name="marvin-servo")
        self._thr.start()
        self._monitor = threading.Thread(target=self._supervise, args=(self._thr,), daemon=True, name="marvin-monitor")
        self._monitor.start()

    def _event(self, kind: str, **fields: Any) -> None:
        if self._event_cb is not None:
            try:
                self._event_cb(kind, epoch=self._epoch, send_seq=self._send_seq, **fields)
            except Exception:
                pass

    def fail_control(self, reason: str, **detail) -> None:
        if not self.control_fault:
            self.control_fault = str(reason)
            self.stopped = True
            self._event("control_fault", status="stopped", reason=str(reason), **detail)

    def _supervise(self, thread: threading.Thread) -> None:
        while thread is self._thr and not self._stop.wait(0.02):
            if self._servo_inhibited():
                return
            if not thread.is_alive():
                self.fail_control("servo_heartbeat_lost")
                return
            now = time.monotonic()
            is_moving = any(float(np.max(np.abs(self.q_goal[a] - self.q_safe[a]))) > 1e-4 for a in ARMS)
            hb_limit = self.fb_max_age if is_moving else max(self.fb_max_age, 0.65)
            if now - self._last_tick > hb_limit:
                self.fail_control("servo_heartbeat_lost")
                return

    @contextmanager
    def action_scope(self):
        epoch = self._owner.get()
        token = self._owner.set(self._epoch if epoch is None else epoch)
        try:
            yield
        finally:
            self._owner.reset(token)

    def _authorized(self, epoch: int) -> bool:
        return epoch == self._epoch and not (self.load_issue or self.stopped or self.control_fault or self._stop.is_set())

    def _servo_inhibited(self) -> bool:
        return self._stop.is_set() or self.hard_stopped or (self.control_fault is not None)

    def _freeze_stream(self, arms: Sequence[str]) -> None:
        for a in arms:
            self.q_goal[a] = self.q_safe[a].copy()
            self.q_from[a] = self.q_safe[a].copy()
            if self._otg is not None:
                self._otg[a] = [self.q_safe[a].copy(), np.zeros_like(self.q_safe[a])]
            for stage in self._q_sm or ():
                stage[a] = self.q_safe[a].copy()
        if tuple(arms) == ARMS:
            self.t_goal = time.time()
            self._otg = self._q_sm = None

    def rebase_retarget(self, arm: str) -> np.ndarray:
        with self._lock:
            epoch = self._owner.get()
            if not self._authorized(self._epoch if epoch is None else epoch):
                raise RuntimeError("retarget_revoked")
            self._freeze_stream((arm,))
            return self.q_safe[arm].copy()

    def cancel_motion(self, why: str, *, latch: bool = False) -> None:
        if not self._lock.acquire(timeout=self.fb_max_age):
            self.fail_control("servo_write_blocked")
            return
        try:
            self._epoch += 1
            self.stopped = self.stopped or latch
            self._freeze_stream(ARMS)
        finally:
            self._lock.release()
        if not self._grip_io.acquire(timeout=self.fb_max_age):
            self.fail_control("gripper_write_blocked")
            return
        self._grip_io.release()
        self._event("commands_revoked", reason=why, latched=self.stopped)

    def close(self) -> None:
        self._stop.set()
        for thr in (self.load_watch.thread if self.load_watch else None, self._thr, self._monitor):
            if thr is not None and thr.is_alive() and thr is not threading.current_thread():
                thr.join(1.0)
        if self._cam_client is not None:
            try:
                self._cam_client.close()
            except Exception:
                pass
        if self._session is not None:
            try:
                self._session.release()
            except Exception:
                pass

    def _loop(self) -> None:
        try:
            while not self._stop.is_set() and not self.hard_stopped:
                if not self.stopped and stop_requested():
                    self.estop(hard=False, why="stop_file")
                if self._servo_inhibited():
                    return
                self.step_tick(time.time())
                self._last_tick = time.monotonic()
                rem = (self._last_send or self._last_tick) + self.tick - time.monotonic()
                if rem > 0 and self._stop.wait(rem):
                    return
        except Exception as exc:
            self.fail_control(f"servo_exception:{type(exc).__name__}:{exc}")

    def watchdog(self) -> str | None:
        for a in ARMS:
            age = getattr(self.arms[a], "feedback_age", None)
            if age is not None:
                g = age()
                if not np.isfinite(g) or g > self.fb_max_age:
                    return f"feedback_{a}:{g:.2f}s"
            meas = np.asarray(self.arms[a].read_q(), float)
            if meas.shape != self.q_safe[a].shape or not np.isfinite(meas).all():
                return f"invalid_feedback:{a}"
            if a in self.locked:
                e = float(np.max(np.abs(meas - self.q_lock[a])))
                if e > self.lock_drift_max:
                    return f"locked_moved_{a}:{e:.3f}rad"
            else:
                e = float(np.max(np.abs(meas - self.q_safe[a])))
                if e > self.track_err_max:
                    return f"tracking_{a}:{e:.3f}rad"
        return None

    @contextmanager
    def descent_window(self, review, epoch: int):
        from ..planning.motion_feedback import Unverified

        with self._lock:
            if self._descent_review is not None or not self._authorized(epoch):
                raise Unverified("review_unavailable")
            self._descent_review = review
        try:
            yield
        finally:
            with self._lock:
                if self._descent_review is review:
                    self._freeze_stream((review.arm,))
                    self._descent_review = None

    def _otg_step(self) -> dict[str, np.ndarray]:
        if self._otg is None:
            self._otg = {a: [self.q_safe[a].copy(), np.zeros_like(self.q_safe[a])] for a in ARMS}
        out, dt = {}, self.tick
        for a in ARMS:
            q, v = self._otg[a]
            goal = self.q_goal[a]
            e = goal - q
            d = float(np.max(np.abs(e)))
            v_des = np.zeros_like(v) if d < 1e-7 else e / d * min(self.otg_vmax, np.sqrt(2.0 * self.otg_amax * d))
            v = v + np.clip(v_des - v, -self.otg_amax * dt, self.otg_amax * dt)
            q2 = q + v * dt
            over = (goal - q2) * e < 0
            q2[over], v[over] = goal[over], 0.0
            self._otg[a] = [q2, v]
            out[a] = q2.copy()
        return out

    def step_tick(self, t: float) -> None:
        if self.hard_stopped:
            return
        self._n_tick += 1
        if not self.stopped and self._n_tick % self.wd_every == 0:
            why = self.watchdog()
            if why:
                self.estop(hard=False, why=why)
        with self._lock:
            if self._descent_review is not None and not self.stopped:
                try:
                    sample = self.arms[self._descent_review.arm].read_guard_sample()
                    self._descent_review.observe(time.monotonic(), *sample)
                except Exception:
                    self._descent_review.stop("review_sample_failed")
                if self._descent_review.state == "stop":
                    self._epoch += 1
                    self.stopped = True
                    self._freeze_stream(ARMS)
                elif self._descent_review.state != "tracking":
                    self._freeze_stream((self._descent_review.arm,))

            f = 1.0 if self.dt_action <= 0 else float(np.clip((t - (self.t_goal - self.dt_action)) / self.dt_action, 0.0, 1.0))
            want = self._otg_step() if (self.otg_vmax > 0 and not self.stopped) else {
                a: self.q_from[a] * (1.0 - f) + self.q_goal[a] * f for a in ARMS
            }
            if self.smooth_tau > 0 and not self.stopped:
                al = self.tick / (0.5 * self.smooth_tau + self.tick)
                if self._q_sm is None:
                    self._q_sm = [{a: self.q_safe[a].copy() for a in ARMS} for _ in range(2)]
                s1 = {a: self._q_sm[0][a] + al * (want[a] - self._q_sm[0][a]) for a in ARMS}
                s2 = {a: self._q_sm[1][a] + al * (s1[a] - self._q_sm[1][a]) for a in ARMS}
                self._q_sm, want = [s1, s2], {a: s2[a].copy() for a in ARMS}
            safe, why = self._filter(want) if self.locked else self.safety.filter(want, self.q_safe)
            if why:
                self.events.append((round(t, 3), why))
                del self.events[:-500]
            if self._servo_inhibited():
                return
            epoch = self._epoch
            self._send_tick(safe, epoch)
            if epoch != self._epoch or self._servo_inhibited():
                return
            self.q_safe = safe
            self._sent_epoch = epoch
            self._send_seq += 1
            self._last_send = time.monotonic()

    def _send_tick(self, safe: dict[str, np.ndarray], epoch: int) -> None:
        free = [a for a in ARMS if a not in self.locked]
        if len(free) >= 2:
            sessions = [getattr(self.arms[a], "session", None) for a in free]
            if sessions[0] is not None and all(s is sessions[0] for s in sessions) and hasattr(sessions[0], "cmd_set_joint_poses_deg"):
                poses = {self.arms[a].ch: self.arms[a].prepare_send_q_deg(safe[a]) for a in free}
                if any(v is None for v in poses.values()) or self._servo_inhibited() or epoch != self._epoch:
                    raise RuntimeError("incomplete_dual_command")
                if sessions[0].cmd_set_joint_poses_deg(poses) is False:
                    raise RuntimeError("dual_send_failed")
                return
        for a in free:
            if self._servo_inhibited() or epoch != self._epoch:
                return
            if self.arms[a].send_q(safe[a]) is False:
                raise RuntimeError(f"send_failed:{a}")

    def _filter(self, want: dict):
        free = [a for a in ARMS if a not in self.locked]
        out, why = self.safety.filter({a: want[a] for a in free}, {a: self.q_safe[a] for a in free}) if free else ({}, [])
        out.update({a: self.q_lock[a].copy() for a in self.locked})
        if free:
            d = self.safety.arm_clear(out)
            if d < marvin_safety.arm_dist_limit(self.safety.cfg):
                last = {**{a: self.q_safe[a] for a in free}, **{a: self.q_lock[a] for a in self.locked}}
                if d < self.safety.arm_clear(last):
                    why = list(why) + [f"arm_dist {d:.3f}"]
                    out.update({a: self.q_safe[a].copy() for a in free})
        return out, why

    def estop(self, hard: bool = False, why: str = "estop") -> None:
        if hard:
            self.hard_stopped = True
        self.cancel_motion(why, latch=True)
        self.events.append((round(time.time(), 3), [f"{'hard' if hard else 'soft'}_stop:{why}"]))
        if hard:
            self._stop.set()
            if self._thr and self._thr is not threading.current_thread():
                self._thr.join(1.0)
            for a in ARMS:
                if a not in self.locked:
                    try:
                        self.arms[a].estop(hard=True)
                    except TypeError:
                        self.arms[a].estop()
                    except Exception:
                        pass

    def resume(self) -> None:
        if stop_requested():
            raise RuntimeError(f"[real_env] stop file {os.environ.get('MARVIN_STOP_FILE', STOP_FILE)} still present")
        if self.control_fault:
            raise RuntimeError(self.control_fault)
        was_hard, running = self.hard_stopped, self._thr is not None
        if was_hard:
            for a in ARMS:
                if a not in self.locked and hasattr(self.arms[a], "resume"):
                    self.arms[a].resume()
        with self._lock:
            poses = {a: np.asarray(self.arms[a].read_q(), float) for a in ARMS}
            self._epoch += 1
            for a, q in poses.items():
                self.q_safe[a], self.q_goal[a], self.q_from[a] = q, q.copy(), q.copy()
                if a in self.locked:
                    self.q_lock[a] = q.copy()
            self.t_goal = time.time()
            self._otg = self._q_sm = None
            self.load_issue = None
            self.hard_stopped = self.stopped = False
        if was_hard and running and self._thr is not None and not self._thr.is_alive():
            self._start_threads()

    # ---------------------------------------------------------------- Observations & Actions
    def get_state_obs(self) -> dict[str, Any]:
        state = {}
        for a in ARMS:
            qa = np.asarray(self.arms[a].read_q(), float)
            state[f"{a}_arm_joint_state"] = qa
            state[f"{a}_ee_pose"] = T_to_pose(self.chain.fk(a, qa))
            state[f"{a}_ee_joint_state"] = np.array([self.grip[a]], dtype=float)
        return {"vision": {}, "state": state, "instruction": self.instruction, "additional_info": {"frequency": SIM_HZ}}

    def get_obs(self) -> dict[str, Any]:
        obs = self.get_state_obs()
        q = {a: obs["state"][f"{a}_arm_joint_state"] for a in ARMS}
        for a in ARMS:
            gr = self.grippers.get(a)
            if gr is not None:
                fb = gr.read_width()
                if fb is not None:
                    GRIP_FEEDBACK[a] = float(fb)
                if hasattr(gr, "read_torque"):
                    tau = gr.read_torque()
                    if tau is not None:
                        GRIP_TORQUE[a] = float(tau)
        vision = {}
        for name, cam in self.cams.items():
            raw = cam.read()
            fr = {k: raw[k] for k in _ALLOWED_CAM_KEYS if k in raw}
            if "extrinsic_matrix" not in fr:
                fr["extrinsic_matrix"] = self.cam2world_usd(name, q)
            fr["shape"] = list(np.asarray(fr["color"]).shape)
            vision[name] = fr
        obs["vision"] = vision
        return obs

    def wrist_T(self, arm: str) -> np.ndarray:
        T = (getattr(self.spec, "wrist_cam_T_vlink6_cv_arm", None) or {}).get(arm)
        if T is None:
            T = (self.cell.get("wrist_T_vlink6_cam_cv") or {}).get(arm)
        if T is None:
            T = self.spec.wrist_cam_T_vlink6_cv
        return np.asarray(T, dtype=float)

    def cam2world_usd(self, name: str, q: dict) -> np.ndarray:
        T_cv = (
            np.asarray(self.cell["head_T_cam2world_cv"], dtype=float)
            if name == "cam_head"
            else self.chain.fk(name.split("_")[1], q[name.split("_")[1]]) @ self.wrist_T(name.split("_")[1])
        )
        return T_cv @ CV2USD

    def _grip_write(self, epoch: int, send, *args, **kwargs):
        with self._grip_io:
            if not self._authorized(epoch) or stop_requested():
                raise _Revoked
            ok = send(*args, **kwargs)
            if ok is False:
                self.fail_control("gripper_send_failed")
                raise _Revoked
            return ok

    def _grip_fault(self, driver, default: str) -> None:
        self.fail_control(getattr(driver, "io_fault", None) or default, arm=getattr(driver, "arm", None))

    def take_action(self, act: dict, block: bool = True) -> None:
        try:
            epoch = self._owner.get()
            self._take_action(act, block, self._epoch if epoch is None else epoch)
        except _Revoked:
            if stop_requested() and not self.stopped:
                self.estop(why="stop_file")

    def _take_action(self, act: dict, block: bool, epoch: int) -> None:
        if not self.stopped and stop_requested():
            self.estop(hard=False, why="stop_file")
        if self.stopped:
            return
        now = time.time()
        with self._lock:
            if not self._authorized(epoch):
                return
            if self._thr is None and block and self._inline_t is not None:
                now = max(now, self._inline_t)
            for a in ARMS:
                if a in self.locked:
                    continue
                self.q_from[a] = self.q_safe[a].copy()
                if f"{a}_arm_joint_state" in act:
                    self.q_goal[a] = np.asarray(act[f"{a}_arm_joint_state"], float)
                else:
                    self.q_goal[a] = self.q_safe[a].copy()
                g = act.get(f"{a}_ee_joint_state")
                if g is not None:
                    self.grip[a] = float(np.asarray(g).reshape(-1)[0])
                    self._grip_epoch[a] = self._epoch
            self.t_goal = now + self.dt_action
            self.last_action_t = now
            if self._thr is None and block:
                self._inline_t = self.t_goal

        for a in ARMS:
            if not self._authorized(epoch) or a in self.locked or self._grip_epoch[a] != epoch:
                continue
            w = 2.0 * self.spec.grip_half_open(self.grip[a])
            gr = self.grippers.get(a)
            if gr is not None:
                dm = isinstance(gr, OmniGripper)
                write = partial(self._grip_write, epoch, gr.send)
                prev = self._grip_last.get(a)
                if SLOW_CLOSE and block and w < GRIP_CLOSE_BELOW and prev is not None and prev > GRIP_CLOSE_BELOW:
                    firm = bool(GRIP_FIRM.get(a))
                    cprof = GRIP_CONTACT_PROFILE.pop(a, None)
                    hint = GRIP_HINT.pop(a, None)
                    final, contact, why = grip_close_slow(
                        gr, hint, floor=w, send=write,
                        squeeze_body=SQUEEZE_FIRM if (firm and cprof is None) else None,
                        contact_profile=cprof,
                    )
                    self._grip_hold[a] = final
                    GRIP_CLOSE_REASON[a], GRIP_HELD_CMD[a] = str(why), float(final)
                    if contact is not None:
                        GRIP_CONTACT[a] = contact
                elif w < GRIP_CLOSE_BELOW and a in self._grip_hold:
                    write(self._grip_hold[a], **({"poll_wait_s": 0.0} if dm else {}))
                    GRIP_HELD_CMD[a] = float(self._grip_hold[a])
                else:
                    was = self._grip_hold.pop(a, None)
                    if w >= GRIP_CLOSE_BELOW:
                        for d in (GRIP_CONTACT, GRIP_CLOSE_REASON, GRIP_HELD_CMD, GRIP_FIRM_KP, GRIP_CONTACT_PROFILE, GRIP_FIRM):
                            d.pop(a, None)
                    if SLOW_OPEN and block and was is not None and w >= GRIP_CLOSE_BELOW:
                        grip_open_slow(gr, w, start=was, send=partial(self._grip_write, epoch, gr.send_open_step) if dm else write)
                    else:
                        write(w)
                self._grip_last[a] = w
                fb = gr.read_width()
                if fb is not None:
                    GRIP_FEEDBACK[a] = float(fb)
                if hasattr(gr, "read_torque"):
                    tau = gr.read_torque()
                    if tau is not None:
                        GRIP_TORQUE[a] = float(tau)
            elif hasattr(self.arms[a], "send_gripper"):
                self._grip_write(epoch, self.arms[a].send_gripper, w)

        if block:
            if self._thr is None:
                n = max(1, int(round(self.dt_action / self.tick)))
                for i in range(n):
                    self.step_tick(self.t_goal - self.dt_action + (i + 1) * self.dt_action / n)
            else:
                time.sleep(max(0.0, self.t_goal - time.time()))


def make_offline_env(
    spec: RobotSpec | None = None,
    npz_path: str | None = None,
    q0: dict | None = None,
    instruction: str = "",
    locked_arms: Sequence[str] = (),
    held_width: float | None = 0.035,
) -> RealMarvinEnv:
    cams = {c: NpzCam(npz_path, c) for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")} if npz_path else {}
    return RealMarvinEnv(fake=True, spec=spec or MARVIN_M6_CCS_40, cams=cams, q0=q0, held_width=held_width, instruction=instruction, locked_arms=locked_arms)


def make_real_env(
    cell: dict[str, Any],
    spec: RobotSpec | None = None,
    instruction: str = "",
    time_scale: float | None = None,
    allow_unaccepted: bool = False,
    locked_arms: Sequence[str] = (),
    defer_enable: bool = False,
) -> RealMarvinEnv:
    return RealMarvinEnv(
        cell=cell, fake=False, spec=spec, time_scale=time_scale, instruction=instruction,
        locked_arms=locked_arms, allow_unaccepted=allow_unaccepted, defer_enable=defer_enable,
    )


def enable_free_arms(env: RealMarvinEnv, cell: dict[str, Any]) -> tuple[str, ...]:
    free = tuple(a for a in getattr(env, "deferred_enable", ()) if a not in env.locked)
    _apply_dual_vel_acc_batch(env.arms, free)
    for a in free:
        arm_obj = env.arms[a]
        if hasattr(arm_obj, "control"):
            arm_obj.control = True
        if hasattr(arm_obj, "enable"):
            arm_obj.enable()
    _apply_dual_vel_acc_batch(env.arms, free)
    if getattr(env.spec, "gripper", "") == "omni_dm" and free and env._session is not None:
        env.grippers = {**env.grippers, **make_grippers(env._session, cell, arms=free, control=True)}
    env.deferred_enable = ()
    return free


__all__ = [
    "ARMS",
    "CV2USD",
    "FakeMarvinArm",
    "FakeMarvinGripper",
    "GRIP_CLOSE_BELOW",
    "GRIP_CLOSE_REASON",
    "GRIP_CONTACT",
    "GRIP_CONTACT_PROFILE",
    "GRIP_DT",
    "GRIP_FEEDBACK",
    "GRIP_FIRM",
    "GRIP_FIRM_KP",
    "GRIP_HELD_CMD",
    "GRIP_HINT",
    "GRIP_TORQUE",
    "NpzCam",
    "RealMarvinEnv",
    "SIM_HZ",
    "STOP_FILE",
    "SimIntrinsics",
    "T_to_pose",
    "enable_free_arms",
    "load_cell",
    "make_grippers",
    "make_offline_env",
    "make_real_cams",
    "make_real_env",
    "stop_requested",
]
