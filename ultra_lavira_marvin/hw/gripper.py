"""Omni-Gripper DM (DM-J4310) MIT CANFD codec, arm-passthrough driver, and compliant ramp helpers."""
from __future__ import annotations

import time
from functools import wraps
from threading import RLock
from typing import Any, Sequence

import numpy as np

from .gripper_io import GripperIO

DM4310_LIMITS: tuple[float, float, float] = (12.5, 30.0, 10.0)
DM_KP_RANGE: tuple[float, float] = (0.0, 500.0)
DM_KD_RANGE: tuple[float, float] = (0.0, 5.0)
DM_CMD_CLEAR_ERR, DM_CMD_ENABLE, DM_CMD_DISABLE, DM_CMD_SET_ZERO = 0xFB, 0xFC, 0xFD, 0xFE
DM_REFRESH_CAN_ID, DM_REFRESH_BYTE = 0x7FF, 0xCC

DM_ERROR_MESSAGES: dict[int, str] = {
    0x0: "Off", 0x1: "On", 0x8: "Overvoltage", 0x9: "Undervoltage", 0xA: "Overcurrent",
    0xB: "MOS Overtemp", 0xC: "Rotor Overtemp", 0xD: "Comm Lost", 0xE: "Overload",
}
DEFAULT_MOTOR_ID: dict[str, int] = {"left": 1, "A": 1, "right": 2, "B": 2}
ARM_TO_CH: dict[str, str] = {"left": "A", "A": "A", "right": "B", "B": "B"}


# ---- Pure Python + NumPy MIT CANFD codec ----
def float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    xf = min(max(float(x), float(x_min)), float(x_max))
    span = float(x_max) - float(x_min)
    if span <= 0.0:
        raise ValueError(f"Invalid range [{x_min}, {x_max}]")
    return int(((xf - float(x_min)) / span) * ((1 << int(bits)) - 1))


def uint_to_float(x_int: int, x_min: float, x_max: float, bits: int) -> float:
    return float((float(int(x_int)) / float((1 << int(bits)) - 1)) * (float(x_max) - float(x_min)) + float(x_min))


def encode_dm_mit_payload(kp: float, kd: float, q: float, dq: float = 0.0, tau: float = 0.0, limits=DM4310_LIMITS) -> bytes:
    q_max, dq_max, tau_max = limits
    kp_u = float_to_uint(kp, *DM_KP_RANGE, 12)
    kd_u = float_to_uint(kd, *DM_KD_RANGE, 12)
    q_u = float_to_uint(q, -q_max, q_max, 16)
    dq_u = float_to_uint(dq, -dq_max, dq_max, 12)
    tau_u = float_to_uint(tau, -tau_max, tau_max, 12)
    return bytes((
        (q_u >> 8) & 0xFF, q_u & 0xFF, (dq_u >> 4) & 0xFF,
        ((dq_u & 0x0F) << 4) | ((kp_u >> 8) & 0x0F), kp_u & 0xFF,
        (kd_u >> 4) & 0xFF, ((kd_u & 0x0F) << 4) | ((tau_u >> 8) & 0x0F), tau_u & 0xFF,
    ))


def decode_dm_mit_payload(data8: bytes | bytearray | Sequence[int], limits=DM4310_LIMITS) -> dict[str, float]:
    d = bytes(data8)
    if len(d) != 8:
        raise ValueError(f"Expected 8-byte MIT payload, got {len(d)}")
    q_max, dq_max, tau_max = limits
    return {
        "q": uint_to_float((d[0] << 8) | d[1], -q_max, q_max, 16),
        "dq": uint_to_float((d[2] << 4) | (d[3] >> 4), -dq_max, dq_max, 12),
        "kp": uint_to_float(((d[3] & 0x0F) << 8) | d[4], *DM_KP_RANGE, 12),
        "kd": uint_to_float((d[5] << 4) | (d[6] >> 4), *DM_KD_RANGE, 12),
        "tau": uint_to_float(((d[6] & 0x0F) << 8) | d[7], -tau_max, tau_max, 12),
    }


def pack_marvin_can_hex(can_id: int, data8: bytes | bytearray | Sequence[int]) -> str:
    raw = bytes(data8)
    if len(raw) > 8:
        raise ValueError(f"CAN data must be <= 8 bytes, got {len(raw)}")
    payload = int(can_id).to_bytes(4, "little", signed=False) + raw.ljust(8, b"\x00")
    return " ".join(f"{b:02X}" for b in payload)


def encode_dm_cmd_hex(motor_id: int, cmd_byte: int) -> str:
    return pack_marvin_can_hex(int(motor_id), bytes((0xFF,) * 7 + (int(cmd_byte) & 0xFF,)))


def encode_dm_refresh_hex(motor_id: int) -> str:
    mid = int(motor_id)
    return pack_marvin_can_hex(DM_REFRESH_CAN_ID, bytes((mid & 0xFF, (mid >> 8) & 0xFF, DM_REFRESH_BYTE, 0, 0, 0, 0, 0)))


def encode_dm_feedback_hex(
    can_id: int, q: float, dq: float, tau: float, err_code: int = 1,
    temp_mos: int = 30, temp_rotor: int = 32, motor_id: int | None = None, limits=DM4310_LIMITS,
) -> str:
    q_max, dq_max, tau_max = limits
    mid = (int(can_id) if motor_id is None else int(motor_id)) & 0x0F
    d0 = ((int(err_code) & 0x0F) << 4) | mid
    q_u = float_to_uint(q, -q_max, q_max, 16)
    dq_u = float_to_uint(dq, -dq_max, dq_max, 12)
    tau_u = float_to_uint(tau, -tau_max, tau_max, 12)
    data = bytes((
        d0, (q_u >> 8) & 0xFF, q_u & 0xFF, (dq_u >> 4) & 0xFF,
        ((dq_u & 0x0F) << 4) | ((tau_u >> 8) & 0x0F), tau_u & 0xFF, int(temp_mos) & 0xFF, int(temp_rotor) & 0xFF,
    ))
    return pack_marvin_can_hex(int(can_id), data)


def decode_dm_feedback_hex(tag: int, hex_str: str, limits=DM4310_LIMITS) -> dict[str, Any] | None:
    if tag is None or int(tag) <= 0 or not hex_str:
        return None
    parts = str(hex_str).strip().split()
    n = int(tag)
    if n not in (8, 12) or len(parts) < n:
        return None
    try:
        raw = bytes(int(b, 16) for b in parts[:n])
    except ValueError:
        return None
    can_id = int.from_bytes(raw[0:4], "little", signed=False) if n >= 12 else int(raw[0] & 0x0F)
    data = raw[4:12] if n >= 12 else raw[:8]
    q_max, dq_max, tau_max = limits
    err_code = int((data[0] & 0xF0) >> 4)
    return {
        "can_id": can_id,
        "motor_id": int(data[0] & 0x0F),
        "q": uint_to_float((data[1] << 8) | data[2], -q_max, q_max, 16),
        "dq": uint_to_float((data[3] << 4) | (data[4] >> 4), -dq_max, dq_max, 12),
        "tau": uint_to_float(((data[4] & 0x0F) << 8) | data[5], -tau_max, tau_max, 12),
        "err_code": err_code,
        "err_msg": DM_ERROR_MESSAGES.get(err_code, f"Unknown(0x{err_code:X})"),
        "temp_mos": int(data[6]),
        "temp_rotor": int(data[7]),
    }


# ---- Configurable 50 Hz compliance constants ----
SLOW_CLOSE = True
SLOW_OPEN = True
GRIP_DT = 0.02
GRIP_FAST_STEP = 0.0024
GRIP_SLOW_STEP = 0.00048
GRIP_SQUEEZE_STEP = 0.00064
GRIP_FLOOR_STEP = 0.0012
CLOSE_GAP = 0.008
CONTACT_LAG = 0.0030
PHASE3_LAG = 0.0065
SQUEEZE = 0.002
SQUEEZE_BODY = 0.011
SQUEEZE_FIRM = 0.012
BODY_MIN_W = 0.02
GRIP_CLOSE_BELOW = 0.02
TAU_CONTACT = 0.55
POST_SQUEEZE_MIN_TAU = 0.12
POST_SQUEEZE_MIN_LAG = 0.0015
TAU_HOLD_MIN = 0.42
FORCE_CLAMP_STEP = 0.0020
FORCE_CLAMP_MAX_STEPS = 2
GRIP_OPEN_SLOW_STEP = 0.00090
GRIP_OPEN_SLOW_MM = 0.012

GRIP_CONFIG: dict[str, Any] = {
    "slow_close": SLOW_CLOSE, "slow_open": SLOW_OPEN, "dt": GRIP_DT,
    "fast_step_m": GRIP_FAST_STEP, "slow_step_m": GRIP_SLOW_STEP, "squeeze_step_m": GRIP_SQUEEZE_STEP,
    "floor_step_m": GRIP_FLOOR_STEP, "close_gap_m": CLOSE_GAP, "contact_lag_m": CONTACT_LAG,
    "phase3_lag_m": PHASE3_LAG, "squeeze_m": SQUEEZE, "squeeze_body_m": SQUEEZE_BODY,
    "squeeze_firm_m": SQUEEZE_FIRM, "body_min_width_m": BODY_MIN_W, "close_below_m": GRIP_CLOSE_BELOW,
    "tau_contact_nm": TAU_CONTACT, "post_squeeze_min_tau_nm": POST_SQUEEZE_MIN_TAU,
    "post_squeeze_min_lag_m": POST_SQUEEZE_MIN_LAG, "tau_hold_min_nm": TAU_HOLD_MIN,
    "force_clamp_step_m": FORCE_CLAMP_STEP, "force_clamp_max_steps": FORCE_CLAMP_MAX_STEPS,
    "open_slow_step_m": GRIP_OPEN_SLOW_STEP, "open_slow_mm": GRIP_OPEN_SLOW_MM,
}

_UNSET = object()


class GripperFeedbackError(RuntimeError):
    """Raised when a required feedback measurement fails during a gripper command."""


def _send_ramp_step(gr, cmd_w: float, vw_m_s: float = 0.0, poll_wait_s: float | None = None, *, send=None) -> None:
    fn = gr.send if send is None else send
    vel_fn = getattr(gr, "width_vel_to_dq", None)
    if callable(vel_fn):
        fn(cmd_w, dq=0.85 * float(vel_fn(vw_m_s)) if abs(vw_m_s) > 1e-6 else 0.0, poll_wait_s=poll_wait_s)
    else:
        fn(cmd_w)


def _sleep_rem(t0: float, dt: float) -> None:
    rem = dt - (time.monotonic() - t0)
    if dt > 0.0 and rem > 0.0:
        time.sleep(rem)


def grip_close_slow(
    gr,
    hint: float | None = None,
    floor: float = 0.0,
    squeeze_body: float | None = None,
    tau_contact: Any = _UNSET,
    *,
    send=None,
    contact_profile: Any = None,
    tau_hold_min: float | None = None,
) -> tuple[float, float | None, str]:
    """Smooth 50 Hz compliant close with position-lag + torque contact sensing and force clamping."""
    pname = str(
        (contact_profile.get("name") if isinstance(contact_profile, dict) else getattr(contact_profile, "name", ""))
        or ""
    ).upper()
    compliant = pname == "COMPLIANT"
    fc_step = 0.0010 if compliant else FORCE_CLAMP_STEP
    max_steps = 6 if compliant else FORCE_CLAMP_MAX_STEPS
    min_tau = {"COMPLIANT": 0.04, "FRAGILE": 0.06}.get(pname, POST_SQUEEZE_MIN_TAU)

    eff_tc = TAU_CONTACT if tau_contact is _UNSET else tau_contact
    if contact_profile is not None:
        getf = (lambda k: contact_profile.get(k)) if isinstance(contact_profile, dict) else (lambda k: getattr(contact_profile, k, None))
        if squeeze_body is None and getf("squeeze_m") is not None:
            squeeze_body = float(getf("squeeze_m"))
        if tau_contact is _UNSET and getf("tau_contact_nm") is not None:
            eff_tc = float(getf("tau_contact_nm"))
        if tau_hold_min is None and getf("tau_hold_min_nm") is not None:
            tau_hold_min = float(getf("tau_hold_min_nm"))
    tau_contact = eff_tc
    eff_hold = float(TAU_HOLD_MIN if tau_hold_min is None else tau_hold_min)
    dt = float(GRIP_DT)

    def _read_w() -> float | None:
        if isinstance(gr, OmniGripper):
            for i in range(5):
                w_v = gr.read_width(refresh=True)
                if w_v is not None and np.isfinite(w_v):
                    return w_v
                if gr.io_fault or gr.feedback_result in ("gripper_feedback_mismatch", "gripper_controller_fault"):
                    break
                if dt > 0.0 and i < 4:
                    time.sleep(0.03 * (i + 1))
            raise GripperFeedbackError(gr.io_fault or gr.feedback_result or "missing_dm_width")
        try:
            return gr.read_width(refresh=True)
        except TypeError:
            return gr.read_width()

    def _read_tau() -> float | None:
        if not hasattr(gr, "read_torque"):
            return None
        try:
            return gr.read_torque(refresh=False)
        except TypeError:
            return gr.read_torque()

    max_w = float(getattr(gr, "max_width_m", getattr(gr, "max_width", 0.072)))
    w0 = _read_w()
    c = max_w if w0 is None else float(w0)
    floor = float(floor)
    v_fast = -(GRIP_FAST_STEP / dt) if dt > 0 else 0.0
    v_slow = -(GRIP_SLOW_STEP / dt) if dt > 0 else 0.0
    v_flr = -(GRIP_FLOOR_STEP / dt) if dt > 0 else 0.0
    v_sq = -(GRIP_SQUEEZE_STEP / dt) if dt > 0 else 0.0

    def _check(cmd_w: float, hits: int, lag_th: float):
        m, t = gr.read_width(), _read_tau()
        lh = m is not None and (float(m) - cmd_w > lag_th)
        th = t is not None and tau_contact is not None and abs(float(t)) >= float(tau_contact)
        if lh or th:
            return hits + 1, ("contact+torque" if (lh and th) else ("torque" if th else "contact")), m
        return 0, None, m

    if hint is not None:
        w_slow = max(floor, float(hint) + CLOSE_GAP)
        while c > w_slow + 1e-6:
            ts = time.monotonic()
            c = max(w_slow, c - GRIP_FAST_STEP)
            _send_ramp_step(gr, c, v_fast, 0.0, send=send)
            _sleep_rem(ts, dt)

    hits, contact, reason = 0, None, "floor"
    slow_end = max(floor, float(hint) - 0.015) if hint is not None else floor
    while c > slow_end + 1e-6:
        ts = time.monotonic()
        c = max(slow_end, c - GRIP_SLOW_STEP)
        _send_ramp_step(gr, c, v_slow, 0.008, send=send)
        _sleep_rem(ts, dt)
        hits, hr, m = _check(c, hits, CONTACT_LAG)
        if hits >= 2:
            ts2 = time.monotonic()
            _send_ramp_step(gr, c, 0.0, 0.012, send=send)
            _sleep_rem(ts2, dt)
            mv, tv = _read_w(), _read_tau()
            lok = mv is not None and (float(mv) - c > CONTACT_LAG)
            tok = tv is not None and tau_contact is not None and abs(float(tv)) >= float(tau_contact)
            if not (lok or tok):
                hits = 0
                continue
            contact = float(mv) if mv is not None else float(c)
            reason = "contact+torque" if (lok and tok) else ("torque" if tok else "contact")
            break

    def _seek_floor(start: float):
        cc, hh = start, 0
        while cc > floor + 1e-6:
            ts = time.monotonic()
            cc = max(floor, cc - GRIP_FLOOR_STEP)
            _send_ramp_step(gr, cc, v_flr, 0.008, send=send)
            _sleep_rem(ts, dt)
            hh, _, _ = _check(cc, hh, PHASE3_LAG)
            if hh >= 2:
                ts2 = time.monotonic()
                _send_ramp_step(gr, cc, 0.0, 0.010, send=send)
                _sleep_rem(ts2, dt)
                mv, tv = _read_w(), _read_tau()
                lok = mv is not None and (float(mv) - cc > CONTACT_LAG)
                tok = tv is not None and tau_contact is not None and abs(float(tv)) >= float(tau_contact)
                if lok or tok:
                    return cc, float(mv) if mv is not None else cc, ("contact+torque" if (lok and tok) else ("torque" if tok else "contact"))
                hh = 0
        return cc, None, "floor"

    if contact is None:
        c, contact, reason = _seek_floor(c)

    final = floor
    for vp in range(2):
        if contact is not None:
            sq = (squeeze_body if squeeze_body is not None else SQUEEZE_BODY) if (hint or contact) > BODY_MIN_W else SQUEEZE
            final = max(floor, contact - sq)
        else:
            final = floor
        while contact is not None and c > final + 1e-9:
            ts = time.monotonic()
            c = max(final, c - GRIP_SQUEEZE_STEP)
            _send_ramp_step(gr, c, v_sq, 0.0, send=send)
            _sleep_rem(ts, dt)
        _send_ramp_step(gr, final, 0.0, 0.015, send=send)
        if dt > 0.0:
            time.sleep(0.10)
        if vp == 0 and not compliant and contact is not None and contact >= BODY_MIN_W and final > floor + 0.005:
            mp, tp = _read_w(), _read_tau()
            if mp is not None and (float(mp) - final) < POST_SQUEEZE_MIN_LAG and tp is not None and abs(float(tp)) < min_tau:
                c, contact, reason = _seek_floor(float(final))
                continue
        break

    if max_steps and contact is not None and final > floor + fc_step and hasattr(gr, "read_torque"):
        m_fc, tau_fc = _read_w(), _read_tau()
        steps = 0
        while (
            tau_fc is not None and m_fc is not None and np.isfinite(m_fc)
            and 0.003 <= m_fc <= max_w and min_tau <= abs(float(tau_fc)) < 0.95 * eff_hold
            and not (hasattr(gr, "stale") and gr.stale()) and final > floor + fc_step and steps < max_steps
        ):
            ts = time.monotonic()
            final = max(floor, final - fc_step)
            _send_ramp_step(gr, final, v_sq, 0.012, send=send)
            _sleep_rem(ts, dt)
            m_fc, tau_fc = _read_w(), _read_tau()
            steps += 1
        if steps > 0:
            _send_ramp_step(gr, final, 0.0, 0.012, send=send)
            if tau_fc is not None:
                reason = f"{reason}+fc({abs(float(tau_fc)):.2f}Nm)"
    return float(final), contact, reason


def grip_open_slow(gr, target: float, start: float | None = None, *, send=None) -> None:
    if send is None and isinstance(gr, OmniGripper):
        send = gr.send_open_step
    dt = float(GRIP_DT)
    w = gr.read_width()
    c = float(start if start is not None else (w if w is not None else 0.0))
    tgt = float(target)
    slow_end = min(tgt, c + GRIP_OPEN_SLOW_MM)
    v_slow = (GRIP_OPEN_SLOW_STEP / dt) if dt > 0 else 0.0
    v_fast = (GRIP_FAST_STEP / dt) if dt > 0 else 0.0
    for goal, step, vel in ((slow_end, GRIP_OPEN_SLOW_STEP, v_slow), (tgt, GRIP_FAST_STEP, v_fast)):
        while c < goal - 1e-6:
            ts = time.monotonic()
            c = min(goal, c + step)
            _send_ramp_step(gr, c, vel, 0.012, send=send)
            _sleep_rem(ts, dt)
    _send_ramp_step(gr, tgt, 0.0, 0.012, send=send)


def _foreground_io(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        with self.io.foreground(self, fn.__name__):
            return fn(self, *args, **kwargs)
    return run


class OmniGripper:
    """Omni-Gripper DM (DM-J4310) over `MarvinArmSession` CANFD passthrough."""

    def __init__(
        self,
        session,
        arm: str,
        motor_id: int | None = None,
        min_pos: float = 0.0,
        max_pos: float = 1.6,
        kp: float = 3.0,
        kd: float = 0.12,
        invert: bool = False,
        max_width_m: float = 0.072,
        control: bool = False,
        fb_timeout: float = 5.0,
        limits: tuple[float, float, float] = DM4310_LIMITS,
        poll_wait_s: float = 0.025,
    ):
        if arm not in ARM_TO_CH:
            raise ValueError(f"[dm_gripper] invalid arm {arm!r}")
        self.session = session
        self.arm = "left" if ARM_TO_CH[arm] == "A" else "right"
        self.ch = ARM_TO_CH[arm]
        self.motor_id = int(DEFAULT_MOTOR_ID[self.arm] if motor_id is None else motor_id)
        self.min_pos, self.max_pos = float(min_pos), float(max_pos)
        if abs(self.max_pos - self.min_pos) < 1e-9:
            raise ValueError("[dm_gripper] min_pos and max_pos must differ")
        self.kp, self.kd, self.invert = float(kp), float(kd), bool(invert)
        self.max_width_m = self.max_width = float(max_width_m)
        self.control, self.fb_timeout, self.limits = bool(control), float(fb_timeout), limits
        self._poll_wait_s = max(0.0, float(poll_wait_s))
        self.enabled = False
        self._last_fb: dict[str, Any] | None = None
        self._t_fb = 0.0
        self._probe_gate = RLock()
        self.io = getattr(session, "gripper_io", None) or GripperIO()
        self.io_fault: str | None = None
        self.feedback_result: str | None = None
        self.motor_error: int | None = None
        self._probe_epoch = 0
        self._probe_until = 0.0
        self.query_attempts = self.query_frames = self.query_rejections = self.position_attempts = 0
        self.query_spread_m = self.query_spread_nm = 0.0

    def width_to_pos(self, width_m: float) -> float:
        frac = float(np.clip(float(width_m) / self.max_width_m, 0.0, 1.0))
        return (self.max_pos - frac * (self.max_pos - self.min_pos)) if self.invert else (self.min_pos + frac * (self.max_pos - self.min_pos))

    def pos_to_width(self, pos: float) -> float:
        span = self.max_pos - self.min_pos
        frac = (self.max_pos - float(pos)) / span if self.invert else (float(pos) - self.min_pos) / span
        return float(np.clip(frac, 0.0, 1.0) * self.max_width_m)

    def width_vel_to_dq(self, vw_m_s: float) -> float:
        span = self.max_pos - self.min_pos
        return float(np.clip(float(vw_m_s) * ((-span if self.invert else span) / self.max_width_m), -10.0, 10.0))

    def _matches_motor(self, fb: dict[str, Any]) -> bool:
        return int(fb.get("motor_id", -1)) == (self.motor_id & 0x0F) and int(fb.get("can_id", -1)) in (self.motor_id, self.motor_id + 0x10, 0)

    def _receive(self):
        try:
            tag, data = self.session.recv_can_frame(self.ch)
        except Exception:
            self.io_fault = "gripper_receive_exception"
            raise
        if tag < 0:
            self.io_fault = "gripper_receive_failed"
        return tag, data

    def _clear_tx_cache(self) -> bool:
        fn = getattr(self.session, "clear_can_cache", None)
        if not callable(fn):
            return True
        if not fn(self.ch):
            self.io_fault = "gripper_cache_clear_failed"
            return False
        return True

    @_foreground_io
    def poll_feedback(self, max_reads: int = 4) -> dict[str, Any] | None:
        if self.io_fault:
            return None
        latest = None
        for _ in range(max(1, int(max_reads))):
            tag, hex_str = self._receive()
            if tag <= 0 or not hex_str:
                break
            fb = decode_dm_feedback_hex(tag, hex_str, limits=self.limits)
            if fb is not None and self._matches_motor(fb):
                if self.control and self.enabled and fb["err_code"] != 1:
                    self.io_fault = self.feedback_result = "gripper_controller_fault"
                    self.motor_error = fb["err_code"]
                    self._last_fb = None
                    return None
                self._last_fb, self._t_fb, latest = fb, time.monotonic(), fb
        return latest

    @_foreground_io
    def refresh_status(self, wait_s: float = 0.030, max_reads: int = 8, retries: int = 6, *, deadline: float | None = None) -> dict[str, Any] | None:
        self.feedback_result = None
        if self.io_fault:
            return None
        for attempt in range(max(1, int(retries))):
            self.query_attempts = attempt + 1
            if not self._clear_tx_cache():
                return None
            if deadline is not None and time.monotonic() >= deadline:
                self.feedback_result = "gripper_feedback_timeout"
                return None
            if not self.session.send_can_frame(self.ch, encode_dm_refresh_hex(self.motor_id)):
                self.feedback_result = "gripper_query_send_failed"
                return None
            until = time.monotonic() + max(0.0, float(wait_s))
            if deadline is not None:
                until = min(until, deadline)
            latest = self.poll_feedback(max_reads=max_reads)
            while latest is None and not self.io_fault and time.monotonic() < until:
                time.sleep(min(0.002, max(0.0, until - time.monotonic())))
                latest = self.poll_feedback(max_reads=max_reads)
            if latest is not None:
                self.feedback_result = "received"
                self.query_frames = 1
                return latest
        self.feedback_result = "gripper_feedback_timeout"
        return None

    @_foreground_io
    def verified_status(self, *, deadline: float | None = None) -> dict[str, Any] | None:
        end = min(time.monotonic() + 0.060, deadline) if deadline is not None else (time.monotonic() + 0.060)
        return self.refresh_status(wait_s=0.012, max_reads=4, retries=4, deadline=end)

    def stale(self) -> bool:
        return bool(self.io_fault) or self._last_fb is None or (time.monotonic() - self._t_fb) > self.fb_timeout

    def read_feedback(self, refresh: bool = False) -> dict[str, Any] | None:
        if self.io_fault:
            return None
        if refresh:
            fr = self.verified_status() if self.control else self.refresh_status()
            return dict(fr) if fr is not None else None
        if self._last_fb is None or (time.monotonic() - self._t_fb) >= 0.035:
            self.poll_feedback(max_reads=1)
        return None if self.io_fault or self.stale() else dict(self._last_fb)

    def read_width(self, refresh: bool = False) -> float | None:
        fb = self.read_feedback(refresh=refresh)
        return None if fb is None else self.pos_to_width(fb["q"])

    def read_torque(self, refresh: bool = False) -> float | None:
        fb = self.read_feedback(refresh=refresh)
        return None if fb is None else float(fb["tau"])

    def _require_control(self, op: str) -> None:
        if not self.control:
            raise RuntimeError(f"[dm_gripper] {self.arm}: {op} refused when control=False")

    @_foreground_io
    def enable(self) -> bool:
        self._require_control("enable()")
        self.enabled = bool(self.session.send_can_frame(self.ch, encode_dm_cmd_hex(self.motor_id, DM_CMD_ENABLE)))
        return self.enabled

    @_foreground_io
    def disable(self) -> bool:
        self._require_control("disable()")
        ok = bool(self.session.send_can_frame(self.ch, encode_dm_cmd_hex(self.motor_id, DM_CMD_DISABLE)))
        self.enabled = False
        return ok

    @_foreground_io
    def clear_error(self) -> bool:
        self._require_control("clear_error()")
        return bool(self.session.send_can_frame(self.ch, encode_dm_cmd_hex(self.motor_id, DM_CMD_CLEAR_ERR)))

    @_foreground_io
    def send_open_step(self, width_m: float, *, dq: float, poll_wait_s: float | None, verify_tries: int = 3) -> bool:
        if not self.send(width_m, dq=dq, poll_wait_s=poll_wait_s):
            raise GripperFeedbackError(self.io_fault or "gripper_send_failed")
        fb = self._last_fb if self.feedback_result == "received" else self.verified_status()
        if fb is None:
            raise GripperFeedbackError(self.io_fault or self.feedback_result or "gripper_feedback_timeout")
        if fb["err_code"] != 1:
            self.io_fault = self.feedback_result = "gripper_controller_fault"
            self.motor_error = fb["err_code"]
            raise GripperFeedbackError("gripper_controller_fault")
        return True

    @_foreground_io
    def send(
        self, width_m: float, kp: float | None = None, kd: float | None = None,
        dq: float = 0.0, tau: float = 0.0, poll_wait_s: float | None = None,
    ) -> bool:
        self._require_control("send()")
        self.position_attempts += 1
        payload = encode_dm_mit_payload(self.kp if kp is None else float(kp), self.kd if kd is None else float(kd), self.width_to_pos(width_m), float(dq), float(tau), limits=self.limits)
        if self.io_fault or not self._clear_tx_cache():
            return False
        if not self.session.send_can_frame(self.ch, pack_marvin_can_hex(self.motor_id, payload)):
            self.io_fault = "gripper_send_failed"
            return False
        wait_s = self._poll_wait_s if poll_wait_s is None else max(0.0, float(poll_wait_s))
        latest = self.poll_feedback(max_reads=4 if wait_s > 0.0 else 1)
        if latest is None and wait_s > 0.0:
            until = time.monotonic() + wait_s
            while latest is None and not self.io_fault and time.monotonic() < until:
                time.sleep(min(0.002, max(0.0, until - time.monotonic())))
                latest = self.poll_feedback(max_reads=4)
        self.feedback_result = "received" if latest is not None else ("gripper_feedback_timeout" if wait_s else "pending")
        return not bool(self.io_fault)

    def open(self) -> bool:
        return self.send(self.max_width_m)

    def close(self) -> bool:
        return self.send(0.0)


MarvinDmGripper = OmniGripper


class FakeMarvinGripper:
    """Offline Omni-Gripper mock supporting position-lag and torque contact simulation."""

    def __init__(self, arm: str, held_width: float | None = None, max_width: float = 0.072, contact_tau: float = 2.0):
        self.arm = arm
        self.held_width = None if held_width is None else float(held_width)
        self.max_width = self.max_width_m = float(max_width)
        self.contact_tau = float(contact_tau)
        self.width = self.cmd_width = float(max_width)
        self.tau, self.kp, self.kd = 0.0, 3.0, 0.12
        self.enabled = self.control = True

    def send(self, width_m: float, **kwargs: Any) -> bool:
        w_cmd = float(np.clip(float(width_m), 0.0, self.max_width))
        self.cmd_width = w_cmd
        if self.held_width is not None and w_cmd < self.held_width - 1e-9:
            self.width, self.tau = self.held_width, self.contact_tau
        else:
            self.width, self.tau = w_cmd, 0.0
        return True

    def open(self) -> bool:
        return self.send(self.max_width)

    def close(self) -> bool:
        return self.send(0.0)

    def read_width(self, refresh: bool = False) -> float | None:
        return None if self.held_width is None else float(self.width)

    def read_torque(self, refresh: bool = False) -> float | None:
        return 0.0 if self.held_width is None else float(self.tau)

    def stale(self) -> bool:
        return False

    def enable(self) -> bool:
        self.enabled = True
        return True

    def disable(self) -> bool:
        self.enabled = False
        return True

    def refresh_status(self) -> dict[str, Any]:
        return {
            "can_id": DEFAULT_MOTOR_ID.get(self.arm, 1), "motor_id": DEFAULT_MOTOR_ID.get(self.arm, 1),
            "q": float(self.width / max(self.max_width, 1e-6)), "dq": 0.0, "tau": float(self.tau),
            "err_code": 1 if self.enabled else 0, "err_msg": "On" if self.enabled else "Off",
            "temp_mos": 28, "temp_rotor": 30,
        }


def make_marvin_grippers(session, cell: dict, arms: Sequence[str] = ("left", "right"), control: bool = False) -> dict[str, OmniGripper]:
    out: dict[str, OmniGripper] = {}
    gcfg = cell.get("grippers") or {}
    for a in arms:
        cfg = gcfg.get(a) or {}
        kw = {"fb_timeout": float(cfg["fb_timeout"])} if cfg.get("fb_timeout") is not None else {}
        out[a] = OmniGripper(
            session=session, arm=a, motor_id=cfg.get("motor_id", DEFAULT_MOTOR_ID[a]),
            min_pos=float(cfg.get("min_pos", 0.0)), max_pos=float(cfg.get("max_pos", 1.6)),
            kp=float(cfg.get("kp", 3.0)), kd=float(cfg.get("kd", 0.12)),
            invert=bool(cfg.get("invert", False)), max_width_m=float(cfg.get("max_width_m", 0.072)),
            control=bool(control), **kw,
        )
    return out


__all__ = [
    "ARM_TO_CH", "BODY_MIN_W", "CLOSE_GAP", "CONTACT_LAG", "DEFAULT_MOTOR_ID", "DM4310_LIMITS",
    "DM_CMD_CLEAR_ERR", "DM_CMD_DISABLE", "DM_CMD_ENABLE", "DM_CMD_SET_ZERO", "DM_ERROR_MESSAGES",
    "DM_KD_RANGE", "DM_KP_RANGE", "DM_REFRESH_BYTE", "DM_REFRESH_CAN_ID", "FORCE_CLAMP_MAX_STEPS",
    "FORCE_CLAMP_STEP", "FakeMarvinGripper", "GRIP_CLOSE_BELOW", "GRIP_CONFIG", "GRIP_DT",
    "GRIP_FAST_STEP", "GRIP_FLOOR_STEP", "GRIP_OPEN_SLOW_MM", "GRIP_OPEN_SLOW_STEP",
    "GRIP_SLOW_STEP", "GRIP_SQUEEZE_STEP", "GripperFeedbackError", "MarvinDmGripper", "OmniGripper",
    "PHASE3_LAG", "POST_SQUEEZE_MIN_LAG", "POST_SQUEEZE_MIN_TAU", "SLOW_CLOSE", "SLOW_OPEN",
    "SQUEEZE", "SQUEEZE_BODY", "SQUEEZE_FIRM", "TAU_CONTACT", "TAU_HOLD_MIN",
    "decode_dm_feedback_hex", "decode_dm_mit_payload", "encode_dm_cmd_hex", "encode_dm_feedback_hex",
    "encode_dm_mit_payload", "encode_dm_refresh_hex", "float_to_uint", "grip_close_slow",
    "grip_open_slow", "make_marvin_grippers", "pack_marvin_can_hex", "uint_to_float",
]
