"""Franka Panda FCI hardware backends (`franky-control`) and RealSense camera management.

All hardware SDK imports (`franky`, `pyrealsense2`) are lazy so offline/shadow tests run without hardware drivers.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np


def _mat(x) -> np.ndarray:
    """Convert franky Affine / 16-float column-major libfranka array / 4x4 matrix to `(4, 4)` ndarray."""
    if hasattr(x, "matrix"):
        return np.asarray(x.matrix, float)
    a = np.asarray(x, float)
    return a.reshape(4, 4, order="F") if a.size == 16 and a.ndim == 1 else a.reshape(4, 4)


class FrankyArm:
    """Franka Panda FCI arm interface with non-blocking velocity/position streaming."""

    V_LIMIT = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])

    def __init__(self, ip: str, control: bool = False, dynamics: float = 0.08, dynamics_max: float = 0.2):
        import franky   # lazy
        self.franky = franky
        self.ip, self.control = ip, control
        self.dyn_max = float(dynamics_max)
        self._robot_lock = threading.RLock()
        self._q_cache_lock = threading.Lock()
        self._last_q = None
        self._last_q_t = 0.0
        self._vel_active = False
        self._vel_idle_since = None
        self.robot = franky.Robot(ip)
        if control:
            self.robot.recover_from_errors()
            self.set_dynamics(dynamics)
            self._apply_collision_behavior()
        try:
            q0 = np.asarray(self.robot.current_joint_state.position, float).copy()
            with self._q_cache_lock:
                self._last_q = q0
                self._last_q_t = time.time()
        except Exception:   # noqa: BLE001
            pass

    def _apply_collision_behavior(self):
        try:
            self.robot.set_collision_behavior(
                [40.0, 40.0, 40.0, 40.0, 30.0, 30.0, 30.0],
                [60.0, 60.0, 60.0, 55.0, 45.0, 45.0, 45.0],
                [45.0, 45.0, 45.0, 35.0, 35.0, 35.0],
                [65.0, 65.0, 65.0, 50.0, 50.0, 50.0],
            )
        except Exception as e:   # noqa: BLE001
            print(f"[franky] set_collision_behavior warn: {e}", flush=True)

    def set_dynamics(self, f: float):
        f = float(f)
        if not 0 < f <= self.dyn_max:
            raise ValueError(f"dynamics factor {f} outside (0, {self.dyn_max}]")
        self.robot.relative_dynamics_factor = f
        self.dyn = f

    def read_q(self, max_age: float = 0.05) -> np.ndarray:
        if max_age and max_age > 0.0:
            with self._q_cache_lock:
                if self._last_q is not None and (time.time() - self._last_q_t) <= float(max_age):
                    return self._last_q.copy()
        with self._robot_lock:
            q = np.asarray(self.robot.current_joint_state.position, float).copy()
        with self._q_cache_lock:
            self._last_q = q.copy()
            self._last_q_t = time.time()
        return q

    def state(self) -> dict:
        with self._robot_lock:
            s = self.robot.state
            has_err = bool(self.robot.has_errors)
        q = np.asarray(s.q, float)
        with self._q_cache_lock:
            self._last_q = q.copy()
            self._last_q_t = time.time()
        return {
            "q": q,
            "O_T_EE": _mat(s.O_T_EE),
            "F_T_EE": _mat(s.F_T_EE),
            "NE_T_EE": _mat(s.NE_T_EE),
            "robot_mode": str(s.robot_mode),
            "errors": str(s.current_errors),
            "has_errors": has_err,
        }

    def T_base_flange(self) -> np.ndarray:
        s = self.state()
        return s["O_T_EE"] @ np.linalg.inv(s["F_T_EE"])

    def _need_control(self):
        if not self.control:
            raise RuntimeError("FrankyArm opened read-only (control=False)")

    def move_joints(self, qs, dynamics=None):
        self._need_control()
        f = self.franky
        d = self.dyn if dynamics is None else float(dynamics)
        if not 0 < d <= self.dyn_max:
            raise ValueError(f"dynamics factor {d} outside (0, {self.dyn_max}]")
        with self._robot_lock:
            self.robot.relative_dynamics_factor = 1.0
            self._vel_dyn_set = False
            self._vel_active = False
            self._vel_idle_since = None
            wps = [f.JointWaypoint(f.JointState(np.asarray(q, float))) for q in qs]
            self.robot.move(f.JointWaypointMotion(wps, relative_dynamics_factor=d))

    def stop(self):
        try:
            with self._robot_lock:
                self._vel_active = False
                self._vel_idle_since = None
                self.robot.stop()
        except Exception as e:   # noqa: BLE001
            print(f"[franky] stop failed: {e}")

    def recover(self):
        self._need_control()
        with self._robot_lock:
            self._vel_active = False
            self._vel_idle_since = None
            self.robot.recover_from_errors()
            self._apply_collision_behavior()

    def send_q(self, q, min_period: float = 0.01):
        self._need_control()
        if getattr(self, "error", None) is not None:
            return
        now = time.time()
        q = np.asarray(q, float)
        last = getattr(self, "_last_send", (0.0, None))
        min_period = getattr(self, "min_period", min_period)
        if last[1] is not None and (now - last[0] < min_period or np.max(np.abs(q - last[1])) < 1e-4):
            return
        try:
            with self._robot_lock:
                if not getattr(self, "_pos_dyn_set", False):
                    self.robot.relative_dynamics_factor = 1.0
                    self._pos_dyn_set = True
                eff_dyn = min(float(getattr(self, "stream_dyn", self.dyn)), self.dyn_max)
                self.robot.move(
                    self.franky.JointMotion(self.franky.JointState(q), relative_dynamics_factor=eff_dyn),
                    asynchronous=True,
                )
        except Exception as e:   # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            print(f"[franky] send_q error latched: {self.error}", flush=True)
            return
        self._last_send = (now, q.copy())

    def send_qv(self, q_cmd, v_ff, kp=3.0, vmax=1.0, duration_ms=120, min_period=0.01, vel_guard=None):
        self._need_control()
        if getattr(self, "error", None) is not None:
            return
        now = time.time()
        last = getattr(self, "_last_v", 0.0)
        eff_period = getattr(self, "min_period", min_period)
        if not self._vel_active and (now - last) < max(eff_period, 0.04):
            q_cmd_a = np.asarray(q_cmd, float)
            v_ff_a = np.asarray(v_ff, float)
            with self._q_cache_lock:
                q_cached = None if self._last_q is None else self._last_q.copy()
            if (
                q_cached is not None
                and float(np.max(np.abs(v_ff_a))) < 1e-4
                and float(np.max(np.abs(q_cmd_a - q_cached))) < 1.5e-3
            ):
                return
        if now - last < eff_period:
            return
        try:
            with self._robot_lock:
                if not getattr(self, "_vel_dyn_set", False):
                    self.robot.relative_dynamics_factor = 1.0
                    self._vel_dyn_set = True
                q = np.asarray(self.robot.current_joint_state.position, float)
                with self._q_cache_lock:
                    self._last_q = q.copy()
                    self._last_q_t = now
                q_cmd_a = np.asarray(q_cmd, float)
                v_ff_a = np.asarray(v_ff, float)
                v = v_ff_a + kp * (q_cmd_a - q)
                lim = np.minimum(vmax, 0.9 * self.V_LIMIT)
                v = np.clip(v, -lim, lim)
                if vel_guard is not None:
                    v = np.asarray(vel_guard(q, v, duration_ms), float)
                    v = np.clip(v, -lim, lim)
                is_still = (
                    float(np.max(np.abs(v_ff_a))) < 1e-4
                    and float(np.max(np.abs(q_cmd_a - q))) < 1.5e-3
                    and float(np.max(np.abs(v))) < 4e-3
                )
                if is_still:
                    if not self._vel_active:
                        self._last_v = now
                        self.v_last = np.zeros_like(v)
                        return
                    if self._vel_idle_since is None:
                        self._vel_idle_since = now
                    elif (now - self._vel_idle_since) >= (float(duration_ms) / 1000.0 + 0.06):
                        self._vel_active = False
                        self._vel_idle_since = None
                        self._last_v = now
                        self.v_last = np.zeros_like(v)
                        return
                else:
                    self._vel_active = True
                    self._vel_idle_since = None
                eff_dyn = min(float(getattr(self, "stream_dyn", self.dyn)), self.dyn_max)
                self.robot.move(
                    self.franky.JointVelocityMotion(v, self.franky.Duration(int(duration_ms)), eff_dyn),
                    asynchronous=True,
                )
        except Exception as e:   # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            print(f"[franky] send_qv error latched: {self.error}", flush=True)
            return
        self._last_v = now
        self.v_last = v

    def feedback_age(self) -> float:
        return 1e9 if getattr(self, "error", None) is not None else 0.0

    def estop(self):
        self.stop()

    def resume(self):
        self.recover()
        self.error = None


class FrankaHand:
    """Franka Hand (`franky.Gripper`) with cached width feedback to avoid GIL stalls during streaming."""

    supports_slow_close = False
    _ACTIVE = None

    def __init__(self, ip: str, speed: float = 0.05, force: float = 20.0, eps_outer: float = 0.03):
        import franky
        self.g = franky.Gripper(ip)
        self.speed, self.force, self.eps_outer = float(speed), float(force), float(eps_outer)
        try:
            self._cached_width = float(self.g.width)
        except Exception:   # noqa: BLE001
            self._cached_width = None
        type(self)._ACTIVE = self

    def width(self) -> float:
        w = float(self.g.width)
        self._cached_width = w
        return w

    def max_width(self) -> float:
        return float(self.g.max_width)

    def move(self, width: float) -> bool:
        ok = bool(self.g.move(float(np.clip(width, 0.0, 0.08)), self.speed))
        try:
            self._cached_width = float(self.g.width)
        except Exception:   # noqa: BLE001
            pass
        return ok

    def open(self) -> bool:
        return self.move(self.max_width())

    def grasp(self, expected_width: float = 0.0, eps_inner=None) -> bool:
        e_in = float(expected_width) if eps_inner is None else float(eps_inner)
        ok = bool(self.g.grasp(float(expected_width), self.speed, self.force, e_in, self.eps_outer))
        try:
            self._cached_width = float(self.g.width)
        except Exception:   # noqa: BLE001
            pass
        return ok

    def is_grasped(self) -> bool:
        return bool(self.g.is_grasped)

    def send(self, width_m: float):
        close = width_m < 0.001
        last = getattr(self, "_last_target", None)
        if last is not None:
            if close and last == "close":
                return
            if not close and last != "close" and abs(width_m - last) < 0.005:
                return
        fut = getattr(self, "_fut", None)
        if fut is not None:
            try:
                fut.wait(1.5)
            except Exception:   # noqa: BLE001
                pass
        if close:
            force_use = self.force
            try:
                from ultra_lavira.core.env_base import GRIP_FIRM
                if GRIP_FIRM.get("right"):
                    force_use = max(force_use, 70.0)
            except Exception:   # noqa: BLE001
                pass
            self._fut = self.g.grasp_async(0.0, self.speed, float(force_use), 0.0, 0.08)
            self._last_target = "close"
            try:
                self._fut.wait(1.5)
            except Exception:   # noqa: BLE001
                pass
            if force_use > self.force + 1.0:
                time.sleep(0.15)
            try:
                self._cached_width = float(self.g.width)
            except Exception:   # noqa: BLE001
                pass
        else:
            w_clamped = float(np.clip(width_m, 0.0, 0.08))
            self._fut = self.g.move_async(w_clamped, self.speed)
            self._last_target = w_clamped
            self._cached_width = w_clamped

    def read_width(self, fresh: bool = False):
        if not fresh and self._cached_width is not None:
            return float(self._cached_width)
        try:
            self._cached_width = float(self.g.width)
            return float(self._cached_width)
        except Exception:   # noqa: BLE001
            return self._cached_width


class AsyncCam:
    """Background-threaded camera cache: `read()` returns the latest frame in <0.1 ms."""

    def __init__(self, cam):
        self.cam = cam
        self.K = getattr(cam, "K", None)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._latest = cam.read()
        self._seq = 1
        self._err = None
        self._consec_err = 0
        self._thr = threading.Thread(target=self._loop, daemon=True, name="async_cam")
        self._thr.start()

    def _loop(self):
        try:
            while not self._stop.is_set():
                try:
                    fr = self.cam.read()
                    self._consec_err = 0
                    with self._cond:
                        self._latest = fr
                        self._seq += 1
                        self._err = None
                        self._cond.notify_all()
                except Exception as e:   # noqa: BLE001
                    self._consec_err += 1
                    self._err = e
                    if self._stop.wait(0.35 if self._consec_err >= 3 else 0.08):
                        break
        finally:
            close_cam(self.cam)

    def read(self) -> dict:
        with self._lock:
            return dict(self._latest)

    def read_fresh(self, timeout: float = 0.35) -> dict:
        with self._cond:
            target = self._seq + 1
            deadline = time.time() + float(timeout)
            while self._seq < target and not self._stop.is_set():
                rem = deadline - time.time()
                if rem <= 0:
                    break
                self._cond.wait(rem)
            return dict(self._latest)

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thr.is_alive() and threading.current_thread() is not self._thr:
            self._thr.join(timeout=3.0)


def close_cam(cam):
    """Stop any `AsyncCam` / `SimIntrinsics` / `RealSenseCam` pipeline cleanly."""
    seen = set()
    cur = cam
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, AsyncCam):
            cur.close()
            return
        if hasattr(cur, "pipe"):
            try:
                cur.pipe.stop()
            except Exception:   # noqa: BLE001
                pass
            return
        cur = getattr(cur, "cam", None)


def _format_health_summary(h: dict) -> str:
    vf = float(h.get("valid_frac", 0.0)) * 100.0
    zt = h.get("table_z_in_base")
    ez = h.get("expected_table_z_in_base")
    dz = h.get("table_dz_m")
    if zt is None:
        return f"valid={vf:.1f}% table_z_base=N/A"
    if ez is not None and dz is not None:
        return f"valid={vf:.1f}% table_z_base={zt * 1000:+.1f}mm (exp {ez * 1000:+.1f}mm, dz={dz * 1000:+.1f}mm)"
    return f"valid={vf:.1f}% table_z_base={zt * 1000:+.1f}mm"


def check_head_depth_health(depth, K, cell, *, min_valid_frac=0.55, max_table_dz_m=0.025) -> dict:
    """Check head D435i aligned depth quality (valid pixel fraction + tabletop Z consistency in Franka base frame)."""
    from ultra_lavira.franka import robot_spec as RS

    d = np.asarray(depth, float)
    valid = np.isfinite(d) & (d > 0.1) & (d < 3.0)
    valid_frac = float(np.mean(valid)) if d.size else 0.0
    reasons = []
    if valid_frac < float(min_valid_frac):
        reasons.append(f"low_valid_depth({valid_frac * 100:.1f}%<{float(min_valid_frac) * 100:.0f}%)")

    exp_tz_raw = (cell or {}).get("table_z_in_base") if isinstance(cell, dict) else None
    exp_tz = None if exp_tz_raw is None else float(exp_tz_raw)
    zt = None
    dz_m = None
    n_ws = 0
    ws = (cell or {}).get("workspace_base") if isinstance(cell, dict) else None

    if d.ndim == 2 and K is not None and isinstance(cell, dict):
        try:
            Tbc = RS.T_base_cam(cell)
        except Exception:   # noqa: BLE001
            Tbc = None
        if Tbc is not None:
            h, w = d.shape
            Km = np.asarray(K, float)
            ds = d[::2, ::2]
            vs = valid[::2, ::2]
            if np.any(vs) and Km.shape == (3, 3) and Km[0, 0] > 0 and Km[1, 1] > 0:
                u = np.arange(0, w, 2, dtype=float)[None, :]
                v = np.arange(0, h, 2, dtype=float)[:, None]
                x = (u - Km[0, 2]) / Km[0, 0] * ds
                y = (v - Km[1, 2]) / Km[1, 1] * ds
                P = np.stack([x, y, ds], -1)[vs] @ Tbc[:3, :3].T + Tbc[:3, 3]
                if ws:
                    m = (
                        (P[:, 0] > float(ws["x"][0])) & (P[:, 0] < float(ws["x"][1]))
                        & (P[:, 1] > float(ws["y"][0])) & (P[:, 1] < float(ws["y"][1]))
                    )
                    z_ws = P[m, 2]
                else:
                    z_ws = P[:, 2]
                z_ws = z_ws[(z_ws > -0.3) & (z_ws < 0.3)]
                n_ws = int(z_ws.size)
                if n_ws >= 300:
                    hist, edges = np.histogram(z_ws, bins=300, range=(-0.3, 0.3))
                    idx = int(hist.argmax())
                    z_pk = 0.5 * (edges[idx] + edges[idx + 1])
                    zz = z_ws[np.abs(z_ws - z_pk) <= 0.006]
                    zt = float(np.median(zz)) if zz.size else float(z_pk)
                    if exp_tz is not None:
                        dz_m = float(zt - exp_tz)
                        if abs(dz_m) > float(max_table_dz_m):
                            reasons.append(f"table_z_bias({dz_m * 1000:+.1f}mm>{float(max_table_dz_m) * 1000:.0f}mm)")

    return {
        "ok": len(reasons) == 0,
        "valid_frac": round(valid_frac, 4),
        "table_z_in_base": None if zt is None else round(float(zt), 5),
        "expected_table_z_in_base": exp_tz,
        "table_dz_m": None if dz_m is None else round(float(dz_m), 5),
        "n_ws": int(n_ws),
        "reasons": reasons,
        "reset_performed": False,
    }


def _hw_reset_realsense_cam(cam, wait_s=4.5, enum_timeout_s=12.0):
    pipe = getattr(cam, "pipe", None)
    if pipe is not None:
        try:
            pipe.stop()
        except Exception:   # noqa: BLE001
            pass

    if hasattr(cam, "rs") and hasattr(cam, "_serial"):
        rs = cam.rs
        serial = str(cam._serial)
        target = None
        for dev in rs.context().query_devices():
            if dev.supports(rs.camera_info.serial_number) and dev.get_info(rs.camera_info.serial_number) == serial:
                target = dev
                break
        if target is None:
            raise RuntimeError(f"RealSense {serial} not found for hardware_reset")
        target.hardware_reset()
        del target
        time.sleep(float(wait_s))

        deadline = time.monotonic() + float(enum_timeout_s)
        found = False
        while time.monotonic() < deadline:
            sns = [
                d.get_info(rs.camera_info.serial_number)
                for d in rs.context().query_devices()
                if d.supports(rs.camera_info.serial_number)
            ]
            if serial in sns:
                found = True
                break
            time.sleep(0.5)
        if not found:
            raise RuntimeError(f"RealSense {serial} did not re-enumerate after hardware_reset")
        time.sleep(0.8)

        new_pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, cam._w, cam._h, rs.format.rgb8, cam._fps)
        cfg.enable_stream(rs.stream.depth, cam._w, cam._h, rs.format.z16, cam._fps)
        prof = new_pipe.start(cfg)
        cam.pipe = new_pipe
        cam._cfg = cfg
        cam.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        for _ in range(3):
            new_pipe.wait_for_frames(5000)
        return

    if hasattr(cam, "_restart"):
        cam._restart(hw_reset=True)


def verify_or_reset_head_cam(
    cam,
    cell,
    *,
    warmup_frames=12,
    min_valid_frac=0.55,
    max_table_dz_m=0.025,
    allow_reset=True,
    max_resets=2,
) -> dict:
    fr = None
    for _ in range(max(1, int(warmup_frames))):
        fr = cam.read()
    health = check_head_depth_health(
        fr["depth"], fr["intrinsic_matrix"], cell,
        min_valid_frac=min_valid_frac, max_table_dz_m=max_table_dz_m,
    )
    summary = _format_health_summary(health)
    if health["ok"]:
        print(f"[cam_head] health OK: {summary}", flush=True)
        cam.health_report = health
        return health

    print(f"[cam_head] WARNING depth anomaly ({', '.join(health['reasons'])}; {summary})", flush=True)
    if allow_reset and (hasattr(cam, "rs") or hasattr(cam, "_restart")):
        health_cur = health
        for attempt in range(1, max(1, int(max_resets)) + 1):
            try:
                _hw_reset_realsense_cam(cam)
            except Exception as e:   # noqa: BLE001
                print(f"[cam_head] WARNING hardware_reset() #{attempt} failed: {type(e).__name__}: {e}", flush=True)
                health_cur["reset_error"] = f"{type(e).__name__}: {e}"
                cam.health_report = health_cur
                return health_cur
            fr2 = None
            for _ in range(max(25, int(warmup_frames))):
                fr2 = cam.read()
            health2 = check_head_depth_health(
                fr2["depth"], fr2["intrinsic_matrix"], cell,
                min_valid_frac=min_valid_frac, max_table_dz_m=max_table_dz_m,
            )
            health2["reset_performed"] = True
            health2["reset_attempts"] = attempt
            health2["before_reset"] = health
            summary2 = _format_health_summary(health2)
            if health2["ok"]:
                print(f"[cam_head] hardware_reset() #{attempt} RECOVERED: {summary2}", flush=True)
                cam.health_report = health2
                return health2
            print(
                f"[cam_head] WARNING anomaly persists after hardware_reset() #{attempt}: "
                f"{', '.join(health2['reasons'])}; {summary2}",
                flush=True,
            )
            health_cur = health2
        cam.health_report = health_cur
        return health_cur

    cam.health_report = health
    return health


def open_head_cam(cell: dict, resample: bool = True, async_read: bool = False, check_health: bool = True):
    from ultra_lavira.franka import realsense as RS_CAM
    c = cell["cameras"]["cam_head"]
    w, h, fps = c.get("stream", [640, 480, 30])
    cam = RS_CAM.RealSenseCam(c["serial"], w, h, fps, depth_corr=c.get("depth_corr"))
    health = verify_or_reset_head_cam(cam, cell) if check_health else None
    if resample:
        sim_sz = c.get("sim_size")
        out_w, out_h = (int(sim_sz[0]), int(sim_sz[1])) if sim_sz else (640, 480)
        fx = c.get("sim_fx") or float(cam.K[0, 0]) * float(out_w) / float(w)
        RS_CAM.SIM_K["cam_head"] = float(fx)
        cam = RS_CAM.SimIntrinsics(cam, "cam_head", W=out_w, H=out_h)
        if health is not None:
            cam.health_report = health
    out = AsyncCam(cam) if async_read else cam
    if health is not None:
        out.health_report = health
    return out


class _DepthBiasCam:
    """Thin additive optical-Z bias wrapper (m) for cameras with constant depth offset."""

    def __init__(self, cam, bias_m: float):
        self.cam = cam
        self.K = getattr(cam, "K", None)
        self.bias_m = float(bias_m)

    def read(self) -> dict:
        fr = dict(self.cam.read())
        dep = fr.get("depth")
        if dep is not None and abs(self.bias_m) > 1e-9:
            d = np.asarray(dep, dtype=np.float32).copy()
            ok = np.isfinite(d) & (d > 0.01)
            d[ok] = np.maximum(0.01, d[ok] + self.bias_m)
            fr["depth"] = d
        return fr


def open_wrist_cam(cell: dict, arm: str = "right", resample: bool = True, async_read: bool = False):
    from ultra_lavira.franka import realsense as RS_CAM
    name = f"cam_{arm}_wrist"
    c = (cell.get("cameras") or {}).get(name)
    if not c:
        return None
    w, h, fps = c.get("stream", [640, 480, 30])
    cam = RS_CAM.RealSenseCam(c["serial"], w, h, fps, depth_corr=c.get("depth_corr"))
    bias_m = float(c.get("depth_bias_m") or 0.0)
    if abs(bias_m) > 1e-6:
        cam = _DepthBiasCam(cam, bias_m)
    if resample:
        fx = c.get("sim_fx") or float(cam.K[0, 0]) * 640.0 / w
        RS_CAM.SIM_K[name] = float(fx)
        cam = RS_CAM.SimIntrinsics(cam, name)
    return AsyncCam(cam) if async_read else cam


def open_cams(
    cell: dict,
    resample: bool = True,
    include_wrist: bool = True,
    async_read: bool = False,
    wrist_optional: bool = False,
    check_health: bool = True,
) -> dict:
    cams = {"cam_head": open_head_cam(cell, resample=resample, async_read=async_read, check_health=check_health)}
    if include_wrist and "cam_right_wrist" in (cell.get("cameras") or {}):
        wc = (cell.get("cameras") or {}).get("cam_right_wrist") or {}
        want_sn = str(wc.get("serial") or "")
        if wrist_optional and want_sn:
            try:
                import pyrealsense2 as rs
                sns = {
                    d.get_info(rs.camera_info.serial_number)
                    for d in rs.context().query_devices()
                    if d.supports(rs.camera_info.serial_number)
                }
                if want_sn not in sns:
                    print(
                        f"[wrist_d405] WARNING: D405 serial {want_sn} not detected on USB; "
                        "skipping wrist camera and using cam_head + gripper width",
                        flush=True,
                    )
                    return cams
            except Exception:   # noqa: BLE001
                pass
        try:
            wcam = open_wrist_cam(cell, "right", resample=resample, async_read=async_read)
            if wcam is not None:
                cams["cam_right_wrist"] = wcam
        except Exception as e:   # noqa: BLE001
            if not wrist_optional:
                raise
            print(
                f"[wrist_d405] WARNING: failed to open cam_right_wrist ({type(e).__name__}: {e}); "
                "continuing with cam_head + gripper width only",
                flush=True,
            )
    return cams


def stop_file(cell: dict) -> str:
    return os.environ.get("FRANKA_STOP_FILE", cell.get("stop_file", "/tmp/franka_stop"))
