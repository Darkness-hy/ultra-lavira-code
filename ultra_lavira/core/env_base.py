"""Tabletop robot environment base class, software E-STOP, and offline mock backends."""
from __future__ import annotations

import os
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from ultra_lavira.core import safety as _safety
from ultra_lavira.core.safety import SafetyCfg, SafetyLayer
from ultra_lavira.franka.kin_franka import Chain

ARMS = ("left", "right")
CV2USD = np.diag([1.0, -1.0, -1.0, 1.0])
SIM_HZ = 25
STOP_FILE = os.environ.get("FRANKA_STOP_FILE", "/tmp/franka_stop")


def stop_requested() -> bool:
    """True while the software E-STOP file exists (re-reads FRANKA_STOP_FILE dynamically)."""
    return os.path.exists(os.environ.get("FRANKA_STOP_FILE", STOP_FILE))


def T_to_pose(T: np.ndarray) -> np.ndarray:
    x, y, z, w = Ro.from_matrix(T[:3, :3]).as_quat()
    return np.r_[T[:3, 3], w, x, y, z]


class FakeArm:
    """Perfect-tracking mock arm (q = last command) for offline/shadow runs."""

    def __init__(self, q0):
        self.q = np.asarray(q0, float).copy()
        self.width = 0.08

    def read_q(self):
        return self.q.copy()

    def send_q(self, q):
        self.q = np.asarray(q, float).copy()

    def send_gripper(self, width_m, effort=1.0):
        self.width = float(width_m)

    def estop(self):
        pass

    def resume(self):
        pass

    def info(self):
        return {"firmware": "fake", "fps": 0, "status": "fake", "enable": [True] * len(self.q)}


GRIP_FEEDBACK: dict[str, float] = {}
GRIP_HINT: dict[str, float] = {}
GRIP_CONTACT: dict[str, float] = {}
GRIP_FIRM: dict[str, bool] = {}

SLOW_CLOSE = False
SLOW_OPEN = False
GRIP_CLOSE_BELOW = 0.02


class FakeGripper:
    """Offline mock gripper: optional `held_width` simulates an object stopping finger closure."""

    supports_slow_close = False

    def __init__(self, arm: str, held_width: float | None = None):
        self.arm, self.width, self.held_width = arm, 0.08, held_width

    def send(self, width_m: float):
        self.width = float(width_m) if self.held_width is None else max(float(width_m), self.held_width)

    def read_width(self):
        return None if self.held_width is None else self.width


class NpzCam:
    """Static RGB-D camera backed by a `.npz` frame dump (offline shadow testing)."""

    def __init__(self, npz_path: str, cam: str):
        d = np.load(npz_path)
        self.f = {k: d[f"{cam}__{k}"] for k in ("color", "depth", "intrinsic_matrix")}
        ext_key = f"{cam}__extrinsic_matrix"
        if ext_key in d:
            self.f["extrinsic_matrix"] = d[ext_key]

    def read(self) -> dict:
        return dict(self.f)


class TabletopRealEnv:
    """Thread-safe tabletop robot environment adapter with SafetyLayer filtering & software E-STOP."""

    def __init__(
        self,
        spec,
        arms: dict,
        cams: dict,
        cell: dict | None = None,
        time_scale: float = 4.0,
        tick_hz: int = 200,
        safety: SafetyCfg | None = None,
        instruction: str = "",
        grippers: dict | None = None,
        locked_arms=(),
    ):
        bad = set(locked_arms or ()) - set(ARMS)
        if bad:
            raise ValueError(f"[env] locked_arms {sorted(bad)} not in {ARMS}")
        self.locked = tuple(a for a in ARMS if a in set(locked_arms or ()))
        self.spec, self.arms, self.cams, self.cell = spec, arms, cams, cell or {}
        self.grippers = grippers or {}
        self.chain = Chain(spec)
        self.safety = SafetyLayer(spec, safety)
        self.dt_action = float(time_scale) / SIM_HZ
        self.tick = 1.0 / float(tick_hz)
        self.instruction = instruction
        self.grip = {a: 1.0 for a in ARMS}
        self.q_safe = {a: np.asarray(arms[a].read_q(), float) for a in ARMS}
        self.q_goal = {a: self.q_safe[a].copy() for a in ARMS}
        self.q_from = {a: self.q_safe[a].copy() for a in ARMS}
        self.q_lock = {a: self.q_safe[a].copy() for a in self.locked}
        self.n_lock_drop = {a: 0 for a in self.locked}
        self.lock_drift_max = 0.05
        self.t_goal = time.time()
        self.last_action_t = time.time()
        self.events: list = []
        self.stopped = False
        self.hard_stopped = False
        self.fb_max_age = 0.25
        self.track_err_max = 0.35
        self.wd_every = 20
        self._n_tick = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thr = None
        self.adapt_period = False
        self.smooth_tau = 0.0
        self.otg_vmax, self.otg_amax = 0.0, 0.0
        self.stream_mode = "otg"
        self.otg_jmax = 20.0
        self.ramp_k = 1.2
        self.trk_tau = 0.10
        self.trk_ff_tau = 0.12
        self.land_tau = 0.08
        self._otg = None
        self._ramp = None
        self._trk = None
        self._p_est = None
        self._last_goal_t = None
        self._q_sm = None
        self._overhead = None
        self._returned = None
        self.periods: list[float] = []

    def margin_violations(self) -> dict:
        out = {}
        for a in ARMS:
            q = np.asarray(self.arms[a].read_q(), float)
            v = self.safety.margin_violations(a, q)
            if v:
                out[a] = v
        return out

    def start(self):
        bad = self.margin_violations()
        for a in self.locked:
            bad.pop(a, None)
        if bad:
            msg = "; ".join(
                f"{a}: " + ", ".join(
                    f"J{j + 1}={np.degrees(q):.1f}deg not in [{np.degrees(lo):.1f}, {np.degrees(hi):.1f}]"
                    for j, q, lo, hi in v
                )
                for a, v in bad.items()
            )
            raise RuntimeError(f"[env] joints outside safety margin ({msg}). Recover arm into ready pose first.")
        with self._lock:
            for a in ARMS:
                q = np.asarray(self.arms[a].read_q(), float)
                self.q_safe[a], self.q_goal[a], self.q_from[a] = q, q.copy(), q.copy()
                if a in self.locked:
                    self.q_lock[a] = q.copy()
            self.t_goal = time.time()
            self._otg = self._trk = self._ramp = self._q_sm = None
        self._stop.clear()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def close(self):
        self._stop.set()
        if self._thr and self._thr is not threading.current_thread():
            self._thr.join(1.0)

    def _loop(self):
        while not self._stop.is_set() and not self.hard_stopped:
            t = time.time()
            if not self.stopped and stop_requested():
                self.estop(hard=False, why="stop_file")
            self.step_tick(t)
            time.sleep(max(0.0, self.tick - (time.time() - t)))

    def watchdog(self):
        for a in ARMS:
            age = getattr(self.arms[a], "feedback_age", None)
            if age is not None:
                g = age()
                if g > self.fb_max_age:
                    return f"feedback_{a}:{g:.2f}s"
            if a in self.locked:
                e = float(np.max(np.abs(np.asarray(self.arms[a].read_q(), float) - self.q_lock[a])))
                if e > self.lock_drift_max:
                    return f"locked_moved_{a}:{e:.3f}rad"
                continue
            e = float(np.max(np.abs(np.asarray(self.arms[a].read_q(), float) - self.q_safe[a])))
            if e > self.track_err_max:
                return f"tracking_{a}:{e:.3f}rad"
        return None

    def step_tick(self, t: float):
        if self.hard_stopped:
            return
        self._n_tick += 1
        if not self.stopped and self._n_tick % self.wd_every == 0:
            why = self.watchdog()
            if why:
                self.estop(hard=False, why=why)
        with self._lock:
            f = 1.0 if self.dt_action <= 0 else np.clip((t - (self.t_goal - self.dt_action)) / self.dt_action, 0, 1)
            want = {a: self.q_from[a] * (1 - f) + self.q_goal[a] * f for a in ARMS}
            safe, why = self._filter(want) if self.locked else self.safety.filter(want, self.q_safe)
            if why:
                self.events.append((round(t, 3), why))
                del self.events[:-500]
            self.q_safe = safe
        if self.hard_stopped:
            return
        for a in ARMS:
            if a in self.locked:
                continue
            self.arms[a].send_q(safe[a])

    def _filter(self, want: dict):
        free = [a for a in ARMS if a not in self.locked]
        out, why = self.safety.filter({a: want[a] for a in free}, {a: self.q_safe[a] for a in free}) if free else ({}, [])
        why = list(why)
        counted = bool(why)
        out.update({a: self.q_lock[a].copy() for a in self.locked})
        if free:
            d = self.safety.arm_clear(out)
            if d < _safety.arm_dist_limit(self.safety.cfg):
                why.append(f"arm_dist {d:.3f}")
                last = {**{a: self.q_safe[a] for a in free}, **{a: self.q_lock[a] for a in self.locked}}
                if d < self.safety.arm_clear(last):
                    out.update({a: np.asarray(self.q_safe[a], float).copy() for a in free})
                log = self.safety.cfg.log
                if counted and log:
                    log[-1] = list(why)
                else:
                    self.safety.n_reject += 1
                    log.append(list(why))
                    del log[:-200]
        return out, why

    def _drop_locked(self, act: dict, now: float):
        for a in self.locked:
            keys = [k for k in act if k.startswith(a + "_")]
            if not keys:
                continue
            self.n_lock_drop[a] += 1
            n = self.n_lock_drop[a]
            if n == 1 or n % 25 == 0:
                q = act.get(f"{a}_arm_joint_state")
                dq = float(np.max(np.abs(np.asarray(q, float) - self.q_lock[a]))) if q is not None else 0.0
                g = act.get(f"{a}_ee_joint_state")
                g = None if g is None else round(float(np.asarray(g).reshape(-1)[0]), 3)
                self.events.append((round(now, 3), [f"locked_drop:{a}:n={n}:dq={dq:.4f}:g={g}"]))
                del self.events[:-500]

    def estop(self, hard: bool = False, why: str = "estop"):
        with self._lock:
            for a in ARMS:
                self.q_goal[a] = self.q_safe[a].copy()
                self.q_from[a] = self.q_safe[a].copy()
            self.t_goal = time.time()
            self.stopped = True
            if hard:
                self.hard_stopped = True
            self.events.append((round(time.time(), 3), [f"{'hard' if hard else 'soft'}_stop:{why}"]))
        sf = os.environ.get("FRANKA_STOP_FILE", STOP_FILE)
        print(f"[env] {'HARD' if hard else 'soft'} stop ({why}); resume: rm {sf} then env.resume()")
        if hard:
            self._stop.set()
            if self._thr and self._thr is not threading.current_thread():
                self._thr.join(1.0)
            for a in ARMS:
                if a in self.locked:
                    continue
                try:
                    self.arms[a].estop()
                except Exception as e:   # noqa: BLE001
                    print(f"[env] {a} estop failed: {e}")

    def resume(self):
        if stop_requested():
            sf = os.environ.get("FRANKA_STOP_FILE", STOP_FILE)
            raise RuntimeError(f"[env] stop file {sf} still present")
        was_hard, running = self.hard_stopped, self._thr is not None
        if was_hard:
            for a in ARMS:
                if a not in self.locked:
                    self.arms[a].resume()
        with self._lock:
            for a in ARMS:
                q = np.asarray(self.arms[a].read_q(), float)
                self.q_safe[a], self.q_goal[a], self.q_from[a] = q, q.copy(), q.copy()
                if a in self.locked:
                    self.q_lock[a] = q.copy()
            self.t_goal = time.time()
            self._otg = self._trk = self._ramp = self._q_sm = None
            self.hard_stopped = self.stopped = False
        if was_hard and running and not self._thr.is_alive():
            self._stop.clear()
            self._thr = threading.Thread(target=self._loop, daemon=True)
            self._thr.start()

    def get_obs(self) -> dict:
        state, vision = {}, {}
        q = {a: self.arms[a].read_q() for a in ARMS}
        for a in ARMS:
            state[f"{a}_arm_joint_state"] = q[a]
            state[f"{a}_ee_pose"] = T_to_pose(self.chain.fk(a, q[a]))
            state[f"{a}_ee_joint_state"] = np.array([self.grip[a]])
        for name, cam in self.cams.items():
            fr = cam.read()
            if "extrinsic_matrix" not in fr:
                fr["extrinsic_matrix"] = self.cam2world_usd(name, q)
            fr["shape"] = list(np.asarray(fr["color"]).shape)
            vision[name] = fr
        return {
            "vision": vision,
            "state": state,
            "instruction": self.instruction,
            "additional_info": {"frequency": SIM_HZ},
        }

    def wrist_T(self, arm: str) -> np.ndarray:
        T = (getattr(self.spec, "wrist_cam_T_vlink6_cv_arm", None) or {}).get(arm)
        if T is None:
            T = (self.cell.get("wrist_T_vlink6_cam_cv") or {}).get(arm)
        if T is None:
            T = self.spec.wrist_cam_T_vlink6_cv
        return np.asarray(T, float)

    def cam2world_usd(self, name: str, q: dict) -> np.ndarray:
        if name == "cam_head":
            T_cv = np.asarray(self.cell["head_T_cam2world_cv"], float)
        else:
            arm = name.split("_")[1]
            T_cv = self.chain.fk(arm, q[arm]) @ self.wrist_T(arm)
        return T_cv @ CV2USD

    def take_action(self, act: dict, block: bool = True):
        now0 = time.time()
        if self._returned is not None and self.dt_action > 0:
            o = now0 - self._returned
            if o < self.dt_action:
                self._overhead = o if self._overhead is None else 0.8 * self._overhead + 0.2 * o
        if getattr(self, "_last_call", None) is not None:
            self.periods.append(now0 - self._last_call)
            del self.periods[:-2000]
        self._last_call = now0
        try:
            return self._take_action(act, block)
        finally:
            self._returned = time.time()

    def _set_goals(self, act: dict, now: float):
        if self._last_goal_t is not None:
            o = now - self._last_goal_t
            if 0.0 < o < 3.0 * max(self.dt_action, self.tick):
                self._p_est = o if self._p_est is None else 0.8 * self._p_est + 0.2 * o
        self._last_goal_t = now
        self.last_action_t = now
        if self.locked:
            self._drop_locked(act, now)
        for a in ARMS:
            if a in self.locked:
                continue
            k = f"{a}_arm_joint_state"
            self.q_from[a] = self.q_safe[a].copy()
            if k in act:
                self.q_goal[a] = np.asarray(act[k], float)
            else:
                self.q_goal[a] = self.q_safe[a].copy()
            g = act.get(f"{a}_ee_joint_state")
            if g is not None:
                self.grip[a] = float(np.asarray(g).reshape(-1)[0])
        self.t_goal = now + self.dt_action

    def _take_action(self, act: dict, block: bool = True):
        if not self.stopped and stop_requested():
            self.estop(hard=False, why="stop_file")
        if self.stopped:
            return
        now = time.time()
        with self._lock:
            if self.stopped:
                return
            self._set_goals(act, now)
        for a in ARMS:
            if self.stopped:
                return
            if a in self.locked:
                continue
            w = 2.0 * self.spec.grip_half_open(self.grip[a])
            if a in self.grippers:
                if w >= GRIP_CLOSE_BELOW:
                    GRIP_CONTACT.pop(a, None)
                    GRIP_FIRM.pop(a, None)
                self.grippers[a].send(w)
                self._grip_last = dict(getattr(self, "_grip_last", {}), **{a: w})
                fb = self.grippers[a].read_width()
                if fb is not None:
                    GRIP_FEEDBACK[a] = fb
            else:
                self.arms[a].send_gripper(w)
        if block:
            if self._thr is None:
                n = max(1, int(round(self.dt_action / self.tick)))
                for i in range(n):
                    self.step_tick(self.t_goal - self.dt_action + (i + 1) * self.dt_action / n)
            else:
                lead = min(self._overhead or 0.0, 0.5 * self.dt_action) if self.adapt_period else 0.0
                time.sleep(max(0.0, self.t_goal - lead - time.time()))
