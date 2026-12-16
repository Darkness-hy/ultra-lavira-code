"""FrankaRealEnv: smooth 100 Hz cascaded velocity/position streaming with closed-loop tabletop CBF barrier."""
from __future__ import annotations

import math
import time

import numpy as np

from ultra_lavira.core.env_base import ARMS, TabletopRealEnv


class FrankaRealEnv(TabletopRealEnv):
    """Smooth real-time streaming environment for Franka Panda.

    Supports:
      - `control="velocity"`: continuous linear reference ramp followed by `n_stages` cascaded 1st-order
        exponential filters (`C^2`-smooth velocity/acceleration with zero overshoot on monotonic descents)
        plus a closed-loop Control Barrier Function (CBF) + discrete-horizon tabletop floor barrier.
      - `control="position"`: lookahead rest-target streaming (`JointMotion`) with adaptive loop-overhead lead.
    """

    def __init__(
        self,
        *a,
        lookahead: float = 0.06,
        adapt_period: bool = True,
        control: str = "position",
        kp: float = 4.0,
        vmax: float = 1.0,
        duration_ms: int = 120,
        vff_tau: float = 0.06,
        smooth_tau: float = 0.16,
        ramp_k: float = 1.15,
        n_stages: int = 3,
        vel_brake_band: float = 0.035,
        vel_brake_gain: float = 5.0,
        vel_horizon_s: float = 0.12,
        **kw,
    ):
        super().__init__(*a, **kw)
        self.control = control
        self.kp, self.vmax, self.duration_ms = float(kp), float(vmax), int(duration_ms)
        self.vff_tau = float(vff_tau)
        self.smooth_tau = float(smooth_tau)
        self.ramp_k = float(ramp_k)
        self.n_stages = max(1, int(n_stages))
        self.vel_brake_band = max(0.01, float(vel_brake_band))
        self.vel_brake_gain = max(0.5, float(vel_brake_gain))
        self.vel_horizon_s = max(0.02, float(vel_horizon_s))
        self.n_vel_floor_clamp = 0
        self._last_floor_log_t = 0.0
        self._vff = None
        self._vramp = None
        self._vstages = None
        self._vp_est = None
        self._vlast_t = None
        self._v_prev_t = None
        if control == "velocity":
            lookahead = 0.0
        self.lookahead = float(lookahead)
        self.dt_nominal = self.dt_action
        if self.dt_action > 0 and self.lookahead > 0:
            self.dt_action = self.dt_nominal + self.lookahead
        self.adapt = bool(adapt_period)
        self._overhead = None
        self._returned = None
        self.sent_lookahead = 0
        self.lookahead_rejected = 0

    def _reset_vel_state(self):
        self._vff = None
        self._vramp = None
        self._vstages = None
        self._vp_est = None
        self._vlast_t = None
        self._v_prev_t = None

    def start(self):
        self._reset_vel_state()
        return super().start()

    def resume(self):
        self._reset_vel_state()
        return super().resume()

    def _vref_pos(self, a: str, t: float) -> np.ndarray:
        rp = (self._vramp or {}).get(a)
        if rp is None:
            return np.asarray(self.q_goal[a], float)
        r0, r1, t0, T = rp
        s = 1.0 if T <= 0 else float(np.clip((t - t0) / T, 0.0, 1.0))
        return r0 + (r1 - r0) * s

    def _set_goals(self, act: dict, now: float):
        old_goals = {a: np.asarray(self.q_goal[a], float).copy() for a in ARMS}
        super()._set_goals(act, now)
        if self.control != "velocity" or self.smooth_tau <= 0:
            return
        if self._vlast_t is not None and self.dt_nominal > 0:
            o = now - self._vlast_t
            if 0.0 < o < 2.5 * max(self.dt_nominal, self.tick):
                self._vp_est = o if self._vp_est is None else 0.8 * self._vp_est + 0.2 * o
        self._vlast_t = now
        if self._vramp is None:
            self._vramp = {}
        p = self._vp_est if self._vp_est is not None else self.dt_nominal
        T = float(np.clip(self.ramp_k * p, max(self.dt_nominal, self.tick), 2.5 * max(self.dt_nominal, self.tick)))
        for a in ARMS:
            if a in self.locked:
                continue
            if f"{a}_arm_joint_state" not in act:
                self.q_goal[a] = old_goals[a]
            goal = np.asarray(self.q_goal[a], float)
            rp = self._vramp.get(a)
            if rp is not None and np.max(np.abs(rp[1] - goal)) < 1e-9:
                continue
            if rp is not None:
                r0 = self._vref_pos(a, now)
            elif self._vstages is not None and a in self._vstages:
                r0 = self._vstages[a][-1].copy()
            else:
                r0 = np.asarray(self.q_safe[a], float).copy()
            self._vramp[a] = (np.asarray(r0, float).copy(), goal.copy(), float(now), T)

    def take_action(self, act: dict, block: bool = True):
        now = time.time()
        if self.adapt and self._returned is not None and self.dt_action > 0:
            o = now - self._returned
            if o < self.dt_nominal:
                self._overhead = o if self._overhead is None else 0.8 * self._overhead + 0.2 * o
        super().take_action(act, block=False)
        if block and self._thr is not None and not self.stopped:
            lead = (self._overhead or 0.0) if self.adapt else 0.0
            lead = min(lead + (self.dt_action - self.dt_nominal), 0.8 * self.dt_action)
            time.sleep(max(0.0, self.t_goal - lead - time.time()))
        elif block and self._thr is None:
            n = max(1, int(round(self.dt_action / self.tick)))
            for i in range(n):
                self.step_tick(self.t_goal - self.dt_action + (i + 1) * self.dt_action / n)
        self._returned = time.time()

    def _interp(self, t: float) -> dict:
        f = 1.0 if self.dt_action <= 0 else np.clip((t - (self.t_goal - self.dt_action)) / self.dt_action, 0, 1)
        return {a: self.q_from[a] * (1 - f) + self.q_goal[a] * f for a in ARMS}

    def _filter_quiet(self, want: dict):
        sl = self.safety
        n_clip, n_rej, n_log, dq0 = sl.n_clip, sl.n_reject, len(sl.cfg.log), sl.cfg.max_dq_tick
        sl.cfg.max_dq_tick = dq0 * (1.0 + self.lookahead / self.tick)
        try:
            return self._filter(want) if self.locked else sl.filter(want, self.q_safe)
        finally:
            sl.cfg.max_dq_tick = dq0
            sl.n_clip, sl.n_reject = n_clip, n_rej
            del sl.cfg.log[n_log:]

    def _vel_floor_guard(self, arm: str, q_meas: np.ndarray, v: np.ndarray, duration_ms: int) -> np.ndarray:
        """Closed-loop CBF + discrete-horizon tabletop floor guard on measured joint angles `q_meas`."""
        sl = self.safety
        q = np.asarray(q_meas, float)
        v_out = np.asarray(v, float).copy()
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(v_out)):
            return np.zeros_like(q)

        h0 = sl.table_clearance_margin(arm, q)
        if h0 > self.vel_brake_band + 0.14:
            return v_out
        dt_h = max(float(duration_ms) / 1000.0, self.vel_horizon_s)

        if h0 > self.vel_brake_band + 0.03:
            if sl.table_clearance_margin(arm, q + v_out * dt_h) > self.vel_brake_band:
                return v_out

        eps = 1e-4
        g = np.zeros(len(q), float)
        for j in range(len(q)):
            qp = q.copy()
            qp[j] += eps
            g[j] = (sl.table_clearance_margin(arm, qp) - h0) / eps
        g2 = float(g @ g)
        clamped = False

        if h0 <= self.vel_brake_band and g2 > 1e-10:
            req = -self.vel_brake_gain * h0 if h0 > 0.0 else min(0.06, self.vel_brake_gain * (-h0))
            rate = float(g @ v_out)
            if rate < req:
                v_out = v_out + ((req - rate) / g2) * g
                clamped = True

        h_pred = sl.table_clearance_margin(arm, q + v_out * dt_h)
        target_pred = 0.0 if h0 >= 0.0 else max(h0, -1e-4)
        if h_pred < target_pred:
            clamped = True
            if g2 > 1e-10:
                req2 = (-0.85 * h0 / dt_h) if h0 > 0.0 else max(0.02, min(0.06, -h0 / dt_h))
                rate2 = float(g @ v_out)
                if rate2 < req2:
                    v_out = v_out + ((req2 - rate2) / g2) * g
                h_pred = sl.table_clearance_margin(arm, q + v_out * dt_h)
            if h_pred < target_pred:
                if h0 >= 0.0:
                    lo, hi = 0.0, 1.0
                    v_base = v_out.copy()
                    for _ in range(8):
                        mid = 0.5 * (lo + hi)
                        if sl.table_clearance_margin(arm, q + (v_base * mid) * dt_h) >= 0.0:
                            lo = mid
                        else:
                            hi = mid
                    v_out = v_base * lo
                elif g2 > 1e-10:
                    v_out = (min(0.06, self.vel_brake_gain * (-h0) + 0.01) / g2) * g
                else:
                    v_out = np.zeros_like(v_out)

        if clamped:
            self.n_vel_floor_clamp += 1
            now = time.time()
            if now - self._last_floor_log_t >= 1.0:
                self._last_floor_log_t = now
                print(
                    f"[safety:vel_floor] {arm} clamped downward velocity: h0={h0 * 1000:+.1f}mm "
                    f"h_pred={sl.table_clearance_margin(arm, q + v_out * dt_h) * 1000:+.1f}mm "
                    f"(count={self.n_vel_floor_clamp})",
                    flush=True,
                )
        return v_out

    def step_tick(self, t: float):
        if self.hard_stopped:
            return
        self._n_tick += 1
        if self._n_tick % self.wd_every == 1 and "right" not in self.locked:
            try:
                e = float(np.max(np.abs(np.asarray(self.arms["right"].read_q(), float) - self.q_safe["right"])))
                self.max_track = max(getattr(self, "max_track", 0.0), e)
            except Exception:   # noqa: BLE001
                pass
        if not self.stopped and self._n_tick % self.wd_every == 0:
            why = self.watchdog()
            if why:
                self.estop(hard=False, why=why)
        with self._lock:
            use_cascade = self.control == "velocity" and self.smooth_tau > 0
            if use_cascade:
                if self.stopped:
                    self._vstages = None
                    self._vramp = None
                    self._v_prev_t = None
                    want = {a: np.asarray(self.q_safe[a], float).copy() for a in ARMS}
                    v_cand = {a: np.zeros_like(want[a]) for a in ARMS}
                else:
                    if self._vstages is None:
                        self._vstages = {
                            a: [np.asarray(self.q_safe[a], float).copy() for _ in range(self.n_stages)]
                            for a in ARMS
                        }
                        self._v_prev_t = float(t)
                    dt_tick = self.tick if self._v_prev_t is None else float(np.clip(t - self._v_prev_t, 1e-3, 0.05))
                    self._v_prev_t = float(t)
                    tau_s = self.smooth_tau / max(1, self.n_stages)
                    al = 1.0 - math.exp(-dt_tick / tau_s)
                    want, v_cand = {}, {}
                    for a in ARMS:
                        if a in self.locked:
                            want[a] = np.asarray(self.q_safe[a], float).copy()
                            v_cand[a] = np.zeros_like(want[a])
                            continue
                        st = self._vstages[a]
                        prev_x = st[-1].copy()
                        inp = self._vref_pos(a, t)
                        for j in range(len(st)):
                            st[j] = st[j] + al * (inp - st[j])
                            inp = st[j]
                        want[a] = st[-1].copy()
                        v_cand[a] = (st[-1] - prev_x) / dt_tick
            else:
                want = self._interp(t)
                v_cand = None
                dt_tick = self.tick

            all_static = all(
                (a in self.locked)
                or float(np.max(np.abs(np.asarray(want[a], float) - np.asarray(self.q_safe[a], float)))) < 1e-9
                for a in ARMS
            )
            if all_static:
                safe, why = self.q_safe, []
            else:
                sl = self.safety
                dq0 = sl.cfg.max_dq_tick
                if use_cascade and dt_tick > self.tick:
                    sl.cfg.max_dq_tick = dq0 * min(3.0, dt_tick / self.tick)
                try:
                    safe, why = self._filter(want) if self.locked else sl.filter(want, self.q_safe)
                finally:
                    sl.cfg.max_dq_tick = dq0
            if why:
                self.events.append((round(t, 3), why))
                del self.events[:-500]
            prev_safe = self.q_safe
            self.q_safe = safe
            send = safe
            if use_cascade:
                vff = {}
                for a in ARMS:
                    clipped = (
                        a not in self.locked
                        and float(np.max(np.abs(np.asarray(safe[a]) - np.asarray(want[a])))) > 1e-7
                    )
                    if self.stopped or (v_cand is None) or (why and clipped):
                        if self._vstages is not None and a in self._vstages:
                            s_ = np.asarray(safe[a], float).copy()
                            self._vstages[a] = [s_.copy() for _ in range(self.n_stages)]
                        vff[a] = np.zeros_like(safe[a])
                    elif clipped:
                        vff[a] = (np.asarray(safe[a], float) - np.asarray(prev_safe[a], float)) / max(dt_tick, 1e-3)
                    else:
                        vff[a] = v_cand[a]
            elif self.control == "velocity":
                f = (t - (self.t_goal - self.dt_action)) / self.dt_action if self.dt_action > 0 else 1.0
                moving = 0.0 < f < 1.0 and not why and not self.stopped
                raw = {
                    a: ((self.q_goal[a] - self.q_from[a]) / self.dt_action if moving else np.zeros_like(safe[a]))
                    for a in ARMS
                }
                al = self.tick / (self.vff_tau + self.tick) if self.vff_tau > 0 else 1.0
                if self._vff is None or self.stopped:
                    self._vff = {a: np.zeros_like(raw[a]) for a in ARMS}
                self._vff = {a: self._vff[a] + al * (raw[a] - self._vff[a]) for a in ARMS}
                vff = (
                    self._vff
                    if not getattr(self, "cap_vff", True)
                    else {
                        a: np.where(
                            self._vff[a] * raw[a] > 0,
                            np.sign(raw[a]) * np.minimum(np.abs(self._vff[a]), np.abs(raw[a])),
                            0.0,
                        )
                        for a in ARMS
                    }
                )
            if self.control != "velocity" and not why and not self.stopped and self.lookahead > 0:
                s2, w2 = self._filter_quiet(self._interp(t + self.lookahead))
                if not w2:
                    send = s2
                    self.sent_lookahead += 1
                else:
                    self.lookahead_rejected += 1
        if self.hard_stopped:
            return
        for a in ARMS:
            if a in self.locked:
                continue
            if self.control == "velocity" and hasattr(self.arms[a], "send_qv"):
                self.arms[a].send_qv(
                    send[a],
                    vff[a],
                    kp=self.kp,
                    vmax=self.vmax,
                    duration_ms=self.duration_ms,
                    vel_guard=lambda qm, vv, dms, arm=a: self._vel_floor_guard(arm, qm, vv, dms),
                )
            else:
                self.arms[a].send_q(send[a])
