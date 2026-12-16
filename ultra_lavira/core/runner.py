"""Episode execution loop, telemetry recorder, policy lock, and run summary helpers."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time

import numpy as np

from ultra_lavira.core.env_base import ARMS, GRIP_FEEDBACK

LOCK_TOL = 1e-3
FAIL_PREFIXES = (
    "stall", "empty_grasp", "approach_retry", "infeasible",
    "verify_fail", "missing", "relay_lost", "land_fail", "replan:",
)


def cell_identity(path: str) -> tuple[str, str]:
    """Return `(absolute_path, sha256_hex)` for a cell JSON file."""
    p = os.path.abspath(path)
    with open(p, "rb") as f:
        return p, hashlib.sha256(f.read()).hexdigest()


def _f(x):
    if x is None:
        return None
    a = np.asarray(x, float)
    return round(float(a), 5) if a.ndim == 0 else [round(float(v), 5) for v in a.ravel()]


def _obj(o: dict) -> dict:
    return {
        "id": o.get("id"),
        "name": o.get("name"),
        "desc": str(o.get("desc", ""))[:80],
        "center": _f(o["center"]),
        "top_z": _f(o["top_z"]),
        "half": _f(o["half"]),
        "yaw_deg": _f(o.get("yaw_deg", 0.0)),
    }


def install_policy_lock(ra, locked):
    """Ensure locked phantom arms are always infeasible and hold their measured pose."""
    if getattr(ra.ArmCtl, "_policy_lock", None) is not None:
        ra.ArmCtl._policy_lock = tuple(locked)
        return
    reach0, rest0, home0 = ra.ArmCtl.reach, ra.ArmCtl.go_rest, ra.ArmCtl.go_home

    def reach(self, tcp, R):
        if self.arm in ra.ArmCtl._policy_lock:
            return False
        return reach0(self, tcp, R)

    def _hold(self, name):
        self.q_cmd = self.q().copy()
        self.track_bad = 0
        self.events.append(f"locked_hold:{name}")
        yield

    def go_rest(self):
        if self.arm in ra.ArmCtl._policy_lock:
            return (yield from _hold(self, "rest"))
        return (yield from rest0(self))

    def go_home(self):
        if self.arm in ra.ArmCtl._policy_lock:
            return (yield from _hold(self, "home"))
        return (yield from home0(self))

    ra.ArmCtl._policy_lock = tuple(locked)
    ra.ArmCtl.reach, ra.ArmCtl.go_rest, ra.ArmCtl.go_home = reach, go_rest, go_home


def install_move_labels(ra):
    """Tag `ctl._cur_move` with the active motion primitive name for trace diagnostics."""
    if getattr(ra.ArmCtl, "_move_labels", False):
        return
    goto0, drive0, grip0 = ra.ArmCtl.goto_T, ra.ArmCtl._drive_q, ra.ArmCtl.set_grip

    def goto_T(self, T_goal, *args, **kw):
        self._cur_move = kw.get("name", args[2] if len(args) > 2 else "move")
        return (yield from goto0(self, T_goal, *args, **kw))

    def _drive_q(self, q_goal, name, *args, **kw):
        self._cur_move = name
        return (yield from drive0(self, q_goal, name, *args, **kw))

    def set_grip(self, g, n, *args, **kw):
        self._cur_move = "grip_close" if float(g) <= 0.01 else "grip_open"
        return (yield from grip0(self, g, n, *args, **kw))

    ra.ArmCtl.goto_T, ra.ArmCtl._drive_q, ra.ArmCtl.set_grip = goto_T, _drive_q, set_grip
    ra.ArmCtl._move_labels = True


class Probe:
    """Records perceived object inventories, pick plans, and place parameters."""

    def __init__(self, ra, spec):
        self.ra, self.spec = ra, spec
        self.inventories: list[dict] = []
        self.picks: list[dict] = []
        self.places: list[dict] = []
        self.in_place: dict[str, bool] = {}
        self.n_action = 0
        pick0, place0 = ra.pick, ra.place
        me = self

        def pick(ctl, obj, carry_z=None, lift=0.10, gp=None, safe_z=None):
            g = gp or ra.plan_grasp(ctl, obj)
            rec = {
                "action": me.n_action,
                "arm": ctl.arm,
                "obj": _obj(obj),
                "carry_z": _f(carry_z),
                "safe_z": _f(safe_z),
            }
            if g is not None:
                tcp = np.asarray(g["tcp"], float)
                rec.update(
                    tcp=_f(tcp),
                    pitch=_f(g["pitch"]),
                    mode=g.get("mode"),
                    hold_dz=_f(g["hold_dz"]),
                    open_g=_f(g.get("open", 1.0)),
                    open_width_m=_f(2.0 * spec.grip_half_open(g.get("open", 1.0))),
                    close_width_m=_f(2.0 * spec.grip_half_open(0.0)),
                    tcp_minus_center_xy=_f(tcp[:2] - np.asarray(obj["center"][:2], float)),
                    tcp_below_top=_f(float(obj["top_z"]) - tcp[2]),
                    tip_z=_f(tcp[2] - (getattr(spec, "fingertip_past_tcp", None) or 0.010)),
                )
            me.picks.append(rec)
            ctl._cur_op = f"pick:{obj.get('id')}"
            try:
                out = yield from pick0(ctl, obj, carry_z=carry_z, lift=lift, gp=gp, safe_z=safe_z)
            finally:
                ctl._cur_op = ""
            rec["holding"] = _f(out.get("holding")) if isinstance(out, dict) else None
            return out

        def place(ctl, gp, xy, support_top_z, clearance=0.006, carry_z=None, dpsi_target=None, drop_ok=False):
            rec = {
                "action": me.n_action,
                "arm": ctl.arm,
                "xy": _f(xy),
                "support_top_z": _f(support_top_z),
                "clearance": _f(clearance),
                "carry_z": _f(carry_z),
                "hold_dz": _f(gp.get("hold_dz")),
                "release_tcp_z": _f(support_top_z + gp["hold_dz"] + clearance),
                "drop_ok": bool(drop_ok),
            }
            pp = ra.place_plan(
                ctl, gp, xy, support_top_z,
                max(carry_z or 0.0, support_top_z + gp["hold_dz"] + clearance + 0.05),
                clearance, dpsi_target=dpsi_target,
            )
            if pp is not None:
                rec.update(release_tcp_xy=_f(np.asarray(xy, float) + pp[1]), dpsi_deg=_f(pp[2]))
            me.places.append(rec)
            ctl._cur_op = "place"
            me.in_place[ctl.arm] = True
            try:
                out = yield from place0(
                    ctl, gp, xy, support_top_z,
                    clearance=clearance, carry_z=carry_z, dpsi_target=dpsi_target, drop_ok=drop_ok,
                )
            finally:
                me.in_place[ctl.arm] = False
                ctl._cur_op = ""
            rec["done"] = True
            return out

        ra.pick, ra.place = pick, place


class Recorder:
    """Records per-action telemetry, clearances, and periodic head camera snapshots."""

    def __init__(self, env, spec, out: str, locked, img_every: int, real: bool):
        self.env, self.spec, self.out, self.locked, self.img_every, self.real = (
            env, spec, out, locked, img_every, real
        )
        self.free = tuple(a for a in ARMS if a not in locked)
        self.rows: list[dict] = []
        self.lock_viol: list = []
        self.mins: dict = {}
        self.n_img = 0
        self.t0 = time.time()
        self.q_lock0 = {a: np.asarray(env.arms[a].read_q(), float).copy() for a in ARMS}
        self.lo, self.hi = env.safety._lims()

    def image(self, obs: dict, tag: str):
        try:
            import cv2
            c = np.asarray(obs["vision"]["cam_head"]["color"], np.uint8)
            cv2.imwrite(os.path.join(self.out, f"head_{tag}.jpg"), c[:, :, ::-1])
            self.n_img += 1
        except Exception as e:   # noqa: BLE001
            print(f"[runner] head image failed: {e}")

    def on_obs(self, n: int, obs: dict):
        if n == 0 or (self.img_every and n % self.img_every == 0):
            self.image(obs, f"{n:04d}")

    def on_action(self, n: int, act: dict, agent) -> bool:
        for a in self.locked:
            q = act.get(f"{a}_arm_joint_state")
            if q is not None:
                dq = float(np.max(np.abs(np.asarray(q, float) - self.q_lock0[a])))
                if dq > LOCK_TOL:
                    self.lock_viol.append((n, a, round(dq, 5)))
        return not self.lock_viol

    def after_action(self, n: int, act: dict, agent):
        env, sl = self.env, self.env.safety
        row = {"n": n, "t": round(time.time() - self.t0, 3)}
        tc = getattr(self, "t_call", None)
        row["t_call"] = np.nan if tc is None else round(tc - self.t0, 4)
        mv_lbl = []
        qa, ga, qs, qm, wc, fb, tcp, tip, body, braw, marg = ([] for _ in range(11))
        for a in ARMS:
            q = act.get(f"{a}_arm_joint_state")
            g = act.get(f"{a}_ee_joint_state")
            n_j = len(env.q_safe[a])
            qa.append(np.full(n_j, np.nan) if q is None else np.asarray(q, float))
            gv = np.nan if g is None else float(np.asarray(g).reshape(-1)[0])
            ga.append(gv)
            qs.append(np.asarray(env.q_safe[a], float))
            qmeas = np.asarray(env.arms[a].read_q(), float)
            qm.append(qmeas)
            wc.append(np.nan if (a in self.locked or not np.isfinite(gv)) else 2.0 * self.spec.grip_half_open(gv))
            f = GRIP_FEEDBACK.get(a)
            fb.append(np.nan if f is None else float(f))
            _, p_tcp, p_tip = sl.tool_points(a, qmeas)
            tcp.append(p_tcp)
            tip.append(p_tip[2] - self.spec.table_z)
            body.append(sl.body_clearance(a, qmeas))
            braw.append(sl.body_clearance(a, qmeas, raw=True))
            jm = np.minimum(qmeas - self.lo, self.hi - qmeas)
            marg.append(float(jm.min()))
            if a in self.free:
                c = agent.ctl[a] if agent is not None else None
                move = ""
                if c is not None:
                    op, mv = getattr(c, "_cur_op", ""), getattr(c, "_cur_move", "")
                    move = f"{op}/{mv}" if op else mv
                mv_lbl.append(move)
                for k, v in (
                    ("tcp_z_above_table", p_tcp[2] - self.spec.table_z),
                    ("tip_above_table", tip[-1]),
                    ("body_clearance", body[-1]),
                    ("body_clearance_raw", braw[-1]),
                    ("joint_margin_rad", marg[-1]),
                ):
                    key = f"{a}.{k}"
                    if np.isfinite(v) and (key not in self.mins or v < self.mins[key]["value"]):
                        self.mins[key] = {"value": round(float(v), 5), "action": n, "move": move}
                        if k == "joint_margin_rad":
                            self.mins[key]["joint"] = f"J{int(np.argmin(jm)) + 1}"
        if not self.locked:
            v = sl.arm_clear({a: q for a, q in zip(ARMS, qm)})
            if np.isfinite(v) and ("both.arm_clearance" not in self.mins or v < self.mins["both.arm_clearance"]["value"]):
                self.mins["both.arm_clearance"] = {"value": round(float(v), 5), "action": n, "move": ""}
        row["move"] = "|".join(mv_lbl)
        row.update(
            act_q=np.array(qa),
            act_g=np.array(ga),
            q_safe=np.array(qs),
            q_meas=np.array(qm),
            grip_w_cmd=np.array(wc),
            grip_fb=np.array(fb),
            tcp=np.array(tcp),
            tip_clear=np.array(tip),
            body_clear=np.array(body),
            body_clear_raw=np.array(braw),
            joint_margin=np.array(marg),
        )
        self.rows.append(row)

    def save_npz(self) -> str | None:
        if not self.rows:
            return None
        keys = [k for k in self.rows[0] if k not in ("n", "t", "t_call", "move")]
        d = {k: np.array([r[k] for r in self.rows]) for k in keys}
        d["n"] = np.array([r["n"] for r in self.rows])
        d["t"] = np.array([r["t"] for r in self.rows])
        d["t_call"] = np.array([r.get("t_call", np.nan) for r in self.rows], float)
        d["move"] = np.array([str(r.get("move", "")) for r in self.rows])
        p = os.path.join(self.out, "trace.npz")
        np.savez_compressed(p, **d)
        return p


class FRecorder(Recorder):
    """7-DOF Recorder subclass ensuring missing arm keys are padded with NaN(n_joints)."""

    def after_action(self, n: int, act: dict, agent):
        act = dict(act)
        for arm in ARMS:
            if f"{arm}_arm_joint_state" not in act:
                act[f"{arm}_arm_joint_state"] = np.full(len(self.env.q_safe[arm]), np.nan)
        return super().after_action(n, act, agent)


def chosen_arms(log: list[str]) -> list[dict]:
    out = []
    for x in log:
        mt = re.match(r"^(left|right):pick:(\w+)->(.*) cz=([\d.]+)", x)
        if mt:
            out.append({"arm": mt.group(1), "id": mt.group(2), "dest": mt.group(3), "cz": float(mt.group(4))})
    return out


def counts(items) -> dict:
    c = {}
    for x in items:
        k = str(x).split(":")[0].split(" ")[0]
        c[k] = c.get(k, 0) + 1
    return dict(sorted(c.items()))


def safety_key(x) -> str:
    x = str(x)
    head, _, rest = x.partition(":")
    if head in ARMS and rest:
        return f"{head}.{rest.split(' ')[0].split(':')[0]}"
    return head.split(" ")[0]


def safety_counts(items) -> dict:
    c = {}
    for x in items:
        k = safety_key(x)
        c[k] = c.get(k, 0) + 1
    return dict(sorted(c.items()))


def build_summary(a, env, h, rec, probe, status: str, extra: dict) -> dict:
    from ultra_lavira.franka import env as FE
    ag = getattr(h, "agent", None)
    log = list(getattr(ag, "log", []) or [])
    safety_reasons = [w for _, ws in env.events for w in (ws if isinstance(ws, list) else [ws])]
    return {
        "mode": a.mode,
        "instruction": a.instruction,
        "locked_arms": list(a.locked),
        "spec": a.spec,
        "ik_used": FE.IK_USED,
        "time_scale": a.time_scale,
        "status": status,
        "ops": getattr(a, "ops", 0),
        "actions": len(rec.rows),
        "agent_t": getattr(h, "t", None),
        "done_at": getattr(ag, "done_at", None),
        "agent_error": getattr(h, "failed", None),
        "wall_s": round(time.time() - rec.t0, 1),
        "q0_deg": {k: _f(np.degrees(v)) for k, v in rec.q_lock0.items()},
        "inventory_start": probe.inventories[0] if probe.inventories else None,
        "inventories": probe.inventories,
        "la": getattr(getattr(ag, "la", None), "meta", None),
        "plan": getattr(ag, "plan", None),
        "replan": getattr(ag, "replan", None),
        "chosen_arm_per_op": chosen_arms(log),
        "picks": probe.picks,
        "places": probe.places,
        "minima": rec.mins,
        "lock_violations": rec.lock_viol,
        "safety": {
            "n_clip": env.safety.n_clip,
            "n_reject": env.safety.n_reject,
            "reason_counts": safety_counts(safety_reasons),
            "events_tail": [list(e) for e in env.events[-60:]],
        },
        "ra_events": {k: counts(c.events) for k, c in (ag.ctl.items() if ag else [])},
        "ra_events_tail": {k: c.events[-40:] for k, c in (ag.ctl.items() if ag else [])},
        "agent_log": log,
        "gripper_cmd_widths_m": sorted({
            round(float(w), 4) for r in rec.rows for w in r["grip_w_cmd"] if np.isfinite(w)
        }),
        "n_head_images": rec.n_img,
        "allow_replan": bool(a.allow_replan),
        "max_body_grasp": getattr(a, "max_body_grasp", None),
        "max_actions": a.max_actions,
        "pipeline": getattr(a, "pipeline", "ultra_lavira"),
        "t_wall": time.time(),
        **extra,
    }


def human(s: dict) -> str:
    L = []
    p = L.append
    p(f"==== Ultra-LaViRA {s['mode'].upper()} Summary ====")
    p(f"instruction : {s['instruction']}")
    p(f"locked      : {s['locked_arms']}   IK: {s['ik_used']}   status: {s['status']}   actions: {s['actions']}"
      f"   done_at: {s['done_at']}   agent_error: {s['agent_error']}")
    inv = (s.get("inventory_start") or {}).get("objs") or []
    p(f"initial inventory ({len(inv)}):")
    for o in inv:
        p(f"   {o['id']:6s} {str(o['name'])[:24]:24s} center {np.round(o['center'][:2], 3).tolist()} top_z "
          f"{o['top_z']:.3f} size_mm {np.round(np.array(o['half']) * 2000, 1).tolist()}")
    for k in s["picks"]:
        o = k["obj"]
        if "tcp" not in k:
            p(f"pick: {o['id']} arm {k['arm']}: NO grasp plan")
            continue
        p(f"pick: {o['id']} ({o['name']}) arm {k['arm']} | tcp {k['tcp']} mode {k['mode']} pitch {k['pitch']} "
          f"holding {k.get('holding')}")
    for k in s["places"]:
        p(f"place: arm {k['arm']} xy {k['xy']} release_tcp_z {k['release_tcp_z']} carry_z {k['carry_z']} "
          f"done {k.get('done', False)}")
    p("minima (m above table):")
    for key, v in sorted(s["minima"].items()):
        p(f"   {key:28s} {v['value']:+.4f}  @action {v['action']} ({v['move']}) {v.get('joint', '')}")
    sf = s["safety"]
    p(f"safety: clips {sf['n_clip']} rejects {sf['n_reject']} reasons {sf['reason_counts']}")
    if s["lock_violations"]:
        p(f"!! LOCK VIOLATIONS {s['lock_violations'][:5]}")
    return "\n".join(L)


def gate(a, h, probe, act, n_log, last_g, locked):
    if h.failed:
        return "agent_error", str(h.failed)[:200]
    if getattr(a, "ops", 0) and sum(1 for r in probe.places if r.get("done")) >= a.ops:
        return "ops_done", f"{a.ops} place(s) completed"
    lg = list(getattr(h.agent, "log", []) or [])
    for x in lg[n_log:]:
        if str(x).startswith("stall_top"):
            return "stall_top", str(x)[:200]
        if not a.allow_replan and str(x).startswith(FAIL_PREFIXES):
            return ("replan_blocked" if str(x).startswith("replan:") else "agent_failure"), str(x)[:200]
    if not a.allow_replan:
        for arm in ARMS:
            if arm in locked:
                continue
            g = act.get(f"{arm}_ee_joint_state")
            if g is None or last_g.get(arm) is None:
                continue
            g = float(np.asarray(g).reshape(-1)[0])
            if last_g[arm] <= 0.01 and g > 0.25 and not probe.in_place.get(arm):
                return "grip_open_while_holding", f"{arm} g {last_g[arm]:.2f} -> {g:.2f} outside place"
    return None


def drive(a, env, h, rec, probe, log=print, info=None) -> str:
    """Main control loop with pre-action safety/failure gating."""
    info = {} if info is None else info
    h.reset()
    status = "max_actions"
    n_log = 0
    last_g = {}
    stop = None
    for n in range(a.max_actions):
        probe.n_action = n
        obs = env.get_obs()
        rec.on_obs(n, obs)
        h.update_obs(obs)
        for act in h.get_action():
            stop = gate(a, h, probe, act, n_log, last_g, rec.locked)
            if stop is not None:
                break
            if not rec.on_action(n, act, h.agent):
                stop = ("lock_violation", str(rec.lock_viol[:3]))
                break
            rec.t_call = time.time()
            env.take_action(act)
            for arm in ARMS:
                g = act.get(f"{arm}_ee_joint_state")
                if g is not None:
                    last_g[arm] = float(np.asarray(g).reshape(-1)[0])
            rec.after_action(n, act, h.agent)
        if stop is not None:
            status = stop[0]
            info["stop_detail"] = stop[1]
            log(f"[runner] STOP before action {n + 1}: {stop[0]} ({stop[1]})")
            break
        ag = h.agent
        n_log = len(getattr(ag, "log", []) or [])
        if getattr(ag, "done_at", None) is not None:
            log(f"[runner] agent done at action {n + 1}")
            status = "done"
            break
        if env.stopped:
            log(f"[runner] env stopped at action {n + 1}: {env.events[-1] if env.events else ''}")
            status = "env_stopped"
            break
    if status not in ("done", "ops_done") and not env.stopped:
        env.estop(hard=False, why=status)
    return status


def finish(a, out: str, env, h, rec, probe, status: str, extra: dict) -> dict:
    try:
        h.close()
    except Exception as e:   # noqa: BLE001
        extra["harness_close_error"] = str(e)
    p = rec.save_npz()
    s = build_summary(a, env, h, rec, probe, status, extra)
    s["trace_npz"] = p
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1, default=str)
    txt = human(s)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    print(f"[runner] logs: {out}")
    return s


def _refuse(out: str, why: str, extra: dict | None = None) -> int:
    print(f"[runner] REFUSED: {why}")
    try:
        with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump({"mode": "real", "status": "refused", "why": why, **(extra or {})}, f, indent=1, default=str)
    except OSError:
        pass
    return 2
