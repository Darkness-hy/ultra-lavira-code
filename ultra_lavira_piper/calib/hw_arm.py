"""Bring-up phase (d): one Piper arm at a time, smallest possible motions, every move confirmed by typing "yes".

  read   : read-only (never enables): raw SDK q (deg), policy q, SDK end pose, info(), margin violations at 5 Hz
  hold   : enable (speed 10 %), command the CURRENT q for --secs, report drift; then soft-stop demo on a PRIVATE
           stop file (the shared STOP_FILE is never written / removed; if it appears, hold stops the script).
           --test-hard-estop: SDK e-stop (damped descent, arm SAGS) then resume (re-enable checked)
  jog    : one joint by --delta (|delta| <= 0.1 rad) at --vmax (<= 0.1 rad/s) via capture.move_slow, then back
  unfold : joints outside [q_lo + margin, q_hi - margin] (folded J2 = J3 = 0) -> minimal inward goal (margin + 1 deg)
The other arm is opened READ-ONLY for the arm-arm clearance check (--ignore-other if it is not connected).
No --yes for moving commands. Soft stop any time: python -m ultra_lavira_piper.calib.estop (another terminal).
After a moving command the arm stays enabled and holds its last target (never disabled: Piper drops when de-energised).
usage (robot PC, <repo-root>):
  python -m ultra_lavira_piper.calib.hw_arm read   --cell config/cell.json --arm left
  python -m ultra_lavira_piper.calib.hw_arm unfold --cell ... --arm left
  python -m ultra_lavira_piper.calib.hw_arm hold   --cell ... --arm left [--secs 5] [--test-hard-estop]
  python -m ultra_lavira_piper.calib.hw_arm jog    --cell ... --arm left --joint 1 --delta 0.05 [--vmax 0.05]
"""
import argparse
import json
import os
import time

import numpy as np

from ultra_lavira_piper.real_env import STOP_FILE, stop_requested

D = np.degrees


def load(a):
    """cell, spec (cell geometry applied, same as capture --plan), SafetyLayer (cell safety.max_dq_tick_deg)"""
    from ultra_lavira_piper.calib.capture import safety_for
    cell = json.load(open(a.cell))
    spec, sl = safety_for(cell, a.spec)
    return cell, spec, sl


def margins(spec, sl):
    m = sl.cfg.joint_margin
    return spec.q_lo + m, spec.q_hi - m


def fmt(v, k=1, deg=True):
    return "[" + " ".join(f"{x:+7.{k}f}" for x in (D(v) if deg else v)) + "]"


class LogArm:
    """proxy that records every command (t, q_cmd, q_meas) for commanded-vs-measured reports"""

    def __init__(self, arm, name):
        self._a, self.arm, self.name, self.log = arm, name, name, []

    def send_q(self, q):
        self._a.send_q(q)
        self.log.append((time.time(), np.asarray(q, float).copy(), self._a.read_q()))

    def __getattr__(self, k):
        return getattr(self._a, k)


def open_one(cell, arm, control, ignore_other):
    """(this arm, other arm read-only or None)"""
    from ultra_lavira_piper.calib.capture import open_arms
    me = open_arms(cell, [arm], control=control)[arm]
    other = "right" if arm == "left" else "left"
    try:
        oa = open_arms(cell, [other], control=False)[other]
    except Exception as e:
        if not ignore_other:
            raise RuntimeError(f"other arm ({other}, {cell['can'][other]}) not readable ({e}); arm-arm clearance "
                               f"cannot be checked. Pass --ignore-other ONLY if that arm is parked far away.")
        print(f"[hw_arm] WARNING other arm not readable ({e}); --ignore-other: no arm-arm clearance check")
        oa = None
    return me, oa


def report_violations(sl, arm, q):
    v = sl.margin_violations(arm, q)
    for j, qv, lo, hi in v:
        print(f"  J{j + 1} = {D(qv):+.2f} deg outside margins [{D(lo):+.2f}, {D(hi):+.2f}] deg")
    return v


def plan_and_confirm(rows, vmax, title):
    """rows: [(joint index, from, to)]; prints the plan and asks for 'yes'"""
    from ultra_lavira_piper.calib.capture import confirm
    dmax = max([abs(t - f) for _, f, t in rows] or [0.0])
    lines = [f"PLAN {title}: vmax {vmax:.3f} rad/s ({D(vmax):.1f} deg/s), expected {dmax / vmax + 1.0:.1f} s"]
    lines += [f"  J{j + 1}: {D(f):+8.2f} -> {D(t):+8.2f} deg (d {D(t - f):+.2f})" for j, f, t in rows]
    lines.append(f"  soft stop any time: python -m ultra_lavira_piper.calib.estop   (creates {STOP_FILE})")
    if stop_requested():
        print("\n".join(lines))
        print(f"[hw_arm] {STOP_FILE} present -> refusing to move (estop --clear first)")
        return False
    return confirm("\n".join(lines))   # never assume_yes for motion


def run_move(me, goal, spec, sl, oa, vmax):
    """capture.move_slow (whole path safety-checked before any motion, stop file polled every step) with the other
    arm's q for the clearance check; returns False if the stop file halted it"""
    from ultra_lavira_piper.calib.capture import StopRequested, move_slow
    other_q = None if oa is None else oa.read_q()
    try:
        move_slow(me, goal, spec, sl, other_q=other_q, vmax=vmax)
    except StopRequested as e:
        print(f"[hw_arm] STOPPED: {e}\n[hw_arm] arm holds at {fmt(me.read_q())} deg; estop --clear before moving again")
        return False
    except RuntimeError as e:   # path refused (nothing sent) or goal not reached: arm stays enabled, holds its target
        print(f"[hw_arm] MOVE FAILED: {e}\n[hw_arm] arm holds at {fmt(me.read_q())} deg (still enabled)")
        return False
    return True


def track_report(me, goal):
    q = me.read_q()
    print(f"  goal     {fmt(goal, 2)} deg\n  measured {fmt(q, 2)} deg\n  error    {fmt(q - goal, 3)} deg")
    if me.log:
        lag = max(float(np.max(np.abs(c - m))) for _, c, m in me.log)
        print(f"  {len(me.log)} commands over {me.log[-1][0] - me.log[0][0]:.1f} s, max |cmd - measured| during "
              f"the move {D(lag):.2f} deg")
    return q


# ----------------------------------------------------------------------------------------------- subcommands
def cmd_read(a):
    cell, spec, sl = load(a)
    from ultra_lavira_piper.calib.capture import open_arms
    arm = open_arms(cell, [a.arm], control=False)[a.arm]
    print(f"[read] {a.arm} on {cell['can'][a.arm]} (read-only, motors untouched) info: {arm.info()}")
    v = report_violations(sl, a.arm, arm.read_q())
    if v:
        print(f"[read] -> run: python -m ultra_lavira_piper.calib.hw_arm unfold --cell {a.cell} --arm {a.arm}")
    t_end, k = time.time() + a.secs, 0
    while time.time() < t_end:
        q, qr = arm.read_q(), arm.read_q_raw()
        p, r = arm.read_end_pose()
        print(f"raw {fmt(qr)} | policy {fmt(q)} deg | sdk xyz {np.round(p * 1000, 1).tolist()} mm "
              f"rpy {np.round(D(r), 1).tolist()} deg | viol {len(sl.margin_violations(a.arm, q))}", flush=True)
        k += 1
        if k % 5 == 0:
            print(f"  info {arm.info()}")
        time.sleep(0.2)


def cmd_hold(a):
    cell, spec, sl = load(a)
    from ultra_lavira_piper.calib.capture import confirm, open_arms
    ro = open_arms(cell, [a.arm], control=False)[a.arm]
    q0 = ro.read_q()
    report_violations(sl, a.arm, q0)
    sp = (cell.get("robot") or {}).get("arm", {})
    sp = sp.get("speed_pct", 10) if isinstance(sp, dict) else 10
    msg = (f"PLAN hold: ENABLE {a.arm} ({cell['can'][a.arm]}, speed {sp} %) and command its current q for {a.secs:.1f} s"
           f"\n  q0 {fmt(q0, 2)} deg (no motion expected; watch for a jump at enable)"
           f"\n  then soft-stop demo (private demo file, {STOP_FILE} untouched): hold 2 s")
    if a.test_hard_estop:
        msg += ("\n  then HARD E-STOP (MotionCtrl_1 0x01): DAMPED DESCENT, the arm SAGS under gravity -> have it low "
                "over a clear table; then resume (MotionCtrl_1 0x02) at the sagged pose")
    if stop_requested():
        print(msg + f"\n[hold] {STOP_FILE} present -> refusing (estop --clear first)")
        return
    if not confirm(msg):
        return
    me = ro
    me.enable()                             # target = measured q, then enable + CAN command mode
    q0 = me.read_q()                        # re-read after enable
    print(f"[hold] enabled: {me.info()['enable']}")
    drift, t_end = 0.0, time.time() + a.secs
    while time.time() < t_end:
        if stop_requested():                # operator stop: keep the q0 target, end the script (no demo / e-stop)
            print(f"[hold] {STOP_FILE} seen: holding q0, script ends (estop --clear when done)")
            return
        me.send_q(q0)
        drift = max(drift, float(np.max(np.abs(me.read_q() - q0))))
        time.sleep(0.02)
    print(f"[hold] {a.secs:.1f} s hold: max |q - q0| {D(drift):.3f} deg {'OK' if D(drift) < 0.5 else 'LARGE'}")
    # soft stop demo on a private file: the hold target freezes at the last safe q while the file exists
    demo = f"{STOP_FILE}.hw_arm_demo.{os.getpid()}"
    open(demo, "w").write("hw_arm hold demo\n")
    q_frz, d2, t_end, seen = me.read_q(), 0.0, time.time() + 2.0, False
    try:
        while time.time() < t_end:
            if stop_requested():
                print(f"[hold] {STOP_FILE} seen during the demo: holding, script ends")
                return
            if os.path.exists(demo):
                seen = True
                me.send_q(q_frz)
            d2 = max(d2, float(np.max(np.abs(me.read_q() - q_frz))))
            time.sleep(0.02)
    finally:
        if os.path.exists(demo):
            os.remove(demo)
    print(f"[hold] soft stop demo: stop seen {seen}, held with max drift {D(d2):.3f} deg")
    if not a.test_hard_estop:
        print("[hold] HOLD_OK (arm stays enabled, holding q0)")
        return
    if not confirm("HARD E-STOP now (arm will sag)?"):
        return
    me.estop()
    qs = []
    for _ in range(40):                     # 2 s of the damped descent
        qs.append(me.read_q())
        time.sleep(0.05)
    sag = np.max(np.abs(np.array(qs) - q0), 0)
    print(f"[hold] hard e-stop: sag per joint over 2 s {fmt(sag, 2)} deg | info {me.info()}")
    if not confirm("RESUME at the current (sagged) pose? (MotionCtrl_1 0x02 + MotionCtrl_2; commands measured q)"):
        print("[hold] left in e-stop; release with: python -m ultra_lavira_piper.calib.estop --release")
        return
    q_now = me.read_q()
    try:
        me.resume()                         # 0x02, JointCtrl(measured), EnablePiper loop, MotionCtrl_2, JointCtrl
    except RuntimeError as e:
        print(f"[hold] RESUME FAILED: {e} | info {me.info()}\n[hold] HOLD_FAIL")
        return
    for _ in range(100):                    # command the sagged pose so the arm does not jump back to q0
        me.send_q(q_now)
        time.sleep(0.02)
    en = me.info()["enable"]
    ok = isinstance(en, (list, tuple)) and len(en) > 0 and all(bool(x) for x in en)
    print(f"[hold] resumed at {fmt(q_now, 2)} deg, now {fmt(me.read_q(), 2)} deg | info {me.info()}")
    print("[hold] HOLD_OK" if ok else f"[hold] HOLD_FAIL: joints not all enabled after resume ({en})")


def cmd_jog(a):
    cell, spec, sl = load(a)
    j = a.joint - 1
    if not 0 <= j < 6:
        raise SystemExit("--joint 1..6")
    if abs(a.delta) > 0.1 or a.vmax > 0.1 or a.vmax <= 0:
        raise SystemExit("|--delta| <= 0.1 rad and 0 < --vmax <= 0.1 rad/s")
    me, oa = open_one(cell, a.arm, control=False, ignore_other=a.ignore_other)
    q0 = me.read_q()
    goal = q0.copy()
    goal[j] += a.delta
    lo, hi = margins(spec, sl)
    if not (lo[j] <= goal[j] <= hi[j]):
        raise SystemExit(f"goal J{j + 1} {D(goal[j]):+.2f} deg outside margins [{D(lo[j]):+.2f}, {D(hi[j]):+.2f}]")
    start_in = not sl.margin_violations(a.arm, q0)
    if not start_in and not sl.inward_ok(a.arm, q0, goal):
        raise SystemExit("start is outside the margins and this jog is not inward: run hw_arm unfold first")
    from ultra_lavira_piper.calib.capture import plan_slow
    try:                                    # dry run of the whole path BEFORE confirm / enable (nothing sent)
        plan_slow(a.arm, q0, goal, sl, None if oa is None else (oa.name, oa.read_q()), a.vmax)
    except RuntimeError as e:
        raise SystemExit(f"jog refused, nothing enabled or moved: {e}"
                         + ("" if start_in else "\n-> start is outside the margins: run hw_arm unfold first"))
    rows = [(j, q0[j], goal[j])] + ([(j, goal[j], q0[j])] if start_in else [])
    if not plan_and_confirm(rows, a.vmax, f"jog {a.arm} J{j + 1} {a.delta:+.3f} rad" + (" and back" if start_in else "")):
        return
    me.enable()                             # target = measured q, then enable + CAN command mode
    me = LogArm(me, a.arm)
    if not run_move(me, goal, spec, sl, oa, a.vmax):
        return
    print(f"[jog] at goal (J{j + 1} {a.delta:+.3f} rad):")
    track_report(me, goal)
    if stop_requested():
        return
    if not start_in:
        print("[jog] start was outside the margins -> no return move")
        return
    time.sleep(0.5)
    me.log.clear()
    if not run_move(me, q0, spec, sl, oa, a.vmax):
        return
    print("[jog] back at start:")
    track_report(me, q0)
    print("[jog] JOG_DONE (check the joint moved the expected direction on the real arm)")


def cmd_unfold(a):
    cell, spec, sl = load(a)
    me, oa = open_one(cell, a.arm, control=False, ignore_other=a.ignore_other)
    q0 = me.read_q()
    v = report_violations(sl, a.arm, q0)
    if not v:
        print(f"[unfold] {a.arm} already inside the margins: nothing to do")
        return
    lo, hi = margins(spec, sl)
    goal = q0.copy()
    for j, qv, _, _ in v:                   # minimal inward goal: 1 deg inside the margin
        goal[j] = lo[j] + np.radians(1) if qv < lo[j] else hi[j] - np.radians(1)
    if not sl.inward_ok(a.arm, q0, goal):
        raise SystemExit(f"inward_ok refused the unfold path {fmt(q0, 2)} -> {fmt(goal, 2)} deg")
    vmax = min(a.vmax, 0.05)
    from ultra_lavira_piper.calib.capture import plan_slow
    try:                                    # dry run of the whole path BEFORE confirm / enable (nothing sent)
        plan_slow(a.arm, q0, goal, sl, None if oa is None else (oa.name, oa.read_q()), vmax)
    except RuntimeError as e:
        raise SystemExit(f"unfold refused, nothing enabled or moved: {e}")
    if not plan_and_confirm([(j, q0[j], goal[j]) for j, *_ in v], vmax, f"unfold {a.arm}"):
        return
    me.enable()                             # target = measured q, then enable + CAN command mode
    me = LogArm(me, a.arm)
    if not run_move(me, goal, spec, sl, oa, vmax):
        return
    q = track_report(me, goal)
    left = sl.margin_violations(a.arm, q)
    print("[unfold] UNFOLD_OK" if not left else f"[unfold] still outside: {left}")


def cmd_goto(a):
    """move through explicit joint waypoints (deg, ';'-separated), e.g. a calibration pose -> park. The WHOLE route is
    dry-run through the safety layer first (nothing enabled on refusal), printed, confirmed, then driven waypoint by
    waypoint with capture.move_slow (stop file polled every step)"""
    from ultra_lavira_piper.calib.capture import confirm, plan_slow
    cell, spec, sl = load(a)
    me, oa = open_one(cell, a.arm, control=False, ignore_other=a.ignore_other)
    wps = [np.radians([float(x) for x in w.split(",")]) for w in a.deg.split(";") if w.strip()]
    if not wps or any(len(w) != 6 for w in wps):
        raise SystemExit("--deg 'j1,...,j6;j1,...,j6' (degrees, 6 values per waypoint)")
    vmax = min(a.vmax, 0.15)
    q0, q, t = me.read_q(), me.read_q(), 0.0
    other = None if oa is None else (oa.name, oa.read_q())
    try:
        for w in wps:
            plan_slow(a.arm, q, w, sl, other, vmax)
            t += float(np.max(np.abs(w - q))) / vmax + 1.0
            q = w
    except RuntimeError as e:
        raise SystemExit(f"goto refused, nothing enabled or moved: {e}")
    lines = [f"PLAN goto {a.arm}: {len(wps)} waypoint(s), vmax {vmax:.3f} rad/s ({D(vmax):.1f} deg/s), ~{t:.0f} s",
             f"  start {fmt(q0)} deg"] + [f"  wp {i + 1}  {fmt(w)} deg" for i, w in enumerate(wps)]
    lines.append(f"  soft stop any time: python -m ultra_lavira_piper.calib.estop   (creates {STOP_FILE})")
    if stop_requested():
        raise SystemExit("\n".join(lines) + f"\n[hw_arm] {STOP_FILE} present -> refusing to move")
    if not confirm("\n".join(lines)):
        return
    me.enable()                             # target = measured q, then enable + CAN command mode
    me = LogArm(me, a.arm)
    for i, w in enumerate(wps):
        if not run_move(me, w, spec, sl, oa, vmax):
            return
        print(f"[goto] waypoint {i + 1}/{len(wps)} reached")
    track_report(me, wps[-1])
    print("[goto] GOTO_OK (arm stays enabled, holding the last waypoint)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "hold", "jog", "unfold", "goto"])
    ap.add_argument("--deg", default="", help="goto: waypoints 'j1,...,j6;j1,...,j6' in degrees")
    ap.add_argument("--cell", default="config/cell.json")
    ap.add_argument("--arm", required=True, choices=["left", "right"])
    ap.add_argument("--spec", default="piper_riser01")
    ap.add_argument("--secs", type=float, default=None, help="read: 10, hold: 5")
    ap.add_argument("--joint", type=int, default=1, help="jog: 1..6")
    ap.add_argument("--delta", type=float, default=0.05, help="jog: rad, |delta| <= 0.1")
    ap.add_argument("--vmax", type=float, default=0.05, help="rad/s, <= 0.1 (unfold caps at 0.05)")
    ap.add_argument("--test-hard-estop", action="store_true", help="hold: SDK e-stop (arm sags) then resume")
    ap.add_argument("--ignore-other", action="store_true", help="other arm not connected: skip clearance check")
    a = ap.parse_args()
    if a.secs is None:
        a.secs = 10.0 if a.cmd == "read" else 5.0
    {"read": cmd_read, "hold": cmd_hold, "jog": cmd_jog, "unfold": cmd_unfold, "goto": cmd_goto}[a.cmd](a)


if __name__ == "__main__":
    main()
