"""Calibration capture on the robot PC: every sample stores all cameras (RGB + aligned depth + factory K / dist) and
both arms' joint angles, taken only while the arms are STATIC (time sync by construction: q read before and after
the frames must agree within --still rad).

Manual (default): move the arm by hand in Piper drag-teach mode (read-only SDK, motors untouched) or by the teach
pendant, then press SPACE (window) / ENTER (--headless) to save; q / Ctrl-C to quit.
Auto: --plan views.json (from gen_views.py) drives one arm (--arm, the only arm with motors enabled; the other arm is
read-only for the clearance check) through the listed joint targets slowly, after a typed "yes" to the printed plan;
every path is checked by safety.SafetyLayer before any motion; the stop file /tmp/piper_stop (calib.estop) halts it.

usage (robot PC, <repo-root>, Python env with opencv-python, pyrealsense2, pyorbbecsdk, piper_sdk):
  python -m ultra_lavira_piper.calib.capture --cell config/cell.json --out logs/calib/<session> \
      [--cams cam_head,cam_left_wrist,cam_right_wrist] [--arms left,right] [--headless] [--plan views.json --arm left]
output: <out>/sample_000.npz ... with img_<cam>, depth_<cam>, K_<cam>, dist_<cam>, t_<cam>, q_left, q_right, q_raw_*,
        t_q, meta (json: session note, board on table / in gripper, arm moved)
"""
import argparse
import json
import os
import time

import numpy as np



def confirm(msg, assume_yes=False):
    """print the motion plan; True only if the operator types 'yes' (EOF / anything else -> False)"""
    print(msg, flush=True)
    if assume_yes:
        print("(--yes given: confirmed)")
        return True
    try:
        return input('type "yes" to start (anything else aborts): ').strip().lower() == "yes"
    except EOFError:
        return False


def open_cams(cell, names):
    from ultra_lavira_piper.real_env import OrbbecCam, RealSenseCam
    cams = {}
    cc = cell["cameras"]
    for n in names:
        c = cc[n]
        if "orbbec" in c.get("model", "") or n == "cam_head":
            w, h, f = c.get("stream", [1280, 800, 30])   # 336L: full resolution for calibration
            cams[n] = OrbbecCam(c.get("serial") or None, w, h, f)
        else:
            w, h, f = c.get("stream", [1280, 720, 30])   # D405: widest view for calibration
            cams[n] = RealSenseCam(c["serial"], w, h, f, depth_corr=c.get("depth_corr"))
        if c.get("K_override") is not None:            # check_intrinsics --write (same stream resolution!)
            cams[n].K = np.asarray(c["K_override"], float)
            cams[n].dist = np.asarray(c.get("dist_override") or np.zeros(5), float)
            print(f"[cams] {n}: using K_override / dist_override from the cell")
    return cams


def cell_speed(cell, speed_pct=None):
    arm = (cell.get("robot") or {}).get("arm")
    return int(speed_pct if speed_pct is not None else (arm.get("speed_pct", 10) if isinstance(arm, dict) else 10))


def open_arms(cell, names, control, speed_pct=None):
    """control: bool (all arms) or a collection of arm names that get control=True; the others are opened read-only
    (feedback only, motors untouched). Each arm object gets .name = 'left' / 'right'."""
    from ultra_lavira_piper.real_env import SdkPiperArm
    ctl = (lambda a: bool(control)) if isinstance(control, bool) else (lambda a: a in control)  # noqa: E731
    sp = cell_speed(cell, speed_pct)
    out = {}
    for a in names:
        out[a] = SdkPiperArm(cell["can"][a], cell["joint_sign"][a], cell["joint_offset_rad"][a], speed_pct=sp,
                             control=ctl(a))
        out[a].name = a
        print(f"[arms] {a}: {cell['can'][a]} {'CONTROL (motors enabled)' if ctl(a) else 'read-only'}"
              + (f", speed {sp} %" if ctl(a) else ""), flush=True)
    return out


def safety_for(cell, spec_name):
    """(spec, SafetyLayer) for scripted calibration motion: calibrated cell geometry if present (unaccepted entries
    allowed, it only refines bases / table), max_dq_tick from cell.safety.max_dq_tick_deg"""
    from ultra_lavira_piper.robot_spec import SPECS, from_cell
    from ultra_lavira_piper.safety import SafetyCfg, SafetyLayer
    spec = from_cell(SPECS[spec_name], cell, allow_unaccepted=True)
    dq = (cell.get("safety") or {}).get("max_dq_tick_deg")
    return spec, SafetyLayer(spec, SafetyCfg(max_dq_tick=np.radians(dq)) if dq is not None else SafetyCfg())


def still_q(arms, wait=0.4):
    q0 = {a: arm.read_q() for a, arm in arms.items()}
    time.sleep(wait)
    q1 = {a: arm.read_q() for a, arm in arms.items()}
    return q0, q1


def grab(cams, arms, still, flush=3):
    """returns a sample dict, or None if an arm moved during the capture"""
    qa, qb = still_q(arms)
    if any(np.max(np.abs(qa[a] - qb[a])) > still for a in arms):
        return None
    s = {}
    for n, c in cams.items():
        for _ in range(flush):          # drop buffered frames taken while the arm was still moving
            c.read()
        fr = c.read()
        s[f"img_{n}"] = fr["color"]
        s[f"depth_{n}"] = np.asarray(fr["depth"], np.float32)
        s[f"K_{n}"] = np.asarray(fr["intrinsic_matrix"], float)
        s[f"dist_{n}"] = np.asarray(getattr(c, "dist", np.zeros(5)), float)
        s[f"t_{n}"] = time.time()
    qc = {a: arm.read_q() for a, arm in arms.items()}
    if any(np.max(np.abs(qc[a] - qb[a])) > still for a in arms):
        return None
    for a, arm in arms.items():
        s[f"q_{a}"] = qc[a]
        s[f"q_raw_{a}"] = arm.read_q_raw()
    s["t_q"] = time.time()
    return s


def preview(board, s, cams):
    import cv2
    tiles = []
    for n in cams:
        im = cv2.cvtColor(s[f"img_{n}"], cv2.COLOR_RGB2BGR)
        c = board.detect(s[f"img_{n}"])
        if c is not None:
            cv2.drawChessboardCorners(im, (board.cols, board.rows), c.astype(np.float32).reshape(-1, 1, 2), True)
        cv2.putText(im, f"{n}: {'BOARD' if c is not None else 'no board'}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if c is not None else (0, 0, 255), 2)
        tiles.append(cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))))
    h = max(t.shape[0] for t in tiles)
    return np.concatenate([np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles], 1)


class StopRequested(RuntimeError):
    pass


def plan_slow(name, q0, goal, sl, other=None, vmax=0.25, hz=100):
    """waypoints q0 -> goal (excl. q0), each checked by sl.filter; raises RuntimeError (nothing sent) if the goal is
    outside the joint margins, the start is outside and the move is not inward, or any waypoint is rejected / clipped
    by > 1e-3 rad. other = (name, q) of the other arm (static) for the arm-arm clearance."""
    q0, goal = np.asarray(q0, float), np.asarray(goal, float)
    bad = sl.margin_violations(name, goal)
    if bad:
        raise RuntimeError(f"{name}: goal outside the joint margins {bad}")
    if sl.margin_violations(name, q0) and not sl.inward_ok(name, q0, goal):
        raise RuntimeError(f"{name}: start outside the margins and the move is not inward - run "
                           f"'python -m ultra_lavira_piper.calib.hw_arm unfold --arm {name}' first")
    step = min(vmax / hz, 0.8 * sl.cfg.max_dq_tick)
    n = max(1, int(np.ceil(np.max(np.abs(goal - q0)) / step)))
    qs, q_prev = [], q0
    for i in range(1, n + 1):
        q = q0 + (goal - q0) * i / n
        tgt, last = {name: q}, {name: q_prev}
        if other is not None:
            tgt[other[0]] = last[other[0]] = np.asarray(other[1], float)
        out, why = sl.filter(tgt, last)
        dev = float(np.max(np.abs(out[name] - q)))
        if dev > 1e-3:
            raise RuntimeError(f"{name}: waypoint {i}/{n} {np.round(q, 3).tolist()} rejected by the safety layer "
                               f"(dev {dev:.4f} rad) {why} - nothing was moved")
        qs.append(q)
        q_prev = q
    return qs


def move_slow(arm, goal, spec, sl, other_q=None, vmax=0.25, hz=100, name=None, tol=0.02):
    """joint-space move of ONE arm at <= vmax rad/s. The whole path is checked by the safety layer first (no motion
    on any rejection, see plan_slow); other_q = the other arm's current q (read-only) for the clearance check. The
    stop file (real_env.STOP_FILE, calib.estop) is polled every step: the arm stops at the last waypoint and
    StopRequested is raised. spec is kept for backward compatibility (sl.spec is used)."""
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    name = name or getattr(arm, "name", None)
    if name is None:
        raise ValueError("move_slow: arm name unknown (open the arm with open_arms or pass name=)")
    other = None if other_q is None else ("right" if name == "left" else "left", other_q)
    if stop_requested():
        raise StopRequested(f"stop file {STOP_FILE} present - remove it before moving")
    qs = plan_slow(name, arm.read_q(), goal, sl, other, vmax, hz)
    for q in qs:
        if stop_requested():
            raise StopRequested(f"{name}: stop file seen - arm holds {np.round(q, 3).tolist()}")
        arm.send_q(q)
        time.sleep(1.0 / hz)
    time.sleep(1.0)
    err = float(np.max(np.abs(arm.read_q() - np.asarray(goal, float))))
    if err > tol:
        raise RuntimeError(f"{name}: did not reach the goal (max joint error {err:.3f} rad) - arm enabled? CAN ok?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cams", default="cam_head,cam_left_wrist,cam_right_wrist")
    ap.add_argument("--arms", default="left,right")
    ap.add_argument("--note", default="")
    ap.add_argument("--board-on", default="table", choices=["table", "gripper_left", "gripper_right", "free"])
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--still", type=float, default=0.002, help="max joint change (rad) allowed during a capture")
    ap.add_argument("--plan", help="views.json from gen_views.py (auto mode)")
    ap.add_argument("--arm", default="left", help="arm driven by --plan")
    ap.add_argument("--spec", default="piper_riser01")
    ap.add_argument("--board", default=None, help="board json for the live preview (default board.json)")
    ap.add_argument("--yes", action="store_true", help="skip the typed confirmation (NOT recommended)")
    ap.add_argument("--vmax", type=float, default=0.25, help="--plan: joint speed limit rad/s (<= 0.25)")
    a = ap.parse_args()
    cell = json.load(open(a.cell))
    raise SystemExit("Standalone board-capture CLI is not bundled in this release; "
                     "use ultra_lavira_piper.calib.capture helpers (open_cams, open_arms, move_slow, safety_for).")
    os.makedirs(a.out, exist_ok=True)
    cams = open_cams(cell, a.cams.split(","))
    names = a.arms.split(",")
    if a.plan and a.arm not in names:
        raise SystemExit(f"--arm {a.arm} must be in --arms {a.arms}")
    arms = open_arms(cell, names, control=False)   # --plan: the moving arm is enabled only after the typed "yes"
    meta = {"note": a.note, "board_on": a.board_on, "cams": a.cams, "arms": a.arms, "cell": os.path.abspath(a.cell)}
    k = len([f for f in os.listdir(a.out) if f.startswith("sample_")])

    def save(s, extra):
        nonlocal k
        s["meta"] = json.dumps({**meta, **extra})
        np.savez_compressed(os.path.join(a.out, f"sample_{k:03d}.npz"), **s)
        seen = [n for n in cams if board.detect(s[f"img_{n}"]) is not None]
        print(f"saved sample_{k:03d}  board seen by: {seen}", flush=True)
        k += 1

    if a.plan:
        spec, sl = safety_for(cell, a.spec)
        views = [np.asarray(q, float) for q in json.load(open(a.plan))["q"]]
        oth = next((x for x in arms if x != a.arm), None)
        vmax = min(float(a.vmax), 0.25)
        msg = "\n".join([f"AUTO CAPTURE: the {a.arm} arm ({cell['can'][a.arm]}) moves through {len(views)} views at <= "
                         f"{vmax:.2f} rad/s, {cell_speed(cell)} % speed; other arm: "
                         f"{oth + ' read-only (clearance check)' if oth else 'NOT CONNECTED (keep it parked away)'}",
                         f"  start q {np.round(arms[a.arm].read_q(), 3).tolist()}"]
                        + [f"  view {i:2d}: {np.round(q, 3).tolist()}" for i, q in enumerate(views)]
                        + ["stop: touch /tmp/piper_stop (python -m ultra_lavira_piper.calib.estop) or Ctrl-C"])
        if not confirm(msg, a.yes):
            raise SystemExit("aborted, nothing moved")
        arms[a.arm].enable()   # target = measured q, then enable + CAN command mode
        print(f"[arms] {a.arm}: CONTROL (motors enabled), speed {cell_speed(cell)} %", flush=True)
        for i, q in enumerate(views):
            try:
                move_slow(arms[a.arm], q, spec, sl, other_q=arms[oth].read_q() if oth else None, vmax=vmax)
            except StopRequested as e:
                raise SystemExit(f"STOPPED: {e}")
            except RuntimeError as e:
                print(f"view {i}: not moved / not reached ({e}), skipped")
                continue
            s = None
            for _ in range(5):
                s = grab(cams, arms, a.still)
                if s is not None:
                    break
            if s is None:
                print(f"view {i}: arm not still, skipped")
                continue
            save(s, {"view": i, "moved_arm": a.arm})
        return

    import cv2
    print("SPACE/ENTER = save (arm must be still), q = quit")
    while True:
        if a.headless:
            if input("ENTER to capture, q+ENTER to quit: ").strip() == "q":
                break
            s = grab(cams, arms, a.still)
        else:
            s = grab(cams, arms, 1e9)    # live preview; stillness is re-checked on save
            cv2.imshow("capture", preview(board, s, cams))
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key != ord(" "):
                continue
            s = grab(cams, arms, a.still)
        if s is None:
            print("arm moved during capture - hold still and retry")
            continue
        save(s, {})


if __name__ == "__main__":
    main()
