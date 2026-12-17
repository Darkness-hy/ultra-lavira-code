"""Scripted primitive (no policy): lift a glass test tube vertically out of its rack and simulate pouring it into a
beaker with ONE Piper arm + Pika. The frozen policy cannot do this (its VA does not see transparent glass, and there is
no pour op), so every pose here comes from the MEASURED scene (head camera, 2026-10-21) and is planned offline.

Motion (one arm; the other arm stays parked, is never commanded, and is part of every arm-arm clearance check):
  to_park     start -> PARK_DEG (skipped when already there)
  open        Pika open (90 mm), width feedback >= OPEN_MIN_W
  above_pre   joint move to the pre-grasp pose raised by PRE_UP (fingers horizontal, camera up, approach pitch below)
  down_pre    straight down to the pre-grasp: TCP PRE_BACK behind the grasp point along the approach axis
  approach    straight line along the approach axis to the grasp point (the tube passes between the open fingers)
  close       Pika SLOW close (grip_close_slow: ramp, contact from the width feedback, small squeeze, --grip-current
              A, never a single open -> 0 step): HOLDING only if the measured width is in [HOLD_W_LO, HOLD_W_HI]
              (24 mm tube -> ~24 mm), else the script STOPS (arm holds the grasp pose, gripper keeps its command)
  lift        straight up by --lift (tube stays vertical; Cartesian 1 cm waypoints, <= --vlin m/s); holding re-checked
  transit     joint move lift-top -> pour-high (tube upright: lean <= LEAN_MAX_DEG on every sample)
  pretilt     J6 ONLY at pour-high until the tube axis is --pre-axis-deg (75) from vertical: the mouth is still 5.2 cm
              ABOVE the tube bottom (no flow). The J6 axis IS the approach axis (virtual x) and passes through the
              TCP = the grasp point on the tube axis, so the roll swings the tube about the approach axis in the plane
              perpendicular to it while the grasp point stays fixed (checked numerically: TCP drift ~0)
  descend     straight down (pretilted tube, Cartesian) to the pour pose TCP; mouth stays >= DRY_MIN above the bottom
  pour        J6 ONLY the rest of --tilt-deg (~29 deg) at the pour pose: the mouth crosses below the bottom HERE, with
              the lowest lip ~3.4 cm above the rim (flow start, checked <= --mouth-clear + FLOW_LIP_SLACK) and ends
              --mouth-clear above the rim, mouth centre over the beaker centre (+- MOUTH_XY_TOL); hold --hold s.
              (Review 2026-10-21: the former single tilt at pour-high started the flow 17.5 cm above the rim, and
              pour-high cannot simply be lowered: body / rack / held-tube checks fail -> split tilt.)
  unpour / ascend / untilt / back   reverse: J6 back to the pretilt, up, J6 upright, joint move back to EXACTLY the
              lift-top joint configuration (repeatability, not absolute accuracy, puts the tube back over its hole)
  lower       the lift's joint path reversed (same waypoints)
  release     Pika open, width feedback >= OPEN_MIN_W
  retreat / up_pre / park   the approach / descent reversed, then PARK_DEG

Why the approach is pitched 10 deg (grasp AND pour), from offline DLS reach scans 2026-10-21 (measured cell):
  the Piper wrist centre sits 0.2725 m behind the TCP (J5 -> flange 0.091 + tcp_offset 0.1815) and J5 is +-70 deg
  (65 usable with the 5 deg safety band). A HORIZONTAL tool at tube / beaker height (TCP 0.12-0.17 m above the base)
  close to a base puts the wrist near the shoulder axis: the forearm must point 60-80 deg down and J5 cannot bring the
  tool back to horizontal.
  * left arm, tube 0.52 m away: horizontal side grasp has NO IK inside the margins at any grasp height in [0.915,
    0.947] (0.947 = rim - 3 cm puts J5 ON its margin at the grasp, the 8-10 cm pre-grasp is unreachable)
  * right arm, tube 0.63 m away: horizontal grasp only at 0.947 with 3.8 deg (9 cm pre-grasp) / 5.0 deg (8 cm) joint
    margin; the beaker is 0.44 m from its base -> horizontal pour only with the TCP >= ~1.0 (mouth 10+ cm over the rim)
  * pitching the approach axis DOWN about the horizontal finger axis y_v raises the wrist: 10 deg gives the left arm
    15 deg and the right arm 23 deg of margin at the grasp. The fingers still close HORIZONTALLY and the vertical tube
    still lies in the pad plane (the pads are normal to y_v; x_v and z_v span the pad plane), so the pads keep their
    full line contact; the tube axis in the gripper frame (u_local) is 80 deg from the approach axis instead of 90.
  Grasp pitch candidates GRASP_PITCHES_DEG = (0, 10, 20): 0 (strictly horizontal, the task's wording) wins whenever it
  has >= PREF_MARGIN on every joint; --grasp-pitch-deg 0 forces it: then NO arm passes (left: no grasp IK; right:
  no pre-grasp IK at the default grasp height; with --grasp-below-top 0.03 no pour candidate has IK for the descent).
  The pour pitch beta (POUR_BETAS_DEG) is ranked by the tube lean |beta - grasp pitch| so the tube stays upright in
  transit (beta = grasp pitch -> 0 lean). The J6 tilt then turns the tube about the
  (10 deg inclined) approach axis: 105 deg of J6 -> the tube axis ends 102.8 deg from vertical.
  Result (measured scene, --plan): BOTH arms PASS; LEFT is chosen (min joint margin away from park 15.5 deg incl. J5;
  the right arm's pour pose has J5 only 1.8 deg inside its safety margin).

Checks on EVERY interpolated sample (capture.plan_slow samples at 100 Hz, i.e. what move_slow streams):
  * safety.SafetyLayer.filter via capture.plan_slow (joint margins incl. J5, per-tick dq, TCP / fingertip / Pika body
    vs table, workspace box, arm-arm capsules with the other arm at its measured / parked q)
  * rack box (x, y from the measured centre / size, z table .. rack top) vs the 31 Pika vlink6 collision spheres
    (assets/piper_pika/curobo.yml, the same set safety.py uses, incl. its calibrated-tip x shift) + the OPEN finger
    copies (finger spheres moved to y +-(45 + 12) mm while the gripper is open) + the arm link capsules: >= CLR_RACK
  * beaker (solid cylinder table .. rim, rim diameter) vs the same spheres / capsules: >= CLR_BEAKER
  * standing tube (before the grasp / after the release; cylinder 24 mm x 200 mm) vs the Pika spheres: >= CLR_TUBE;
    while the fingers straddle it (approach / close / retreat) the finger spheres are excluded (they are meant to be
    around it; the approach line is the tube axis by construction)
  * held tube (24 mm x 200 mm cylinder rigidly at the grasp point, axis = the world vertical at the grasp expressed in
    the virtual link6 frame) vs table / beaker / rack: >= CLR_HELD, while it is out of the hole; inside the hole
    (lift / lower) the axis must stay vertical (tilt <= INRACK_TILT_DEG) and on the hole axis (xy <= INRACK_XY_TOL);
    upright transits (transit / back): lean from vertical <= LEAN_MAX_DEG (liquid)
  * Pika body vs table (safety.body_clearance, with its tip slack) >= CLR_BODY_TABLE
  * pour pose (FK of the planned q, not the construction): mouth xy, lip height above the rim, mouth below the bottom
  * no flow outside the pour: mouth >= DRY_MIN above the tube bottom on every carrying sample except pour / unpour;
    flow start (first pour sample with the mouth below the bottom): lip <= mouth_clear + FLOW_LIP_SLACK, xy <= FLOW_XY_TOL
Velocity caps: joint moves <= 0.15 rad/s (max-norm), J6 tilt <= 0.3 rad/s, Cartesian segments (approach / lift /
lower / descend / retreat) <= 0.02 m/s TCP speed (the per-pair vmax is scaled down so the TCP never exceeds --vlin).

--plan (default, offline, no hardware): prints the segment table for --arm (auto = both, best one chosen).
--real: robot PC only. Opens ONLY the chosen arm with control (enabled after the first typed "yes") + its Pika; the
other arm is opened READ-ONLY for the clearance check (hw_arm.open_one; --ignore-other only if it is not connected).
Re-plans from the MEASURED start / other-arm q, refuses on any FAIL (nothing enabled). Then, before the arm is
enabled: the Pika is opened from cell grippers.<arm>.port ONLY (the unverified real_env.DEFAULT_PIKA_PORT fallback is
refused), width feedback is required, and the operator identifies it (+-5 mm and back, typed yes that the chosen
arm's gripper moved). Then segment by segment, each after a printed description and a typed "yes"
(calib.capture.confirm); the stop file is re-checked right after every yes. The arm is enabled after the first yes.
Each motion segment: all its plan_slow samples from the measured start (SafetyLayer on every sample, = what
capture.move_slow checks) + the extra checks above, then ONE continuous stream (stream_path: stop file polled every
step, one 1 s settle, one reached check) - no stop-and-go between Cartesian waypoints. Gripper commands poll the stop
file too (on a stop the gripper is commanded to its measured width). Soft stop: /tmp/piper_stop (python -m
ultra_lavira_piper.calib.estop), Ctrl-C, SIGHUP, SIGTERM -> the arm HOLDS its last target (motors on), the gripper keeps
its last command, the script exits. Never resumes on its own. Any other error (serial port, ...) is reported the same
way (hold state + port closed).

usage (<repo-root>):
  PYTHONDONTWRITEBYTECODE=1 python3 -m ultra_lavira_piper.tools.pour_tube --plan [--arm auto|left|right]
      [--ik cpu|gpu|auto]   (opt-in GPU IK, tools/gpu_ik.py: the checks stay the CPU ones; default cpu)
  python -m ultra_lavira_piper.tools.pour_tube --real --cell config/cell.json [--arm right]
      [--tube-xy -0.110,0.028 | --tube-xy=-0.110,0.028] [--tube-top-z 0.977] [--beaker-xy 0.184,-0.025] [--beaker-rim-z 0.845] [--tilt-deg 105]
Without a cell.json (Mac) the spec is SPECS[--spec] with the measured cell geometry below (bases / yaw / tcp_offset);
on the robot --cell applies the calibrated cell exactly like hw_arm (capture.safety_for).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from dataclasses import dataclass, field, replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PIPER = os.path.dirname(HERE)
D, R_ = np.degrees, np.radians
ARMS = ("left", "right")
PARK_DEG = [0.0, 6.0, -6.0, 0.0, 20.0, 0.0]        # both arms' parked pose (nominal parked pose)

# ---------------------------------------------------------------------------------------------- measured scene
# env / world frame, metres, head camera 2026-10-21 (main session). Tube: vertical in a rack hole, top rim 0.977,
# outer diameter ~24 mm, length ~200 mm (bottom ~0.777 on the rack base), 0.122 above the rack top.
TUBE_XY, TUBE_TOP_Z, TUBE_LEN, TUBE_D = (-0.110, 0.028), 0.977, 0.200, 0.024
RACK_C, RACK_SIZE, RACK_TOP_Z = (-0.126, 0.016), (0.229, 0.074), 0.855   # box, long axis along world x, height 0.09
BEAKER_XY, BEAKER_RIM_Z, BEAKER_D = (0.184, -0.025), 0.845, 0.057        # glass beaker, height ~0.08
TABLE_Z = 0.766
# measured cell geometry (cell.json, robot only; used when no --cell file exists): calibrated base position + yaw
# (touch_world step 5, 2026-10-20). The 1.08 / 0.71 deg base tilts are not applied (axis not in the summary).
CELL_BASES = {"left": ((-0.3049, -0.45, 0.7795), 88.5), "right": ((0.3049, -0.45, 0.7794), 89.3)}
CELL_TCP_OFFSET = 0.1815

# ---------------------------------------------------------------------------------------------- motion design
GRASP_BELOW_TOP = 0.055     # grasp point (TCP, tube axis) below the tube rim: allowed [0.03, top - (rack top + 0.06)]
GRASP_MIN_BELOW_TOP = 0.03  # fingers (24 mm pads) stay >= 3 cm below the rim
GRASP_MIN_ABOVE_RACK = 0.06  # grasp >= 6 cm above the rack top (fingers + Pika body over the rack)
PRE_BACK = 0.09             # pre-grasp: TCP 9 cm back along the approach axis (fingertips 7.5 cm from the tube axis)
PRE_UP = 0.08               # pre-grasp entered from 8 cm above (the joint move from park never sweeps at tube height)
LIFT = 0.13                 # >= 0.12 and tube bottom >= rack top + 3 cm (0.777 + 0.13 = 0.907 -> 5.2 cm)
LIFT_MIN, LIFT_BOTTOM_CLEAR = 0.12, 0.03
CART_STEP = 0.01            # Cartesian waypoint spacing (joint-linear in between: sub-mm deviation at this spacing)
GRASP_YAW_SPAN_DEG = (0, -5, 5, -10, 10, -15, 15, -20, 20, -25, 25, -30, 30)   # around the base -> tube radial
# grasp approach pitched DOWN about the (horizontal) finger axis: the vertical tube then still lies in the pad plane
# (pads = planes normal to y_v, which contain x_v and z_v), so the pads keep their full line contact. 0 = the
# horizontal side grasp of the task; larger pitches are only used when 0 has < PREF_MARGIN joint margin (reach)
GRASP_PITCHES_DEG = (0, 10, 20)
POUR_BETAS_DEG = (0, 10, 20, 30)                # approach pitch down at the pour, least tube lean first
POUR_YAW_SPAN_DEG = (0, -10, 10, -20, 20, -30, 30, -40, 40)   # around the base -> beaker radial
TILT_DEG = 105.0            # J6 roll; ~100-115: mouth below the bottom, J6 stays inside +-115 (120 - 5 margin)
TILT_RANGE_DEG = (95.0, 115.0)
MOUTH_CLEAR = 0.022         # LOWEST lip point above the beaker rim (2-3 cm; the mouth centre is r * sin(tilt) higher)
MOUTH_CLEAR_RANGE = (0.015, 0.035)
MOUTH_XY_TOL = 0.01
POUR_HIGH_EXTRA = 0.03      # pour-high: upright (pre-tilt) tube bottom >= beaker rim + this before the tilt starts
# split tilt (review 2026-10-21: a full tilt at pour-high starts the flow ~17.5 cm above the rim, and pour-high cannot be
# lowered: body / rack / held-tube checks fail). The tilt is split into
#   pretilt at pour-high: J6 only until the tube axis is PRE_AXIS_DEG from vertical (mouth still ABOVE the bottom by
#           L cos(PRE_AXIS_DEG) = 5.2 cm: no flow), then the Cartesian descent with that tube attitude,
#   pour    at the pour pose: the remaining J6 roll (~28 deg); the mouth crosses below the bottom only here.
# Checked on every sample: mouth >= DRY_MIN above the bottom on every carrying segment except pour / unpour, and the
# lowest lip point at the first wet sample (flow start) <= mouth_clear + FLOW_LIP_SLACK above the rim, mouth centre
# <= FLOW_XY_TOL from the beaker centre (the roll pivots about the TCP: flow starts ~1.2 cm higher than the final lip)
PRE_AXIS_DEG = 75.0
DRY_MIN = 0.03
FLOW_LIP_SLACK, FLOW_XY_TOL = 0.015, 0.015
HOLD_S = 2.0
PREF_MARGIN = R_(3.0)       # candidate ranking: prefer >= 3 deg inside the 5 deg safety margin on every joint
# clearances (m)
CLR_RACK = 0.015            # Pika spheres / arm capsules vs the rack box
CLR_BEAKER = 0.015          # Pika spheres / arm capsules vs the beaker
# PIPER_CLR_BEAKER (m, env: inherited by the forked / spawned check workers): the user relaxed it for ls1b tube 3
# (2026-10-26: the real tube mouth ~8 mm off the plan -> a 15 mm correction leaves 1.39-1.45 cm); never below 1.15 cm
# (the user relaxed the floor 1.2 -> 1.15 cm for the code policy, 2026-10-26)
# the startup notes print in the main process only (a spawned worker re-imports this module: SpawnProcess-N)
MAIN_PROCESS = multiprocessing.current_process().name == "MainProcess"
if os.environ.get("PIPER_CLR_BEAKER"):
    CLR_BEAKER = float(os.environ["PIPER_CLR_BEAKER"])
    if not 0.0115 <= CLR_BEAKER <= 0.015:
        raise SystemExit(f"PIPER_CLR_BEAKER {CLR_BEAKER} outside 0.0115..0.015 m")
    if MAIN_PROCESS:   # A7: once per run, not once per spawned check / fit worker
        print(f"[pour_tube] beaker clearance {CLR_BEAKER * 100:.1f} cm (PIPER_CLR_BEAKER; default 1.5)",
              file=sys.stderr)
CLR_TUBE = 0.015            # standing tube vs Pika spheres (fingers excluded while straddling)
CLR_HELD = 0.02             # held tube vs table / beaker / rack (out of the hole)
CLR_BODY_TABLE = 0.02       # Pika body spheres vs table (safety.body_clearance, tip slack)
INRACK_TILT_DEG, INRACK_XY_TOL = 1.0, 0.003
LEAN_MAX_DEG = 15.0         # upright held tube (lift-top <-> pour-high joint transits): max lean from vertical (liquid)
UPRIGHT_SEGS = ("transit", "back")
# speeds
VMAX_CAP, VTILT_CAP, VLIN_CAP = 0.15, 0.30, 0.02
VMAX, VTILT, VLIN = 0.12, 0.25, 0.015
HZ = 100                    # capture.move_slow streaming rate (plan_slow samples)
# speed classes (user 2026-10-24: "fast where it can be, slow where it must be"): (joint max-norm rad/s, Cartesian TCP
# m/s, ramp s). Named segments get their class's vmax / vlin (pour_bimanual.seg_samples); every other segment keeps
# --vmax / --vlin (near-contact, cooperation, pour / tilt: unchanged). plan_slow clamps a step to 0.8 x the cell's
# max_dq_tick (0.3 deg -> 0.419 rad/s at 100 Hz), so "free" stays inside the existing safety layer. The ramp: every
# stream starts and ends on a linear rate ramp over the checked samples (never faster than planned, same path)
SPEED_CLASSES = {"free": (0.40, 0.05, 0.4), "carry": (0.20, 0.03, 0.6)}
RAMP_S = 0.3                # the ramp of the unclassed segments
SEG_SPEED = {n: "free" for n in ("to_park", "r_to_park", "above_pre", "park", "r_look", "r_above_pre", "r_park",
                                 "l_park", "r_watch", "r_unwatch", "l_up", "up_pre", "r_up")}
SEG_SPEED.update({n: "carry" for n in ("transit", "back", "r_carry", "r_carry_back", "l_give")})
# user 2026-10-28 ("fast where it can be"; the moves with liquid may be faster too): the pretilted tube's straight
# descend / ascend over the beaker, the open grippers' straight down to a pre-grasp (9 / 8 cm behind the object), the
# left's joint move to its handover pre-grasp (12-16 cm back) and the right's lift-off after the handover. Kept at
# --vmax / --vlin: everything in the rack hole or straddling an object, the beaker under / out from under the tube, the
# pour / drain rotations, l_back (the person's hand)
SEG_SPEED.update({n: "carry" for n in ("descend", "ascend", "down_pre", "r_down_pre", "l_above_pre", "r_hup")})
SPEED_MODE = "classes"      # "classic": every segment at --vmax / --vlin (pour_bimanual --classic-speed)
# user 2026-10-28 (Q3, glass), speed classes "by geometry" (pour_bimanual.seg_samples, left arm):
# (a) lift / lower slow (--vmax / --vlin) ONLY while the tube is in its hole: a Cartesian waypoint pair whose LOWER end
#     has the tube bottom below the rack top + HOLE_EXIT_CLEAR keeps --vlin; above it the carry class, blended over
#     HOLE_BLEND of height (one 1 cm pair at the mean: no speed step at the hole exit). pol_r4: the bottom sits 8.0-8.1
#     cm deep, so 9 of the 13 cm stay slow
# (c) a FAR-REACH grasp (grasp TCP >= FAR_REACH_XY from the left J1 axis, xy) lifts its first FAR_SLOW_DZ at FAR_VLIN:
#     pol_r3 / pol_r4 hole 6 (566 mm, J2 109 deg) was the only grasp that ended 14.2 / 14.3 deg tilted in the pads (the
#     others at 501-538 mm: 4.8-9.3 deg); at full reach the Cartesian lift tracks slightly off vertical and the hole
#     wall twists the tube about the finger-closing axis. The lower keeps --vlin in the hole (unchanged)
# (b) untilt (J6 only, the drained tube from its pretilt back to upright) at VTILT_UNTILT = the --vtilt cap: the TCP
#     stays put, the mouth moves <= 1.2 cm/s (pol_r4 pour 3 plan; the carry class moves the whole tube at 3 cm/s). The
#     tube starts with its mouth above its bottom (the pretilt: no flow) and turns mouth UP, so a drop left after the
#     drain + shake runs to the bottom, not out of the mouth: no need for the mouth over the beaker (it has left at
#     r_extract). The bottom end moves 4.2 cm/s (3.5 at --vtilt 0.25 before)
HOLE_SEGS = ("lift", "lower")
HOLE_EXIT_CLEAR, HOLE_BLEND = 0.010, 0.020
FAR_REACH_XY, FAR_SLOW_DZ, FAR_VLIN = 0.555, 0.040, 0.0075
VTILT_UNTILT = VTILT_CAP
SEG_VTILT = {"untilt": VTILT_UNTILT}
SETTLE_MAX, SETTLE_DT, SETTLE_STILL = 1.0, 0.05, 5e-4   # after a stream: until the arm stopped (2 reads < 0.5 mrad
#                                                         apart) within tol, at most the former fixed 1 s


def seg_speed(name):
    """(vmax, vlin) of a named segment's speed class, or None (--vmax / --vlin)"""
    c = SEG_SPEED.get(name) if SPEED_MODE == "classes" else None
    return None if c is None else SPEED_CLASSES[c][:2]


def seg_vtilt(name):
    """J6 rad/s of a named tilt segment's class (SEG_VTILT), or None (--vtilt)"""
    return SEG_VTILT.get(name) if SPEED_MODE == "classes" else None


def hole_speed(name, dz, dz_exit, far, vmax, vlin):
    """(vmax, vlin) of one lift / lower waypoint pair (Q3 a / c): dz = the pair's LOWER TCP height above the grasp,
    dz_exit = where the tube bottom is HOLE_EXIT_CLEAR above the rack top, far = a far-reach grasp, vmax / vlin =
    --vmax / --vlin (in the hole). None: not a hole segment (or SPEED_MODE classic)"""
    if name not in HOLE_SEGS or SPEED_MODE != "classes":
        return None
    if far and name == "lift" and dz < FAR_SLOW_DZ - 1e-9:
        return vmax, min(vlin, FAR_VLIN)
    f = float(np.clip((dz - dz_exit) / HOLE_BLEND, 0.0, 1.0))
    cv, cl = SPEED_CLASSES["carry"][:2]
    return vmax + f * max(0.0, cv - vmax), vlin + f * max(0.0, cl - vlin)


def seg_ramp(name):
    """ramp seconds of a named segment"""
    c = SEG_SPEED.get(name)
    return RAMP_S if c is None else SPEED_CLASSES[c][2]


def ramp_samples(qs, hz=HZ, ramp_s=RAMP_S, with_u=False):
    """the checked samples re-timed with a linear rate ramp at both ends: the sample index advances at most 1 per tick
    (the planned speed), from rest and back to rest within ramp_s; intermediate q interpolate two ADJACENT checked
    samples (the same joint-space line). Returns the q list to send at hz (with_u: (u, q) pairs, u = the fractional
    index into qs)"""
    qs = [np.asarray(q, float) for q in qs]
    n = len(qs) - 1
    if n <= 0 or ramp_s <= 0:
        return [(float(i), q) for i, q in enumerate(qs)] if with_u else qs
    a = 1.0 / max(1.0, ramp_s * hz)   # rate change per tick
    out, u, v = [], 0.0, 0.0
    while u < n - 1e-9:
        v = min(1.0, v + a, max(a, np.sqrt(2.0 * a * (n - u))))
        u = min(float(n), u + v)
        i = min(int(u), n - 1)
        f = u - i
        q = qs[i] * (1.0 - f) + qs[i + 1] * f
        out.append((u, q) if with_u else q)
    return out


def stream_core(arm, qs, name, hz=HZ, tol=0.02, ramp_s=None, stop=None, progress=None):
    """send the ramped samples at hz (the sleep subtracts the send time: the planned rate, never faster), poll the
    stop file (StopRequested) and stop() (a reason string: return it at once, the arm holds its last sent q) every
    sample, then settle until the arm stopped within tol (SETTLE_*). progress(u): called after each send with the
    fractional index into qs already commanded. None = reached; raises when not reached"""
    from ultra_lavira_piper.calib.capture import StopRequested
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    if stop_requested():
        raise StopRequested(f"stop file {STOP_FILE} present - nothing sent")
    t = time.time()
    for u, q in ramp_samples(qs, hz, seg_ramp(name) if ramp_s is None else ramp_s, with_u=True):
        if stop_requested():
            raise StopRequested(f"{name}: stop file seen - arm holds {np.round(q, 3).tolist()}")
        if stop is not None:
            why = stop()
            if why:
                return why
        arm.send_q(q)
        if progress is not None:
            progress(u)
        time.sleep(max(0.0, 1.0 / hz - (time.time() - t)))
        t = time.time()
    goal, prev = np.asarray(qs[-1], float), None
    t_end = time.time() + SETTLE_MAX
    while True:
        time.sleep(SETTLE_DT)
        cur = np.asarray(arm.read_q(), float)
        err = float(np.max(np.abs(cur - goal)))
        if prev is not None and err <= tol and float(np.max(np.abs(cur - prev))) < SETTLE_STILL:
            break
        if time.time() > t_end:
            break
        prev = cur
    if err > tol:
        raise RuntimeError(f"{name}: did not reach the segment end (max joint error {err:.3f} rad)")
    return None
# gripper (Pika, metres of opening)
OPEN_W, OPEN_MIN_W = 0.09, 0.07
HOLD_W_LO, HOLD_W_HI = 0.015, 0.035
# slow close / open (user 2026-10-21: "close the gripper slowly on the glass tube, never a 0 -> 1 step"):
# free fingers ramp at GRIP_FAST_STEP per GRIP_DT down to tube_d + CLOSE_GAP, then GRIP_SLOW_STEP per GRIP_DT; contact
# = the measured width stays > GRIP_CONTACT_LAG above the command on 2 consecutive reads -> final command = contact
# width - --grip-squeeze (gentle position-error squeeze), never below HOLD_W_LO (no contact by then: NOT holding)
GRIP_DT, GRIP_FAST_STEP, GRIP_SLOW_STEP = 0.1, 0.002, 0.0005
GRIP_OPEN_STEP = 0.010      # opening only (100 mm/s, user 2026-10-25: faster where safe): nothing is squeezed; every
#                             close keeps the slow ramps above
GRIP_OPEN_NEAR = 0.0015     # an open is done once the measured width is this close to the target (no 0.8 s floor)
CLOSE_GAP, GRIP_CONTACT_LAG, GRIP_SQUEEZE = 0.012, 0.0025, 0.002
# velocity contact (pour_bimanual beaker only, grip_close_slow stall=True): over the last GRIP_STALL_N slow steps
# the measured width closed < GRIP_STALL_FRAC of the commanded 0.5 mm / step while lagging > GRIP_STALL_LAG
GRIP_STALL_N, GRIP_STALL_FRAC, GRIP_STALL_LAG = 3, 0.4, 0.0012
GRIP_CURRENT_A = 0.8        # Pika current limit for the glass tube (cell default 1.0 A)
def open_min_w(w):
    """the width feedback an open to w (m) must reach: OPEN_MIN_W for the full opening, w - 15 mm for a smaller one"""
    return min(OPEN_MIN_W, w - 0.015)


OPEN_FINGER_Y = OPEN_W / 2 + 0.012   # open finger sphere centres (inner face at the 45 mm half opening)


@dataclass
class Scene:
    tube_xy: tuple = TUBE_XY
    tube_top_z: float = TUBE_TOP_Z
    tube_len: float = TUBE_LEN
    tube_d: float = TUBE_D
    rack_c: tuple = RACK_C
    rack_size: tuple = RACK_SIZE
    rack_top_z: float = RACK_TOP_Z
    rack_yaw_deg: float = 0.0   # long axis from world +x (the rack box is checked in its own frame, see rack_local)
    beaker_xy: tuple = BEAKER_XY
    beaker_rim_z: float = BEAKER_RIM_Z
    beaker_d: float = BEAKER_D
    table_z: float = TABLE_Z
    tube_open_w: float = OPEN_W   # the LEFT Pika's opening around the tube (open / release; its open-finger model)

    def rack_box(self):
        c, s = np.asarray(self.rack_c, float), np.asarray(self.rack_size, float)
        return np.r_[c - s / 2, self.table_z], np.r_[c + s / 2, self.rack_top_z]

    def rack_local(self, P):
        """world points (N, 3) rotated by -rack_yaw about the rack centre: rack_box() is axis-aligned in this frame"""
        P = np.array(P, float, copy=True)
        if abs(self.rack_yaw_deg) < 1e-9:
            return P
        c, t = np.asarray(self.rack_c, float), np.radians(self.rack_yaw_deg)
        d = P[:, :2] - c
        P[:, :2] = c + d @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]).T
        return P


@dataclass
class Opts:
    grasp_below_top: float = GRASP_BELOW_TOP
    lift: float = LIFT
    tilt_deg: float = TILT_DEG
    mouth_clear: float = MOUTH_CLEAR
    hold_s: float = HOLD_S
    pre_axis_deg: float = PRE_AXIS_DEG
    vmax: float = VMAX
    vtilt: float = VTILT
    vlin: float = VLIN
    grasp_pitches_deg: tuple = GRASP_PITCHES_DEG


@dataclass
class Seg:
    """one confirmable segment: joint waypoints (start excluded), how they are driven and what holds during it.
    kind: joint (straight joint interpolation, vmax) | cart (Cartesian waypoints, TCP <= vlin) | tilt (J6 only, vtilt)
    | grip (gripper command, no arm motion) | hold (dwell). tube: standing | held_in_rack | held | none.
    open: gripper open during the segment (open finger spheres). straddle: fingers around the standing tube."""
    name: str
    kind: str
    wps: list
    tube: str
    open: bool
    straddle: bool = False
    grip: float | None = None
    hold_s: float = 0.0
    desc: str = ""


@dataclass
class Plan:
    arm: str
    start: np.ndarray
    segs: list
    info: dict = field(default_factory=dict)


class PlanError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- spec / geometry
def measured_spec(spec_name="piper_riser01"):
    """SPECS[spec_name] with the measured cell geometry (CELL_BASES, CELL_TCP_OFFSET): offline stand-in for
    from_cell(cell.json) when the robot's cell file is not available"""
    from scipy.spatial.transform import Rotation as Ro

    from ultra_lavira_piper.robot_spec import SPECS
    bT = {}
    for a, (xyz, yaw) in CELL_BASES.items():
        T = np.eye(4)
        T[:3, :3] = Ro.from_euler("z", yaw, degrees=True).as_matrix()
        T[:3, 3] = xyz
        bT[a] = T
    s = SPECS[spec_name]
    return replace(s, name=s.name + "+measured", base_T_world=bT, bases={a: bT[a][:3, 3].copy() for a in bT},
                   base_yaw=float(np.mean([R_(y) for _, y in CELL_BASES.values()])), tcp_offset=CELL_TCP_OFFSET)


def load_spec(cell_path, spec_name):
    """(cell or None, spec, SafetyLayer): the robot cell through capture.safety_for (same as hw_arm) if the file
    exists, else the measured stand-in with the default SafetyCfg"""
    from ultra_lavira_piper.safety import SafetyLayer
    if cell_path and os.path.exists(cell_path):
        from ultra_lavira_piper.calib.capture import safety_for
        cell = json.load(open(cell_path))
        spec, sl = safety_for(cell, spec_name)
        return cell, spec, sl
    spec = measured_spec(spec_name)
    return None, spec, SafetyLayer(spec)


def tool_R(psi, beta=0.0, roll=0.0):
    """virtual link6 rotation: approach x_v at world yaw psi pitched DOWN by beta, finger axis y_v horizontal,
    camera / tube axis z_v = x_v x y_v (up for beta 0; leans forward by beta), then a roll about x_v (= +J6)"""
    cb, sb = np.cos(beta), np.sin(beta)
    x = np.array([np.cos(psi) * cb, np.sin(psi) * cb, -sb])
    y = np.array([-np.sin(psi), np.cos(psi), 0.0])
    R = np.c_[x, y, np.cross(x, y)]
    c, s = np.cos(roll), np.sin(roll)
    return R @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def box_dist(P, lo, hi):
    """signed distance of points (N, 3) to an axis-aligned box (negative inside)"""
    d = np.maximum(lo - P, P - hi)
    out = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    return np.where(np.all(d <= 0, axis=1), d.max(axis=1), out)


def cyl_dist(P, c_xy, r, z0, z1):
    """signed distance of points (N, 3) to a solid vertical cylinder (axis c_xy, radius r, z0..z1)"""
    dr = np.linalg.norm(P[:, :2] - np.asarray(c_xy, float), axis=1) - r
    dz = np.maximum(z0 - P[:, 2], P[:, 2] - z1)
    d = np.c_[dr, dz]
    out = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    return np.where(np.all(d <= 0, axis=1), d.max(axis=1), out)


class Geo:
    """per-arm geometry on top of the SafetyLayer: Pika spheres (world), arm link sample points, tube models"""

    def __init__(self, sl, scene, arm):
        self.sl, self.sc, self.arm, self.chain = sl, scene, arm, sl.chain
        if sl.body_c is None:
            raise PlanError("Pika body spheres unavailable (spec gripper != pika or curobo.yml missing): the rack / "
                            "beaker / tube checks need them")
        self.C, self.r = sl.body_c, sl.body_r                      # (N, 4) homogeneous vlink6 (tip-shifted), (N,)
        self.fing = self.r < 0.015                                 # the 10 finger spheres (r 0.012)
        Co = self.C[self.fing].copy()                              # open-finger copies at y +-OPEN_FINGER_Y
        wo = getattr(scene, "tube_open_w", OPEN_W) if arm == "left" else OPEN_W   # (the tube arm may open less)
        Co[:, 1] = np.sign(Co[:, 1]) * (OPEN_FINGER_Y - (OPEN_W - wo) / 2)
        self.C_open, self.r_open = Co, self.r[self.fing]
        self.box = scene.rack_box()
        self.lo = np.asarray(sl.spec.q_lo, float) + sl.cfg.joint_margin
        self.hi = np.asarray(sl.spec.q_hi, float) - sl.cfg.joint_margin
        self.u_n = np.linspace(0.0, 1.0, 13)                       # arm capsule samples (<= 2.4 cm spacing)
        self.t_n = np.linspace(0.0, 1.0, 21)                       # tube axis samples (1 cm spacing)
        self.u_local = np.array([0.0, 0.0, 1.0])                   # set per plan (grasp pitch)

    def tcp_R(self, q):
        T = self.chain.fk(self.arm, q)
        return T, T[:3, 3] + T[:3, 0] * self.sl.spec.tcp_offset

    def spheres(self, T, open_):
        """(world centres (N, 3), radii, finger mask) incl. the open-finger copies when open_"""
        P, r, f = (self.C @ T.T)[:, :3], self.r, self.fing
        if open_:
            P = np.r_[P, (self.C_open @ T.T)[:, :3]]
            r = np.r_[r, self.r_open]
            f = np.r_[f, np.ones(len(self.r_open), bool)]
        return P, r, f

    def arm_pts(self, q):
        """arm link capsules (joint origins -> virtual link6 origin) sampled: (points (M, 3), radius)"""
        caps = self.sl.tool_points(self.arm, q)[0][:len(self.sl.spec.joints)]   # the arm links only
        P = np.concatenate([a + (b - a) * self.u_n[:, None] for a, b, _ in caps])
        return P, self.sl.cfg.link_radius

    def held_tube(self, T, tcp, d_top):
        """held tube axis samples (21, 3) from bottom to mouth, axis u (world; = T u_local, u_local = the vertical tube
        axis in the virtual link6 frame at the grasp: virtual z for a horizontal grasp), mouth, bottom"""
        u = T[:3, :3] @ self.u_local
        bot, mouth = tcp - (self.sc.tube_len - d_top) * u, tcp + d_top * u
        return bot + (mouth - bot) * self.t_n[:, None], u, mouth, bot


# ---------------------------------------------------------------------------------------------- per-sample metrics
MIN_KEYS = ("margin", "margin_work", "j5", "table_tcp", "body_table", "rack", "beaker", "tube_grip", "held_table",
            "held_beaker", "held_rack", "arm_arm", "dry")   # merged as minima; inrack_xy / inrack_tilt / lean as maxima
WET_SEGS = ("pour", "unpour")   # the only segments where the mouth may go below the tube bottom


def sample_metrics(g, q, seg, d_top, other):
    """clearances / margins of one sample (dict, metres / rad). other = (name, q) of the parked arm or None"""
    sc, q = g.sc, np.asarray(q, float)
    T, tcp = g.tcp_R(q)
    mar = np.minimum(q - g.lo, g.hi - q)
    m = {"margin": float(mar.min()), "j5": float(mar[4]), "table_tcp": float(tcp[2] - sc.table_z),
         "body_table": g.sl.body_clearance(g.arm, q, T)}
    P, r, f = g.spheres(T, seg.open)
    Pa, ra = g.arm_pts(q)
    lo, hi = g.box
    rb = sc.beaker_d / 2
    m["rack"] = float(min((box_dist(sc.rack_local(P), lo, hi) - r).min(),
                          (box_dist(sc.rack_local(Pa), lo, hi) - ra).min()))
    m["beaker"] = float(min((cyl_dist(P, sc.beaker_xy, rb, sc.table_z, sc.beaker_rim_z) - r).min(),
                            (cyl_dist(Pa, sc.beaker_xy, rb, sc.table_z, sc.beaker_rim_z) - ra).min()))
    rt = sc.tube_d / 2
    if seg.tube == "standing":
        keep = ~f if seg.straddle else np.ones(len(r), bool)
        m["tube_grip"] = float((cyl_dist(P[keep], sc.tube_xy, rt, sc.tube_top_z - sc.tube_len, sc.tube_top_z)
                                - r[keep]).min())
    elif seg.tube in ("held", "held_in_rack"):
        pts, u, mouth, bot = g.held_tube(T, tcp, d_top)
        m["dry"] = float(mouth[2] - bot[2])          # > 0: mouth above the bottom (no flow)
        if seg.tube == "held":
            m["held_table"] = float((pts[:, 2] - rt).min() - sc.table_z)
            m["held_beaker"] = float((cyl_dist(pts, sc.beaker_xy, rb, sc.table_z, sc.beaker_rim_z) - rt).min())
            m["held_rack"] = float((box_dist(sc.rack_local(pts), lo, hi) - rt).min())
            m["lean"] = float(np.arccos(np.clip(u[2], -1.0, 1.0)))
        else:   # inside the hole: stays on the hole axis, vertical
            m["inrack_xy"] = float(np.linalg.norm(tcp[:2] - np.asarray(sc.tube_xy, float)))
            m["inrack_tilt"] = float(np.arccos(np.clip(u[2], -1.0, 1.0)))
    if other is not None:
        m["arm_arm"] = g.sl.arm_clear({g.arm: q, other[0]: np.asarray(other[1], float)})
    return m


def merge(acc, m):
    for k, v in m.items():
        if k in MIN_KEYS:
            acc[k] = min(acc.get(k, np.inf), v)
        else:
            acc[k] = max(acc.get(k, -np.inf), v)
    return acc


def violations(m, seg=None):
    """list of human-readable threshold violations of a merged metric dict"""
    bad = []
    lim = {"rack": CLR_RACK, "beaker": CLR_BEAKER, "tube_grip": CLR_TUBE, "held_table": CLR_HELD,
           "held_beaker": CLR_HELD, "held_rack": CLR_HELD, "body_table": CLR_BODY_TABLE, "margin": 0.0, "j5": 0.0}
    for k, v in lim.items():
        if k in m and m[k] < v - 1e-9:
            f, u = (D(1), "deg") if k in ("margin", "j5") else (100, "cm")
            bad.append(f"{k} {m[k] * f:.2f}{u} < {v * f:.1f}")
    if m.get("inrack_xy", 0.0) > INRACK_XY_TOL:
        bad.append(f"in-rack axis offset {m['inrack_xy'] * 1000:.1f} mm > {INRACK_XY_TOL * 1000:.0f}")
    if D(m.get("inrack_tilt", 0.0)) > INRACK_TILT_DEG:
        bad.append(f"in-rack tilt {D(m['inrack_tilt']):.2f} deg > {INRACK_TILT_DEG}")
    if seg is not None and seg.name not in WET_SEGS and m.get("dry", np.inf) < DRY_MIN - 1e-9:
        bad.append(f"mouth only {m['dry'] * 100:.1f} cm above the tube bottom (< {DRY_MIN * 100:.0f}: liquid flows) "
                   f"during {seg.name}")
    if seg is not None and seg.name in UPRIGHT_SEGS and D(m.get("lean", 0.0)) > LEAN_MAX_DEG:
        bad.append(f"held tube leans {D(m['lean']):.1f} deg > {LEAN_MAX_DEG} during {seg.name}")
    return bad


# ---------------------------------------------------------------------------------------------- planner
class Planner:
    def __init__(self, sl, scene, arm, opts=None, other_q=None, start=None, gik=None):
        """gik: tools/gpu_ik.GpuIK (--ik gpu: batched cuRobo IK, every solution re-verified on the CPU) or None (CPU
        DLS, the default). Only the IK changes; every check stays the CPU one"""
        self.sl, self.sc, self.arm, self.o, self.gik = sl, scene, arm, opts or Opts(), gik
        self.g = Geo(sl, scene, arm)
        self.chain, self.spec = sl.chain, sl.spec
        self.other = ("right" if arm == "left" else "left",
                      np.asarray(other_q if other_q is not None else R_(PARK_DEG), float))
        self.park = R_(PARK_DEG)
        self.start = np.asarray(start if start is not None else self.park, float)
        self.rng = np.random.default_rng(0)

    # --------------------------------------------------------- IK
    def T_of(self, G, R):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.asarray(G, float) - R[:, 0] * self.spec.tcp_offset
        return T

    def ik(self, G, R, seeds, continuity=False):
        """q inside the safety joint margins reaching TCP G with rotation R (Chain.ik DLS, spec.ik_margin = 5 deg),
        or None. continuity: the solution from seeds[0] if it converges (Cartesian lines); else the converged
        solution with the largest min joint margin over seeds + canonical + 6 fixed-rng random starts"""
        if self.gik is not None:   # GPU: one call, seeded with seeds[0]; closest to it (continuity) or max margin
            q, ok = self.gik.solve_tcp(self.arm, [G], [R], seeds[0] if len(seeds) else self.park,
                                       "seed" if continuity else "margin")
            return q[0] if ok[0] else None
        T = self.T_of(G, R)
        lo, hi = self.g.lo, self.g.hi
        sols = []   # up to 3 converged solutions are compared (the DLS from more starts rarely finds a better branch)
        starts = list(seeds) + self.chain.canonical_seeds() + [self.rng.uniform(lo, hi) for _ in range(6)]
        for i, s0 in enumerate(starts):
            q, ok, _, _ = self.chain.ik(self.arm, T, s0, seeds=1)
            if not ok or self.sl.margin_violations(self.arm, q):
                continue
            if continuity and i == 0:
                return q
            sols.append(q)
            if continuity and i < len(seeds):
                return q
            if len(sols) >= 3:
                break
        if not sols:
            return None
        return max(sols, key=lambda s: float(np.minimum(s - lo, hi - s).min()))

    def cart(self, q0, G0, G1, R, what):
        """Cartesian straight line G0 -> G1 at fixed R: IK every CART_STEP seeded from the previous waypoint;
        refuses a branch jump (> 0.15 rad between neighbours)"""
        G0, G1 = np.asarray(G0, float), np.asarray(G1, float)
        n = max(1, int(np.ceil(np.linalg.norm(G1 - G0) / CART_STEP)))
        return self.line(q0, [G0 + (G1 - G0) * i / n for i in range(1, n + 1)], [R] * n, what)

    def line(self, q0, Gs, Rs, what):
        """joint path through the TCP waypoints Gs / rotations Rs (start q0 excluded), no branch jump (> 0.15 rad
        between neighbours). CPU: IK seeded from the previous waypoint; GPU: all waypoints in one batch seeded with q0,
        broken links re-solved sequentially (gpu_ik.GpuIK.line); continuity checked here for both"""
        qs, q = [], np.asarray(q0, float)
        if self.gik is not None:
            Q, bad_i, why = self.gik.line(self.arm, q, np.asarray(Gs, float), np.asarray(Rs, float))
            stop = len(Gs) if bad_i is None else bad_i
            for i in range(stop):   # the same continuity rule as the CPU path below
                if np.max(np.abs(Q[i] - q)) > 0.15:
                    stop = i
                    break
                qs.append(Q[i])
                q = Q[i]
            if stop == len(Gs):
                return qs
            G = np.asarray(Gs[stop], float)
            if bad_i == stop and why == "no IK":
                raise PlanError(f"{what}: no IK inside the joint margins at TCP {np.round(G, 3).tolist()}")
            raise PlanError(f"{what}: IK branch jump {D(np.max(np.abs(Q[stop] - q))):.1f} deg at "
                            f"{np.round(G, 3).tolist()}")
        for G, R in zip(Gs, Rs):
            q2 = self.ik(G, R, [q], continuity=True)
            if q2 is None:
                raise PlanError(f"{what}: no IK inside the joint margins at TCP {np.round(G, 3).tolist()}")
            if np.max(np.abs(q2 - q)) > 0.15:
                raise PlanError(f"{what}: IK branch jump {D(np.max(np.abs(q2 - q))):.1f} deg at "
                                f"{np.round(G, 3).tolist()}")
            qs.append(q2)
            q = q2
        return qs

    def margin_of(self, qs):
        return float(min(np.minimum(q - self.g.lo, self.g.hi - q).min() for q in qs))

    # --------------------------------------------------------- candidates
    def validate(self):
        o, sc = self.o, self.sc
        hi_d = sc.tube_top_z - (sc.rack_top_z + GRASP_MIN_ABOVE_RACK)
        if not GRASP_MIN_BELOW_TOP - 1e-9 <= o.grasp_below_top <= hi_d + 1e-9:
            raise PlanError(f"grasp {o.grasp_below_top * 100:.1f} cm below the rim outside "
                            f"[{GRASP_MIN_BELOW_TOP * 100:.1f}, {hi_d * 100:.1f}] cm (>= 3 cm below the rim, >= 6 cm "
                            f"above the rack top)")
        bottom = sc.tube_top_z - sc.tube_len
        if o.lift < LIFT_MIN - 1e-9 or bottom + o.lift < sc.rack_top_z + LIFT_BOTTOM_CLEAR - 1e-9:
            raise PlanError(f"lift {o.lift:.3f}: needs >= {LIFT_MIN} and tube bottom >= rack top + "
                            f"{LIFT_BOTTOM_CLEAR} ({sc.rack_top_z + LIFT_BOTTOM_CLEAR - bottom:.3f})")
        if not TILT_RANGE_DEG[0] <= o.tilt_deg <= TILT_RANGE_DEG[1]:
            raise PlanError(f"tilt {o.tilt_deg} deg outside {TILT_RANGE_DEG} (mouth below the bottom, J6 range)")
        pre_max = D(np.arccos(DRY_MIN / sc.tube_len))   # mouth >= DRY_MIN above the bottom at the pretilt (81.4)
        if not 30.0 <= o.pre_axis_deg <= pre_max:
            raise PlanError(f"pretilt axis {o.pre_axis_deg} deg outside [30, {pre_max:.1f}] (no flow before the pour)")
        if not MOUTH_CLEAR_RANGE[0] <= o.mouth_clear <= MOUTH_CLEAR_RANGE[1]:
            raise PlanError(f"mouth clearance {o.mouth_clear} outside {MOUTH_CLEAR_RANGE}")
        if o.vmax > VMAX_CAP or o.vtilt > VTILT_CAP or o.vlin > VLIN_CAP or min(o.vmax, o.vtilt, o.vlin) <= 0:
            raise PlanError(f"speeds: vmax <= {VMAX_CAP} rad/s, vtilt <= {VTILT_CAP} rad/s, vlin <= {VLIN_CAP} m/s")

    def grasp_candidates(self):
        """[(rank key, psi, pitch, {pre_up, pre, grasp, lift_top: q})] for (approach pitch, yaw): key poses
        IK-feasible inside the margins and statically clear (rack / tube / table). Ranked: >= PREF_MARGIN first, then
        the smallest pitch (horizontal preferred), then the largest min joint margin"""
        sc, o = self.sc, self.o
        G = np.r_[sc.tube_xy, sc.tube_top_z - o.grasp_below_top]
        base = self.chain.base_T(self.arm)[:3, 3]
        radial = np.arctan2(G[1] - base[1], G[0] - base[0])
        out, why = [], []
        for pdeg in o.grasp_pitches_deg:
            for dd in GRASP_YAW_SPAN_DEG:
                psi = radial + R_(dd)
                R = tool_R(psi, R_(pdeg))
                a = R[:, 0]
                self.g.u_local = R.T @ [0.0, 0.0, 1.0]   # the vertical tube in this grasp's vlink6 frame
                keys = {"grasp": G, "pre": G - PRE_BACK * a, "pre_up": G - PRE_BACK * a + [0, 0, PRE_UP],
                        "lift_top": G + [0, 0, o.lift]}
                qs, seed, tag = {}, self.park, f"pitch {pdeg:g} yaw {D(psi):.0f}"
                for k in ("pre_up", "pre", "grasp", "lift_top"):
                    q = self.ik(keys[k], R, [seed])
                    if q is None:
                        why.append(f"{tag}: no IK at {k}")
                        break
                    qs[k], seed = q, q
                else:
                    chk = [(qs["pre_up"], Seg("k", "joint", [], "standing", True)),
                           (qs["pre"], Seg("k", "joint", [], "standing", True)),
                           (qs["grasp"], Seg("k", "joint", [], "standing", True, straddle=True)),
                           (qs["lift_top"], Seg("k", "joint", [], "held", False))]
                    bad = [violations(sample_metrics(self.g, q, s, o.grasp_below_top, self.other)) for q, s in chk]
                    if any(bad):
                        why.append(f"{tag}: {sum(bad, [])[:2]}")
                        continue
                    mg = self.margin_of(qs.values())
                    out.append(((0 if mg >= PREF_MARGIN else 1, pdeg, -mg), psi, R_(pdeg), qs))
        out.sort(key=lambda c: c[0])
        return out, why

    def pre_roll(self, psi, beta, sgn):
        """J6 pretilt (rad, >= 0): the largest roll <= tilt (0.5 deg grid) with the tube axis <= pre_axis_deg from
        vertical (mouth above the bottom: no flow during the descent)"""
        lim = np.cos(R_(self.o.pre_axis_deg)) - 1e-9
        best = 0.0
        for r in np.arange(0.0, self.o.tilt_deg + 1e-9, 0.5):
            if (tool_R(psi, beta, sgn * R_(r)) @ self.g.u_local)[2] >= lim:
                best = R_(r)
        return best

    def pour_candidates(self, q_lift):
        """[(rank key, info)] for (beta, psi, sign): pour-high (upright tube) -> J6 pretilt (tube axis pre_axis_deg
        from vertical, mouth still above the bottom) -> Cartesian descent at that attitude -> J6 pour roll (the rest of
        --tilt-deg) at the pour pose. Mouth target (after the full roll): beaker centre xy, lowest lip point
        mouth_clear above the rim. The pour roll pivots about the TCP, so the TCP of the pour pose is fixed by the
        FULL-tilt geometry and the descent ends there"""
        sc, o = self.sc, self.o
        d, L, rt = o.grasp_below_top, sc.tube_len, sc.tube_d / 2
        th = R_(o.tilt_deg)
        base = self.chain.base_T(self.arm)[:3, 3]
        radial = np.arctan2(sc.beaker_xy[1] - base[1], sc.beaker_xy[0] - base[0])
        out, why = [], []
        for bdeg in POUR_BETAS_DEG:   # ranked by the tube lean |beta - grasp pitch| (0 = upright tube in transit)
            beta = R_(bdeg)
            for dd in POUR_YAW_SPAN_DEG:
                psi = radial + R_(dd)
                for sgn in (1, -1):
                    Rp, Rt = tool_R(psi, beta), tool_R(psi, beta, sgn * th)
                    thp = self.pre_roll(psi, beta, sgn)
                    Rq = tool_R(psi, beta, sgn * thp)
                    u, up = Rt @ self.g.u_local, Rp @ self.g.u_local     # tube axis tilted / upright (world)
                    M = np.r_[sc.beaker_xy, sc.beaker_rim_z + o.mouth_clear + rt * np.sqrt(max(0.0, 1 - u[2] ** 2))]
                    Gp = M - d * u
                    zh = sc.beaker_rim_z + POUR_HIGH_EXTRA + (L - d) * up[2] + rt * np.sqrt(max(0.0, 1 - up[2] ** 2))
                    Gh = np.r_[Gp[:2], max(Gp[2] + 0.02, zh)]
                    tag = f"beta {bdeg} yaw {D(psi):.0f} sign {sgn:+d}"
                    if thp < R_(30.0):
                        why.append(f"{tag}: pretilt only {D(thp):.1f} deg (tube axis > {o.pre_axis_deg} deg already)")
                        continue
                    qh = self.ik(Gh, Rp, [q_lift])
                    if qh is None:
                        why.append(f"{tag}: no IK at pour-high")
                        continue
                    qt = qh.copy()
                    qt[5] += sgn * thp
                    if self.sl.margin_violations(self.arm, qt):
                        why.append(f"{tag}: J6 {D(qt[5]):.0f} deg outside the margin after the pretilt")
                        continue
                    T = self.chain.fk(self.arm, qt)
                    if np.linalg.norm(T[:3, 3] + T[:3, 0] * self.spec.tcp_offset - Gh) > 1e-3 or \
                            np.linalg.norm(T[:3, :3] - Rq) > 1e-2 or u[2] >= 0:
                        why.append(f"{tag}: J6 roll does not reproduce the planned pretilt (TCP / axis mismatch)")
                        continue
                    try:
                        qd = self.cart(qt, Gh, Gp, Rq, "descend")
                    except PlanError as e:
                        why.append(f"{tag}: {e}")
                        continue
                    qp = qd[-1].copy()
                    qp[5] += sgn * (th - thp)
                    if self.sl.margin_violations(self.arm, qp):
                        why.append(f"{tag}: J6 {D(qp[5]):.0f} deg outside the margin at the pour")
                        continue
                    T = self.chain.fk(self.arm, qp)
                    if np.linalg.norm(T[:3, 3] + T[:3, 0] * self.spec.tcp_offset - Gp) > 2e-3 or \
                            np.linalg.norm(T[:3, :3] - Rt) > 1e-2:
                        why.append(f"{tag}: pour roll does not reproduce the planned tilt (TCP / axis mismatch)")
                        continue
                    held = Seg("k", "joint", [], "held", False)
                    bad = sum([violations(sample_metrics(self.g, q, held, d, self.other))
                               for q in (qh, qt, qd[-1], qp)], [])
                    if bad:
                        why.append(f"{tag}: {bad[:2]}")
                        continue
                    mg = self.margin_of([qh, qt, qp] + qd)
                    info = {"beta": beta, "psi": psi, "sign": sgn, "G_high": Gh, "G_pour": Gp, "mouth": M,
                            "pre_roll": thp, "q_high": qh, "q_tilt": qt, "descend": qd, "q_pour": qp, "margin": mg}
                    out.append(((0 if mg >= PREF_MARGIN else 1, abs(bdeg - D(self.grasp_pitch)), -mg), info))
        out.sort(key=lambda c: c[0])
        return out, why

    # --------------------------------------------------------- segments
    def segments(self, gc, pc):
        _, psi, pitch, k = gc
        o, sc = self.o, self.sc
        R = tool_R(psi, pitch)
        a = R[:, 0]
        G = np.r_[sc.tube_xy, sc.tube_top_z - o.grasp_below_top]
        Gpre = G - PRE_BACK * a
        down = self.cart(k["pre_up"], Gpre + [0, 0, PRE_UP], Gpre, R, "down_pre")
        appr = self.cart(down[-1], Gpre, G, R, "approach")
        lift = self.cart(appr[-1], G, G + [0, 0, o.lift], R, "lift")
        q_g, q_lt = appr[-1], lift[-1]
        qh, qt, qd, qp = pc["q_high"], pc["q_tilt"], pc["descend"], pc["q_pour"]
        asc = qd[-2::-1] + [qt]                     # the descent reversed (ends at the tilted pour-high)
        lower = lift[-2::-1] + [q_g]                # the lift's joint path reversed (ends at the grasp q)
        retreat = appr[-2::-1] + [down[-1]]
        up = down[-2::-1] + [k["pre_up"]]
        bdeg, gp, m = D(pc["beta"]), pc["G_pour"], pc["mouth"]
        segs = [
            Seg("to_park", "joint", [self.park] if np.max(np.abs(self.start - self.park)) > R_(0.2) else [],
                "standing", False, desc="start -> park pose (gripper unchanged)"),
            Seg("open", "grip", [], "standing", True, grip=sc.tube_open_w,
                desc=f"Pika open to {sc.tube_open_w * 1000:.0f} mm"),
            Seg("above_pre", "joint", [k["pre_up"]], "standing", True,
                desc=f"joint move to {PRE_UP * 100:.0f} cm above the pre-grasp (approach yaw {D(psi):.1f} deg, pitched "
                     f"down {D(pitch):.0f} deg; fingers horizontal)"),
            Seg("down_pre", "cart", down, "standing", True,
                desc=f"straight down {PRE_UP * 100:.0f} cm to the pre-grasp ({PRE_BACK * 100:.0f} cm behind the tube)"),
            Seg("approach", "cart", appr, "standing", True, straddle=True,
                desc=f"straight {PRE_BACK * 100:.0f} cm along the approach axis: tube between the open fingers, "
                     f"TCP at z {G[2]:.3f} ({o.grasp_below_top * 100:.1f} cm below the rim)"),
            Seg("close", "grip", [], "standing", False, straddle=True, grip=0.0,
                desc=f"Pika SLOW close (to tube+{CLOSE_GAP * 1000:.0f} mm at 20 mm/s, then 5 mm/s until the width "
                     f"feedback shows contact, then contact-{GRIP_SQUEEZE * 1000:.0f} mm, {GRIP_CURRENT_A} A): holding "
                     f"only if {HOLD_W_LO * 1000:.0f} <= width <= "
                     f"{HOLD_W_HI * 1000:.0f} mm (tube ~{sc.tube_d * 1000:.0f} mm)"),
            Seg("lift", "cart", lift, "held_in_rack", False,
                desc=f"straight up {o.lift * 100:.0f} cm (tube vertical; bottom ends "
                     f"{(sc.tube_top_z - sc.tube_len + o.lift - sc.rack_top_z) * 100:.1f} cm above the rack top)"),
            Seg("transit", "joint", [qh], "held", False,
                desc=f"joint move lift-top -> pour-high (TCP {np.round(pc['G_high'], 3).tolist()}, approach pitched "
                     f"down {bdeg:.0f} deg: the tube leans {abs(bdeg - D(pitch)):.0f} deg)"),
            Seg("pretilt", "tilt", [qt], "held", False,
                desc=f"J6 ONLY {D(qt[5] - qh[5]):+.1f} deg at pour-high: tube axis {o.pre_axis_deg:.0f} deg from "
                     f"vertical, mouth still above the bottom (no flow)"),
            Seg("descend", "cart", qd, "held", False,
                desc=f"straight down {(pc['G_high'][2] - gp[2]) * 100:.1f} cm to the pour pose TCP (tube pretilted, "
                     f"mouth above the bottom: no flow)"),
            Seg("pour", "tilt", [qp], "held", False, hold_s=o.hold_s,
                desc=f"J6 ONLY {D(qp[5] - qd[-1][5]):+.1f} deg at the pour pose (total tilt {o.tilt_deg:.0f} deg "
                     f"about the approach axis): the flow starts here, mouth centre ends {np.round(m, 3).tolist()}; "
                     f"hold {o.hold_s:.0f} s"),
            Seg("unpour", "tilt", [qd[-1]], "held", False,
                desc=f"J6 ONLY {D(qd[-1][5] - qp[5]):+.1f} deg back to the pretilt (mouth above the bottom)"),
            Seg("ascend", "cart", asc, "held", False, desc="straight up back to pour-high (tube pretilted)"),
            Seg("untilt", "tilt", [qh], "held", False, desc=f"J6 ONLY {D(qh[5] - qt[5]):+.1f} deg back (tube upright)"),
            Seg("back", "joint", [q_lt], "held", False, desc="joint move back to EXACTLY the lift-top configuration"),
            Seg("lower", "cart", lower, "held_in_rack", False,
                desc=f"the lift's joint path reversed: tube down {o.lift * 100:.0f} cm into its hole"),
            Seg("release", "grip", [], "standing", True, straddle=True, grip=sc.tube_open_w,
                desc=f"Pika open to {sc.tube_open_w * 1000:.0f} mm (width >= "
                     f"{open_min_w(sc.tube_open_w) * 1000:.0f} mm)"),
            Seg("retreat", "cart", retreat, "standing", True, straddle=True,
                desc=f"straight back {PRE_BACK * 100:.0f} cm along the approach axis"),
            Seg("up_pre", "cart", up, "standing", True, desc=f"straight up {PRE_UP * 100:.0f} cm"),
            Seg("park", "joint", [self.park], "standing", True, desc="joint move to the park pose"),
        ]
        info = {"psi_grasp": psi, "grasp_pitch": pitch, "u_local": self.g.u_local.copy(), "beta": pc["beta"],
                "psi_pour": pc["psi"], "tilt_sign": pc["sign"], "pre_roll": pc["pre_roll"],
                "G_grasp": G, "G_high": pc["G_high"], "G_pour": gp, "mouth_target": m, "q_grasp": q_g,
                "q_lift_top": q_lt, "q_pour": qp}
        return segs, info


def pour_check(g, q, sc, d_top):
    """pour pose from FK: (dict, list of violations): mouth over the beaker centre, lip above the rim, mouth below
    the bottom"""
    T, tcp = g.tcp_R(q)
    _, u, mouth, bot = g.held_tube(T, tcp, d_top)
    rt = sc.tube_d / 2
    lip = mouth[2] - rt * np.sqrt(max(0.0, 1 - u[2] ** 2)) - sc.beaker_rim_z
    xy = float(np.linalg.norm(mouth[:2] - np.asarray(sc.beaker_xy, float)))
    tilt = float(D(np.arccos(np.clip(u[2], -1, 1))))
    r = {"mouth": mouth, "mouth_xy_err": xy, "lip_above_rim": float(lip), "tube_tilt_deg": tilt,
         "mouth_below_bottom": float(bot[2] - mouth[2])}
    bad = []
    if xy > MOUTH_XY_TOL:
        bad.append(f"mouth {xy * 100:.1f} cm from the beaker centre (> {MOUTH_XY_TOL * 100:.0f})")
    if not MOUTH_CLEAR_RANGE[0] - 1e-4 <= lip <= MOUTH_CLEAR_RANGE[1] + 1e-4:
        bad.append(f"lip {lip * 100:.1f} cm above the rim outside {MOUTH_CLEAR_RANGE}")
    if bot[2] - mouth[2] <= 0:
        bad.append("mouth not below the tube bottom (no pour)")
    return r, bad


def flow_check(g, qs, sc, o):
    """the pour roll samples (FK): where the flow starts = the first sample with the mouth below the tube bottom.
    (dict, violations): lowest lip point above the rim and mouth centre xy error at that sample"""
    rt = sc.tube_d / 2
    for q in qs:
        T, tcp = g.tcp_R(q)
        _, u, mouth, bot = g.held_tube(T, tcp, o.grasp_below_top)
        if mouth[2] < bot[2]:
            lip = float(mouth[2] - rt * np.sqrt(max(0.0, 1 - u[2] ** 2)) - sc.beaker_rim_z)
            xy = float(np.linalg.norm(mouth[:2] - np.asarray(sc.beaker_xy, float)))
            bad = []
            if lip > o.mouth_clear + FLOW_LIP_SLACK + 1e-4:
                bad.append(f"flow starts with the lip {lip * 100:.1f} cm above the rim (> "
                           f"{(o.mouth_clear + FLOW_LIP_SLACK) * 100:.1f})")
            if xy > FLOW_XY_TOL:
                bad.append(f"flow starts with the mouth {xy * 100:.1f} cm from the beaker centre (> "
                           f"{FLOW_XY_TOL * 100:.1f})")
            return {"flow_lip_above_rim": lip, "flow_xy_err": xy}, bad
    return {}, ["pour roll never puts the mouth below the tube bottom (no flow)"]


def roll_check(g, q0, q1):
    """what the J6-only tilt really does (FK): (TCP drift m, angle between the rotation axis and the approach axis
    x_v in deg, rotation angle deg). The J6 axis is the virtual x axis through the virtual link6 origin, and the TCP
    lies on it -> drift ~0, axis error ~0: the tube swings about the approach axis, the grasp point stays put"""
    from scipy.spatial.transform import Rotation as Ro
    T0, p0 = g.tcp_R(q0)
    T1, p1 = g.tcp_R(q1)
    rv = Ro.from_matrix(T0[:3, :3].T @ T1[:3, :3]).as_rotvec()
    ang = float(np.linalg.norm(rv))
    err = float(D(np.arccos(min(1.0, abs(rv[0]) / max(ang, 1e-12)))))
    return float(np.linalg.norm(p1 - p0)), err, float(D(ang))


def pair_vmax(g, seg, o, q0, q1):
    """joint max-norm speed for one waypoint pair: joint moves vmax, J6 tilt vtilt, Cartesian TCP <= vlin"""
    if seg.kind == "tilt":
        return o.vtilt
    v = o.vmax
    if seg.kind == "cart":
        dp = float(np.linalg.norm(g.tcp_R(q1)[1] - g.tcp_R(q0)[1]))
        dq = float(np.max(np.abs(np.asarray(q1) - np.asarray(q0))))
        if dp > 1e-6:
            v = min(v, dq * o.vlin / dp)
    return max(v, 1e-4)


def pair_samples(g, seg, o, q0, q1, other):
    """capture.plan_slow samples of one pair (SafetyLayer.filter on each, raises RuntimeError) + its vmax"""
    from ultra_lavira_piper.calib.capture import plan_slow
    v = pair_vmax(g, seg, o, q0, q1)
    return plan_slow(g.arm, q0, q1, g.sl, other, v, HZ), v


def evaluate(plan, sl, sc, o, other_q, fail_fast=False):
    """dense check of every segment: rows [(seg, metrics, duration s, n samples, violations, end q)], ok.
    fail_fast: stop at the first failing segment (candidate search; the printed plan is always fully evaluated)"""
    g = Geo(sl, sc, plan.arm)
    g.u_local = np.asarray(plan.info["u_local"], float)
    other = ("right" if plan.arm == "left" else "left", np.asarray(other_q, float))
    rows, ok, q = [], True, np.asarray(plan.start, float)
    plan.info.pop("dry_min", None)
    for seg in plan.segs:
        acc, dur, n, bad, q_in, flow_qs = {}, 0.0, 0, [], q.copy(), [q.copy()]
        merge(acc, sample_metrics(g, q, seg, o.grasp_below_top, other))
        for w in seg.wps:
            if np.max(np.abs(np.asarray(w) - R_(PARK_DEG))) > 1e-6:
                # margin over the waypoints except the park pose (J2 6 / J3 -6 deg sit 1 deg inside the safety band
                # by design): joint-linear in between, so this is the path minimum away from park (arm ranking)
                merge(acc, {"margin_work": float(np.minimum(np.asarray(w) - g.lo, g.hi - np.asarray(w)).min())})
            try:
                qs, v = pair_samples(g, seg, o, q, w, other)
            except RuntimeError as e:
                bad.append(f"safety layer: {e}")
                break
            for qq in qs:
                merge(acc, sample_metrics(g, qq, seg, o.grasp_below_top, other))
            flow_qs += qs
            n += len(qs)
            dur += len(qs) / HZ                        # streamed at HZ (run_real: one stream per segment)
            q = np.asarray(w, float)
        dur += (1.0 if seg.wps else 0.0)               # one 1 s settle + reached check per segment (stream_path)
        dur += seg.hold_s + (2.0 if seg.kind == "grip" else 0.0)
        bad += violations(acc, seg)
        if seg.name in ("pretilt", "pour"):
            plan.info["roll_" + seg.name] = roll_check(g, q_in, q)
        if seg.name == "pour":
            pr, pb = pour_check(g, q, sc, o.grasp_below_top)
            fl, fb = flow_check(g, flow_qs, sc, o)
            pr.update(fl)
            plan.info["pour"] = pr
            bad += pb + fb
        if seg.name not in WET_SEGS and "dry" in acc:
            plan.info["dry_min"] = min(plan.info.get("dry_min", np.inf), acc["dry"])
        ok &= not bad
        rows.append((seg, acc, dur, n, bad, q.copy()))
        if bad and fail_fast:
            break
    return rows, ok


def plan_arm(sl, sc, arm, o, other_q=None, start=None, gik=None):
    """(Plan | None, rows | None, ok, reasons): the best-ranked candidate that passes the dense evaluation
    (gik: Planner)"""
    pl = Planner(sl, sc, arm, o, other_q, start, gik)
    reasons = []
    try:
        pl.validate()
        gcs, gwhy = pl.grasp_candidates()
        if not gcs:
            return None, None, False, [f"no feasible side grasp: " + "; ".join(gwhy[:4])]
        last = None
        for gc in gcs[:4]:
            pl.grasp_pitch = gc[2]
            pl.g.u_local = tool_R(gc[1], gc[2]).T @ [0.0, 0.0, 1.0]
            pcs, pwhy = pl.pour_candidates(gc[3]["lift_top"])
            if not pcs:
                reasons.append(f"grasp pitch {D(gc[2]):.0f} yaw {D(gc[1]):.0f}: no feasible pour: "
                               + "; ".join(pwhy[:4]))
                continue
            for _, pc in pcs[:6]:
                try:
                    segs, info = pl.segments(gc, pc)
                except PlanError as e:
                    reasons.append(str(e))
                    continue
                plan = Plan(arm, pl.start, segs, info)
                rows, ok = evaluate(plan, sl, sc, o, pl.other[1], fail_fast=True)
                if ok:
                    return plan, rows, True, reasons
                last = plan
                reasons.append(f"grasp pitch {D(gc[2]):.0f} yaw {D(gc[1]):.0f} / pour beta {D(pc['beta']):.0f} "
                               f"yaw {D(pc['psi']):.0f}: "
                               + "; ".join(sum([r[4] for r in rows], [])[:3]))
        if last:
            return last, evaluate(last, sl, sc, o, pl.other[1])[0], False, reasons
        return None, None, False, reasons
    except PlanError as e:
        return None, None, False, reasons + [str(e)]


# ---------------------------------------------------------------------------------------------- report
def fmt(v, k=1):
    return "[" + " ".join(f"{x:+7.{k}f}" for x in D(v)) + "]"


def cm(m, k):
    return "   -  " if k not in m else f"{m[k] * 100:6.1f}"


def print_plan(plan, rows, ok, sl, sc, o, title=""):
    g = Geo(sl, sc, plan.arm)
    g.u_local = np.asarray(plan.info["u_local"], float)
    inf = plan.info
    print(f"\n=== {title}{plan.arm} arm: {'PASS' if ok else 'FAIL'} ===")
    print(f"  grasp: approach yaw {D(inf['psi_grasp']):.1f} deg pitched down {D(inf['grasp_pitch']):.0f} deg, TCP "
          f"{np.round(inf['G_grasp'], 3).tolist()} | pour: approach yaw {D(inf['psi_pour']):.1f} deg pitched down "
          f"{D(inf['beta']):.0f} deg, J6 tilt {inf['tilt_sign'] * o.tilt_deg:+.0f} deg (pretilt "
          f"{inf['tilt_sign'] * D(inf['pre_roll']):+.1f} at pour-high), pour-high TCP "
          f"{np.round(inf['G_high'], 3).tolist()}, pour TCP {np.round(inf['G_pour'], 3).tolist()}")
    for k in ("pretilt", "pour"):
        if "roll_" + k in inf:
            dr, ae, an = inf["roll_" + k]
            print(f"  J6 {k} (FK): rotation {an:.1f} deg about an axis {ae:.3f} deg from the approach axis, grasp "
                  f"point (TCP) drift {dr * 1000:.2f} mm")
    if "pour" in inf:
        p = inf["pour"]
        print(f"  pour pose (FK): mouth {np.round(p['mouth'], 3).tolist()} | {p['mouth_xy_err'] * 1000:.1f} mm from "
              f"the beaker centre | lowest lip {p['lip_above_rim'] * 100:.1f} cm above the rim | tube axis "
              f"{p['tube_tilt_deg']:.1f} deg from vertical | mouth {p['mouth_below_bottom'] * 100:.1f} cm below the "
              f"bottom")
        if "flow_lip_above_rim" in p:
            print(f"  flow start (first pour-roll sample with the mouth below the bottom): lowest lip "
                  f"{p['flow_lip_above_rim'] * 100:.1f} cm above the rim, mouth {p['flow_xy_err'] * 1000:.1f} mm from "
                  f"the beaker centre; every other carrying segment keeps the mouth >= {DRY_MIN * 100:.0f} cm above "
                  f"the bottom (min {inf.get('dry_min', np.nan) * 100:.1f} cm)")
    print("  clearances in cm (min over every sample): tcp = TCP above table, body = Pika spheres above table (tip "
          "slack), rack / beaker = Pika spheres + arm links, tube = standing tube vs Pika, held = held tube vs "
          "table / beaker / rack, arm = arm-arm surface; margin = min joint margin (deg) inside the 5 deg safety band")
    print(f"  {'segment':10s} {'n':>5s} {'t s':>5s} {'tcp':>6s} {'body':>6s} {'rack':>6s} {'beaker':>6s} {'tube':>6s} "
          f"{'held_t':>6s} {'held_b':>6s} {'held_r':>6s} {'arm':>6s} {'margin':>6s} {'J5m':>6s}  end q (deg) | TCP")
    tot = 0.0
    for seg, m, dur, n, bad, q in rows:
        tot += dur
        _, tcp = g.tcp_R(q)
        print(f"  {seg.name:10s} {n:5d} {dur:5.1f} {cm(m, 'table_tcp')} {cm(m, 'body_table')} {cm(m, 'rack')} "
              f"{cm(m, 'beaker')} {cm(m, 'tube_grip')} {cm(m, 'held_table')} {cm(m, 'held_beaker')} "
              f"{cm(m, 'held_rack')} {cm(m, 'arm_arm')} {D(m['margin']):6.1f} {D(m['j5']):6.1f}  {fmt(q)} | "
              f"{np.round(tcp, 3).tolist()} {'PASS' if not bad else 'FAIL ' + '; '.join(bad)}")
        if "inrack_xy" in m:
            print(f"  {'':10s} in-rack: axis offset max {m['inrack_xy'] * 1000:.2f} mm, tube tilt max "
                  f"{D(m['inrack_tilt']):.2f} deg")
        if seg.name in UPRIGHT_SEGS and "lean" in m:
            print(f"  {'':10s} upright held tube: max lean from vertical {D(m['lean']):.1f} deg (<= {LEAN_MAX_DEG})")
    allm = {}
    for r in rows:
        merge(allm, r[1])
    print(f"  total ~{tot:.0f} s (+ confirmations) | min joint margin {D(allm['margin']):.2f} deg (park pose J2 / J3 "
          f"1 deg by design; away from park {D(allm['margin_work']):.2f} deg), J5 margin "
          f"{D(allm['j5']):.2f} deg | min arm-arm {allm.get('arm_arm', np.inf) * 100:.1f} cm | "
          f"{'PLAN_PASS' if ok else 'PLAN_FAIL'}")
    return allm


# ---------------------------------------------------------------------------------------------- real
class Halt(Exception):
    pass


def _signals_soft_stop():
    """SIGHUP / SIGTERM -> KeyboardInterrupt (signal handler): the arm holds its last target"""
    import signal

    def h(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    for s in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(s, h)


def grip_wait(gr, w_cmd, secs=3.0, near=None):
    """command a width and wait until the measured width settles (or secs): last measured width (m) or None.
    The stop file is polled every 0.2 s: on a stop the gripper is commanded to its MEASURED width (it holds where it
    is, e.g. a release stops opening) and Halt is raised"""
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    gr.send(w_cmd)
    t_end, last, prev = time.time() + secs, None, None
    while time.time() < t_end:
        time.sleep(0.2)
        last = gr.read_width()
        if stop_requested():
            if last is not None:
                gr.send(last)
            raise Halt(f"{STOP_FILE} present during the gripper command (gripper held at "
                       f"{'?' if last is None else f'{last * 1000:.1f}'} mm)")
        if last is not None and prev is not None and abs(last - prev) < 5e-4 and time.time() > t_end - secs + 0.8:
            break
        if near is not None and last is not None and abs(last - w_cmd) <= near:
            break
        prev = last
    return last


def _grip_step(gr, w):
    """one ramp command + read; stop file -> hold the measured width, Halt"""
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    gr.send(w)
    time.sleep(GRIP_DT)
    m = gr.read_width()
    if stop_requested():
        if m is not None:
            gr.send(m)
        raise Halt(f"{STOP_FILE} present during the gripper ramp (gripper held at "
                   f"{'?' if m is None else f'{m * 1000:.1f}'} mm)")
    return m


def grip_open_slow(gr, w_target):
    """ramp the opening at GRIP_FAST_STEP / GRIP_DT (20 mm/s) to w_target, then settle: measured width or None. Up
    (the normal open) or DOWN (an open to less than the fingers are at now: the left Pika's --tube-open-mm from the
    parked 90 mm, nothing between the fingers)"""
    w = gr.read_width()
    for _ in range(3):   # never ramp from a guessed width (review 2026-10-25: from 0 the first step would squeeze)
        if w is not None:
            break
        time.sleep(0.05)
        w = gr.read_width()
    if w is None:
        return None   # the callers halt: the gripper did not open
    if abs(w - w_target) <= GRIP_OPEN_NEAR:   # already there (hr11: the left parks at 71.5 mm)
        gr.send(w_target)
        return float(w)
    c = float(w)
    while c < w_target - 1e-6:
        c = min(w_target, c + GRIP_OPEN_STEP)
        _grip_step(gr, c)
    while c > w_target + 1e-6:
        c = max(w_target, c - GRIP_FAST_STEP)
        _grip_step(gr, c)
    return grip_wait(gr, w_target, secs=1.5, near=GRIP_OPEN_NEAR)


def grip_close_slow(gr, tube_d, squeeze=GRIP_SQUEEZE, w_floor=None, w_stop=None, stall=False, info=None):
    """slow close on the tube: fast ramp (free fingers) to tube_d + CLOSE_GAP, slow ramp (5 mm/s) until contact
    (measured > command + GRIP_CONTACT_LAG twice), then command contact - squeeze and settle. Never commands below
    w_floor - squeeze (default HOLD_W_LO; pour_bimanual passes its own hold window for the tube / the beaker): no
    contact by w_floor -> returns the (too small) measured width and the caller halts.
    pour_bimanual's beaker (compliant pads on glass, e15: the width followed the command at 5 mm/s down to the 50 mm
    floor, lag <= 1 mm, the lag rule never fired): w_stop = the lowest RAMP command (the squeeze limit, beaker_d -
    squeeze_max; the ramp is clamped there) and w_floor = the HARD floor (no command, contact - squeeze included, ever
    goes below it); with w_stop the command after a contact is min(contact - squeeze, w_stop) (the beaker's squeeze
    target: the compliant pads report a contact early, e15 / e16); stall = also a velocity contact: the measured width
    moved < GRIP_STALL_FRAC of the commanded closing over
    the last GRIP_STALL_N steps while it lags > GRIP_STALL_LAG. info (dict): filled with the stop reason ("contact",
    "stall", "squeeze_limit", "floor") and the ramp trace [(command, measured)].
    Returns (measured width or None, contact width or None)"""
    w_floor = HOLD_W_LO if w_floor is None else float(w_floor)
    hard = w_floor - squeeze if w_stop is None else w_floor
    lo = None if w_stop is None else max(float(w_stop), hard)   # the beaker ramp: clamped, ends exactly here
    w = gr.read_width()
    c = OPEN_W if w is None else float(w)
    w_slow = tube_d + CLOSE_GAP
    while c > w_slow + 1e-6:
        c = max(w_slow, c - GRIP_FAST_STEP)
        _grip_step(gr, c)
    hits, contact, why, trace = 0, None, None, []
    while (c > w_floor - 1e-6) if lo is None else (c > lo + 1e-9):
        c = c - GRIP_SLOW_STEP if lo is None else max(c - GRIP_SLOW_STEP, lo)
        m = _grip_step(gr, c)
        trace.append((c, m))
        hits = hits + 1 if (m is not None and m - c > GRIP_CONTACT_LAG) else 0
        if hits >= 2:
            contact, why = float(m), "contact"
            break
        if stall and m is not None and len(trace) > GRIP_STALL_N and trace[-1 - GRIP_STALL_N][1] is not None:
            moved = trace[-1 - GRIP_STALL_N][1] - m
            if m - c > GRIP_STALL_LAG and moved < GRIP_STALL_FRAC * GRIP_STALL_N * GRIP_SLOW_STEP:
                contact, why = float(m), "stall"
                break
    if why is None:
        why = "squeeze_limit" if w_stop is not None and c > w_floor + 1e-6 else "floor"
    final = (contact - squeeze) if contact is not None else c
    if contact is not None and lo is not None:
        final = min(final, lo)   # the beaker: squeeze target w_stop also after an early contact
    final = max(final, hard)
    while c > final + 1e-9:   # below the last ramp command (the beaker's squeeze target): at the slow rate, no jump
        c = max(final, c - GRIP_SLOW_STEP)
        _grip_step(gr, c)
    _grip_step(gr, final)
    if info is not None:
        info.update(why=why, final_cmd=final, trace=trace, hard_floor=hard)
    return grip_wait(gr, final, secs=1.0), contact


def stream_path(arm, qs, name, hz=HZ, tol=0.02, ramp_s=None):
    """stream one segment's pre-checked samples (all waypoint pairs concatenated: no stop-and-go between Cartesian
    waypoints) at hz with the start / end ramp, polling the stop file every step (the arm keeps its last sent q,
    StopRequested), then settle until still and ONE reached check on the final sample (stream_core). ramp_s None: the
    named segment's class ramp"""
    stream_core(arm, qs, name, hz, tol, ramp_s)


def open_pika(cell, arm):
    """the chosen arm's Pika, opened BEFORE any arm enable (init holds the measured angle: no motion). Refuses the
    real_env.DEFAULT_PIKA_PORT fallback: cell['grippers'][arm]['port'] must be set (ttyUSB numbering can swap after a
    replug, and the default map is unverified). (gripper, port, measured width)"""
    from ultra_lavira_piper.real_env import make_grippers
    g = (cell.get("grippers") or {}).get(arm) or {}
    if g.get("driver", "serial") != "ros" and not g.get("port"):
        raise SystemExit(f"[pour] cell grippers.{arm}.port missing: refusing the unverified DEFAULT_PIKA_PORT "
                         f"fallback (set the {arm} Pika port, preferably a /dev/serial/by-id path, in cell.json)")
    gr = make_grippers(cell, arms=(arm,))[arm]   # current_a: run_real sets --grip-current in the cell copy
    w = gr.read_width()
    if w is None:
        gr.close()
        raise SystemExit(f"[pour] {arm} Pika ({g.get('port', 'ros')}): no width feedback -> nothing enabled or moved")
    return gr, g.get("port", "ros"), w


def identify_pika(gr, arm, port, w0, confirm, n_segs):
    """the operator confirms that the opened port IS the chosen arm's Pika: +5 mm (or -5 mm near the stroke end) and
    back to the measured width, then a typed yes that the correct gripper moved. A wrong port moves the other arm's
    gripper by only 5 mm, before anything else is commanded"""
    dw = 0.005 if w0 + 0.005 <= OPEN_W else -0.005
    if not confirm(f"SEGMENT 0/{n_segs} identify (gripper only): Pika port {port} reads {w0 * 1000:.1f} mm. It will move "
                   f"{dw * 1000:+.0f} mm and back. WATCH the {arm.upper()} arm's gripper (no arm moves)."):
        raise Halt("Pika identification not confirmed")
    grip_wait(gr, w0 + dw, secs=1.5)
    w1 = grip_wait(gr, w0, secs=1.5)
    if not confirm(f"SEGMENT 0/{n_segs} identified ? Did the {arm.upper()} arm's gripper (and ONLY it) move? "
                   f"(now {'-' if w1 is None else f'{w1 * 1000:.1f}'} mm)"):
        raise Halt(f"Pika on {port} is not the {arm} arm's gripper: fix cell grippers.{arm}.port")


def run_real(a, sc, o):
    from ultra_lavira_piper.calib import capture
    from ultra_lavira_piper.calib.capture import StopRequested
    from ultra_lavira_piper.calib.hw_arm import LogArm, open_one
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    if not os.path.exists(a.cell):
        raise SystemExit(f"--real needs the robot cell file ({a.cell} not found)")
    cell, spec, sl = load_spec(a.cell, a.spec)
    if a.arm == "auto":
        raise SystemExit("--real needs an explicit --arm (run --plan first and use the arm it chose)")
    if stop_requested():
        raise SystemExit(f"{STOP_FILE} present -> refusing (python -m ultra_lavira_piper.calib.estop --clear)")
    me, oa = open_one(cell, a.arm, control=False, ignore_other=a.ignore_other)   # both read-only for now
    q0 = me.read_q()
    oq = oa.read_q() if oa is not None else R_(PARK_DEG)
    if oa is None:
        print("[pour] WARNING other arm not readable: assumed parked at PARK_DEG for the clearance checks")
    plan, rows, ok, reasons = plan_arm(sl, sc, a.arm, o, other_q=oq, start=q0)
    if plan is None:
        raise SystemExit("[pour] no plan, nothing enabled or moved: " + "; ".join(reasons[:4]))
    print_plan(plan, rows, ok, sl, sc, o, title="REAL (measured start / other arm) ")
    if not ok:
        raise SystemExit("[pour] plan FAIL -> nothing enabled or moved")
    g = Geo(sl, sc, a.arm)
    g.u_local = np.asarray(plan.info["u_local"], float)
    other = (("right" if a.arm == "left" else "left"), oq)
    gr, enabled = None, False
    try:
        # the Pika first (port from the cell only, width feedback, operator identification), the arm after
        cell = dict(cell, grippers=dict(cell.get("grippers") or {}))
        if cell["grippers"].get(a.arm) is not None:
            cell["grippers"][a.arm] = dict(cell["grippers"][a.arm], current_a=float(a.grip_current))
        gr, port, w0 = open_pika(cell, a.arm)
        identify_pika(gr, a.arm, port, w0, capture.confirm, len(rows))
        for i, (seg, *_r) in enumerate(rows):
            if stop_requested():
                raise Halt(f"{STOP_FILE} present")
            if seg.kind != "grip" and not seg.wps:
                continue
            lines = [f"SEGMENT {i + 1}/{len(rows)} {seg.name} ({a.arm} arm): {seg.desc}"]
            if seg.wps:
                lines.append(f"  {len(seg.wps)} waypoint(s), last {fmt(seg.wps[-1])} deg; "
                             + {"joint": f"vmax {o.vmax} rad/s", "tilt": f"J6 only at {o.vtilt} rad/s",
                                "cart": f"TCP <= {o.vlin * 100:.1f} cm/s"}[seg.kind])
            lines.append(f"  the other arm ({other[0]}) is not commanded. Soft stop: python -m "
                         f"ultra_lavira_piper.calib.estop / Ctrl-C")
            if not capture.confirm("\n".join(lines)):
                raise Halt(f"not confirmed at {seg.name}")
            if stop_requested():                # raised while the prompt was waiting: nothing of this segment runs
                raise Halt(f"{STOP_FILE} present (raised during the {seg.name} prompt)")
            if not enabled:                    # first confirmed segment: enable at the measured q
                enabled = True                 # set first: a failing enable still reports "motors on?"
                me.enable()
                me = LogArm(me, a.arm)
            if seg.kind == "grip":
                if seg.grip == 0:              # slow close, contact detected from the width feedback
                    w, wc = grip_close_slow(gr, sc.tube_d, a.grip_squeeze)
                    print(f"[pour] {seg.name}: slow close, contact at "
                          f"{'-' if wc is None else f'{wc * 1000:.1f}'} mm -> measured "
                          f"{'-' if w is None else f'{w * 1000:.1f}'} mm")
                else:
                    w = grip_open_slow(gr, seg.grip)
                    print(f"[pour] {seg.name}: slow open to {seg.grip * 1000:.0f} mm -> measured "
                          f"{'-' if w is None else f'{w * 1000:.1f}'} mm")
                if seg.grip > 0 and (w is None or w < open_min_w(seg.grip)):
                    raise Halt(f"gripper did not open (width {w})")
                if seg.grip == 0 and (w is None or not HOLD_W_LO <= w <= HOLD_W_HI):
                    raise Halt(f"NOT HOLDING the tube (width {w}; expected {HOLD_W_LO * 1000:.0f}.."
                               f"{HOLD_W_HI * 1000:.0f} mm)")
                continue
            # the whole segment from the MEASURED start: safety layer on every sample (plan_slow, raises) + the
            # extra rack / beaker / tube / held-tube checks, then ONE continuous stream (no per-waypoint stops)
            qm = me.read_q()
            oq_now = oa.read_q() if oa is not None else oq
            qs, acc = [], {}
            for w in seg.wps:
                qq_, _ = pair_samples(g, seg, o, qm, w, (other[0], oq_now))
                qs += qq_
                qm = np.asarray(w, float)
            for qq in qs:
                merge(acc, sample_metrics(g, qq, seg, o.grasp_below_top, (other[0], oq_now)))
            bad = violations(acc, seg)
            if bad:
                raise Halt(f"{seg.name}: measured-start path fails the extra checks: {bad}")
            if qs:
                stream_path(me, qs, a.arm)
            if seg.hold_s:
                t_end = time.time() + seg.hold_s
                while time.time() < t_end:
                    if stop_requested():
                        raise Halt(f"{STOP_FILE} present during the hold")
                    time.sleep(0.05)
            if seg.name == "lift":
                wl = gr.read_width()
                if wl is None or not HOLD_W_LO <= wl <= HOLD_W_HI:
                    raise Halt(f"tube lost during the lift (width {wl})")
            print(f"[pour] {seg.name} done: q {fmt(me.read_q(), 2)} deg")
        print("[pour] POUR_DONE (arm parked, enabled, holding)")
        return 0
    except StopRequested as e:
        print(f"[pour] STOPPED by the stop file: {e}")
    except KeyboardInterrupt as e:
        print(f"[pour] INTERRUPTED ({e})")
    except Halt as e:
        print(f"[pour] HALT: {e}")
    except RuntimeError as e:
        print(f"[pour] MOVE REFUSED / NOT REACHED: {e}")
    except Exception as e:   # noqa: BLE001 - serial / value errors: still report the hold state and close the port
        print(f"[pour] ERROR {type(e).__name__}: {e}")
    finally:
        if gr is not None:
            gr.close()
    try:
        qh = me.read_q()
        print(f"[pour] the {a.arm} arm HOLDS its last target (motors {'on' if enabled else 'never enabled'}), now "
              f"{fmt(qh, 2)} deg; gripper keeps its last command. Inspect; continue by hand with calib.hw_arm goto "
              f"(estop --clear first if the stop file was used).")
    except Exception as e:   # noqa: BLE001
        print(f"[pour] arm state unreadable ({type(e).__name__}: {e}); motors {'on' if enabled else 'never enabled'}")
    return 1


# ---------------------------------------------------------------------------------------------- main
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--plan", action="store_true", help="offline (default): plan + checks, no hardware")
    m.add_argument("--real", action="store_true", help="robot PC: execute segment by segment (typed yes each)")
    ap.add_argument("--cell", default="config/cell.json")
    ap.add_argument("--spec", default="piper_riser01")
    ap.add_argument("--arm", default="auto", choices=["auto", "left", "right"])
    ap.add_argument("--ignore-other", action="store_true", help="--real: other arm not connected (assumed parked)")
    xy = lambda s: tuple(float(v) for v in s.split(","))   # noqa: E731
    ap.add_argument("--tube-xy", type=xy, default=TUBE_XY)
    ap.add_argument("--tube-top-z", type=float, default=TUBE_TOP_Z)
    ap.add_argument("--beaker-xy", type=xy, default=BEAKER_XY)
    ap.add_argument("--beaker-rim-z", type=float, default=BEAKER_RIM_Z)
    ap.add_argument("--rack-xy", type=xy, default=RACK_C, help="rack box centre x,y")
    ap.add_argument("--rack-yaw-deg", type=float, default=0.0, help="rack long axis from world +x")
    ap.add_argument("--rack-top-z", type=float, default=RACK_TOP_Z)
    ap.add_argument("--tilt-deg", type=float, default=TILT_DEG)
    ap.add_argument("--grasp-below-top", type=float, default=GRASP_BELOW_TOP)
    ap.add_argument("--lift", type=float, default=LIFT)
    ap.add_argument("--mouth-clear", type=float, default=MOUTH_CLEAR)
    ap.add_argument("--hold", type=float, default=HOLD_S)
    ap.add_argument("--pre-axis-deg", type=float, default=PRE_AXIS_DEG,
                    help="pretilt at pour-high: tube axis from vertical (mouth must stay >= DRY_MIN above the bottom)")
    ap.add_argument("--grasp-pitch-deg", default=",".join(f"{v:g}" for v in GRASP_PITCHES_DEG),
                    help="grasp approach pitch(es) down, tried in order of rank; '0' = strictly horizontal")
    ap.add_argument("--grip-current", type=float, default=GRIP_CURRENT_A, help="Pika current limit A (<= 1.5)")
    ap.add_argument("--grip-squeeze", type=float, default=GRIP_SQUEEZE, help="m below the contact width (<= 0.005)")
    ap.add_argument("--vmax", type=float, default=VMAX, help=f"joint moves rad/s (<= {VMAX_CAP})")
    ap.add_argument("--vtilt", type=float, default=VTILT, help=f"J6 tilt rad/s (<= {VTILT_CAP})")
    ap.add_argument("--vlin", type=float, default=VLIN, help=f"Cartesian TCP m/s (<= {VLIN_CAP})")
    ap.add_argument("--ik", default="cpu", choices=["cpu", "gpu", "auto"],
                    help="--plan only: IK backend (cpu = DLS, the default; gpu = tools/gpu_ik batched cuRobo, every "
                         "solution re-verified on the CPU; auto = gpu when available). --real always plans on the CPU")
    # "--tube-xy -0.110,0.028": argparse takes "-0.110,0.028" for an option (it is not a plain negative number), so
    # the x,y options are glued to their value ("--tube-xy=-0.110,0.028", which argparse accepts) before parsing
    argv = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(argv) - 1, -1, -1):
        if argv[i] in ("--tube-xy", "--beaker-xy", "--rack-xy") and i + 1 < len(argv):
            argv[i:i + 2] = [f"{argv[i]}={argv[i + 1]}"]
    a = ap.parse_args(argv)
    if a.vmax > VMAX_CAP or a.vtilt > VTILT_CAP or a.vlin > VLIN_CAP:
        ap.error(f"speed caps: --vmax <= {VMAX_CAP}, --vtilt <= {VTILT_CAP}, --vlin <= {VLIN_CAP}")
    if len(a.tube_xy) != 2 or len(a.beaker_xy) != 2:
        ap.error("--tube-xy / --beaker-xy: x,y")
    if not 0.2 <= a.grip_current <= 1.5:
        ap.error("--grip-current must be in [0.2, 1.5] A")
    if not 0.0 <= a.grip_squeeze <= 0.005:
        ap.error("--grip-squeeze must be in [0, 0.005] m")
    return a


def main(argv=None):
    _signals_soft_stop()
    a = parse(argv)
    sc = replace(Scene(), tube_xy=a.tube_xy, tube_top_z=a.tube_top_z, beaker_xy=a.beaker_xy,
                 beaker_rim_z=a.beaker_rim_z, rack_c=tuple(a.rack_xy), rack_yaw_deg=a.rack_yaw_deg,
                 rack_top_z=a.rack_top_z)
    o = Opts(grasp_below_top=a.grasp_below_top, lift=a.lift, tilt_deg=a.tilt_deg, mouth_clear=a.mouth_clear,
             hold_s=a.hold, pre_axis_deg=a.pre_axis_deg, vmax=a.vmax, vtilt=a.vtilt, vlin=a.vlin,
             grasp_pitches_deg=tuple(float(v) for v in a.grasp_pitch_deg.split(",")))
    if a.real:
        return run_real(a, sc, o)
    cell, spec, sl = load_spec(a.cell, a.spec)
    from ultra_lavira_piper.tools import gpu_ik
    gik = gpu_ik.make(sl, a.ik)
    t0 = time.time()
    print(f"[pour] spec {spec.name} ({'cell ' + a.cell if cell else 'measured cell stand-in, no cell.json'}) | "
          f"tcp_offset {spec.tcp_offset:.4f} | tube {sc.tube_xy} top {sc.tube_top_z} | beaker {sc.beaker_xy} rim "
          f"{sc.beaker_rim_z} | tilt {o.tilt_deg} deg | other arm parked {PARK_DEG}")
    res = {}
    for arm in (ARMS if a.arm == "auto" else (a.arm,)):
        plan, rows, ok, reasons = plan_arm(sl, sc, arm, o, gik=gik)
        if plan is None:
            print(f"\n=== {arm} arm: FAIL (no plan) ===\n  " + "\n  ".join(reasons[:6]))
            res[arm] = (False, -np.inf)
            continue
        allm = print_plan(plan, rows, ok, sl, sc, o)
        if not ok and reasons:
            print("  other candidates: " + "\n    ".join(reasons[:4]))
        res[arm] = (ok, min(allm["margin_work"], allm["j5"]))
    print(f"\n[pour] planned in {time.time() - t0:.1f} s, IK {'GPU: ' + gik.report() if gik else 'CPU (DLS)'}")
    good = [x for x in res if res[x][0]]
    if not good:
        print("\n[pour] NO ARM PASSES -> do not run --real")
        return 1
    best = max(good, key=lambda x: res[x][1])
    print(f"\n[pour] chosen arm: {best} (largest min joint margin away from park: "
          + ", ".join(f"{x} {D(res[x][1]):.2f} deg" for x in good) + ")\n"
          f"[pour] run on the robot PC: python -m ultra_lavira_piper.tools.pour_tube --real --arm {best} --cell "
          f"config/cell.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
