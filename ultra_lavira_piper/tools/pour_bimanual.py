"""Scripted bimanual pour (no policy): the LEFT Piper + Pika lifts the glass test tube out of its rack (tools/pour_tube.py
motion), the RIGHT Piper + Pika picks up the glass beaker and holds it under the tube, the LEFT wrist camera measures
where the tube mouth will land relative to the beaker rim, the right arm moves the beaker by that offset, then the left
arm pours. Built on pour_tube.py (planner, checks, slow gripper ramps, stream, Pika identification, soft stop); this
file only adds the right arm, the held beaker, the pour station and the closed-loop correction.

Why (user decision 2026-10-21, after two real pour_tube runs): grasp / lift / return were solid but the pour landed
open-loop inaccurate. Offline study of the left-wrist video (tools/pour_vision.py; test_bringup_offline (q) re-runs it
on videos/pour_20261021_1559 / _1653 when present), with the CURRENT rim radius 30 mm (the 60 mm beaker; the fitted rim
height 842.9 / 841.4 mm matches the ruler 0.841, the earlier 28 mm fit put it 6 mm high): pour error (mouth - rim)
run 1 ~10 mm (pour pose), run 2 ~25 mm (descend; tube ~1 cm higher in the gripper than planned + a different tilt;
J6 roll turns that into a horizontal error), the beaker itself 11-14 mm off its head-camera position. (The 28 mm fit
had given 2.6 / 19.4 mm and 6-7 mm.) A run-2-like grasp therefore exceeds CORR_MAX = 20 mm and HALTS at the
measurement (safe, both arms holding). Measured in the SAME wrist camera, both errors drop out: the tube is rigid in
the left wrist camera, so its mouth at the pour is predicted exactly by FK(q_pour) @ hand-eye.

ONE ARM MOVES AT A TIME; the other holds (motors on, not commanded) and is part of every check. Sequence (order of
the segments, see BiPlanner.assemble):
  L1 left   (pour_tube) open, above_pre, down_pre, approach, SLOW close on the tube (HOLD window TUBE_HOLD_W), lift,
            transit (Cartesian, yaw about the vertical only: the tube stays upright) to pour-high while the right is
            still PARKED; waits there (tube upright)
  R1 right  open, LOOK (r_look: joint move to a pose whose wrist camera looks down 50-90 deg at the standing beaker,
            12-25 cm from its rim, rim fully in view also with the beaker 30 mm off, every sample clear of the beaker
            also 30 mm off; r_look_meas: N_LOOK frames -> rim fit, radius --beaker-d / 2, height free +- LOOK_DZ;
            |measured - head| <= LOOK_MAX: beaker xy / rim z replaced, the right grasp + every later segment
            RE-PLANNED from the current state (fixed station, GPU IK) and CPU-verified from the measured q before any
            motion (replan_after_look); else HALT: nothing touched, the right holds the look pose),
            above_pre, down_pre, approach (side grasp, fingers horizontal across the beaker body --beaker-grasp-h
            above the table, approach pitched down about the finger axis like the tube grasp: the pads stay vertical
            planes, full line contact), SLOW close (same ramp, contact from the width feedback, HOLD window
            BEAKER_HOLD_W), lift straight up --beaker-lift, r_hand_meas (right wrist, N_MEAS frames: the held rim ->
            the MEASURED in-hand offset; every held segment up to the measure re-checked with it (hand_check, CPU)
            before the carry, else HALT; review 2026-10-22: the e14 grasp shifted the beaker ~12 mm in the hand,
            the look does not remove that), carry (Cartesian, TCP <= --vlin, yaw about the vertical
            only: the beaker stays upright, lean <= BEAKER_LEAN_MAX_DEG on every sample) to the stage beside
            receive-low
  L1 left   pretilt (J6 only at pour-high, mouth still above the bottom: no flow; the left wrist camera records the
            roll: the moving background leaves only the rigid tube -> tube calibration tube_cal)
  R1 right  insert (slide under the tube at receive-low), rise --drop straight up to the receive pose (rim
            --mouth-clear below the final lowest mouth lip)
  C  left   descend (pretilted, Cartesian, approach pitch -> the pour pitch) to the measure pose (= the pour TCP), then
            measure: N_MEAS static frames of BOTH wrists -> rim fits (pour_vision.rim_measure; the right wrist sees the
            held rim ~10 cm in front of it, rigid in that camera: the in-hand offset directly). Decision A
            (2026-10-22: the two wrist hand-eye calibrations disagree by 13-14 mm on the held beaker, e14): the LEFT
            rim is the alignment measurement (mouth and rim in the same image) and drives the correction, the
            measured world and the collision checks (no averaging of the biased pair); the RIGHT rim must be fitted
            and is kept in the right-TCP frame as its own reference (rim_ref); during the correction it must not move
            in that frame by more than RSELF_GATE_MAX (a slip); |left - right| (xy) only a loose sanity check
            <= --lr-agree-mm (LR_AGREE_MAX) else HALT, logged; the left beaker rim centre (world);
            the calibrated mouth (camera frame) through FK(q_pour) @ hand-eye -> mouth at the pour; offset = mouth -
            rim (xy). |offset| <= CORR_MIN: no move; <= CORR_MAX: the RIGHT arm moves the beaker by it (Cartesian, fixed
            orientation, <= --vlin), re-measure; residual <= CORR_RES_OK -> pour, else one more iteration (CORR_ITERS),
            else HALT. > CORR_MAX (or cumulative > CORR_MAX) -> HALT. Every move runs only after
            post_correction_check (CPU, decision A) passed on it AND on every later segment from the corrected pose
            (pour roll, hold, unpour, ascend, untilt, back; r_lower / r_extract / r_carry_back / r_place re-planned
            from the corrected right q, CPU FK of every re-planned waypoint), in the nominal world and in the
            measured world (beaker where the camera saw the rim, its offset held in the right TCP frame; set down
            where that beaker lands, r_place raised by a measured downward slip; tube as calibrated); the pour starts
            only after that check passed on the final measured pose. Any refusal:
            HALT, both arms hold (tube pretilted, mouth above its bottom: no flow; beaker held). Images, overlays,
            post_check<i>.json and numbers -> --out
  L2 left   gate: J6 ONLY to the POUR GATE angle (the largest roll with the mouth still >= liquid_info dry_gate above
            the tube bottom: --liquid-ml x LIQ_VOL_FACTOR stays LIQ_SURF_MARGIN below the lowest lip; and the rim fully
            in both wrist views); gate_meas: both wrists -> LEFT residual |mouth at the
            pour - rim| <= GATE_RES_MAX, the left rim fully measured, the flow point over the left rim; RIGHT: the rim
            fully fitted and its change in the right-TCP frame vs the measure step <= RSELF_GATE_MAX (cancels the
            right hand-eye bias, detects a slip / wrong pose); |left - right| (xy) <= --lr-agree-mm (sanity); else
            unroll (J6 back to the measure pose, confirmed, CPU-checked) + HALT
  L2 left   pour: J6 ONLY the rest of --tilt-deg at VTILT_POUR (flow starts only now, where the liquid reaches the
            lowest lip: dry_onset; lip above the rim), hold --hold s, both wrists monitored at MON_HZ (PourMonitor:
            MON_MISS_ROLL lost rim fit while rolling / MON_MISS_MAX in the hold where the camera model sees it, a left residual >
            MON_RES_MAX or a right-TCP-frame rim change > RSELF_MON_MAX -> the roll stops, unroll at once (the abort path "unroll", CPU-checked from the measured q), HALT);
            unpour
  R2 right  lower --drop (re-planned from the measured pose: the left ascends past a beaker 3 cm lower; with the
            corrected beaker at the receive height the ascent passed it at 1.2 cm < 1.5, plan 11)
  L2 left   ascend (the descent reversed) to pour-high, pretilted
  R2 right  extract to the stage (re-planned)
  L3 left   untilt (tube upright), waits at pour-high
  R2 right  carry back (re-planned), place (re-planned: straight down, the bottom on the table at the measured in-hand
            height), SLOW open, retreat, up, park
  L3 left   back (the transit reversed, EXACTLY the lift-top configuration), lower into the hole, slow open, retreat,
            park

Pour station (--plan searches it, --station x,y,rim_z skips the search): the beaker rim centre / height while held.
Quick stage over a grid (STATION_X / Y / Z): key-pose IK of the left pour + measure poses and the right receive /
receive-low poses, static clearances, rim visibility in the left wrist camera; score = min(joint margins of BOTH arms
incl. J5 (deg), SCORE_DEG_PER_CM x the smallest clearance excess (cm)). The best STATION_FULL stations get the full
plan + the dense check of every sample; the first that passes is used.

Checks on EVERY interpolated sample (capture.plan_slow samples at 100 Hz) of every segment, with the static arm at its
q: safety.SafetyLayer.filter (joint margins incl. J5, dq, TCP / tip / Pika body vs table, workspace, arm-arm capsules)
+ pour_tube's rack / beaker / standing-tube / held-tube / no-flow / lean checks + new:
  * held beaker (solid cylinder, rim diameter, axis from the right TCP: b_local) vs table >= CLR_BEAKER_TABLE, rack >=
    CLR_RACK, left Pika spheres + left arm links >= CLR_BEAKER, held tube >= CLR_TUBE_BEAKER (tube vs beaker: only the
    mouth comes close, never inside before the pour), lean <= BEAKER_LEAN_MAX_DEG
  * in-hand beaker error (before the rim measurement exists): every held-beaker segment up to the measure
    (HAND_ERR_SEGS: r_lift, r_carry, pretilt, r_insert, r_rise, descend, measure) passes again with the beaker
    --hand-err (default 10 mm along the right approach / 3 mm across the self-centring fingers, 8 directions) off its
    model, carried with the right TCP (CPU verdict + GPU screen); r_lift / r_place: beaker bottom >= table -
    B_TABLE_PRESS (it stands on the table, never pushed into it)
  * held tube vs the right Pika spheres + right arm links >= CLR_TUBE_RIGHT
  * arm-arm: link capsules (r 0.035) >= MIN_ARM_DIST always; fine Pika sphere model left vs right >= CLR_PIKA_PIKA and
    links vs the other Pika >= CLR_LINK_PIKA always; the safety layer's coarse capsules (tool capsule r 0.055 to the
    fingertip + rail / housing) >= MIN_ARM_DIST everywhere EXCEPT in NEAR_SEGS. Reason: holding the beaker under the
    tube puts the two TCPs ~10 cm apart (left TCP ~5 cm beside and ~4 cm above the mouth, right TCP 4-5 cm below the
    rim); two 5.5 cm tool capsules + 8 cm need 19 cm -> geometrically impossible. In NEAR_SEGS the plan_slow safety
    layer is a copy with min_arm_dist off (everything else unchanged) and the fine model above replaces it
  * pour station: rim fully in the left wrist image with RIM_VIS_MARGIN_PX margin, <= RIM_OCC_MAX hidden by the right
    Pika / the held tube, at the measuring pose (descend end); ranked by the rim visibility with the beaker
    RIM_ROBUST_SHIFT off its model (no pass criterion)
  * the NOMINAL plan only (user decision A, 2026-10-21): the 8-direction x CORR_MAX correction envelope is NO pass
    criterion (316 of 482 GPU candidates failed only it, beaker vs left Pika 1.26 cm < 1.5); --report-envelope
    prints it (5 / 10 / 15 / 20 mm x 8 directions: which corrections would be safe) as a report. The actual
    correction is CPU-verified at run time (post_correction_check)
Speeds: pour_tube caps (joint 0.15 rad/s, J6 tilt 0.3 rad/s, Cartesian TCP 0.02 m/s); the beaker carry is Cartesian
(TCP on the beaker axis, <= --vlin, cap 0.02 m/s).
Backend (--ik, default auto): on the robot PC the GPU batch planner (plan_batch): tools/gpu_ik.GpuIK (batched cuRobo
IK + batched DLS Cartesian lines, torch FK of the sidecar chain, continuity / band checked on the GPU) and
tools/gpu_check.GpuWorld (every check above as batched torch ops, each limit STRICTER by --gpu-screen-margin, default
2 mm) screen and rank all candidates; the CPU verdict (final_verdict: the unchanged CPU checks on every sample + CPU
FK of the planned waypoints) then runs in rank order and the first CPU PASS is the plan. Without torch / CUDA /
curobo (the Mac) the CPU planner runs (station_quick / plan_station / evaluate). A PASS is always the CPU verdict.
Robot PC, current scene (2026-10-21): full --plan 40-48 s wall (GPU IK + CPU checks before: 349 s, no plan)

--real (robot PC): both arms opened READ-ONLY, re-plan from the measured q (refuses on any FAIL, nothing enabled);
cameras opened (real_env.make_real_cams) and recorded by ultra_lavira_piper.tools.video_rec.VideoRec (--video, default on: a separate
record_cams would hold the cameras); both Pikas opened from cell grippers.<arm>.port only and identified (+-5 mm and
back, typed yes per arm) before any arm is enabled; then segment by segment: printed description + typed "yes"
(calib.capture.confirm), stop file re-checked after every yes, each arm enabled at its first confirmed motion, ONLY
the segment's arm is commanded (one continuous stream per segment, re-checked from the measured q of both arms).
The planning CPU-verdict worker pool (forked before CUDA) is terminated right after the planning; the run-time CPU
verdicts (the re-plan after the LOOK: GPU screen first, then the CPU verdict; r_hand_meas; every correction check)
run in a SPAWN pool (fresh interpreters, no inherited CUDA / CAN / serial / camera handle; e15: 84 s serial with both
arms holding glass), terminated when the run ends; all workers ignore Ctrl-C / SIGHUP (only the parent soft-stops).
--receive-bias-mm dx,dy: the right receives the beaker with its rim this far (world xy) from the planned mouth
landing point (the systematic mouth - rim offset of the measure step pre-compensated IN THE PLAN, every check on the
biased geometry; the pour / flow checks use the held rim - bias). Right close on the glass beaker's straight BODY
(--beaker-body-d 52 mm; the 60 mm --beaker-d is the lip): --beaker-grip-current (0.7 A), lag OR stall contact,
squeeze target body - --beaker-squeeze-max (48 mm, also after a contact), never below body - BEAKER_FLOOR_BELOW
(46 mm); a close without contact that ends at / above the body is NOT holding (refused before the lift). A refused
r_hand_meas runs a slip search (the held rim far below the model: "the beaker slipped down in the hand") and HALTs.
Soft stop (stop file / Ctrl-C / SIGHUP / SIGTERM) or any HALT: both arms HOLD their last targets (motors on), the
grippers keep their last command, ports / cameras / video closed, the script exits; never resumes on its own.

usage (<repo-root>):
  PYTHONDONTWRITEBYTECODE=1 python3 -m ultra_lavira_piper.tools.pour_bimanual --plan [--station 0.06,-0.10,0.905]
      [--ik auto|gpu|cpu] [--report-envelope] [--gpu-consistency] [--save-plan plan.json]
  python -m ultra_lavira_piper.tools.pour_bimanual --real --cell config/cell.json --station x,y,z
      [--tube-xy=-0.224,-0.022 --tube-top-z 0.966 --tube-d 0.016 --beaker-xy=0.119,-0.107 --beaker-rim-z 0.845 ...]
Without a cell.json (Mac) the spec is pour_tube's measured stand-in plus the measured wrist hand-eye (CELL_WRIST_T).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field, replace

import numpy as np

from ultra_lavira_piper.tools import pour_tube as PT
from ultra_lavira_piper.tools import pour_vision as V
from ultra_lavira_piper.tools.pour_tube import (D, R_, Halt, PlanError, Seg, box_dist, fmt, grip_open_slow,
                                               grip_wait, identify_pika, merge, open_pika, stream_path)

HERE = os.path.dirname(os.path.abspath(__file__))
PIPER = os.path.dirname(HERE)
ARMS = ("left", "right")
OTHER = {"left": "right", "right": "left"}
PARK_DEG = PT.PARK_DEG

# ---------------------------------------------------------------------------------------------- measured scene
# current layout (run 2, head camera 2026-10-21, main session): tube (-0.224, -0.022) top 0.966, rack centre
# (-0.144, -0.016) yaw 13 deg top 0.852, beaker (0.119, -0.107) rim 0.845. Tube outer diameter 16 mm (the Pika closed
# to 16.2 mm on it: pad compression), confirmed by the offline video study (~20 mm).
TUBE_XY, TUBE_TOP_Z, TUBE_D, TUBE_LEN = (-0.224, -0.022), 0.966, 0.020, 0.200   # D / length: ruler 2026-10-21
RACK_C, RACK_YAW_DEG, RACK_TOP_Z = (-0.144, -0.016), 13.0, 0.852
# beaker (user ruler 2026-10-22): straight BODY, outer diameter 52 mm at the bottom and at 35 mm (--beaker-body-d: the
# grasp width, close / squeeze / floor / hold window), flared LIP / rim outer diameter 60 mm (--beaker-d: the vision
# rim fit radius, the pour target, the collision cylinder) in the top BEAKER_LIP_H (--beaker-lip-h), height 75 mm ->
# rim z = 0.766 + 0.075. Collision stays the conservative 60 mm straight cylinder over the full height (e16: modelled
# as a 60 mm cylinder also for the grasp -> the squeeze limit stopped at 54 mm > 52: no contact, the beaker slid down
# on r_lift until the lip caught on the fingers)
BEAKER_XY, BEAKER_RIM_Z, BEAKER_D, BEAKER_H = (0.119, -0.107), 0.841, 0.060, 0.075
BEAKER_BODY_D, BEAKER_LIP_H = 0.052, 0.005
BEAKER_BODY_D_RANGE = (0.040, 0.060)
BEAKER_LIP_H_RANGE = (0.0, 0.020)
BEAKER_LIP_CLR = 0.005              # finger (24 mm pad spheres) top along the beaker axis <= lip start - this, at the
                                    # grasp (rigid in the hand: the same at the carry / pour poses), every pitch
GRASP_BELOW_TOP = 0.054     # the deepest grasp the rack allows (tube top - rack top - 6 cm)
# measured wrist hand-eye (cell.json wrist_T_vlink6_cam_cv, 2026-10-20): used only by the no-cell stand-in (Mac)
CELL_WRIST_T = {
    "left": [[-0.004523000205889971, 0.0007066159210587508, 0.9999895215266392, 0.06461036377659006],
             [-0.9998642575953234, 0.01584022134593005, -0.004533626701048343, 0.0078100018060525385],
             [-0.015843258897399737, -0.9998742861388383, 0.0006348747, 0.04128992499223294],
             [0.0, 0.0, 0.0, 1.0]],
    "right": [[0.003671653826195831, 0.012737049967163683, 0.9999121393984145, 0.06546303843381016],
              [-0.9999198916801875, 0.012159044031844979, 0.003516798332807436, 0.009157200169255428],
              [-0.012113182094832309, -0.9998449505830218, 0.012780673424033828, 0.045158440531797225],
              [0.0, 0.0, 0.0, 1.0]]}

# ---------------------------------------------------------------------------------------------- motion design
# hold windows: the Pika read 16.2 mm while holding the 20 mm tube in both real runs (soft pads compress / width
# feedback offset), so the measured width is NOT the object diameter; contact is detected from the command / feedback
# lag (pour_tube.grip_close_slow), the window floor is only the "closed on nothing" limit
TUBE_HOLD_W = (0.012, 0.024)        # left Pika width while holding the 20 mm tube (~16 mm measured)
# the left close's ramp floor below the tube diameter (2026-10-27): the pads stop ~4 mm under d (20 mm tube: contact
# 16.1 mm), the lag rule needs measured > command + GRIP_CONTACT_LAG twice. The 18 mm tube stalled at 13.8-14.2 mm
# while the ramp ended at the 12 mm hold-window floor (lag 1.4-2.4 mm): "never touched" though it was between the
# pads (every pour 2/3 halt since ls1b). Empty fingers follow the command within 0.4 mm and still end at the floor.
TUBE_FLOOR_BELOW = 0.0085


def tube_close_floor(d):
    """the left close's ramp floor for a tube of outer diameter d"""
    return min(TUBE_HOLD_W[0], d - TUBE_FLOOR_BELOW)
BEAKER_HOLD_W = (0.045, 0.060)      # plausible beaker BODY diameters at the grasp height (plan check); the run-time
                                    # hold window is beaker_hold_w (relative to the body diameter)
# right Pika close on the glass beaker BODY d (52 mm). e15 (0.8 A, modelled 60 mm, ramp to the 50 mm floor): no contact
# detected (the compliant pads follow the command, lag <= 1 mm), measured 50.5 mm -> the 52 mm body WAS held (~1.5 mm
# total pad compression). e16 (0.5 A, ramp end 54 mm = 60 - 6): the fingers never touched the 52 mm body -> slipped.
# Now: fast ramp to d + CLOSE_GAP (64 mm), 5 mm/s on; contact = lag (pour_tube rule) OR velocity stall
# (pour_tube.GRIP_STALL_*); the squeeze target is d - --beaker-squeeze-max (default 4 mm: 48 mm), also after an
# earlier contact (command min(contact - --grip-squeeze, d - squeeze max)); HARD floor d - BEAKER_FLOOR_BELOW (46 mm,
# never commanded below); current --beaker-grip-current (default 0.7 A). Holding only if d - BEAKER_FLOOR_BELOW + 1 mm
# <= width <= d + BEAKER_HOLD_ABOVE (47..52.5 mm) AND NOT (no contact detected and width >= d - BEAKER_FREE_BAND): a
# close that ends at / above the body without a contact never touched it (beaker_holding)
BEAKER_GRIP_CURRENT_A = 0.7
BEAKER_SQUEEZE_MAX = 0.004
BEAKER_SQUEEZE_RANGE = (0.002, 0.006)
BEAKER_FLOOR_BELOW = 0.006
BEAKER_HOLD_ABOVE = 0.0005
BEAKER_FREE_BAND = 0.0005
RECEIVE_BIAS_MAX = 0.030            # |--receive-bias-mm| bound (m)
BEAKER_GRASP_H = 0.035              # right TCP (beaker axis) above the table: fingers across the body, far below the rim
BEAKER_GRASP_H_RANGE = (0.030, 0.045)   # 0.045: the long sequence grasps once for the pours AND the handover (user
# 2026-10-25; hr6: at 0.035 the left could not get under the beaker)
BEAKER_PITCHES_DEG = (0, 10, 20, 30, 40)   # approach pitched down about the finger axis (pads stay vertical): the
                                           # beaker is 0.39 m from the right base at 3.5 cm -> 0-20 deg have no IK
BEAKER_YAW_SPAN_DEG = (0, -10, 10, -20, 20, -30, 30)
BEAKER_PRE_BACK = 0.08              # pre-grasp: TCP 8 cm back along the approach (fingertips ~3.5 cm off the beaker)
BEAKER_PRE_UP = 0.06
BEAKER_LIFT = 0.04                  # straight up after the close (>= 3 cm)
BEAKER_LIFT_MIN = 0.03
DROP = 0.03                         # receive-low: the receive pose this much lower; the last move is straight up
STAGE_DIRS_DEG = (180, 90, -90)    # stage direction from receive-low, relative to the right approach yaw (180 = back
                                    # along the approach; +-90 = sideways), first with IK
STAGE_BACK = 0.10                   # stage: receive-low moved this far (horizontal) in the stage direction: the
                                    # carry ends there (full arm-arm rule), r_insert (NEAR) slides in under the tube
# receive yaw of the right approach RELATIVE to the left pour approach + 180 deg (plan 9, 2026-10-21). At the pour the
# left Pika is rolled ~105 deg about its approach axis x_L: its rail (+-11 cm) stands near vertical 10 cm behind the
# left TCP and its body lies 12-15 cm behind it, i.e. everything of the left Pika is on the -x_L side of the beaker.
# The right Pika (30-40 deg pitch) rises 11 cm above the rim behind its TCP, so its body must be on the +x_L side:
# right approach ~ -x_L. A yaw around the right base -> station radial (plans 1-8) put the right body on the -x_L / mouth
# side: Pika-Pika 0.7-1.6 cm (< 2.5) at every station; relative to -x_L every station of the grid has 4.0-5.0 cm
RECV_REL_YAW_DEG = (-60, -45, -75, -30, -90, -15, 0, 15, 30)   # x tilt sign (mirror)
BEAKER_LEAN_MAX_DEG = 5.0
CARRY_YAW_DELAYS = (0.0, 0.4, 0.7)  # r_carry: the yaw turn starts after this fraction of the line (first with IK)
MOUTH_CLEAR = 0.030                 # final LOWEST lip above the rim (pour_tube range 1.5-3.5 cm); 3 cm (not 2.5):
                                    # the rolled left fingers sit ~1.7 cm from the held rim at 2.5 cm (limit 1.5)
PRE_AXIS_DEG = 80.0                 # pretilt / measure pose: tube axis 80 deg from vertical (mouth 3.5 cm above the
                                    # bottom >= DRY_MIN). pour_tube's 75 leaves the rim 0-3 px inside the left wrist
                                    # image edge (the camera rolls with J6); 80 puts it fully in view
# pour station search (beaker rim centre xy / rim height while held)
STATION_X = tuple(np.round(np.arange(-0.02, 0.181, 0.04), 3))   # x < -0.02: the held beaker meets the rack
STATION_Y = tuple(np.round(np.arange(-0.22, 0.021, 0.04), 3))
STATION_Z = (0.89, 0.91)   # rim z: receive-low keeps the beaker bottom >= table + 1 cm (0.766 + 0.01 + DROP +
                                    # BEAKER_H = 0.885, + 5 mm)
STATION_LEFT_YAW_DEG = (0, -10, 10, -20, 20, -30, 30)   # subset of pour_tube.POUR_YAW_SPAN_DEG
# left pour pitch (approach pitched down at the measure / pour pose). The LEFT WRIST camera looks along the approach
# axis: at pour_tube's 10 deg (= grasp pitch) the rim of the beaker under the mouth sits 250 px off the image centre
# and is only 71-78 % in view (>= 10 px margin) at every station / yaw with the tilt sign the right arm can serve (+1);
# 30 deg puts it 100 % in view, 20 deg 88 %. Pour-high stays at the grasp pitch (tube upright: lean 0 in transit), the
# pitch changes during the Cartesian descent while the tube is pretilted (nearly horizontal: it turns mostly about its
# own axis, the no-flow check runs on every sample)
POUR_BETAS_BI_DEG = (25, 20)
TRANSIT_RETREAT = 0.04        # m: out of the rack row before the transit when other tubes stand there (2026-10-26)
TRANSIT_STEPS = (PT.CART_STEP, PT.CART_STEP / 4)   # Cartesian upright transit waypoint spacing (m), coarse first
STATION_FULL = 8                    # stations that get the full plan + dense check (best quick score first)
# GPU batch planner (plan_batch): stations (best quick score first), left pours per station, free beaker grasps, and
# candidates per dense GPU screening round (S2); the CPU verdict then runs in GPU rank order
GPU_STATIONS, GPU_PCS, GPU_GRASPS, GPU_DENSE = 24, 4, 2, 48
# the GPU station grid (search_batch): finer and wider than STATION_X / Y / Z (cheap on the GPU), every left pour option
# of a station kept (station_quick: the 3 best per tilt sign), more pour pitches
STATION_X_GPU = tuple(np.round(np.arange(-0.06, 0.181, 0.02), 3))
STATION_Y_GPU = tuple(np.round(np.arange(-0.26, 0.061, 0.02), 3))
STATION_Z_GPU = (0.89, 0.90, 0.91, 0.92, 0.93)
POUR_BETAS_GPU_DEG = (25, 20, 30, 15)
SCORE_DEG_PER_CM = 5.0              # station score: 1 cm of clearance excess counts like 5 deg of joint margin
# clearances (m)
MIN_ARM_DIST = 0.08                 # = SafetyCfg.min_arm_dist: link capsules always, full capsules outside NEAR_SEGS
CLR_PIKA_PIKA = 0.025               # Pika sphere model left vs right (all segments; the spheres envelope the body)
CLR_LINK_PIKA = 0.05                # arm link capsules vs the other arm's Pika spheres (all segments)
CLR_BEAKER = PT.CLR_BEAKER          # Pika spheres / arm links vs the beaker (1.5 cm)
CLR_BEAKER_TABLE = 0.01             # carried beaker bottom vs table
CLR_TUBE_BEAKER = 0.015             # held tube vs the beaker (standing or held)
CLR_TUBE_RIGHT = 0.015              # held tube vs the right Pika spheres / right links
CLR_OBST_HELD = 0.015               # held tube vs another tube standing in the rack (BScene.obst_tubes)
# the Pika FINGER spheres vs those tubes (user decision 2026-10-23, the neighbour 65 mm away in the rack: the left Pika
# opens only --tube-open-mm (50) around the tube AND the fingers may pass 5 mm from a neighbour; body / links 1.5 cm)
# 2026-10-26 (user decision, code policy): 5 -> 4 mm; a tall (20 mm) neighbour two holes away left 4.9 mm
CLR_OBST_FINGER = 0.004
NEAR_SEGS = ("r_insert", "r_rise", "descend", "measure", "correct", "pour", "unpour", "ascend", "r_lower",
             "r_extract", "gate", "gate_meas", "unroll")
# camera / correction
RIM_VIS_MARGIN_PX, RIM_VIS_MIN, RIM_OCC_MAX = 10.0, 0.90, 0.30   # = the per-frame fit acceptance (0.9 in view) with a
                                                                # 10 px margin for the arm / hand-eye error
RIM_ROBUST_SHIFT = 0.010            # the rim stays >= RIM_VIS_MIN in the left wrist view (RIM_VIS_MARGIN_PX) with the
                                    # beaker this far off its model in any of 8 directions: ranking first, and a pass
                                    # criterion (RIM_ROBUST_REQUIRED, --rim-robust-mm). The first robot plan had the rim
                                    # at u 450..627 px of 640: 5 mm towards 225 deg left 88 % in view -> HALT; e22 / e24
                                    # the held rim 14.5 / 11 mm off its model (left view), e24 measure1 69-73 % in view
                                    # at 10 mm robust (82/76/82 % planned) -> 3/10 frames -> HALT next to a pour
RIM_ROBUST_REQUIRED = False        # e24 scene: no candidate at 15 or 20 mm (the rim sits at u ~520 of 640 in the left
                                    # wrist view under the planned mouth): opt-in only (--rim-robust-mm)
N_MEAS = 10                         # static frames per rim measurement
CORR_MIN, CORR_MAX, CORR_RES_OK, CORR_ITERS = 0.001, 0.02, 0.003, 3
# CORR_RES_OK 3 mm < GATE_RES_MAX 4 mm (review 2026-10-22: hysteresis, a correction accepted at 3.5-4 mm re-measures
# just over 4 mm at the gate with independent frames -> a refused gate on an aligned setup); one more iteration
CORR_MAX_CAP = 0.030                # --corr-max-mm (default CORR_MAX): the bound a user decision may raise it to; the
                                    # move itself is always decided by post_correction_check (CPU, both worlds)
ENV_REPORT_MAGS = (0.005, 0.010, 0.015, 0.020)   # --report-envelope: correction magnitudes x 8 directions (report only)
LIP_RANGE = (0.010, 0.050)          # measured lowest lip above the measured rim at the pour (else HALT)
# PIPER_LIP_MAX (m, env: inherited by the check workers): the user relaxed the upper lip bound for ls1b tube 1
# (2026-10-26: the measured rim 3 mm below the model -> the flow starts 51 mm above it); never above 6 cm
if os.environ.get("PIPER_LIP_MAX"):
    LIP_RANGE = (LIP_RANGE[0], float(os.environ["PIPER_LIP_MAX"]))
    if not 0.050 <= LIP_RANGE[1] <= 0.060:
        raise SystemExit(f"PIPER_LIP_MAX {LIP_RANGE[1]} outside 0.050..0.060 m")
    if PT.MAIN_PROCESS:   # A7: once per run, not once per spawned check / fit worker (17-21 copies per step)
        print(f"[bimanual] lip window {[x * 1000 for x in LIP_RANGE]} mm (PIPER_LIP_MAX; default 10..50)",
              file=sys.stderr)
# in-hand beaker error BEFORE the rim measurement (review 2026-10-21): r_insert / r_rise / descend bring the left Pika
# to 1.9 cm of the held beaker before the camera has measured it, so the plan must hold for the beaker off its model.
# The side grasp closes the two Pika fingers symmetrically on a beaker that slides on the table: across the fingers
# it is centred (pad compression asymmetry only: HAND_ERR_FIN); along the approach it keeps the table placement error
# (head camera: 6-7 mm in run 2 with the 28 mm rim fit, up to ~11-14 mm with the 30 mm one, see the regression
# numbers above): HAND_ERR_APP. Checked as 8 offsets on that ellipse (world horizontal at the grasp, then carried
# with the right TCP) on every held-beaker segment up to and including the measure (HAND_ERR_SEGS), CPU verdict and
# GPU screen (+ its margin); the segments after the measurement are checked at run time in the measured world
# e14 (review 2026-10-22): the head estimate was right to 1.9 mm (right-wrist look offline), yet the held beaker sat
# 11.8 mm along the approach in the right-TCP frame: the error along the approach comes from the GRASP itself (the look
# does not remove it) -> 12 mm (robot --plan e14 scene: 12 mm PASS, descend 1.61 cm; 14.5 mm NO PLAN). Measured at run
# time right after r_lift (r_hand_meas, right wrist: the held rim is rigid in that camera) and every held segment up
# to the measure re-checked with the MEASURED offset before the left comes close (hand_check)
HAND_ERR_APP, HAND_ERR_FIN = 0.012, 0.003
HAND_SPAN = 0.025                   # r_hand_meas fit window around the modelled held rim (> the hand-err ellipse)
HELD_SLIP_MAX = 0.006               # held start: r_hand_meas at H vs the carried offset (long sequence): more = slipped
HELD_SLIP_TOTAL_MAX = 0.010         # ... vs the first step's in-hand offset (a slow creep over the steps)
HAND_ERR_SEGS = ("r_lift", "r_carry", "pretilt", "r_insert", "r_rise", "descend", "measure")
HAND_ERR_SCREEN_MARGIN = 0.001      # GPU screen of the in-hand error cases: 1 mm stricter (the minimum; the nominal
                                    # samples keep --gpu-screen-margin, default 2 mm): the cases are themselves a
                                    # robustness margin on top of the nominal check; the CPU verdict uses the
                                    # official limits for both (robot 2026-10-21: with 2 mm no candidate passes
                                    # 5 mm, with 1 mm the best one passes 10 mm at 1.62 cm, limit 1.5)
B_TABLE_PRESS = 0.001               # r_lift / r_place (the beaker stands on the table): bottom >= table - this
FINGER_Y_OFF = 0.012                # finger sphere centre outside the pad face (sphere radius)
# right-wrist LOOK at the standing beaker before the grasp (user request 2026-10-22: the head camera's beaker on glass
# was blamed for the e14 HALT). r_look: right joint move to a pose whose wrist camera looks DOWN at the rim (steep:
# the rim fit's depth / size ambiguity then lands mostly in z, not in xy: the e14 right-wrist frames at 33 deg
# depression put the z-free fit 4.7 mm off in xy along the view ray, z fixed at the ruler height 0.6 mm), the camera
# LOOK_DIST from the rim centre, the rim fully in view (RIM_VIS_MARGIN_PX) also with the beaker LOOK_MAX off in any of 8
# directions, not hidden by the open right fingers / the left arm + tube (waiting at pour-high), and every sample of
# the move clear of the beaker also when it stands LOOK_MAX off. r_look_meas: N_LOOK static frames -> rim fit (radius
# --beaker-d / 2, height free within +- LOOK_DZ of --beaker-rim-z, LOOK_STARTS starts) -> |measured - head| <= LOOK_MAX:
# the beaker xy / rim z replaced and the right grasp + every later segment RE-PLANNED from the current state (fixed
# station; GPU IK on the robot) + the CPU verdict before any motion; else HALT (nothing touched, the right holds the
# look pose)
LOOK_PITCHES_DEG = (90, 80, 70, 60, 50)       # optical axis depression (~ the approach pitch), steepest first
LOOK_YAW_SPAN_DEG = (0, -20, 20, -40, 40, -60, 60, -90, 90, 180)   # around the right base -> beaker radial
LOOK_DIST = (0.18, 0.15, 0.21, 0.24, 0.13)    # camera -> rim centre (m), first with IK / clear / in view
LOOK_DIST_RANGE = (0.12, 0.25)
# the look's frames: the MAJORITY mode (user decision after e53: the standing glass lip gives a second mode ~6 mm off,
# 3 of 10 frames -> the 0.8 rule HALTed): >= 60 % of the accepted frames within RIM_OUTLIER of their median; a wrong
# mode is ~6 mm, inside the beaker grasp's planned in-hand error (12 mm), and r_hand_meas measures the hand after the lift
LOOK_KEEP_MIN = 0.6
LOOK_MAX = 0.030                    # |measured - head estimate| (xy) bound -> else HALT before the grasp
LOOK_SPAN = 0.045                   # fit window around the head estimate (> LOOK_MAX: a far beaker is measured, then
                                    # refused by the bound with its number, not by a silent fit failure)
LOOK_DZ = 0.006                     # rim height band of the look fit (standing beaker: table + ruler height)
LOOK_STARTS = 6                     # rim_fit starts (pour_vision.rim_fit: multi-modal glass rim)
LOOK_CANDS = 8                      # look poses densely checked (r_look + r_above_pre) before giving up
N_LOOK = 10                         # static frames of the look (>= 8)
# right-wrist rim at the measure pose (user correction 2026-10-22: the right wrist camera sees the held beaker's rim as
# a full ellipse ~10 cm in front of it; the beaker is rigid in that camera): in-hand offset measured directly.
# DECISION A (2026-10-22): the left / right wrist hand-eye calibrations disagree by 13-14 mm on the held beaker (e14),
# so the two absolute rims are NOT fused: the LEFT rim (mouth and rim in the same image) is the alignment measurement
# (correction, measured world, gate residual, monitor residual); the RIGHT one checks its OWN consistency: the held
# rim in the right-TCP frame (rim_ref, rim_in_tcp) must not move vs the measure step by more than RSELF_GATE_MAX at
# the gate / during the correction and RSELF_MON_MAX while monitoring (the right hand-eye bias cancels; a slip or a
# wrong pose does not); |left - right| (xy) is only a loose sanity check <= LR_AGREE_MAX (--lr-agree-mm), logged
LR_AGREE_MAX = 0.020
RSELF_GATE_MAX = 0.004
RSELF_MON_MAX = 0.006
INHAND_DZ = 0.010                   # rim height band of the right in-hand fit (e14: the beaker 5-8 mm low in the hand)
RIGHT_STARTS = 6
# the right wrist's held-rim fits after r_hand_meas (measure, gate, monitor): centred on the rim r_hand_meas measured in
# the right-TCP frame, window +-RIGHT_REF_SPAN (e28 measure0: the rack behind the beaker gave a second mode 6.5 mm off,
# 6 of 10 frames, the true one 1 mm from the reference: 0 accepted around the median -> HALT). A slip larger than this
# leaves no fit -> HALT as before. 5 -> 8 mm (user decision A after e51b: measure0 HALTed with 7 of 10 frames on the
# outer / inner lip mode 5-6 mm off; the right wrist is the L/R sanity only, the left drives): both lip modes fit in
# the window, RIGHT_SANITY's median / outlier rule then keeps the majority mode
RIGHT_REF_SPAN = 0.008
# the right wrist's held-rim measurement at the measure / gate = the L/R SANITY only (user decision after e34: the glass
# lip seen from the right wrist gives two modes ~6.5 mm apart, outer / inner edge, around the r_hand_meas reference):
# frame scatter <= 4 mm, outliers > 6 mm, the median; the right-TCP self checks (between the measurements, at the gate,
# in the monitor) are logged only. The LEFT wrist keeps every strict rule and drives
# keep_min 0.6 (user decision after e54: the gate's right fit, 8 mm window, 7 frames on one lip mode + 3 on the other
# 8 mm off -> the 0.8 rule refused the gate although the left passed): the majority mode, as the look (LOOK_KEEP_MIN)
RIGHT_SANITY = dict(scatter_max=0.004, outlier=0.006, keep_min=0.6)
# r_hand_meas refused -> slip search (slip_search, diagnosis only: the run HALTs either way): the same fit with the
# prior moved down the beaker axis by SLIP_STEPS (xy window SLIP_XY_MAX: the z-free fit slides along the view ray),
# SLIP_FRAMES frames; the best-scoring accepted step > SLIP_MIN below the model = "the beaker slipped down in the hand".
# No slip held rim: ~ -6..-7 mm (the rim fit sits ~6 mm below the ruler rim: LOOK rim 0.835 vs 0.841 in e15 and e16;
# e15 held rim -7.3 mm); e16 (fingers at 54 mm on the 52 mm body): best fit ~50 mm below at score 1.0 px
SLIP_STEPS = tuple(np.arange(0.0, 0.0481, 0.006))
SLIP_XY_MAX = 0.040
SLIP_MIN = 0.020
SLIP_FRAMES = 3
# POUR GATE (user request 2026-10-22): the pour roll is split at the largest J6 angle with the mouth still >= DRY_GATE
# above the tube bottom (no flow) and the rim fully in the left wrist view (GATE_VIS_MIN with RIM_VIS_MARGIN_PX,
# hidden <= RIM_OCC_MAX) and in the right one (RIM_VIS_MIN / RIM_OCC_MAX); there: N_MEAS frames of BOTH wrists ->
# LEFT residual |mouth at the pour - rim| <= GATE_RES_MAX, both rims fully measured, the right rim's change in the
# right-TCP frame <= RSELF_GATE_MAX, |left - right| <= LR_AGREE_MAX (sanity), the predicted flow point over the left
# rim (pour_measured) -> the rest of the roll; else unroll (J6 back to the measure pose, confirmed) + HALT. The roll +
# hold are monitored at MON_HZ (both wrists, single-frame fits around each view's gate rim): MON_MISS_MAX consecutive
# lost fits in a view that the camera model says sees the rim, a left residual > MON_RES_MAX or a right-TCP-frame rim
# change > RSELF_MON_MAX -> the roll stops at once and the tube is unrolled to the measure pose (no flow) without a
# prompt, then HALT
DRY_GATE = 0.005                    # the EMPTY-tube floor of the gate; with liquid the gate is liquid_info's dry_gate
GATE_RES_MAX = 0.004
GATE_RES_CAP, GATE_AGREE_CAP, GATE_SCATTER_CAP = 0.006, 0.004, 0.002   # --gate-*-mm: user-decision caps (res = MON_RES_MAX)
# A3a (user decision 2026-10-28, pol_r3 / pol_r4 pour 3): the LEFT rim fit (starts 1, z free) has competing solutions
# 5-7 mm apart along the camera ray (outer / inner glass lip, scores within 0.05 px; 1 mm of depth = ~0.7 mm in xy):
# pour3 gate 4.1 mm vs pour3_resume gate 2.5 mm at the SAME pose. At the gate and in correct_loop (never the monitor:
# it fits around the gate's own rim, MON_DZ) the left fit also runs PINNED to the right-wrist rim z (+-LEFT_ZPIN_BAND,
# RIGHT_STARTS starts; the two captures then read 3.9 / 4.7 mm). Guard: the pinned fit is used only if it is accepted
# and its median score <= the free fit's + LEFT_ZPIN_SCORE_TOL (pol_r4 pour1: free 0.49 vs pinned 0.90 px -> free);
# decided once per N_MEAS-frame measurement, both fits recorded (gate json / measure json / run.json)
LEFT_ZPIN_BAND, LEFT_ZPIN_SCORE_TOL = 1.5e-3, 0.15
# A3b (user decision 2026-10-28): a gate refused ONLY on the left residual (every reason "left residual ...") -> a
# bounded correction AT THE GATE POSE (no flow: the gate keeps the mouth >= dry_gate above the bottom): correct_loop
# from the gate_meas index (the same post_correction_check of the move + every later segment in every world, the same
# CORR_RES_OK, the cumulative CORR_MAX bound), then gate_check again on fresh frames at the same res_max; at most
# GATE_RETRY times (each correct_loop <= CORR_ITERS moves: <= 6 right-arm moves, <= CORR_MAX in total). Any Halt
# or other error (not the stop file) inside -> unroll (left J6 back to the measure pose, CPU-checked from the
# measured q) THEN the Halt. After the retries a refusal that is STILL only the left residual and <=
# GATE_FALLBACK_RES is accepted ONCE (user, 2026-10-28; logged loudly, recorded in the gate json; <= GATE_RES_CAP);
# anything else -> unroll + HALT as before
GATE_RETRY = 2
GATE_FALLBACK_RES = 0.005
assert GATE_FALLBACK_RES <= GATE_RES_CAP
# LIQUID (review 2026-10-22): "mouth above the bottom" is no-flow only for an EMPTY tube. A tube holding V ml spills
# when the liquid surface reaches the LOWEST mouth lip: tube_capacity (tilted cylinder, inner radius tube_d / 2 -
# TUBE_WALL, round bottom subtracted, surface LIQ_SURF_MARGIN below the lip) must hold LIQ_VOL_FACTOR x V at the gate
# (dry_gate), and V at the flow onset (dry_onset: where the pour really starts, the flow-point check); the measure /
# pretilt / unroll target (PT.DRY_MIN) must hold LIQ_VOL_FACTOR x V too (else PlanError). --liquid-ml (required with
# --real; --plan default LIQUID_ML_PLAN). 200 mm tube, ri 8.5 mm: 5.7 mm dry holds 5.5 ml, 10 mm 12 ml, 30 mm 33 ml
TUBE_WALL = 0.0015
LIQ_SURF_MARGIN = 0.002
LIQ_VOL_FACTOR = 1.2
LIQUID_ML_PLAN = 10.0
GATE_VIS_MIN = 0.98
GATE_FIT_VIS = 0.99                 # every accepted gate fit has >= 99 % of the rim inside the image ("fully measured")
MON_RES_MAX = 0.006
# 2026-10-27 pol_r3 pour 2: ONE left frame read 6.4 mm (the ones around it 3.5 / -, the right view saw the held rim
# fixed within 0.4 mm): a single-frame fit flip, not a slip (15 logged pours: max 2.1-5.7 mm, never 2 frames in a row
# over 6). The residual must now exceed MON_RES_MAX on MON_RES_N consecutive valid left fits, or MON_RES_HARD once
MON_RES_N = 2
MON_RES_HARD = 0.010
MON_HZ = 10.0                       # review 2026-10-22: 3 Hz gave ~3 ticks on a 0.85 s roll (a lost fit aborted at
                                    # 67 % of the roll); one fit (starts=2) ~15-70 ms per view
MON_MISS_ROLL = 1                   # consecutive lost fits that abort WHILE ROLLING (1: the first lost fit stops it)
MON_MISS_MAX = 2                    # ... during the hold (static: one bad frame tolerated)
VTILT_POUR = 0.10                   # J6 rad/s of the monitored gate -> pour roll (o.vtilt 0.25 elsewhere): >= 2 s roll
MON_SPAN, MON_DZ = 0.012, 0.004     # single-frame monitor fit window around the gate rim
MON_STEP_DEG = 5.0                  # camera-model visibility samples of the roll (monitor poses)
WET_B = PT.WET_SEGS + ("unroll", "shake", "drain", "drain_shake", "undrain")   # "unroll": the abort path back from the pour (wet at its start)
# shake (user request after e26, the first full pour: liquid left in the tube): after the pour hold, J6 swings +-SHAKE_DEG
# around the pour pose SHAKE_N times at SHAKE_V rad/s, back to the pour pose, SHAKE_HOLD s for the drops. Checked like
# the pour (every sample: the flow over the rim, clearances) in every world; --shake-n 0 disables
# e32 (user): the shake swings only TOWARDS more tilt (pour pose <-> pour pose + SHAKE_DEG), never back above the pour
# angle (a +-swing raised the mouth half the time)
SHAKE_DEG, SHAKE_N, SHAKE_V, SHAKE_HOLD = 8.0, 4, 1.0, 1.0
# drain (user request after e40: drops still left; "the tube must end VERTICAL"): after the shake the left arm rotates
# the held tube ABOUT ITS MOUTH (the mouth stays over the rim) until the tube axis points straight down (mouth down,
# within DRAIN_TOL_DEG), holds DRAIN_HOLD s, and rotates back the same way (undrain) to the pour pose. Cartesian, IK every
# DRAIN_STEP_DEG, every sample checked like the pour (flow over the rim, clearances); --drain-hold 0 disables
DRAIN_HOLD, DRAIN_STEP_DEG, DRAIN_TOL_DEG = 3.0, 2.0, 0.5
# drain_shake (user 2026-10-23, after e49): at the drain pose, DRAIN_SHAKE_N swings back DRAIN_SHAKE_DEG along the
# drain rotation (about the mouth: the mouth stays over the rim) and forth, then DRAIN_HOLD s; 0 swings: none
DRAIN_SHAKE_N, DRAIN_SHAKE_DEG = 4, 10.0
# e40 scene: mouth-down (0 deg) has no IK anywhere near the pour station (the left Pika holds the tube across its
# fingers: the wrist runs into its limits; a workspace scan found it only at the far right, x 0.15): the drain goes to
# the MOST vertical pose the arm can follow, tried from 0 deg in DRAIN_TILT_STEP_DEG steps up to DRAIN_MAX_TILT_DEG
DRAIN_TILT_STEP_DEG, DRAIN_MAX_TILT_DEG, DRAIN_EVAL_MAX, DRAIN_TIME_MAX = 5.0, 45.0, 40, 20.0
# no drain pose passes (another station / scene) -> the plan goes on WITHOUT the drain (pour + shake as before) and
# says so; the drain never makes a plan fail -- unless --drain-max-deg (user 2026-10-23 "as close to vertical as the
# arm allows"): then a candidate whose drain cannot reach that close to mouth-down is REFUSED (the station search goes
# on), the search gets DRAIN_TIME_REQ s
DRAIN_REQUIRED, DRAIN_TIME_REQ = None, 90.0
# --end-left up_pre (with --end-held; user 2026-10-28 "no home between the tubes"): the left ends at up_pre (above the
# returned tube) instead of park; the next held step whose left starts within END_LEFT_TOL_DEG of the saved q_left
# skips to_park (above_pre: one checked joint move from up_pre(k) to up_pre(k+1))
END_LEFT, END_LEFT_TOL_DEG = "park", 1.0
REDRAIN_TIME_MAX = 60.0   # redrain (run time, both arms holding still): the planned direction + 2 less vertical first
# plan-time drain margins (e55: the planned 30 deg drain failed after the 6 mm correction with the beaker 8 mm low in the
# hand: pika_pika 2.27 < 2.5 cm, lip 3.7 > 3.5 cm; every run e51-e55 measured the held beaker 7.5-8.3 mm lower than the
# model): the planner's drain check also runs with the held beaker DRAIN_PLAN_DZ lower and Pika-Pika DRAIN_PLAN_PIKA
# more, so the chosen drain survives the run-time variation (the run-time checks keep the plain thresholds)
DRAIN_PLAN_DZ, DRAIN_PLAN_PIKA = 0.0, 0.0   # 0.008 / 0.005: no drain at the e55 station (e56 plan) -> off pending a decision
FLOW_SEGS = ("pour", "shake", "drain", "drain_shake", "undrain")   # the flow / pour checks (pour_check, flow_check_liq, pour_measured)
LEFT_SEG_NAMES = ("to_park", "open", "above_pre", "down_pre", "approach", "close", "lift", "transit", "pretilt",
                  "descend", "pour", "unpour", "ascend", "untilt", "back", "lower", "release", "retreat", "up_pre",
                  "park")


@dataclass
class BScene(PT.Scene):
    """beaker_d = the LIP / rim outer diameter (vision rim radius, pour target, collision cylinder over the full
    height: conservative), beaker_body_d = the straight BODY below the lip band beaker_lip_h (grasp / close / hold)"""
    beaker_body_d: float = BEAKER_BODY_D
    beaker_lip_h: float = BEAKER_LIP_H
    beaker_h: float = BEAKER_H
    # OTHER tubes standing in the rack (user 2026-10-23: "the others stay"): ((x, y, top_z, d), ...), vertical
    # cylinders from the table to top_z, checked against both arms (Pika spheres + links, CLR_TUBE), the held tube
    # (CLR_OBST_HELD) and the held beaker (CLR_TUBE_BEAKER) in every segment (World.metrics "obst*")
    obst_tubes: tuple = ()

    def beaker_contact_d(self, h):
        """outer diameter at height h above the beaker bottom: the body below the lip band, the lip in it"""
        return self.beaker_body_d if h < self.beaker_h - self.beaker_lip_h - 1e-9 else self.beaker_d

    def beaker_finger_ds(self):
        """finger-sphere widths of the right Pika holding the beaker (World.spheres / gpu_check "beaker" state): the
        fingers on the body (beaker_body_d, the real pads) AND at the lip diameter (the pre-2026-10-22 model): both
        copies are checked, conservative for every obstacle on either side"""
        return tuple(sorted({float(self.beaker_body_d), float(self.beaker_d)}))


@dataclass
class BOpts(PT.Opts):
    beaker_grasp_h: float = BEAKER_GRASP_H
    beaker_lift: float = BEAKER_LIFT
    drop: float = DROP
    beaker_pitches_deg: tuple = BEAKER_PITCHES_DEG
    beaker_yaws_deg: tuple = BEAKER_YAW_SPAN_DEG   # the grasp yaw offsets from radial tried (in this order)
    station: tuple | None = None
    hand_err: tuple = (HAND_ERR_APP, HAND_ERR_FIN)   # in-hand beaker error cases before the measurement (m)
    liquid_ml: float = LIQUID_ML_PLAN                 # fill of the tube (the gate / flow onset, liquid_info)
    beaker_squeeze_max: float = BEAKER_SQUEEZE_MAX    # right close without a detected contact: ramp end d - this
    receive_bias: tuple = (0.0, 0.0)                  # --receive-bias-mm (m, world xy): planned rim = landing + this
    b_off0: tuple = (0.0, 0.0, 0.0)                   # the carried in-hand offset (right TCP frame, m): --held-state


@dataclass
class BSeg(Seg):
    """pour_tube.Seg + arm (the ONLY arm commanded), beaker (table | held: where the beaker is during the segment),
    near (close-cooperation segment, see NEAR_SEGS), phase (L1 R1 C L2 R2 L3), replan (re-planned at run time from
    the measured q), abort (an abort path: checked from the state before it, the state does NOT advance, never run in
    the normal sequence: "unroll" = the pour roll reversed to the measure pose). tube / open / straddle as in pour_tube
    (open / straddle refer to the moving arm; tube = the left's tube state)."""
    arm: str = "left"
    beaker: str = "table"
    near: bool = False
    phase: str = ""
    replan: bool = False
    abort: bool = False
    dry_min: float | None = None    # no-flow floor of this segment (the gate: liquid_info dry_gate), None: PT.DRY_MIN
    vtilt: float | None = None      # J6 speed of this tilt segment (the monitored pour roll: VTILT_POUR), None: o.vtilt
    tilt_max: float | None = None   # in-rack tilt limit (deg) of this segment, None: PT.INRACK_TILT_DEG (compensate_tube)


@dataclass
class BPlan:
    start: dict
    segs: list
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------- attitude
def beaker_hold_w(d_c):
    """right Pika (hard floor, hold window lo, hi) for a beaker BODY diameter d_c: the close never commands below the
    floor; a close that ends there (squeeze limit at the floor) is NOT holding"""
    floor = d_c - BEAKER_FLOOR_BELOW
    return floor, floor + 0.001, d_c + BEAKER_HOLD_ABOVE


def beaker_holding(w, why, d_c):
    """the right close verdict: (holding, reason). Width inside the hold window AND not "no contact detected with the
    width at / above the body - BEAKER_FREE_BAND" (the fingers never touched it: e16 stopped at 54 mm on 52)"""
    _, lo, hi = beaker_hold_w(d_c)
    if w is None:
        return False, "no width feedback"
    if not lo - 1e-9 <= w <= hi + 1e-9:
        return False, f"width {w * 1000:.1f} mm outside {lo * 1000:.1f}..{hi * 1000:.1f} mm"
    if why not in ("contact", "stall") and w >= d_c - BEAKER_FREE_BAND - 1e-9:
        return False, (f"no contact detected and the width {w * 1000:.1f} mm >= body {d_c * 1000:.1f} - "
                       f"{BEAKER_FREE_BAND * 1000:.1f} mm: the fingers never touched the beaker")
    return True, ""


def beaker_finger_model(C, r, fing, sc):
    """the right Pika spheres holding the beaker: (C (N', 4) vlink6, r, finger mask): every non-finger sphere once, the
    finger spheres once per width of sc.beaker_finger_ds() (body 52 mm = the real pads, lip 60 mm = the old model)"""
    Cs, rs, fs = [C[~fing]], [r[~fing]], [np.zeros(int((~fing).sum()), bool)]
    for d in sc.beaker_finger_ds():
        Cf = C[fing].copy()
        Cf[:, 1] = np.sign(Cf[:, 1]) * (d / 2 + FINGER_Y_OFF)
        Cs.append(Cf)
        rs.append(r[fing])
        fs.append(np.ones(int(fing.sum()), bool))
    return np.concatenate(Cs), np.concatenate(rs), np.concatenate(fs)


def finger_lip_clear(sl, sc, o, b_local, d_finger=None):
    """(clearance m, finger top along the beaker axis above the beaker bottom m): the right finger spheres (24 mm pads,
    the fingers on the body d_finger, default beaker_body_d, sampled every 2 mm along each finger) that come within the
    lip radius of the beaker axis (they could meet the lip) vs the lip start (beaker_h - beaker_lip_h). b_local: the
    beaker axis in the right virtual-link6 frame (the plan's b_local; pitch beta: (-sin beta, 0, cos beta)); the beaker
    is rigid in the hand, so this holds at every carry / pour pose"""
    C, r = sl.body_c, sl.body_r
    f = r < 0.015
    Cf, rf = C[f, :3].copy(), r[f]
    d = sc.beaker_body_d if d_finger is None else d_finger
    Cf[:, 1] = np.sign(Cf[:, 1]) * (d / 2 + FINGER_Y_OFF)
    pts, rad = [], []
    for s_ in (1.0, -1.0):   # each finger: densify between consecutive sphere centres (sorted along x)
        P = Cf[np.sign(Cf[:, 1]) == s_]
        R = rf[np.sign(Cf[:, 1]) == s_]
        k = np.argsort(P[:, 0])
        P, R = P[k], R[k]
        for i in range(len(P) - 1):
            n = max(2, int(np.ceil(np.linalg.norm(P[i + 1] - P[i]) / 0.002)) + 1)
            u = np.linspace(0.0, 1.0, n)[:, None]
            pts.append(P[i] + (P[i + 1] - P[i]) * u)
            rad.append(R[i] + (R[i + 1] - R[i]) * u[:, 0])
    P, R = np.concatenate(pts), np.concatenate(rad)
    b = np.asarray(b_local, float) / np.linalg.norm(b_local)
    v = P - np.r_[sl.spec.tcp_offset, 0.0, 0.0]                  # from the TCP (= the beaker axis at the grasp height)
    along = v @ b
    radial = np.linalg.norm(v - along[:, None] * b, axis=1)
    near = radial - R < sc.beaker_d / 2
    top = o.beaker_grasp_h + float((along + R)[near].max()) if near.any() else o.beaker_grasp_h
    return sc.beaker_h - sc.beaker_lip_h - top, top


def recv_target(sc, o, st):
    """the right TCP's receive target (rise end) for the station st = (x, y, rim z of the pour landing point): the
    beaker grasp point under the station rim + the receive bias (bias3). The ONE formula of every receive-target
    path (station_quick, assemble, plan_batch's IK batch and combos)"""
    return np.r_[st[0], st[1], st[2] - sc.beaker_h + o.beaker_grasp_h] + bias3(o)


def bias3(o):
    """the receive bias (--receive-bias-mm) as a world xyz offset (m): the planned held rim = the pour landing point
    (station) + this (every collision check on that biased geometry); the pour / flow checks and the LEFT wrist
    camera's view of the held beaker use the held rim - this (the expected mouth - rim geometry the bias
    pre-compensates: the left camera measures both and will see the rim under the mouth)"""
    b = getattr(o, "receive_bias", None) or (0.0, 0.0)
    return np.r_[float(b[0]), float(b[1]), 0.0]


def tool_R_v(psi, beta=0.0, roll=0.0):
    """pour_tube.tool_R for arrays (broadcast): (N, 3, 3). Closed form of the same matrix: x_v = (c psi c beta,
    s psi c beta, -s beta), y_v = (-s psi, c psi, 0), z_v = x_v x y_v = (s beta c psi, s beta s psi, c beta), then
    the roll about x_v: columns (x_v, c y_v + s z_v, -s y_v + c z_v). The profile of the GPU planner (robot,
    2026-10-21): 3 M scalar tool_R calls (np.cross / np.c_) were 40 s of the station search"""
    psi, beta, roll = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (psi, beta, roll)))
    cp, sp, cb, sb, cr, sr = np.cos(psi), np.sin(psi), np.cos(beta), np.sin(beta), np.cos(roll), np.sin(roll)
    x = np.stack([cp * cb, sp * cb, -sb], -1)
    y = np.stack([-sp, cp, np.zeros_like(cp)], -1)
    z = np.stack([sb * cp, sb * sp, cb], -1)
    return np.stack([x, cr[:, None] * y + sr[:, None] * z, -sr[:, None] * y + cr[:, None] * z], -1)


def tool_R(psi, beta=0.0, roll=0.0):
    """pour_tube.tool_R (same matrix to ~1e-16, tool_R_v), without the per-call np.cross / np.c_ overhead"""
    return tool_R_v(psi, beta, roll)[0]


# ---------------------------------------------------------------------------------------------- spec / world
def load_bi(cell_path, spec_name="piper_riser01"):
    """(cell or None, spec, SafetyLayer, SafetyLayer for NEAR_SEGS): the robot cell like pour_tube.load_spec, else the
    measured stand-in + the measured wrist hand-eye"""
    from ultra_lavira_piper.safety import SafetyLayer
    cell, spec, sl = PT.load_spec(cell_path, spec_name)
    if cell is None:
        spec = replace(spec, wrist_cam_T_vlink6_cv_arm={a: np.asarray(T, float) for a, T in CELL_WRIST_T.items()})
        sl = SafetyLayer(spec, sl.cfg)
    sl_near = SafetyLayer(spec, replace(sl.cfg, min_arm_dist=-np.inf, log=[]))
    return cell, spec, sl, sl_near


def cyl_axis_dist(P, c, b, r, h0, h1):
    """signed distance of points (N, 3) to a solid cylinder with axis point c, unit axis b, radius r, extent [h0, h1]
    along b (negative inside)"""
    d = np.asarray(P, float) - c
    s = d @ b
    rad = np.linalg.norm(d - s[:, None] * b, axis=1) - r
    ax = np.maximum(h0 - s, s - h1)
    q = np.c_[rad, ax]
    out = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    return np.where(np.all(q <= 0, axis=1), q.max(axis=1), out)


def _pairs_min(A, rA, B, rB):
    """min surface distance between two sphere sets"""
    return float((np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2) - rA[:, None] - rB[None, :]).min())


class World:
    """both arms + tube + beaker: metrics of a joint state (dict, metres / rad) for a segment state"""

    def __init__(self, sl, sc, o, u_local=None, b_local=None):
        self.sl, self.sc, self.o, self.spec = sl, sc, o, sl.spec
        self.g = {a: PT.Geo(sl, sc, a) for a in ARMS}
        if u_local is not None:
            self.g["left"].u_local = np.asarray(u_local, float)
        self.b_local = None if b_local is None else np.asarray(b_local, float)
        # the held beaker's offset from its model IN THE RIGHT TCP FRAME (carried and rotated with the hand): the
        # in-hand error cases of the pre-measurement check (hand_err_offsets) and, at run time, where the left wrist
        # camera saw the rim (measured_world). table_xy: the beaker standing on the table (None: sc.beaker_xy; the
        # measured world after the place: where the measured beaker is set down)
        self.b_off_local = np.asarray(getattr(o, "b_off0", (0.0, 0.0, 0.0)), float).copy()   # nominal: --held-state
        self.table_xy = None
        self.place_dz = 0.0   # run time: r_place re-planned this much higher (the beaker slipped down in the hand)
        self.tag = "nominal"
        # the LEFT wrist camera's view of the held beaker + the right hand (rim visibility / occlusion): shifted by
        # -bias (--receive-bias-mm): the bias pre-compensates the measured mouth - rim offset, so the left camera sees
        # the rim (and the right Pika holding it) at the landing point, where it sees the mouth; the measured world
        # (measured_world: the beaker where the left camera saw it) has no shift
        self.lshift = -bias3(o)
        self.n_links = len(sl.spec.joints)
        self._fk = {}

    def fk(self, arm, q):
        k = (arm, np.asarray(q, float).round(9).tobytes())
        v = self._fk.get(k)
        if v is None:
            if len(self._fk) > 4096:
                self._fk.clear()
            T, tcp = self.g[arm].tcp_R(q)
            caps = self.sl.tool_points(arm, q)[0]
            v = self._fk[k] = (T, tcp, caps)
        return v

    def spheres(self, arm, T, state):
        """(centres, radii, finger mask): state open (pour_tube open copies), beaker (fingers at the held beaker
        surface) or closed (model as is)"""
        g = self.g[arm]
        if state == "open":
            return g.spheres(T, True)
        C, r, fing = g.C, g.r, g.fing
        if state == "beaker":
            C, r, fing = beaker_finger_model(g.C, g.r, g.fing, self.sc)
        return (C @ T.T)[:, :3], r, fing

    def beaker_pose(self, q_right):
        """held beaker: (bottom centre, unit axis, radius) from the right TCP (+ the in-hand offset b_off_local,
        rotated with the TCP)"""
        T, tcp, _ = self.fk("right", q_right)
        b = T[:3, :3] @ self.b_local
        return tcp - self.o.beaker_grasp_h * b + T[:3, :3] @ self.b_off_local, b, self.sc.beaker_d / 2

    def b_off_at(self, q_right):
        """the in-hand offset in the world frame at q_right (m)"""
        return self.fk("right", q_right)[0][:3, :3] @ self.b_off_local

    def table_c(self):
        """bottom centre of the beaker standing on the table"""
        return np.r_[self.sc.beaker_xy if self.table_xy is None else self.table_xy, self.sc.table_z]

    def table_beaker_clear(self, q, seg, grip, xys):
        """min clearance (m) of both arms' Pika spheres (state as in metrics) + link capsules to the STANDING beaker for
        each beaker centre in xys (the r_look check with the beaker off its head estimate: beaker metric only)"""
        sc, mv = self.sc, seg.arm
        st = dict(grip)
        st[mv] = "open" if seg.open else st.get(mv, "closed")
        P, r, L = [], [], []
        for a in ARMS:
            T, _, caps = self.fk(a, q[a])
            S = self.spheres(a, T, st[a])
            P.append(S[0])
            r.append(S[1])
            L.append(self.link_pts(caps))
        P, r, L = np.concatenate(P), np.concatenate(r), np.concatenate(L)
        z = np.array([0.0, 0.0, 1.0])
        h1 = sc.beaker_rim_z - sc.table_z
        lr = self.sl.cfg.link_radius
        return [float(min((cyl_axis_dist(P, np.r_[xy, sc.table_z], z, sc.beaker_d / 2, 0.0, h1) - r).min(),
                          (cyl_axis_dist(L, np.r_[xy, sc.table_z], z, sc.beaker_d / 2, 0.0, h1) - lr).min()))
                for xy in xys]

    def link_pts(self, caps):
        u = np.linspace(0.0, 1.0, 13)
        return np.concatenate([a + (b - a) * u[:, None] for a, b, _ in caps[:self.n_links]])

    def metrics(self, q, seg, grip):
        """q = {left, right}; seg: BSeg (arm, tube, beaker, open, straddle); grip = {arm: open | closed | beaker}
        gripper state of each arm during the segment (seg.open overrides the moving arm)"""
        sc, o, sl = self.sc, self.o, self.sl
        mv = seg.arm
        st = dict(grip)
        st[mv] = "open" if seg.open else st.get(mv, "closed")
        F = {a: self.fk(a, q[a]) for a in ARMS}
        g = self.g[mv]
        qm = np.asarray(q[mv], float)
        mar = np.minimum(qm - g.lo, g.hi - qm)
        m = {"margin": float(mar.min()), "j5": float(mar[4]), "table_tcp": float(F[mv][1][2] - sc.table_z),
             "body_table": sl.body_clearance(mv, qm, F[mv][0])}
        S = {a: self.spheres(a, F[a][0], st[a]) for a in ARMS}
        L = {a: self.link_pts(F[a][2]) for a in ARMS}
        lr = sl.cfg.link_radius
        lo, hi = self.g["left"].box
        # rack: both arms' Pika spheres + links
        m["rack"] = float(min(min((box_dist(sc.rack_local(S[a][0]), lo, hi) - S[a][1]).min(),
                                  (box_dist(sc.rack_local(L[a]), lo, hi) - lr).min()) for a in ARMS))
        rt = sc.tube_d / 2
        # beaker
        rb = sc.beaker_d / 2
        if seg.beaker == "table":
            c, b, h1 = self.table_c(), np.array([0.0, 0.0, 1.0]), sc.beaker_rim_z - sc.table_z
            vals = []
            for a in ARMS:
                P, r, f = S[a]
                keep = ~f if (a == "right" and seg.straddle and mv == "right") else np.ones(len(r), bool)
                vals += [(cyl_axis_dist(P[keep], c, b, rb, 0.0, h1) - r[keep]).min(),
                         (cyl_axis_dist(L[a], c, b, rb, 0.0, h1) - lr).min()]
            m["beaker"] = float(min(vals))
        else:
            c, b, rb = self.beaker_pose(q["right"])
            h1 = sc.beaker_h
            P, r, _ = S["left"]
            m["beaker"] = float(min((cyl_axis_dist(P, c, b, rb, 0.0, h1) - r).min(),
                                    (cyl_axis_dist(L["left"], c, b, rb, 0.0, h1) - lr).min()))
            lean = float(np.arccos(np.clip(b[2], -1.0, 1.0)))
            m["b_lean"] = lean
            m["b_table"] = float(c[2] - rb * np.sin(lean) - sc.table_z)
            ax = c + np.linspace(0.0, h1, 9)[:, None] * b
            m["b_rack"] = float((box_dist(sc.rack_local(ax), lo, hi) - rb).min())
            if seg.tube == "standing":
                tc = np.r_[sc.tube_xy, sc.tube_top_z - sc.tube_len]
                m["b_tube"] = float((cyl_axis_dist(ax, tc, np.array([0, 0, 1.0]), rt, 0.0, sc.tube_len) - rb).min())
        # standing tube vs both Pikas (left fingers excluded while they straddle it)
        if seg.tube == "standing":
            tc = np.r_[sc.tube_xy, sc.tube_top_z - sc.tube_len]
            vals = []
            for a in ARMS:
                P, r, f = S[a]
                keep = ~f if (a == "left" and seg.straddle and mv == "left") else np.ones(len(r), bool)
                vals.append((cyl_axis_dist(P[keep], tc, np.array([0, 0, 1.0]), rt, 0.0, sc.tube_len) - r[keep]).min())
            m["tube_grip"] = float(min(vals))
        elif seg.tube in ("held", "held_in_rack"):
            TL, tcpL, _ = F["left"]
            pts, u, mouth, bot = self.g["left"].held_tube(TL, tcpL, o.grasp_below_top)
            m["dry"] = float(mouth[2] - bot[2])
            P, r, _ = S["right"]
            m["tube_right"] = float(min((np.linalg.norm(pts[:, None] - P[None], axis=2) - r[None] - rt).min(),
                                        (np.linalg.norm(pts[:, None] - L["right"][None], axis=2) - lr - rt).min()))
            if seg.tube == "held":
                m["held_table"] = float((pts[:, 2] - rt).min() - sc.table_z)
                if seg.beaker == "table":
                    cb, bb, hb = self.table_c(), np.array([0, 0, 1.0]), sc.beaker_rim_z - sc.table_z
                else:
                    cb, bb, _ = self.beaker_pose(q["right"])
                    hb = sc.beaker_h
                m["held_beaker"] = float((cyl_axis_dist(pts, cb, bb, rb, 0.0, hb) - rt).min())
                m["held_rack"] = float((box_dist(sc.rack_local(pts), lo, hi) - rt).min())
                m["lean"] = float(np.arccos(np.clip(u[2], -1.0, 1.0)))
            else:
                m["inrack_xy"] = float(np.linalg.norm(tcpL[:2] - np.asarray(sc.tube_xy, float)))
                m["inrack_tilt"] = float(np.arccos(np.clip(u[2], -1.0, 1.0)))
        # the OTHER tubes standing in the rack (sc.obst_tubes): both arms (no finger exclusion), the held tube, the
        # held beaker
        zax = np.array([0.0, 0.0, 1.0])
        for ox, oy, oz, od in getattr(sc, "obst_tubes", ()):
            oc, oh, orr = np.r_[ox, oy, sc.table_z], oz - sc.table_z, od / 2
            for a in ARMS:   # Pika body + links: obst (CLR_TUBE); the finger spheres: obst_fing (CLR_OBST_FINGER)
                P_, r_, f_ = S[a]
                d_ = cyl_axis_dist(P_, oc, zax, orr, 0.0, oh) - r_
                v = min(d_[~f_].min() if (~f_).any() else np.inf, (cyl_axis_dist(L[a], oc, zax, orr, 0.0, oh) - lr).min())
                m["obst"] = float(min(m.get("obst", np.inf), v))
                if f_.any():
                    m["obst_fing"] = float(min(m.get("obst_fing", np.inf), d_[f_].min()))
            if seg.tube in ("held", "held_in_rack"):
                pts_ = self.g["left"].held_tube(F["left"][0], F["left"][1], o.grasp_below_top)[0]
                m["obst_held"] = float(min(m.get("obst_held", np.inf),
                                           (cyl_axis_dist(pts_, oc, zax, orr, 0.0, oh) - rt).min()))
            if seg.beaker != "table":
                cb_, bb_, rb_ = self.beaker_pose(q["right"])
                ax_ = cb_ + np.linspace(0.0, sc.beaker_h, 9)[:, None] * bb_
                m["obst_beaker"] = float(min(m.get("obst_beaker", np.inf),
                                             (cyl_axis_dist(ax_, oc, zax, orr, 0.0, oh) - rb_).min()))
        # arm-arm: coarse safety capsules, link capsules, fine Pika spheres, links vs the other Pika
        m["arm_arm"] = sl.arm_clear({"left": q["left"], "right": q["right"]})
        from ultra_lavira_piper.safety import _seg_dist_v
        cl, cr = F["left"][2][:self.n_links], F["right"][2][:self.n_links]
        A0 = np.repeat(np.array([x[0] for x in cl]), len(cr), 0)
        A1 = np.repeat(np.array([x[1] for x in cl]), len(cr), 0)
        B0 = np.tile(np.array([x[0] for x in cr]), (len(cl), 1))
        B1 = np.tile(np.array([x[1] for x in cr]), (len(cl), 1))
        m["links"] = float(_seg_dist_v(A0, A1, B0, B1).min() - 2 * lr)
        m["pika_pika"] = _pairs_min(S["left"][0], S["left"][1], S["right"][0], S["right"][1])
        m["link_pika"] = float(min((np.linalg.norm(L["left"][:, None] - S["right"][0][None], axis=2)
                                    - lr - S["right"][1][None]).min(),
                                   (np.linalg.norm(L["right"][:, None] - S["left"][0][None], axis=2)
                                    - lr - S["left"][1][None]).min()))
        return m


MIN_KEYS = PT.MIN_KEYS + ("b_table", "b_rack", "b_tube", "tube_right", "links", "pika_pika", "link_pika", "obst",
                          "obst_fing", "obst_held", "obst_beaker")


def bmerge(acc, m):
    for k, v in m.items():
        if k in MIN_KEYS:
            acc[k] = min(acc.get(k, np.inf), v)
        else:
            acc[k] = max(acc.get(k, -np.inf), v)
    return acc


def bviolations(m, seg):
    """threshold violations of a merged metric dict for one BSeg"""
    bad = []
    lim = {"rack": PT.CLR_RACK, "beaker": CLR_BEAKER, "tube_grip": PT.CLR_TUBE, "held_table": PT.CLR_HELD,
           "held_beaker": CLR_TUBE_BEAKER, "held_rack": PT.CLR_HELD, "body_table": PT.CLR_BODY_TABLE,
           "margin": 0.0, "j5": 0.0, "b_table": CLR_BEAKER_TABLE, "b_rack": PT.CLR_RACK, "b_tube": CLR_TUBE_BEAKER,
           "tube_right": CLR_TUBE_RIGHT, "links": MIN_ARM_DIST, "pika_pika": CLR_PIKA_PIKA,
           "link_pika": CLR_LINK_PIKA, "obst": PT.CLR_TUBE, "obst_fing": CLR_OBST_FINGER, "obst_held": CLR_OBST_HELD,
           "obst_beaker": CLR_TUBE_BEAKER}
    if not seg.near:
        lim["arm_arm"] = MIN_ARM_DIST
    if seg.name in ("r_lift", "r_place"):   # straight up from / down onto the table: the beaker stands there;
        lim["b_table"] = -B_TABLE_PRESS      # it must reach the table, never be pushed into it
    for k, v in lim.items():
        if k in m and m[k] < v - 1e-9:
            f, u = (D(1), "deg") if k in ("margin", "j5") else (100, "cm")
            bad.append(f"{k} {m[k] * f:.2f}{u} < {v * f:.1f}")
    if m.get("inrack_xy", 0.0) > PT.INRACK_XY_TOL:
        bad.append(f"in-rack axis offset {m['inrack_xy'] * 1000:.1f} mm > {PT.INRACK_XY_TOL * 1000:.0f}")
    tilt_max = getattr(seg, "tilt_max", None) or PT.INRACK_TILT_DEG
    if D(m.get("inrack_tilt", 0.0)) > tilt_max + 1e-9:
        bad.append(f"in-rack tilt {D(m['inrack_tilt']):.2f} deg > {tilt_max:.2f}")
    dry_min = getattr(seg, "dry_min", None)
    if dry_min is None:
        dry_min = DRY_GATE if seg.name in ("gate", "gate_meas") else PT.DRY_MIN   # the gate: just before the flow
    if seg.name not in WET_B and m.get("dry", np.inf) < dry_min - 1e-9:
        bad.append(f"mouth only {m['dry'] * 100:.1f} cm above the tube bottom (< {dry_min * 100:.1f}: liquid flows) "
                   f"during {seg.name}")
    if seg.name in PT.UPRIGHT_SEGS and D(m.get("lean", 0.0)) > PT.LEAN_MAX_DEG:
        bad.append(f"held tube leans {D(m['lean']):.1f} deg > {PT.LEAN_MAX_DEG} during {seg.name}")
    if D(m.get("b_lean", 0.0)) > BEAKER_LEAN_MAX_DEG:
        bad.append(f"held beaker leans {D(m['b_lean']):.1f} deg > {BEAKER_LEAN_MAX_DEG} during {seg.name}")
    return bad


def tube_capacity(dry, L, ri, margin=0.0):
    """volume (m^3) the tilted tube holds with its liquid surface `margin` below the LOWEST mouth lip, the mouth centre
    `dry` above the bottom centre (cylinder of length L, inner radius ri, the round bottom's missing pi ri^3 / 3
    subtracted: conservative). dry >= L: upright"""
    ct = float(np.clip(dry / L, -1.0, 1.0))
    st = float(np.sqrt(max(0.0, 1.0 - ct * ct)))
    zl = L * ct - ri * st - margin                  # lowest lip height over the bottom centre, minus the margin
    s = (np.arange(400) + 0.5) * (L / 400)
    y = (np.arange(200) + 0.5) * (2 * ri / 200) - ri
    S, Y = np.meshgrid(s, y, indexing="ij")
    w = 2 * np.sqrt(np.maximum(ri * ri - Y * Y, 0.0))
    v = float(np.sum((S * ct + Y * st < zl) * w) * (L / 400) * (2 * ri / 200))
    return max(0.0, v - np.pi * ri ** 3 / 3)


def dry_for_liquid(v, L, ri, margin=0.0):
    """the smallest mouth-above-bottom height whose tube_capacity holds v (m^3); L if even upright it does not"""
    if v <= 0:
        return 0.0
    lo, hi = 0.0, float(L)
    if tube_capacity(hi, L, ri, margin) < v:
        return float(L)
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tube_capacity(mid, L, ri, margin) < v else (lo, mid)
    return hi


def liquid_info(sc, o):
    """the liquid numbers of the pour gate: fill ml, dry_gate (mouth above the bottom where LIQ_VOL_FACTOR x the fill
    stays LIQ_SURF_MARGIN below the lowest lip; >= DRY_GATE), dry_onset (where the fill reaches the lowest lip: the
    real flow start), capacity at the pretilt / measure floor PT.DRY_MIN (ml), the largest safe fill at DRY_GATE"""
    ml = float(getattr(o, "liquid_ml", LIQUID_ML_PLAN))
    L, ri, v = sc.tube_len, sc.tube_d / 2 - TUBE_WALL, ml * 1e-6
    return dict(ml=ml, ri=ri,
                dry_gate=max(DRY_GATE, dry_for_liquid(LIQ_VOL_FACTOR * v, L, ri, LIQ_SURF_MARGIN)),
                dry_onset=dry_for_liquid(v, L, ri, 0.0),
                cap_pretilt_ml=tube_capacity(PT.DRY_MIN, L, ri, LIQ_SURF_MARGIN) * 1e6 / LIQ_VOL_FACTOR,
                cap_drygate_ml=tube_capacity(DRY_GATE, L, ri, LIQ_SURF_MARGIN) * 1e6 / LIQ_VOL_FACTOR)


def flow_check_liq(g, qs, sc, o, dry_onset=0.0):
    """pour_tube.flow_check with the LIQUID flow start: the first pour sample whose mouth is less than dry_onset
    above the tube bottom (liquid_info; 0 = the empty-tube rule mouth below the bottom). (dict, violations)"""
    rt = sc.tube_d / 2
    for q in qs:
        T, tcp = g.tcp_R(q)
        _, u, mouth, bot = g.held_tube(T, tcp, o.grasp_below_top)
        if mouth[2] - bot[2] < dry_onset:
            lip = float(mouth[2] - rt * np.sqrt(max(0.0, 1 - u[2] ** 2)) - sc.beaker_rim_z)
            xy = float(np.linalg.norm(mouth[:2] - np.asarray(sc.beaker_xy, float)))
            bad = []
            if lip > o.mouth_clear + PT.FLOW_LIP_SLACK + 1e-4:
                bad.append(f"flow starts with the lip {lip * 100:.1f} cm above the rim (> "
                           f"{(o.mouth_clear + PT.FLOW_LIP_SLACK) * 100:.1f})")
            if xy > PT.FLOW_XY_TOL:
                bad.append(f"flow starts with the mouth {xy * 100:.1f} cm from the beaker centre (> "
                           f"{PT.FLOW_XY_TOL * 100:.1f})")
            return {"flow_lip_above_rim": lip, "flow_xy_err": xy, "flow_dry": float(mouth[2] - bot[2])}, bad
    return {}, ["pour roll never reaches the flow start (no flow)"]


def hand_err_offsets(inf, e_app=None, e_fin=None):
    """the in-hand error cases (HAND_ERR_APP / HAND_ERR_FIN, 8 directions on the ellipse) as offsets in the right
    TCP frame at the grasp (b_off_local, World.beaker_pose): [(direction deg, (3,) offset)]"""
    he = inf.get("hand_err", (HAND_ERR_APP, HAND_ERR_FIN))
    e_app = he[0] if e_app is None else e_app
    e_fin = he[1] if e_fin is None else e_fin
    psi = float(inf["psi_beaker"])
    Rg = tool_R(psi, inf["beaker_pitch"])
    a, f = np.r_[np.cos(psi), np.sin(psi), 0.0], np.r_[-np.sin(psi), np.cos(psi), 0.0]
    return [(45 * k, Rg.T @ (e_app * np.cos(k * np.pi / 4) * a + e_fin * np.sin(k * np.pi / 4) * f))
            for k in range(8)]


# ---------------------------------------------------------------------------------------------- camera geometry
def cam_T(spec, chain, arm, q):
    """OpenCV wrist camera -> world: FK(arm, q) @ wrist hand-eye (real_env.PiperRealEnv.cam2world_usd without CV2USD)"""
    T = spec.wrist_cam(arm)
    if T is None:
        from ultra_lavira_piper.robot_spec import pika_d405_T_vlink6_cv
        T = pika_d405_T_vlink6_cv()
    return chain.fk(arm, q) @ np.asarray(T, float)


def tcp_in_cam(spec, arm):
    """camera <- TCP frame (4x4): the held object's planned pose in the wrist camera"""
    T = np.eye(4)
    T[0, 3] = spec.tcp_offset
    W = spec.wrist_cam(arm)
    return np.linalg.inv(np.asarray(W, float)) @ T


def rim_visibility(W, q, rim_c=None):
    """rim circle of the held beaker in the LEFT wrist camera at q: (fraction in the image with RIM_VIS_MARGIN_PX,
    fraction hidden by the right Pika spheres / the held tube)"""
    spec, chain = W.spec, W.sl.chain
    Tc = cam_T(spec, chain, "left", q["left"])
    K = V.K_of(V_SIM_F["cam_left_wrist"])
    c, b, rb = W.beaker_pose(q["right"])
    sh = getattr(W, "lshift", np.zeros(3))
    top = c + W.sc.beaker_h * b + sh if rim_c is None else np.asarray(rim_c, float)
    P = V.circle3(top[:2], rb, top[2], 72)
    uv, z = V.project(Tc, K, P)
    vis = V.in_image(uv, RIM_VIS_MARGIN_PX) & (z > 0.03)
    # occluders: right Pika spheres (holding the beaker), the held tube (axis samples, radius D/2)
    T, _, _ = W.fk("right", q["right"])
    S, r, _ = W.spheres("right", T, "beaker")
    S = S + sh
    TL, tcpL, _ = W.fk("left", q["left"])
    pts = W.g["left"].held_tube(TL, tcpL, W.o.grasp_below_top)[0]
    occ_c = np.r_[S, pts]
    occ_r = np.r_[r, np.full(len(pts), W.sc.tube_d / 2)]
    ouv, oz = V.project(Tc, K, occ_c)
    rad = K[0, 0] * occ_r / np.maximum(oz, 1e-3)
    hid = np.zeros(len(P), bool)
    for i in range(len(P)):
        hid[i] = bool(np.any((oz > 0.01) & (oz < z[i]) & (np.linalg.norm(ouv - uv[i], axis=1) < rad)))
    return float(vis.mean()), float(hid.mean())


V_SIM_F = {"cam_head": 288.13254097, "cam_left_wrist": 397.0, "cam_right_wrist": 397.0}   # real_env.SIM_K


def rim_vis_left(bp, q_left, rim_xyz):
    """fraction of the (planned) rim circle inside the left wrist image with RIM_VIS_MARGIN_PX (no occluders)"""
    Tc = cam_T(bp.spec, bp.chain, "left", q_left)
    uv, z = V.project(Tc, V.K_of(V_SIM_F["cam_left_wrist"]), V.circle3(rim_xyz[:2], bp.sc.beaker_d / 2, rim_xyz[2], 72))
    return float((V.in_image(uv, RIM_VIS_MARGIN_PX) & (z > 0.03)).mean())


def cam_view(W, cam_arm, q, P, grip, tube=True, margin=RIM_VIS_MARGIN_PX):
    """world points P (N, 3) in the cam_arm wrist camera at q = {left, right}: (in-image mask with margin px, hidden
    mask, uv). Occluders: the OTHER arm's Pika spheres (state grip[other]), the camera arm's own FINGER spheres only
    (its housing spheres surround the camera itself), the held tube (left, tube=True)"""
    Tc = cam_T(W.spec, W.sl.chain, cam_arm, q[cam_arm])
    K = V.K_of(V_SIM_F[f"cam_{cam_arm}_wrist"])
    sh = getattr(W, "lshift", np.zeros(3)) if cam_arm == "left" else np.zeros(3)   # (left: P = the held rim)
    P = np.asarray(P, float) + sh
    uv, z = V.project(Tc, K, P)
    vis = V.in_image(uv, margin) & (z > 0.03)
    occ_c, occ_r = [], []
    for a in ARMS:
        T, _, _ = W.fk(a, q[a])
        S, r, f = W.spheres(a, T, grip.get(a, "closed"))
        keep = f if a == cam_arm else np.ones(len(r), bool)
        occ_c.append(S[keep] + (sh if a == "right" else 0.0))
        occ_r.append(r[keep])
    if tube:
        TL, tcpL, _ = W.fk("left", q["left"])
        pts = W.g["left"].held_tube(TL, tcpL, W.o.grasp_below_top)[0]
        occ_c.append(pts)
        occ_r.append(np.full(len(pts), W.sc.tube_d / 2))
    occ_c, occ_r = np.concatenate(occ_c), np.concatenate(occ_r)
    ouv, oz = V.project(Tc, K, occ_c)
    rad = K[0, 0] * occ_r / np.maximum(oz, 1e-3)
    front = oz > 0.02
    hid = np.array([bool(np.any(front & (oz < z[i]) & (np.linalg.norm(ouv - uv[i], axis=1) < rad))) for i in range(len(P))])
    return vis, hid, uv


def rim_view(W, cam_arm, q, rim_c, grip, tube=True, margin=RIM_VIS_MARGIN_PX):
    """the rim circle (centre rim_c, radius beaker_d / 2) in the cam_arm wrist camera: (fraction in view, fraction
    hidden)"""
    vis, hid, _ = cam_view(W, cam_arm, q, V.circle3(np.asarray(rim_c)[:2], W.sc.beaker_d / 2, rim_c[2], 72), grip, tube,
                           margin)
    return float(vis.mean()), float(hid.mean())


def held_rim(W, q_right):
    """the held beaker's rim centre (model + b_off_local) at q_right"""
    c, b, _ = W.beaker_pose(q_right)
    return c + W.sc.beaker_h * b


def rot_err_deg(R0, R1):
    """angle (deg) between two rotations (3x3; a 4x4 pose's rotation part)"""
    R0, R1 = np.asarray(R0, float)[:3, :3], np.asarray(R1, float)[:3, :3]
    return float(D(np.arccos(np.clip((np.trace(R0.T @ R1) - 1.0) / 2.0, -1.0, 1.0))))


# ---------------------------------------------------------------------------------------------- Cartesian targets
def t_cart(G0, G1, R):
    """pour_tube.Planner.cart's waypoints: (TCP points every CART_STEP, start excluded, rotations)"""
    G0, G1 = np.asarray(G0, float), np.asarray(G1, float)
    n = max(1, int(np.ceil(np.linalg.norm(G1 - G0) / PT.CART_STEP)))
    return [G0 + (G1 - G0) * i / n for i in range(1, n + 1)], [np.asarray(R, float)] * n


def t_cart_rot(G0, G1, R0, R1, step=PT.CART_STEP):
    """BiPlanner.cart_rot's waypoints: TCP line G0 -> G1, orientation slerped R0 -> R1, every step (m) / 2 step /
    CART_STEP deg"""
    from scipy.spatial.transform import Rotation as Ro
    from scipy.spatial.transform import Slerp
    G0, G1 = np.asarray(G0, float), np.asarray(G1, float)
    sl_ = Slerp([0.0, 1.0], Ro.from_matrix([R0, R1]))
    ang = float(np.linalg.norm((Ro.from_matrix(R0).inv() * Ro.from_matrix(R1)).as_rotvec()))
    n = max(1, int(np.ceil(max(np.linalg.norm(G1 - G0) / step, ang / R_(2.0 * step / PT.CART_STEP)))))
    t = np.arange(1, n + 1) / n
    return [G0 + (G1 - G0) * t_ for t_ in t], list(sl_(t).as_matrix())


def t_transit(G0, G1, R0, R1, step=PT.CART_STEP, retreat=None):
    """the left transit's waypoints: t_cart_rot G0 -> G1, first straight sideways by `retreat` (m, world xy) at the
    lift-top attitude when given (out of the rack row before heading to the station: user 2026-10-26, the tube rack
    anywhere, the other tubes standing next to the held one)"""
    if retreat is None or not np.any(retreat):
        return t_cart_rot(G0, G1, R0, R1, step)
    Gr = np.asarray(G0, float) + np.r_[retreat[0], retreat[1], 0.0]
    P0, R0s = t_cart_rot(G0, Gr, R0, R0, step)
    P1, R1s = t_cart_rot(Gr, G1, R0, R1, step)
    return P0 + P1, R0s + R1s


def t_cart_yaw(G0, G1, psi0, psi1, beta, delay=0.0):
    """BiPlanner.cart_yaw's waypoints: TCP line, yaw psi0 -> psi1 about the vertical only (starting after the fraction
    delay of the line), pitch beta"""
    G0, G1 = np.asarray(G0, float), np.asarray(G1, float)
    dpsi = (psi1 - psi0 + np.pi) % (2 * np.pi) - np.pi
    n = max(1, int(np.ceil(max(np.linalg.norm(G1 - G0) / PT.CART_STEP, abs(dpsi) / R_(2.0)))))
    s = np.arange(1, n + 1) / n
    sy = np.clip((s - delay) / max(1e-9, 1.0 - delay), 0.0, 1.0)
    return [G0 + (G1 - G0) * s_ for s_ in s], list(tool_R_v(psi0 + dpsi * sy, beta))


def margin_work(plan, sl):
    """min joint margin (rad) over every waypoint of both arms except the park pose (evaluate's margin_work)"""
    lo, hi = sl._lims()
    W = np.array([w for seg in plan.segs for w in seg.wps]).reshape(-1, 6)
    W = W[np.max(np.abs(W - R_(PARK_DEG)), axis=1) > 1e-6]
    return float(np.minimum(W - lo, hi - W).min()) if len(W) else np.inf


# ---------------------------------------------------------------------------------------------- planner
class BiPlanner:
    def __init__(self, sl, sl_near, sc, o, start=None, gik=None, held=None, end_held=False):
        """gik: tools/gpu_ik.GpuIK (batched cuRobo IK, every solution re-verified on the CPU) or None (CPU DLS).
        held (long sequence, user 2026-10-25: one grasp, three pours, then the handover): the right already holds the
        beaker at start["right"] (the hold pose H above its spot; --held-state: beaker_pitch, ...): no look / grasp /
        lift, the plan starts with the carry. end_held: the plan ends with the beaker still held at H (r_carry_back;
        no place / release / park of the right)"""
        self.sl, self.sl_near, self.sc, self.o, self.gik = sl, sl_near, sc, o, gik
        self.held, self.end_held = held, bool(end_held)
        self._qcache, self._pending, self._deferred = {}, {}, False   # GPU quick_ik (station search rounds)
        self._roll, self._bgr = {}, {}
        self.spec, self.chain = sl.spec, sl.chain
        self.park = R_(PARK_DEG)
        st = start or {}
        self.start = {a: np.asarray(st.get(a, self.park), float) for a in ARMS}
        self.popt = PT.Opts(grasp_below_top=o.grasp_below_top, lift=o.lift, tilt_deg=o.tilt_deg,
                            mouth_clear=o.mouth_clear, hold_s=o.hold_s, pre_axis_deg=o.pre_axis_deg, vmax=o.vmax,
                            vtilt=o.vtilt, vlin=o.vlin, grasp_pitches_deg=o.grasp_pitches_deg)
        self.other_r = self.start["right"] if held else self.park   # where the right is while the left fetches
        self.pl_L = PT.Planner(sl, sc, "left", self.popt, other_q=self.other_r, start=self.start["left"], gik=gik)
        self.pl_R = PT.Planner(sl, sc, "right", self.popt, other_q=self.park, start=self.start["right"], gik=gik)

    # --------------------------------------------------------- validation
    def validate(self):
        o, sc = self.o, self.sc
        self.pl_L.validate()
        if not BEAKER_GRASP_H_RANGE[0] - 1e-9 <= o.beaker_grasp_h <= BEAKER_GRASP_H_RANGE[1] + 1e-9:
            raise PlanError(f"beaker grasp {o.beaker_grasp_h * 100:.1f} cm above the table outside "
                            f"{BEAKER_GRASP_H_RANGE} (fingers across the body, far below the rim)")
        if o.beaker_lift < BEAKER_LIFT_MIN - 1e-9:
            raise PlanError(f"beaker lift {o.beaker_lift} < {BEAKER_LIFT_MIN}")
        if not 0.0 <= o.drop <= 0.06:
            raise PlanError(f"--drop {o.drop} outside [0, 0.06]")
        dc = sc.beaker_contact_d(o.beaker_grasp_h)
        if not BEAKER_HOLD_W[0] < dc <= BEAKER_HOLD_W[1] + 1e-9 or abs(dc - sc.beaker_body_d) > 1e-9:
            raise PlanError(f"beaker {dc * 1000:.0f} mm at the grasp height: not the body (--beaker-body-d "
                            f"{sc.beaker_body_d * 1000:.0f}) or outside {BEAKER_HOLD_W}")
        for pdeg in o.beaker_pitches_deg:   # the pads stay on the straight body, well below the lip (every pitch)
            b_ = np.r_[-np.sin(R_(pdeg)), 0.0, np.cos(R_(pdeg))]
            clr, top = finger_lip_clear(self.sl, sc, o, b_)
            if clr < BEAKER_LIP_CLR - 1e-9:
                raise PlanError(f"right finger pads reach {top * 1000:.0f} mm up the beaker at pitch {pdeg:g} deg: "
                                f"{clr * 1000:.1f} mm below the lip start "
                                f"{(sc.beaker_h - sc.beaker_lip_h) * 1000:.0f} mm (< {BEAKER_LIP_CLR * 1000:.0f})")
        if not TUBE_HOLD_W[0] < sc.tube_d < TUBE_HOLD_W[1]:
            raise PlanError(f"tube {sc.tube_d * 1000:.0f} mm outside the hold window {TUBE_HOLD_W}")

    # --------------------------------------------------------- IK helpers
    def quick_ik(self, arm, G, R, seed):
        """fast IK for the station search: the seed, then the canonical seeds; q inside the margins or None.
        GPU: answers come from a cache keyed by the target (arm, TCP, rotation) that search_stations fills in batched
        rounds (deferred: a missing target is queued with its seed and reported as None for this round)"""
        if self.gik is not None:
            k = (arm, np.round(np.asarray(G, float), 7).tobytes(), np.round(np.asarray(R, float), 7).tobytes())
            if k in self._qcache:
                q = self._qcache[k]
                return None if q is None else q.copy()
            if self._deferred:
                self._pending.setdefault(k, (arm, np.asarray(G, float), np.asarray(R, float), np.asarray(seed, float)))
                return None
            q, ok = self.gik.solve_tcp(arm, [G], [R], seed, "seed")
            self._qcache[k] = q[0] if ok[0] else None
            return q[0].copy() if ok[0] else None
        pl = self.pl_L if arm == "left" else self.pl_R
        T = pl.T_of(G, R)
        for s0 in [seed] + self.chain.canonical_seeds():
            q, ok, _, _ = self.chain.ik(arm, T, s0, seeds=1, iters=120)
            if ok and not self.sl.margin_violations(arm, q):
                return q
        return None

    def flush_ik(self):
        """GPU: solve every queued quick_ik target, one batch per arm (seeds = the queued seeds)"""
        n = len(self._pending)
        for arm in ARMS:
            items = [(k, v) for k, v in self._pending.items() if v[0] == arm]
            if not items:
                continue
            q, ok = self.gik.solve_tcp(arm, [v[1] for _, v in items], [v[2] for _, v in items],
                                       np.array([v[3] for _, v in items]), "seed")
            for (k, _), qq, kk in zip(items, q, ok):
                self._qcache[k] = qq if kk else None
        self._pending = {}
        return n

    def pre_roll(self, pl, psi, beta, sgn):
        """pour_tube.Planner.pre_roll, memoised (a pure function of the attitude, the tube axis and the options)"""
        k = (round(float(psi), 12), round(float(beta), 12), sgn, pl.g.u_local.tobytes(), pl.o.pre_axis_deg,
             pl.o.tilt_deg)
        if k not in self._roll:   # vectorised over the 0.5 deg roll grid (the same rule as pour_tube)
            lim = np.cos(R_(pl.o.pre_axis_deg)) - 1e-9
            r = np.arange(0.0, pl.o.tilt_deg + 1e-9, 0.5)
            ok = (tool_R_v(psi, beta, sgn * R_(r)) @ pl.g.u_local)[:, 2] >= lim
            self._roll[k] = float(R_(r[ok][-1])) if ok.any() else 0.0
        return self._roll[k]

    def cart_yaw(self, q0, G0, G1, psi0, psi1, beta, what, delay=0.0):
        """right arm Cartesian line G0 -> G1 with the yaw interpolated psi0 -> psi1 (rotation about the vertical only:
        the held beaker stays upright); IK every CART_STEP / 2 deg seeded from the previous waypoint, no branch jump.
        delay: the yaw starts turning only after this fraction of the line (close to the base only the grasp yaw has IK)"""
        return self.pl_R.line(q0, *t_cart_yaw(G0, G1, psi0, psi1, beta, delay), what)

    # --------------------------------------------------------- left / right candidates
    def left_grasps(self):
        gcs, why = self.pl_L.grasp_candidates()
        if not gcs:
            raise PlanError("left: no feasible tube grasp: " + "; ".join(why[:3]))
        return gcs

    def beaker_grasps(self, q_left, grip_left, tube_state="held", first=None):
        """[(rank key, psi, pitch, {pre_up, pre, grasp, lift_top: q})] right side grasps of the standing beaker, static
        poses checked with the left arm at q_left. first: (psi, pitch rad, {key: q} seeds) tried FIRST with its key
        poses seeded from those q (the run-time re-plan after the look: the planned grasp attitude at the measured
        beaker, the same IK branch; seeded from park the CPU DLS flips the wrist 170 deg near this reach limit)"""
        sc, o = self.sc, self.o
        G = np.r_[sc.beaker_xy, sc.table_z + o.beaker_grasp_h]
        base = self.chain.base_T("right")[:3, 3]
        radial = np.arctan2(G[1] - base[1], G[0] - base[0])
        W = World(self.sl, sc, o, self.u_local, None)
        out, why = [], []
        todo = [(pdeg, dd, radial + R_(dd), None) for pdeg in o.beaker_pitches_deg for dd in o.beaker_yaws_deg]
        if first is not None:
            todo = [(D(first[1]), None, float(first[0]), first[2])] + todo
        for pdeg, dd, psi, kseed in todo:
            R = tool_R(psi, R_(pdeg))
            a = R[:, 0]
            keys = {"pre_up": G - BEAKER_PRE_BACK * a + [0, 0, BEAKER_PRE_UP], "pre": G - BEAKER_PRE_BACK * a,
                    "grasp": G, "lift_top": G + [0, 0, o.beaker_lift]}
            qs, seed, tag = {}, self.park, f"beaker pitch {pdeg:g} yaw {D(psi):.0f}" + (" (planned)" if kseed else "")
            mk = (round(float(pdeg), 6), dd if kseed is None else round(float(psi), 9), G.tobytes(), o.beaker_lift)
            if self.gik is not None and mk in self._bgr:   # GPU: the key-pose IK does not depend on q_left
                qs, w_ = self._bgr[mk]
                if w_:
                    why.append(w_)
                    continue
                qs = dict(qs)
            else:
                w_ = None
                for k in ("pre_up", "pre", "grasp", "lift_top"):
                    q = (self.pl_R.ik(keys[k], R, [np.asarray(kseed[k], float)], continuity=True)
                         if kseed is not None else self.pl_R.ik(keys[k], R, [seed]))
                    if q is None:
                        w_ = f"{tag}: no IK at {k}"
                        break
                    qs[k], seed = q, q
                else:
                    try:   # the Cartesian down / approach / lift exist without a branch jump (assemble re-builds)
                        dn = self.pl_R.cart(qs["pre_up"], keys["pre_up"], keys["pre"], R, "r_down_pre")
                        ap = self.pl_R.cart(dn[-1], keys["pre"], G, R, "r_approach")
                        self.pl_R.cart(ap[-1], G, keys["lift_top"], R, "r_lift")
                    except PlanError as e:
                        w_ = f"{tag}: {e}"
                if self.gik is not None:
                    self._bgr[mk] = (dict(qs), w_)
                if w_:
                    why.append(w_)
                    continue
            W.b_local = R.T @ [0.0, 0.0, 1.0]
            chk = [(qs["pre_up"], dict(open=True, beaker="table")),
                   (qs["pre"], dict(open=True, beaker="table")),
                   (qs["grasp"], dict(open=True, beaker="table", straddle=True)),
                   (qs["lift_top"], dict(open=False, beaker="held"))]
            bad = []
            for q, kw in chk:
                s_ = BSeg("k", "joint", [], tube_state, kw["open"], straddle=kw.get("straddle", False),
                          arm="right", beaker=kw["beaker"])
                bad += bviolations(W.metrics({"left": q_left, "right": q}, s_,
                                             {"left": grip_left, "right": "beaker"}), s_)
            if bad:
                why.append(f"{tag}: {bad[:2]}")
                continue
            mg = self.pl_R.margin_of(qs.values())
            out.append(((-1 if kseed is not None else 0 if mg >= PT.PREF_MARGIN else 1, pdeg, -mg), psi, R_(pdeg), qs))
        out.sort(key=lambda c: c[0])
        return out, why

    # --------------------------------------------------------- station search
    def station_quick(self, st, gc_l, beta_r, seeds):
        """quick score of one station (x, y, rim z): (score deg or -inf, info / reason)"""
        sc, o = self.sc, self.o
        sx, sy, rz = st
        pl = self.pl_L
        u_local = self.u_local
        d, rt = o.grasp_below_top, sc.tube_d / 2
        th = R_(o.tilt_deg)
        baseL = self.chain.base_T("left")[:3, 3]
        radL = np.arctan2(sy - baseL[1], sx - baseL[0])
        candL = []
        for dd in STATION_LEFT_YAW_DEG:
            psi = radL + R_(dd)
            for sgn, bdeg in ((sg, b) for b in POUR_BETAS_BI_DEG for sg in (1, -1)):
                beta = R_(bdeg)
                Rt = tool_R(psi, beta, sgn * th)
                u = Rt @ u_local
                if u[2] >= 0:
                    continue
                M = np.r_[sx, sy, rz + o.mouth_clear + rt * np.sqrt(max(0.0, 1 - u[2] ** 2))]
                Gp = M - d * u
                qp = self.quick_ik("left", Gp, Rt, seeds.get(("L", sgn), seeds["L"]))
                if qp is None:
                    continue
                thp = self.pre_roll(pl, psi, beta, sgn)
                qd = qp.copy()
                qd[5] -= sgn * (th - thp)
                if self.sl.margin_violations("left", qd) or thp < R_(30.0):
                    continue
                # pour-high at the GRASP pitch (upright tube bottom >= rim + POUR_HIGH_EXTRA), pretilted
                Rp = tool_R(psi, gc_l[2])
                up = Rp @ u_local
                zh = rz + PT.POUR_HIGH_EXTRA + (sc.tube_len - d) * up[2] + rt * np.sqrt(max(0.0, 1 - up[2] ** 2))
                qh = self.quick_ik("left", np.r_[Gp[:2], max(Gp[2] + 0.02, zh)], Rp, qd)
                if qh is None:
                    continue
                qhu = qh.copy()                    # upright: the left waits here during the right's pick + carry
                qh[5] += sgn * self.pre_roll(pl, psi, gc_l[2], sgn)
                if self.sl.margin_violations("left", qh):
                    continue
                candL.append((self.pl_L.margin_of([qp, qd, qh]), qp, qd, psi, sgn, qh, bdeg, qhu))
        if not candL:
            return -np.inf, "left: no pour IK"
        G = recv_target(sc, o, (sx, sy, rz))

        def recv_cands(psi_l, sgn):
            """right receive (rise end) / receive-low / stage IK for the receive yaws relative to the left approach
            (mirrored with the tilt sign: the tube, and with it the left TCP side, flips)"""
            out = []
            for dd in RECV_REL_YAW_DEG:
                psr = psi_l + np.pi + sgn * R_(dd)
                R = tool_R(psr, beta_r)
                qr = self.quick_ik("right", G, R, seeds.get(("R", dd), seeds["R"]))
                if qr is None:
                    continue
                ql = self.quick_ik("right", G - [0, 0, o.drop], R, qr)
                if ql is None:
                    continue
                for sd in STAGE_DIRS_DEG:
                    ang = psr + R_(sd)
                    qs_ = self.quick_ik("right", G - [0, 0, o.drop] + STAGE_BACK * np.r_[np.cos(ang), np.sin(ang), 0.0],
                                        R, ql)
                    if qs_ is not None:
                        seeds[("R", dd)] = qr
                        out.append((self.pl_R.margin_of([qr, ql, qs_]), qr, ql, psr, qs_, sd))
                        break
            return out
        W = World(self.sl, sc, o, u_local, tool_R(0.0, beta_r).T @ [0.0, 0.0, 1.0])
        grip = {"left": "closed", "right": "beaker"}
        best, why = (-np.inf, None), []
        cls = sorted(candL, key=lambda c: -c[0])
        cls = ([c for c in cls if c[4] > 0][:3] + [c for c in cls if c[4] < 0][:3])   # both tilt signs
        cls = [c for c in cls if rim_vis_left(self, c[2], (sx, sy, rz)) >= RIM_VIS_MIN] or cls[:1]
        for cl in cls:
            gi = self.grasp_ok(cl[7], W)        # the right picks the beaker while the left waits at pour-high
            if gi is None:
                why.append("right: no beaker grasp clear of the left at pour-high")
                continue
            candR = recv_cands(cl[3], cl[4])
            if not candR:
                why.append("right: no receive IK")
                continue
            for cr in sorted(candR, key=lambda c: -c[0]):
                pre = min(D(cl[0]), D(cr[0]))
                if pre <= best[0]:
                    continue
                allm, bad = {}, []
                for name, ql_, qr_ in (("pour", cl[1], cr[1]), ("measure", cl[2], cr[1]),
                                       ("r_rise", cl[5], cr[1]), ("r_insert", cl[5], cr[2]),
                                       ("pretilt", cl[5], cr[4]), ("r_carry", cl[7], cr[4])):
                    s_ = BSeg(name, "joint", [], "held", False, arm="left" if name in ("pour", "measure", "pretilt")
                              else "right", beaker="held", near=name in NEAR_SEGS)
                    mm = W.metrics({"left": ql_, "right": qr_}, s_, grip)
                    bad += bviolations({k: v for k, v in mm.items() if k not in ("margin", "j5")}, s_)
                    bmerge(allm, mm)
                    if bad:
                        break
                if not bad:
                    vis, occ = rim_visibility(W, {"left": cl[2], "right": cr[1]})
                    if vis < RIM_VIS_MIN or occ > RIM_OCC_MAX:
                        bad.append(f"rim in the left wrist view {vis:.2f} / hidden {occ:.2f}")
                if bad:
                    why.append("; ".join(bad[:2]))
                    continue
                exs = {"links": allm["links"] - MIN_ARM_DIST, "pika_pika": allm["pika_pika"] - CLR_PIKA_PIKA,
                       "link_pika": allm["link_pika"] - CLR_LINK_PIKA, "beaker": allm["beaker"] - CLR_BEAKER,
                       "tube_right": allm["tube_right"] - CLR_TUBE_RIGHT,
                       "held_beaker": allm["held_beaker"] - CLR_TUBE_BEAKER}
                lim = min(exs, key=exs.get)
                exc = exs[lim]
                score = min(pre, SCORE_DEG_PER_CM * exc * 100)
                if score > best[0]:
                    best = (float(score), dict(margin_l=cl[0], margin_r=cr[0], excess=exc, lim=lim, vis=vis, occ=occ,
                                               grasp=gi, psi_l=cl[3], sign=cl[4], psi_r=cr[3],
                                               beta=cl[6],
                                               stage=cr[5],
                                               q=dict(pour=cl[1], measure=cl[2], high=cl[5], recv=cr[1],
                                                      low=cr[2], stage=cr[4])))
        if best[1] is None:
            return -np.inf, (why[0] if why else "no pair")
        seeds[("L", best[1]["sign"])] = [c for c in candL if c[3] == best[1]["psi_l"] and c[4] == best[1]["sign"]][0][1]
        return best

    def grasp_ok(self, q_left, W):
        """index of the first free-scene beaker grasp (self.free_grasps) whose key poses stay clear of the left arm
        holding the tube at q_left, or None"""
        b0 = W.b_local
        for i, (_, psi, pitch, k) in enumerate(self.free_grasps[:4]):
            W.b_local = tool_R(psi, pitch).T @ [0.0, 0.0, 1.0]
            bad = []
            for key, kw in (("pre_up", dict(open=True, beaker="table")), ("pre", dict(open=True, beaker="table")),
                            ("grasp", dict(open=True, beaker="table", straddle=True)),
                            ("lift_top", dict(open=False, beaker="held"))):
                if self.held and key != "lift_top":   # held start: the right only ever is at H (= lift-top), closed
                    continue
                s_ = BSeg("k", "joint", [], "held", kw["open"], straddle=kw.get("straddle", False), arm="right",
                          beaker=kw["beaker"])
                bad += bviolations({k_: v for k_, v in W.metrics({"left": q_left, "right": k[key]}, s_,
                                                                 {"left": "closed", "right": "beaker"}).items()
                                    if k_ not in ("margin", "j5")}, s_)
                if bad:
                    break
            if not bad:
                W.b_local = b0
                return i
        W.b_local = b0
        return None

    def search_stations(self, gc_l, beta_r, log=print):
        """quick stage over the STATION_X / Y / Z grid. CPU: station by station. GPU: the same station_quick in
        rounds: every quick_ik target a round reaches without an answer is queued (None for that round), then all
        queued targets are solved in one batch per arm; the dependent targets (pretilt -> pour-high, receive ->
        receive-low -> stage) appear in the next round. The round that queues nothing has every answer and IS the
        result (identical station_quick logic, only the IK source differs)"""
        t0 = time.time()
        grid = [(x, y, z) for z in STATION_Z for x in STATION_X for y in STATION_Y]
        n_ik, rounds = 0, 0
        while True:
            seeds, rows = {"L": self.park, "R": self.park}, []
            self._deferred = self.gik is not None
            try:
                for st in grid:
                    s, info = self.station_quick(st, gc_l, beta_r, seeds)
                    rows.append((s, st, info))
            finally:
                self._deferred = False
            rounds += 1
            if not self._pending:
                break
            n_ik += self.flush_ik()
        rows.sort(key=lambda r: -r[0])
        ok = [r for r in rows if np.isfinite(r[0])]
        log(f"[bimanual] station search: {len(rows)} stations, {len(ok)} pass the quick checks ({time.time() - t0:.1f} s"
            + (f", GPU IK: {rounds} rounds, {n_ik} targets)" if self.gik is not None else ", CPU IK)"))
        return rows

    # --------------------------------------------------------- full plan for one station
    def cart_rot(self, q0, G0, G1, R0, R1, what, step=PT.CART_STEP):
        """left Cartesian line G0 -> G1 with the orientation slerped R0 -> R1; IK every step (m) / 2 step / CART_STEP
        deg seeded from the previous waypoint, no branch jump"""
        return self.pl_L.line(q0, *t_cart_rot(G0, G1, R0, R1, step), what)

    def transit_retreat(self, goal_xy):
        """(dx, dy) the held tube first moves out of the rack row (perpendicular to it, toward the side of goal_xy =
        the pour-high point: a retreat away from it made the transit cross the row, 2026-10-26) before the transit
        when other tubes stand in the rack (TRANSIT_RETREAT); None without obstacle tubes"""
        sc = self.sc
        if not getattr(sc, "obst_tubes", ()) or TRANSIT_RETREAT <= 0:
            return None
        a = np.radians(sc.rack_yaw_deg)
        n = np.r_[-np.sin(a), np.cos(a)]
        side = float(np.dot(np.asarray(goal_xy, float)[:2] - np.asarray(sc.tube_xy, float), n))
        return TRANSIT_RETREAT * np.sign(side or 1.0) * n

    def left_pours(self, pl, scs, gc_l):
        """[(rank key, pc)] like pour_tube.Planner.pour_candidates (same pc keys, so pour_tube's segments() builds the
        left segments), but: pour-high upright at the GRASP pitch, J6 pretilt there, then a Cartesian descent that also
        turns the approach pitch to beta (POUR_BETAS_BI_DEG: the rim in the left wrist view at the measure pose), then
        the J6 pour roll. Ranked: rim fully in the left view first, then the min joint margin"""
        sc, o = scs, self.o
        d, L, rt = o.grasp_below_top, sc.tube_len, sc.tube_d / 2
        th, gp = R_(o.tilt_deg), gc_l[2]
        base = self.chain.base_T("left")[:3, 3]
        radial = np.arctan2(sc.beaker_xy[1] - base[1], sc.beaker_xy[0] - base[0])
        q_lift = gc_l[3]["lift_top"]
        G_lt, R_lt = pl.g.tcp_R(q_lift)[1], tool_R(gc_l[1], gp)
        out, why = [], []
        for bdeg in POUR_BETAS_BI_DEG:
            beta = R_(bdeg)
            for dd in STATION_LEFT_YAW_DEG:
                psi = radial + R_(dd)
                for sgn in (1, -1):
                    tag = f"beta {bdeg} yaw {D(psi):.0f} sign {sgn:+d}"
                    Rt = tool_R(psi, beta, sgn * th)
                    u = Rt @ self.u_local
                    thp0 = self.pre_roll(pl, psi, gp, sgn)     # pretilt at pour-high (grasp pitch)
                    thp1 = self.pre_roll(pl, psi, beta, sgn)   # the same tube axis angle at the pour pitch (measure)
                    if u[2] >= 0 or min(thp0, thp1) < R_(30.0):
                        why.append(f"{tag}: tilt / pretilt geometry")
                        continue
                    M = np.r_[sc.beaker_xy, sc.beaker_rim_z + o.mouth_clear + rt * np.sqrt(max(0.0, 1 - u[2] ** 2))]
                    Gp = M - d * u
                    Rp0, Rq0, Rq1 = tool_R(psi, gp), tool_R(psi, gp, sgn * thp0), tool_R(psi, beta, sgn * thp1)
                    up = Rp0 @ self.u_local
                    zh = sc.beaker_rim_z + PT.POUR_HIGH_EXTRA + (L - d) * up[2] + rt * np.sqrt(max(0.0, 1 - up[2] ** 2))
                    Gh = np.r_[Gp[:2], max(Gp[2] + 0.02, zh)]
                    # transit: Cartesian lift-top -> pour-high, yaw about the vertical only at the grasp pitch (the
                    # tube axis stays exactly vertical; a joint move leaned it 17-30 deg, plan 10). Fallback: IK +
                    # upright_mids
                    tr = None
                    for stp in TRANSIT_STEPS:   # near the wrist singularity (J5 ~ 0) J4 / J6 swing: finer steps
                        try:
                            tr = self.pl_L.line(q_lift, *t_transit(G_lt, Gh, R_lt, Rp0, stp, self.transit_retreat(Gh)),
                                                "transit")
                            break
                        except PlanError:
                            pass
                    qh = tr[-1] if tr else pl.ik(Gh, Rp0, [q_lift])
                    if qh is None:
                        why.append(f"{tag}: no IK at pour-high")
                        continue
                    qt = qh.copy()
                    qt[5] += sgn * thp0
                    T = self.chain.fk("left", qt)
                    if self.sl.margin_violations("left", qt) or np.linalg.norm(T[:3, :3] - Rq0) > 1e-2:
                        why.append(f"{tag}: pretilt J6 outside the margin / does not reproduce the attitude")
                        continue
                    try:
                        qd = self.cart_rot(qt, Gh, Gp, Rq0, Rq1, "descend")
                    except PlanError as e:
                        why.append(f"{tag}: {e}")
                        continue
                    qp = qd[-1].copy()
                    qp[5] += sgn * (th - thp1)
                    T = self.chain.fk("left", qp)
                    if self.sl.margin_violations("left", qp) or np.linalg.norm(
                            T[:3, 3] + T[:3, 0] * self.spec.tcp_offset - Gp) > 2e-3 or np.linalg.norm(T[:3, :3] - Rt) > 1e-2:
                        why.append(f"{tag}: pour roll outside the margin / does not reproduce the tilt")
                        continue
                    mg = pl.margin_of([qh, qt, qp] + qd)
                    vis = rim_vis_left(self, qd[-1], (sc.beaker_xy[0], sc.beaker_xy[1], sc.beaker_rim_z))
                    pc = {"beta": beta, "psi": psi, "sign": sgn, "G_high": Gh, "G_pour": Gp, "mouth": M,
                          "pre_roll": thp0, "pre_roll_measure": thp1, "q_high": qh, "q_tilt": qt, "descend": qd,
                          "q_pour": qp, "margin": mg, "vis": vis, "transit": tr}
                    out.append(((0 if vis >= RIM_VIS_MIN else 1, tr is None, -mg), pc))
        out.sort(key=lambda c: c[0])
        return out, why

    def plan_station(self, st, gc_l, gcs_r_fn, pref=None):
        """candidate BPlans (generator) for station st = (x, y, rim z); PlanError if none. pref: the quick stage's choice (left pour yaw /
        sign, right receive yaw), tried first"""
        pref = pref or {}
        sc, o = self.sc, self.o
        sx, sy, rz = st
        scs = replace(sc, beaker_xy=(sx, sy), beaker_rim_z=rz)
        pl = PT.Planner(self.sl, scs, "left", self.popt, other_q=self.other_r, start=self.start["left"], gik=self.gik)
        pl.grasp_pitch = gc_l[2]
        pl.g.u_local = self.u_local.copy()
        pcs, pwhy = self.left_pours(pl, scs, gc_l)
        if not pcs:
            raise PlanError(f"station {st}: no left pour candidate: " + "; ".join(pwhy[:3]))
        if "sign" in pref:   # the quick stage's left pour (sign, pitch, yaw) first
            pcs.sort(key=lambda c: (c[1]["transit"] is None, c[1]["sign"] != pref["sign"], abs(D(c[1]["beta"]) - pref.get("beta", 0)) > 1e-6,
                                    abs((c[1]["psi"] - pref["psi_l"] + np.pi) % (2 * np.pi) - np.pi), c[0]))
        last, n = None, 0
        for _, pc in pcs[:4]:
            try:
                segsL, infoL = pl.segments(gc_l, pc)
            except PlanError as e:
                last = str(e)
                continue
            gcs_r, rwhy = gcs_r_fn(pc["q_high"])   # R1: the left waits at pour-high (upright tube)
            if "grasp" in pref and pref["grasp"] < len(self.free_grasps):   # the quick stage's grasp first
                g0 = self.free_grasps[pref["grasp"]]
                gcs_r.sort(key=lambda g: (abs(g[1] - g0[1]) + abs(g[2] - g0[2]) > 1e-6, g[0]))
            if not gcs_r:
                last = (f"station {st}: no beaker grasp with the left at pour-high: "
                        f"{[w for w in rwhy if 'no IK' not in w][:2]}")
                continue
            for gc_r in gcs_r[:3]:
                try:
                    yield self.assemble(st, segsL, infoL, pc, gc_r, pref)
                    n += 1
                except PlanError as e:
                    last = str(e)
        if not n:
            raise PlanError(f"station {st}: {last}")

    def upright_mids(self, q_a, q_b, infoL, n=3):
        """left joint waypoints between the lift-top q_a and pour-high q_b with the tube UPRIGHT: IK at n evenly spaced
        TCP points, yaw / approach pitch interpolated (the tube axis u_local stays vertical for any yaw at the grasp
        pitch; the pour pitch beta leans it by |beta - pitch| at most). [] if any IK fails"""
        Ta, ga = self.pl_L.g.tcp_R(q_a)
        Tb, gb = self.pl_L.g.tcp_R(q_b)
        ya, yb = np.arctan2(Ta[1, 0], Ta[0, 0]), np.arctan2(Tb[1, 0], Tb[0, 0])
        pa, pb = infoL["grasp_pitch"], infoL["beta"]
        dy = (yb - ya + np.pi) % (2 * np.pi) - np.pi
        out, q = [], np.asarray(q_a, float)
        for i in range(1, n + 1):
            s_ = i / (n + 1)
            q2 = self.pl_L.ik(ga + (gb - ga) * s_, tool_R(ya + dy * s_, pa + (pb - pa) * s_), [q], continuity=True)
            if q2 is None or np.max(np.abs(q2 - q)) > 1.2:
                return []
            out.append(q2)
            q = q2
        return out

    def assemble(self, st, segsL, infoL, pc, gc_r, pref=None, rpaths=None):
        """the interleaved segment list for one left plan + one beaker grasp. Order (one arm moves at a time; the
        reverse half mirrors the forward half, so every arm pair met on the way back was checked on the way in):
          L1  left: tube grasp, lift, transit (upright) -> pour-high; WAITS there (tube upright). The right is still
              parked: the long left sweep never passes the right arm (plan 10: with the right at the stage the
              transit met the full arm-arm capsules at 0-1 cm < 8 cm at every station)
          R1  right: beaker grasp, lift, carry (upright) to the stage beside receive-low
          L1  left: J6 pretilt (tube calibration frames), tube_cal
          R1  right: insert (slide under the tube), rise to the receive pose
          C   left: descend to the measure pose; measure (+ right correction moves)
          L2  left: pour, unpour
          R2  right: lower (re-planned from the measured pose)
          L2  left: ascend (back to pour-high, pretilted) past the lowered beaker
          R2  right: extract to the stage (re-planned)
          L3  left: untilt (tube upright, waits at pour-high)
          R2  right: carry back, place, slow open, retreat, up, park (PAR_REORDER: carry back BEFORE the untilt;
              PAR_TAIL: the parallel block untilt (+ back) || r_carry_back)
          L3  left: back to EXACTLY lift-top (right parked), lower into the hole, slow open, retreat, up, park"""
        pref = pref or {}
        sc, o = self.sc, self.o
        sx, sy, rz = st
        _, psi_g, beta_r, k = gc_r
        Rg = tool_R(psi_g, beta_r)
        a = Rg[:, 0]
        Gb = np.r_[sc.beaker_xy, sc.table_z + o.beaker_grasp_h]
        Gpre = Gb - BEAKER_PRE_BACK * a
        Grecv = recv_target(sc, o, (sx, sy, rz))
        Glow = Grecv - [0, 0, o.drop]
        if self.held:   # the right holds the beaker at H (start): the carry starts there, H = "above its spot"
            q_h = self.start["right"]
            Gb = self.pl_R.g.tcp_R(q_h)[1] - [0.0, 0.0, o.beaker_lift]
            down, appr, lift = [], [], [q_h]
            if not self.end_held:   # placed at the end: the held grasp's lines, solved downward from H
                Gpre = Gb - BEAKER_PRE_BACK * a
                pd = self.pl_R.cart(q_h, Gb + [0, 0, o.beaker_lift], Gb, Rg, "r_place")
                bk = self.pl_R.cart(pd[-1], Gb, Gpre, Rg, "r_retreat")
                up = self.pl_R.cart(bk[-1], Gpre, Gpre + [0, 0, BEAKER_PRE_UP], Rg, "r_up")
                lift, appr, down = pd[-2::-1] + [q_h], bk[-2::-1] + [pd[-1]], up[-2::-1] + [bk[-1]]
                gc_r = (gc_r[0], psi_g, beta_r, dict(k, pre_up=up[-1]))
                k = gc_r[3]
        if rpaths is not None:   # the GPU batch planner's right paths (plan_batch)
            if not self.held:
                down, appr, lift = rpaths["down"], rpaths["appr"], rpaths["lift"]
            best = (rpaths["psi_r"], rpaths["sd"], rpaths["carry"], rpaths["rise"], rpaths["ins"], rpaths["Gst"])
            return self._assemble(st, segsL, infoL, pc, gc_r, k, psi_g, beta_r, Gb, Grecv, Glow, down, appr, lift, best)
        elif not self.held:
            down = self.pl_R.cart(k["pre_up"], Gpre + [0, 0, BEAKER_PRE_UP], Gpre, Rg, "r_down_pre")
            appr = self.pl_R.cart(down[-1], Gpre, Gb, Rg, "r_approach")
            lift = self.pl_R.cart(appr[-1], Gb, Gb + [0, 0, o.beaker_lift], Rg, "r_lift")
        best, why = None, []
        cands = [(pc["psi"] + np.pi + pc["sign"] * R_(dd), sd) for dd in RECV_REL_YAW_DEG for sd in STAGE_DIRS_DEG]
        if "psi_r" in pref:   # the quick stage's receive yaw / stage direction first, then the nearest yaws
            cands.sort(key=lambda c: (abs((c[0] - pref["psi_r"] + np.pi) % (2 * np.pi) - np.pi) > 1e-6
                                      or c[1] != pref.get("stage"),
                                      abs((c[0] - pref["psi_r"] + np.pi) % (2 * np.pi) - np.pi)))
        for psi_r, sd in cands[:6]:
            try:
                Rr = tool_R(psi_r, beta_r)
                ang = psi_r + R_(sd)
                Gst = Glow + STAGE_BACK * np.r_[np.cos(ang), np.sin(ang), 0.0]
                carry, err, dl = None, None, 0.0
                for delay in CARRY_YAW_DELAYS:
                    try:
                        carry = self.cart_yaw(lift[-1], Gb + [0, 0, o.beaker_lift], Gst, psi_g, psi_r, beta_r,
                                              "r_carry", delay)
                        dl = delay
                        break
                    except PlanError as e:
                        err = e
                if carry is None:
                    raise err
                ins = self.pl_R.cart(carry[-1], Gst, Glow, Rr, "r_insert")
                rise = self.pl_R.cart(ins[-1], Glow, Grecv, Rr, "r_rise")
            except PlanError as e:
                why.append(str(e))
                continue
            best = (psi_r, sd, carry, rise, ins, Gst)
            break
        if best is None:
            raise PlanError("right: no carry / rise path: " + "; ".join(why[:2]))
        plan = self._assemble(st, segsL, infoL, pc, gc_r, k, psi_g, beta_r, Gb, Grecv, Glow, down, appr, lift, best)
        Rr = tool_R(best[0], beta_r)
        plan.info["targets_right"] = {   # the TCP targets of the right lines (fk_check of a run-time re-plan)
            "r_down_pre": t_cart(Gpre + [0, 0, BEAKER_PRE_UP], Gpre, Rg), "r_approach": t_cart(Gpre, Gb, Rg),
            "r_lift": t_cart(Gb, Gb + [0, 0, o.beaker_lift], Rg),
            "r_carry": t_cart_yaw(Gb + [0, 0, o.beaker_lift], best[5], psi_g, best[0], beta_r, dl),
            "r_insert": t_cart(best[5], Glow, Rr), "r_rise": t_cart(Glow, Grecv, Rr)}
        if self.held:
            for k_ in ("r_down_pre", "r_approach", "r_lift"):
                plan.info["targets_right"].pop(k_)
        return plan

    def _assemble(self, st, segsL, infoL, pc, gc_r, k, psi_g, beta_r, Gb, Grecv, Glow, down, appr, lift, best):
        """the segment list (assemble) from the right paths"""
        sc, o = self.sc, self.o
        sx, sy, rz = st
        psi_r, sd, carry, rise, ins, Gst = best
        S = {s_.name: s_ for s_ in segsL}
        q_lt = S["lift"].wps[-1]
        if self.held and self.held.get("q_left") is not None and S["to_park"].wps and np.max(np.abs(
                self.start["left"] - np.asarray(self.held["q_left"], float))) <= R_(END_LEFT_TOL_DEG):
            # the left starts where the previous step left it (up_pre over the returned tube): no park in between
            S["to_park"] = replace(S["to_park"], wps=[], desc="(the left starts at the previous step's end: no park)")
        if pc.get("transit"):   # Cartesian upright carry (left_pours); back = the same path reversed
            S["transit"] = replace(S["transit"], kind="cart", wps=list(pc["transit"]),
                                   desc=f"Cartesian lift-top -> pour-high (TCP {np.round(pc['G_high'], 3).tolist()}, "
                                        f"<= {o.vlin * 100:.1f} cm/s), yaw about the vertical only at the grasp pitch "
                                        f"{D(infoL['grasp_pitch']):.0f} deg: tube upright")
            S["back"] = replace(S["back"], kind="cart", wps=list(pc["transit"][-2::-1]) + [q_lt],
                                desc="the transit reversed (Cartesian, tube upright) back to EXACTLY the lift-top "
                                     "configuration")
        else:
            mids = self.upright_mids(q_lt, pc["q_high"], infoL)
            if mids:   # transit / back through upright IK waypoints (a single joint move can lean the tube > 15 deg)
                S["transit"] = replace(S["transit"], wps=mids + [pc["q_high"]])
                S["back"] = replace(S["back"], wps=mids[::-1] + [q_lt])
            S["transit"] = replace(S["transit"], desc=f"joint move lift-top -> pour-high through upright IK waypoints "
                                   f"(TCP {np.round(pc['G_high'], 3).tolist()}, approach at the grasp pitch "
                                   f"{D(infoL['grasp_pitch']):.0f} deg: tube upright)")
        S["descend"] = replace(S["descend"], desc=f"straight down {(pc['G_high'][2] - pc['G_pour'][2]) * 100:.1f} cm to "
                               f"the measure pose (= the pour TCP), approach pitch {D(infoL['grasp_pitch']):.0f} -> "
                               f"{D(pc['beta']):.0f} deg on the way, tube pretilted: no flow")

        def L(name, phase, beaker):
            s_ = S[name]
            return BSeg(s_.name, s_.kind, s_.wps, s_.tube, s_.open, s_.straddle, s_.grip, s_.hold_s, s_.desc,
                        arm="left", beaker=beaker, near=name in NEAR_SEGS, phase=phase)

        def Rs(name, kind, wps, open_, desc, phase, straddle=False, grip=None, beaker="held", replan=False):
            return BSeg(name, kind, wps, "held", open_, straddle, grip, 0.0, desc, arm="right", beaker=beaker,
                        near=name in NEAR_SEGS, phase=phase, replan=replan)
        dc = sc.beaker_contact_d(o.beaker_grasp_h)
        hb = "held" if self.held else "table"   # where the beaker is while the left fetches the tube
        if self.held:   # marker: the right holds the beaker from the start (grip_states -> "beaker"; never commanded)
            # the tube still stands in the rack here (the left is at park): "held" would hang the tube below the
            # parked Pika (tube 1, 20 cm: 1.5 cm above the table -> a false held_table refusal of a tube-1 resume)
            segs = [BSeg("r_held", "grip", [], "standing", False, False, 0.0, arm="right", beaker="held", phase="R1",
                         desc="(the right already holds the beaker at H: no command)"), L("to_park", "L1", hb)]
        else:
            rpark = [self.park] if np.max(np.abs(self.start["right"] - self.park)) > R_(0.2) else []
            segs = [L("to_park", "L1", "table"),
                    BSeg("r_to_park", "joint", rpark, "standing", False, arm="right", beaker="table", phase="L1",
                         desc="right arm: start -> park pose (gripper unchanged)")]
        segs += [L(n, "L1", hb) for n in ("open", "above_pre", "down_pre", "approach", "close", "lift", "transit")]
        rgrasp = [] if self.held else [
                 Rs("r_open", "grip", [], True, f"right Pika open to {PT.OPEN_W * 1000:.0f} mm", "R1", grip=PT.OPEN_W,
                    beaker="table"),
                 Rs("r_above_pre", "joint", [k["pre_up"]], True,
                    f"right: joint move to {BEAKER_PRE_UP * 100:.0f} cm above the beaker pre-grasp (approach yaw "
                    f"{D(psi_g):.1f} deg pitched down {D(beta_r):.0f} deg, fingers horizontal)", "R1", beaker="table"),
                 Rs("r_down_pre", "cart", down, True, f"right: straight down {BEAKER_PRE_UP * 100:.0f} cm to the "
                    f"pre-grasp ({BEAKER_PRE_BACK * 100:.0f} cm behind the beaker axis)", "R1", beaker="table"),
                 Rs("r_approach", "cart", appr, True, f"right: straight {BEAKER_PRE_BACK * 100:.0f} cm along the "
                    f"approach axis: beaker between the open fingers, TCP {o.beaker_grasp_h * 100:.1f} cm above the "
                    f"table", "R1", straddle=True, beaker="table"),
                 Rs("r_close", "grip", [], False, f"right Pika SLOW close on the GLASS beaker BODY ({dc * 1000:.0f} mm"
                    f" at {o.beaker_grasp_h * 100:.1f} cm; lip {sc.beaker_d * 1000:.0f} mm): to body+"
                    f"{PT.CLOSE_GAP * 1000:.0f} mm at 20 mm/s, then 5 mm/s, squeeze target "
                    f"{(dc - o.beaker_squeeze_max) * 1000:.1f} mm (also after a contact), never below "
                    f"{beaker_hold_w(dc)[0] * 1000:.1f}; holding only if {beaker_hold_w(dc)[1] * 1000:.1f} <= width <= "
                    f"{beaker_hold_w(dc)[2] * 1000:.1f} mm and not (no contact and width >= "
                    f"{(dc - BEAKER_FREE_BAND) * 1000:.1f}: never touched)", "R1", straddle=True, grip=0.0,
                    beaker="table"),
                 Rs("r_lift", "cart", lift, False, f"right: straight up {o.beaker_lift * 100:.0f} cm with the beaker",
                    "R1")]
        segs += rgrasp + [Rs("r_carry", "cart", carry, False, f"right: carry the beaker upright (Cartesian, yaw {D(psi_g):.0f} "
                    f"-> {D(psi_r):.0f} deg about the vertical, <= {o.vlin * 100:.1f} cm/s) to the stage "
                    f"{STAGE_BACK * 100:.0f} cm beside the receive-low pose", "R1")]
        segs.append(L("pretilt", "L1", "held"))
        segs.append(BSeg("tube_cal", "vision", [], "held", False, arm="left", beaker="held", phase="L1",
                         desc="left wrist camera: tube mouth from the frames recorded during the pretilt roll "
                              "(no motion)"))
        segs += [Rs("r_insert", "cart", ins, False, f"right: slide the beaker {STAGE_BACK * 100:.0f} cm in under "
                    f"the tube ({o.drop * 100:.0f} cm below the receive pose)", "R1"),
                 Rs("r_rise", "cart", rise, False, f"right: straight up {o.drop * 100:.0f} cm: rim {rz:.3f}, under "
                    f"the planned mouth (lowest lip {o.mouth_clear * 100:.1f} cm above the rim after the pour roll)",
                    "R1")]
        segs.append(L("descend", "C", "held"))     # the left comes down to the measure pose over the held beaker
        segs.append(BSeg("measure", "vision", [], "held", False, arm="right", beaker="held", near=True, phase="C",
                         desc=f"left wrist camera: {N_MEAS} static frames -> rim; mouth at the pour from the tube "
                              f"calibration; offset <= {CORR_MAX * 1000:.0f} mm -> right arm moves the beaker "
                              f"(re-measured, residual <= {CORR_RES_OK * 1000:.0f} mm, <= {CORR_ITERS} moves), else HALT"))
        segs += [L(n, "L2", "held") for n in ("pour", "unpour")]
        segs += [Rs("r_lower", "cart", rise[-2::-1] + [ins[-1]], False,
                    f"right: straight down {o.drop * 100:.0f} cm (re-planned from the measured pose)", "R2", replan=True),
                 L("ascend", "L2", "held"),
                 Rs("r_extract", "cart", ins[-2::-1] + [carry[-1]], False,
                    f"right: slide the beaker {STAGE_BACK * 100:.0f} cm out to the stage (re-planned)", "R2",
                    replan=True)]
        segs.append(L("untilt", "L3", "held"))
        segs.append(Rs("r_carry_back", "cart", carry[-2::-1] + [lift[-1]], False,
                       "right: carry the beaker back above its spot (re-planned from the measured pose)" +
                       (": HOLDS it there (the next pour / the handover)" if self.end_held else ""), "R2",
                       replan=True))
        segs = par_reorder(segs)   # r5 item 8 (PAR_REORDER, off): r_carry_back before the untilt
        rplace = [] if self.end_held else [
                 Rs("r_place", "cart", lift[-2::-1] + [appr[-1]], False,
                    f"right: the lift reversed: beaker down {o.beaker_lift * 100:.0f} cm onto its spot (re-planned: "
                    f"the bottom on the table at the measured in-hand height)", "R2", replan=True),
                 Rs("r_release", "grip", [], True, f"right Pika SLOW open to {PT.OPEN_W * 1000:.0f} mm", "R2",
                    straddle=True, grip=PT.OPEN_W, beaker="table"),
                 Rs("r_retreat", "cart", appr[-2::-1] + [down[-1]], True,
                    f"right: straight back {BEAKER_PRE_BACK * 100:.0f} cm", "R2", straddle=True, beaker="table"),
                 Rs("r_up", "cart", down[-2::-1] + [k["pre_up"]], True, f"right: straight up "
                    f"{BEAKER_PRE_UP * 100:.0f} cm", "R2", beaker="table"),
                 Rs("r_park", "joint", [self.park], True, "right: joint move to the park pose", "R2", beaker="table")]
        segs += rplace
        tail = ("back", "lower", "release", "retreat", "up_pre") + (() if self.end_held and END_LEFT == "up_pre"
                                                                     else ("park",))
        segs += [L(n, "L3", "held" if self.end_held else "table") for n in tail]
        info = dict(infoL)
        info.update(station=tuple(st), psi_beaker=psi_g, beaker_pitch=beta_r, psi_recv=psi_r, stage_dir=sd,
                    b_local=tool_R(psi_g, beta_r).T @ [0.0, 0.0, 1.0], G_recv=Grecv, G_low=Glow,
                    G_beaker=Gb, G_stage=Gst, q_measure=pc["descend"][-1], q_pour=pc["q_pour"], q_recv=rise[-1],
                    q_tilt=pc["q_tilt"], q_beaker_lift=lift[-1], q_beaker=appr[-1] if appr else lift[-1],
                    q_stage=carry[-1], pc=pc, hand_err=tuple(float(v) for v in o.hand_err))
        if self.held:   # the original grasp (measured_world: where the beaker would stand after a place)
            info.update(held=True, q_beaker=np.asarray(self.held.get("q_beaker", lift[-1]), float))
        if self.end_held:
            info["end_held"] = True
            info["end_left"] = END_LEFT
        return BPlan({a_: self.start[a_].copy() for a_ in ARMS}, segs, info)

    # --------------------------------------------------------- top level
    def setup(self, log=print):
        """tube grasp (pour_tube ranking, the best one) + the free-scene beaker grasps; returns (gc_l, beta_r)"""
        self.validate()
        gc_l = self.left_grasps()[0]   # the search is the expensive part: the best tube grasp only
        self.u_local = tool_R(gc_l[1], gc_l[2]).T @ [0.0, 0.0, 1.0]
        self.pl_L.grasp_pitch = gc_l[2]
        self.pl_L.g.u_local = self.u_local.copy()
        if self.held:   # the executed grasp: the right's attitude at H (upright beaker: yaw + pitch, no roll)
            q_h = self.start["right"]
            T = self.pl_R.g.tcp_R(q_h)[0]
            psi, beta_r = float(np.arctan2(T[1, 0], T[0, 0])), float(self.held["beaker_pitch"])
            if rot_err_deg(T, tool_R(psi, beta_r)) > 1.0:
                raise PlanError(f"held start: the right at H is {rot_err_deg(T, tool_R(psi, beta_r)):.1f} deg from "
                                f"yaw {D(psi):.1f} / pitch {D(beta_r):.1f} deg (the held-state grasp)")
            self.free_grasps = [(0.0, psi, beta_r, {"pre_up": q_h, "lift_top": q_h})]
            return gc_l, beta_r
        # beaker grasps in the free scene (left parked, tube in the rack): the station search needs the grasp
        # pitch (b_local); each station re-checks them with the left waiting at pour-high
        gr0, rwhy = self.beaker_grasps(self.park, "closed", "standing")
        if not gr0:
            raise PlanError("right: no beaker grasp: " + "; ".join(rwhy[:3]))
        beta_r = gr0[0][2]
        self.free_grasps = [g for g in gr0 if abs(g[2] - beta_r) < 1e-9]   # same pitch: b_local of the search
        return gc_l, beta_r

    def plan(self, log=print):
        """(BPlan | None, rows, ok, reasons). GPU (gik + torch): plan_batch (GPU screening + ranking, CPU verdict of
        the chosen plan); CPU: station by station, the CPU checks on every candidate"""
        if self.held and self.o.station is None:
            raise PlanError("a held start needs --station (the station search grasps from the table)")
        if self.gik is not None and not getattr(self, "cpu_only", False):
            return self.plan_batch(log)
        t0 = time.time()
        reasons = []
        gc_l, beta_r = self.setup(log)
        if self.o.station is not None:   # the quick stage of that one station: its left pour / receive yaw first
            sq, qi = self.station_quick(tuple(self.o.station), gc_l, beta_r, {"L": self.park, "R": self.park})
            if not np.isfinite(sq):
                log(f"[bimanual] station {tuple(self.o.station)}: the quick checks fail ({str(qi)[:160]}), "
                    f"planning it without a preference")
            cands = [(sq, tuple(self.o.station), qi if np.isfinite(sq) else {})]
        else:
            rows = self.search_stations(gc_l, beta_r, log)
            cands = [r for r in rows if np.isfinite(r[0])][:STATION_FULL]
            if not cands:
                return None, None, False, ["no station passes the quick checks: " + "; ".join(
                    sorted({str(r[2])[:80] for r in rows})[:4])]
        self.prof = {"setup + station search": time.time() - t0}
        self.n_verdicts = 0
        for sq, st, qi in cands:
            try:
                grf = ((lambda qm: (list(self.free_grasps), [])) if self.held
                       else (lambda qm: self.beaker_grasps(qm, "closed")))
                for plan in self.plan_station(st, gc_l, grf, qi):
                    plan.info["station_quick"] = (sq, qi)
                    # the NOMINAL plan only (user decision A, 2026-10-21): the correction envelope is no pass
                    # criterion; the actual correction move is CPU-verified at run time (post_correction_check)
                    try:   # + the right-wrist look and the pour gate (part of the verdict below)
                        plan = augment(self, plan, log=log)
                    except PlanError as e:
                        reasons.append(f"station {st}: {e}")
                        continue
                    self.n_verdicts += 1
                    rows_, ok = evaluate(plan, self, fail_fast=True)
                    if ok:   # fail_fast with ok: every segment was evaluated, the rows are complete
                        ok = not fk_check(plan, self)
                    if ok:
                        if getattr(self, "report_envelope", False):
                            plan.info["envelope"] = envelope(plan, self)[1]
                            plan.info["envelope_mags"] = (CORR_MAX,)
                        self.prof["candidates + CPU checks"] = time.time() - t0 - self.prof["setup + station search"]
                        return plan, rows_, ok, reasons
                    reasons.append(f"station {st}: " + "; ".join(f"{r[0].name}: {b}" for r in rows_
                                                                 for b in r[4])[:300])
            except PlanError as e:
                reasons.append(str(e))
        return None, None, False, reasons

    # --------------------------------------------------------- GPU batch planner
    def lines_gpu(self, arm, items):
        """[(q0, Gs, Rs)] -> [(joint path (list) or None, reason)]: ONE batched DLS march on the GPU
        (tools/gpu_ik.GpuIK.lines: the CPU Planner.line semantics, continuity / band checked on the GPU)"""
        if not items:
            return []
        res = self.gik.lines(arm, [it[0] for it in items], [it[1] for it in items], [it[2] for it in items])
        return [([q for q in Q], "") if k is None else (None, f"{why} at waypoint {k}") for Q, k, why in res]

    def search_batch(self, gc_l, beta_r, GW, log=print):
        """station_quick for the whole STATION grid in batch: each IK stage of every station in one cuRobo call per
        arm (pour -> pour-high, receive -> receive-low -> stage), every static check (the key-pose pairs, the free
        beaker grasps vs the waiting left, rim visibility at the measure pose) in one GPU screen with the STRICTER
        screening thresholds. Same score as station_quick. rows [(score, station, info | reason)], best first"""
        t0 = time.time()
        sc, o, gik = self.sc, self.o, self.gik
        d, rt, Lt = o.grasp_below_top, sc.tube_d / 2, sc.tube_len
        th, gp = R_(o.tilt_deg), gc_l[2]
        grid = [(x, y, z) for z in STATION_Z_GPU for x in STATION_X_GPU for y in STATION_Y_GPU]
        baseL = self.chain.base_T("left")[:3, 3]
        C = []
        for si, (sx, sy, rz) in enumerate(grid):
            radL = np.arctan2(sy - baseL[1], sx - baseL[0])
            for dd in STATION_LEFT_YAW_DEG:
                psi = radL + R_(dd)
                for sgn, bdeg in ((sg, b) for b in POUR_BETAS_GPU_DEG for sg in (1, -1)):
                    beta = R_(bdeg)
                    Rt = tool_R(psi, beta, sgn * th)
                    u = Rt @ self.u_local
                    if u[2] >= 0:
                        continue
                    M = np.r_[sx, sy, rz + o.mouth_clear + rt * np.sqrt(max(0.0, 1 - u[2] ** 2))]
                    C.append(dict(si=si, psi=psi, sgn=sgn, bdeg=bdeg, beta=beta, Rt=Rt, Gp=M - d * u))
        qp, okp = gik.solve_tcp("left", [c["Gp"] for c in C], [c["Rt"] for c in C], self.park, "seed")
        K1 = []
        for c, q, k in zip(C, qp, okp):
            if not k:
                continue
            thp = self.pre_roll(self.pl_L, c["psi"], c["beta"], c["sgn"])
            qd = q.copy()
            qd[5] -= c["sgn"] * (th - thp)
            if self.sl.margin_violations("left", qd) or thp < R_(30.0):
                continue
            Rp = tool_R(c["psi"], gp)
            up = Rp @ self.u_local
            rz = grid[c["si"]][2]
            zh = rz + PT.POUR_HIGH_EXTRA + (Lt - d) * up[2] + rt * np.sqrt(max(0.0, 1 - up[2] ** 2))
            c.update(qp=q, qd=qd, Rp=Rp, Gh=np.r_[c["Gp"][:2], max(c["Gp"][2] + 0.02, zh)])
            K1.append(c)
        qh, okh = gik.solve_tcp("left", [c["Gh"] for c in K1], [c["Rp"] for c in K1],
                                np.array([c["qd"] for c in K1]).reshape(-1, 6), "seed")
        per = {}
        for c, q, k in zip(K1, qh, okh):
            if not k:
                continue
            qt = q.copy()
            qt[5] += c["sgn"] * self.pre_roll(self.pl_L, c["psi"], gp, c["sgn"])
            if self.sl.margin_violations("left", qt):
                continue
            c.update(qhu=q, qh=qt, margin=self.pl_L.margin_of([c["qp"], c["qd"], qt]))
            per.setdefault(c["si"], []).append(c)
        flat = [c for cl in per.values() for c in cl]
        vis = GW.rim_vis_planned(np.array([c["qd"] for c in flat]).reshape(-1, 6),
                                 np.array([grid[c["si"]] for c in flat]).reshape(-1, 3))
        for c, v_ in zip(flat, vis):
            c["vis"] = v_
        cls_all, n_vis = [], 0
        for si, cl in per.items():
            cl = sorted(cl, key=lambda c: -c["margin"])
            cv = [c for c in cl if c["vis"] >= RIM_VIS_MIN]   # GPU rim_vis_left (stricter image margin)
            n_vis += len(cv)
            cls_all += cv or cl[:1]
        n_cls = len(cls_all)
        # the free beaker grasps' key poses with the left waiting at pour-high (grasp_ok), GPU static jobs
        jobs, owners = [], []
        for ci, c in enumerate(cls_all):
            for gi, (_, psi_g, pit, k) in enumerate(self.free_grasps[:4]):
                bl = tool_R(psi_g, pit).T @ [0.0, 0.0, 1.0]
                for key, op, bk, stv in (("pre_up", True, "table", False), ("pre", True, "table", False),
                                         ("grasp", True, "table", True), ("lift_top", False, "held", False)):
                    jobs.append(dict(arm="right", kind="joint", q0=k[key], wps=[], other_q=c["qhu"],
                                     st={"left": "closed", "right": "open" if op else "beaker"}, tube="held",
                                     beaker=bk, straddle=stv, near=False, ul=self.u_local, bl=bl, name="k"))
                    owners.append((ci, gi))
        res = GW.screen(jobs)
        n_gj = len(jobs)
        badg = {}
        for (ci, gi), m in zip(owners, res):
            m = {k_: v for k_, v in m.items() if k_ not in ("margin", "j5")}
            if GW.violations(m, "k", False):
                badg[(ci, gi)] = True
        for ci, c in enumerate(cls_all):
            c["grasp"] = next((gi for gi in range(min(4, len(self.free_grasps))) if (ci, gi) not in badg), None)
        cls_all = [c for c in cls_all if c["grasp"] is not None]
        # right receive / receive-low / stage IK for every left candidate x receive yaw
        R_items = []
        for ci, c in enumerate(cls_all):
            sx, sy, rz = grid[c["si"]]
            G = recv_target(sc, o, (sx, sy, rz))
            for dd in RECV_REL_YAW_DEG:
                psr = c["psi"] + np.pi + c["sgn"] * R_(dd)
                R_items.append(dict(ci=ci, dd=dd, psr=psr, R=tool_R(psr, beta_r), G=G))
        qr, okr = gik.solve_tcp("right", [r["G"] for r in R_items], [r["R"] for r in R_items], self.park, "seed")
        R1 = [dict(r, qr=q) for r, q, k in zip(R_items, qr, okr) if k]
        ql, okl = gik.solve_tcp("right", [r["G"] - [0, 0, o.drop] for r in R1], [r["R"] for r in R1],
                                np.array([r["qr"] for r in R1]).reshape(-1, 6), "seed")
        R2 = [dict(r, ql=q) for r, q, k in zip(R1, ql, okl) if k]
        S_items = []
        for ri, r in enumerate(R2):
            for sd in STAGE_DIRS_DEG:
                ang = r["psr"] + R_(sd)
                S_items.append((ri, sd, r["G"] - [0, 0, o.drop] + STAGE_BACK * np.r_[np.cos(ang), np.sin(ang), 0.0]))
        qs_, oks = gik.solve_tcp("right", [x[2] for x in S_items], [R2[x[0]]["R"] for x in S_items],
                                 np.array([R2[x[0]]["ql"] for x in S_items]).reshape(-1, 6), "seed")
        stage = {}
        for (ri, sd, _), q, k in zip(S_items, qs_, oks):
            if k and ri not in stage:   # the first stage direction with IK (STAGE_DIRS_DEG order)
                stage[ri] = (sd, q)
        R3 = []
        for ri, r in enumerate(R2):
            if ri in stage:
                r = dict(r, sd=stage[ri][0], qs=stage[ri][1])
                r["margin"] = self.pl_R.margin_of([r["qr"], r["ql"], r["qs"]])
                R3.append(r)
        # static key-pose pairs (station_quick) for every (left, right) pair + rim visibility at the measure pose
        bl0 = tool_R(0.0, beta_r).T @ [0.0, 0.0, 1.0]
        jobs, owners = [], []
        grip = {"left": "closed", "right": "beaker"}
        for pi_, r in enumerate(R3):
            c = cls_all[r["ci"]]
            for name, ql_, qr_ in (("pour", c["qp"], r["qr"]), ("measure", c["qd"], r["qr"]),
                                   ("r_rise", c["qh"], r["qr"]), ("r_insert", c["qh"], r["ql"]),
                                   ("pretilt", c["qh"], r["qs"]), ("r_carry", c["qhu"], r["qs"])):
                mv = "left" if name in ("pour", "measure", "pretilt") else "right"
                jobs.append(dict(arm=mv, kind="joint", q0=ql_ if mv == "left" else qr_, wps=[],
                                 other_q=qr_ if mv == "left" else ql_, st=dict(grip), tube="held", beaker="held",
                                 straddle=False, near=name in NEAR_SEGS, ul=self.u_local, bl=bl0, name=name))
                owners.append(pi_)
        res = GW.screen(jobs)
        allm = [dict() for _ in R3]
        badp = [[] for _ in R3]
        for pi_, m, jb in zip(owners, res, jobs):
            m = {k_: v for k_, v in m.items() if k_ not in ("margin", "j5")}
            badp[pi_] += GW.violations(m, jb["name"], jb["near"])
            bmerge(allm[pi_], m)
        vis, occ = (GW.rim_visibility(np.array([cls_all[r["ci"]]["qd"] for r in R3]).reshape(-1, 6),
                                      np.array([r["qr"] for r in R3]).reshape(-1, 6), np.tile(bl0, (len(R3), 1)))
                    if R3 else (np.zeros(0), np.zeros(0)))
        best = {}
        for pi_, r in enumerate(R3):
            c = cls_all[r["ci"]]
            if badp[pi_] or vis[pi_] < RIM_VIS_MIN or occ[pi_] > RIM_OCC_MAX:
                best.setdefault(c["si"], (-np.inf, (badp[pi_] or [f"rim {vis[pi_]:.2f} / {occ[pi_]:.2f}"])[0]))
                continue
            am = allm[pi_]
            exs = {"links": am["links"] - MIN_ARM_DIST, "pika_pika": am["pika_pika"] - CLR_PIKA_PIKA,
                   "link_pika": am["link_pika"] - CLR_LINK_PIKA, "beaker": am["beaker"] - CLR_BEAKER,
                   "tube_right": am["tube_right"] - CLR_TUBE_RIGHT, "held_beaker": am["held_beaker"] - CLR_TUBE_BEAKER}
            lim = min(exs, key=exs.get)
            score = min(D(c["margin"]), D(r["margin"]), SCORE_DEG_PER_CM * exs[lim] * 100)
            if score > best.get(c["si"], (-np.inf,))[0]:
                best[c["si"]] = (float(score), dict(margin_l=c["margin"], margin_r=r["margin"], excess=exs[lim],
                                                    lim=lim, vis=float(vis[pi_]), occ=float(occ[pi_]),
                                                    grasp=c["grasp"], psi_l=c["psi"], sign=c["sgn"], psi_r=r["psr"],
                                                    beta=c["bdeg"], stage=r["sd"],
                                                    q=dict(pour=c["qp"], measure=c["qd"], high=c["qh"],
                                                           recv=r["qr"], low=r["ql"], stage=r["qs"])))
        rows = [(best[si][0], st, best[si][1]) if si in best else (-np.inf, st, "left: no pour IK")
                for si, st in enumerate(grid)]
        rows.sort(key=lambda r_: -r_[0])
        ok = [r_ for r_ in rows if np.isfinite(r_[0])]
        self.consistency_q = [{"left": r_[2]["q"][k1], "right": r_[2]["q"][k2]} for r_ in ok[:4]
                              for k1, k2 in (("measure", "recv"), ("high", "stage"))]
        log(f"[bimanual] station search (batch): {len(rows)} stations, {len(ok)} pass the quick checks "
            f"({time.time() - t0:.1f} s; IK {len(C)} + {len(K1)} left targets -> {n_cls} left candidates "
            f"({n_vis} with the rim in view), {len(cls_all)} with a beaker grasp clear of the waiting left; "
            f"{len(R_items)} + {len(R1)} + {len(S_items)} right targets -> {len(R3)} receive candidates; 5 cuRobo calls, "
            f"{n_gj} + {len(jobs)} static GPU checks)")
        return rows

    def left_pours_batch(self, stations, gc_l):
        """left_pours for many stations at once: {station: [(rank key, pc)]} (same pc dicts / ranking; the transit
        (coarse, then fine waypoint spacing) and descend lines of every option of every station in one batched GPU
        march per stage; the J6 pretilt / pour attitude checks with the GPU FK)"""
        o, sc = self.o, self.sc
        d, L, rt = o.grasp_below_top, sc.tube_len, sc.tube_d / 2
        th, gp = R_(o.tilt_deg), gc_l[2]
        base = self.chain.base_T("left")[:3, 3]
        q_lift = gc_l[3]["lift_top"]
        G_lt, R_lt = self.pl_L.g.tcp_R(q_lift)[1], tool_R(gc_l[1], gp)
        opts = []
        for st in stations:
            sx, sy, rz = st
            radial = np.arctan2(sy - base[1], sx - base[0])
            for bdeg in POUR_BETAS_GPU_DEG:
                beta = R_(bdeg)
                for dd in STATION_LEFT_YAW_DEG:
                    psi = radial + R_(dd)
                    for sgn in (1, -1):
                        Rt = tool_R(psi, beta, sgn * th)
                        u = Rt @ self.u_local
                        thp0 = self.pre_roll(self.pl_L, psi, gp, sgn)
                        thp1 = self.pre_roll(self.pl_L, psi, beta, sgn)
                        if u[2] >= 0 or min(thp0, thp1) < R_(30.0):
                            continue
                        M = np.r_[sx, sy, rz + o.mouth_clear + rt * np.sqrt(max(0.0, 1 - u[2] ** 2))]
                        Gp = M - d * u
                        Rp0 = tool_R(psi, gp)
                        up = Rp0 @ self.u_local
                        zh = rz + PT.POUR_HIGH_EXTRA + (L - d) * up[2] + rt * np.sqrt(max(0.0, 1 - up[2] ** 2))
                        opts.append(dict(st=st, beta=beta, psi=psi, sign=sgn, Rt=Rt, M=M, Gp=Gp, thp0=thp0, thp1=thp1,
                                         Rp0=Rp0, Rq0=tool_R(psi, gp, sgn * thp0), Rq1=tool_R(psi, beta, sgn * thp1),
                                         Gh=np.r_[Gp[:2], max(Gp[2] + 0.02, zh)]))
        tr, todo = [None] * len(opts), list(range(len(opts)))
        for stp in TRANSIT_STEPS:   # near the wrist singularity (J5 ~ 0) J4 / J6 swing: finer steps
            res = self.lines_gpu("left", [(q_lift,) + t_transit(G_lt, opts[i]["Gh"], R_lt, opts[i]["Rp0"], stp,
                                                                  self.transit_retreat(opts[i]["Gh"]))
                                          for i in todo])
            for i, (qs, _) in zip(todo, res):
                if qs is not None:
                    tr[i] = (qs, stp)
            todo = [i for i in todo if tr[i] is None]
        idx = [i for i in range(len(opts)) if tr[i] is not None]
        qt = np.array([tr[i][0][-1] for i in idx]).reshape(-1, 6)
        qt[:, 5] += np.array([opts[i]["sign"] * opts[i]["thp0"] for i in idx])
        Tq = self.gik.fk_batch("left", qt)[1].cpu().numpy() if len(idx) else np.zeros((0, 4, 4))
        keep = [(i, q) for i, q, T in zip(idx, qt, Tq)
                if not self.sl.margin_violations("left", q) and np.linalg.norm(T[:3, :3] - opts[i]["Rq0"]) <= 1e-2]
        res = self.lines_gpu("left", [(q,) + t_cart_rot(opts[i]["Gh"], opts[i]["Gp"], opts[i]["Rq0"], opts[i]["Rq1"])
                                      for i, q in keep])
        cand = [(i, q, qs) for (i, q), (qs, _) in zip(keep, res) if qs is not None]
        qp = np.array([qs[-1] for _, _, qs in cand]).reshape(-1, 6)
        qp[:, 5] += np.array([opts[i]["sign"] * (th - opts[i]["thp1"]) for i, _, _ in cand])
        Tp = self.gik.fk_batch("left", qp)[1].cpu().numpy() if len(cand) else np.zeros((0, 4, 4))
        out = {tuple(st): [] for st in stations}
        for (i, q_t, qd), q_p, T in zip(cand, qp, Tp):
            op = opts[i]
            if (self.sl.margin_violations("left", q_p)
                    or np.linalg.norm(T[:3, 3] + T[:3, 0] * self.spec.tcp_offset - op["Gp"]) > 2e-3
                    or np.linalg.norm(T[:3, :3] - op["Rt"]) > 1e-2):
                continue
            qh = tr[i][0][-1]
            mg = self.pl_L.margin_of([qh, q_t, q_p] + qd)
            vis = rim_vis_left(self, qd[-1], op["st"])
            pc = {"beta": op["beta"], "psi": op["psi"], "sign": op["sign"], "G_high": op["Gh"], "G_pour": op["Gp"],
                  "mouth": op["M"], "pre_roll": op["thp0"], "pre_roll_measure": op["thp1"], "q_high": qh,
                  "q_tilt": q_t, "descend": qd, "q_pour": q_p, "margin": mg, "vis": vis, "transit": tr[i][0],
                  "targets": {"transit": t_transit(G_lt, op["Gh"], R_lt, op["Rp0"], tr[i][1],
                                                         self.transit_retreat(op["Gh"])),
                              "descend": t_cart_rot(op["Gh"], op["Gp"], op["Rq0"], op["Rq1"])}}
            out[tuple(op["st"])].append(((0 if vis >= RIM_VIS_MIN else 1, False, -mg), pc))
        for v in out.values():
            v.sort(key=lambda c: c[0])
        return out

    def plan_batch(self, log=print):
        """GPU batch planner (robot PC): (BPlan | None, rows, ok, reasons).
          1  setup (tube grasp, free beaker grasps) + search_batch over the STATION grid
          2  left pours of the best GPU_STATIONS stations (left_pours_batch), GPU_PCS per station
          3  right paths for every (left pour, free beaker grasp, receive yaw, stage direction): grasp down / approach /
             lift once per grasp, carry (CARRY_YAW_DELAYS, first with IK), insert, rise: batched GPU marches
          4  S1: the static key-pose pairs of every combination (GPU screen) -> score -> the best GPU_DENSE
          5  S2: the DENSE GPU screen of every segment of every candidate (all plan_slow samples, stricter
             thresholds) + rim visibility + pour / flow -> rank. The NOMINAL plan only: the 8-direction correction
             envelope is no pass criterion (user decision A, 2026-10-21); the actual correction move and every segment
             after it are CPU-verified at run time from the measured / corrected pose (post_correction_check)
          6  CPU verdict (final_verdict: evaluate + CPU FK of the planned waypoints) in rank order; the first CPU PASS
             is the plan (n_verdicts = how many CPU verdicts were needed). --report-envelope: the envelope of the
             chosen plan is then computed and printed as a report (which directions / magnitudes are safe)"""
        from ultra_lavira_piper.tools.gpu_check import GpuWorld
        T0 = time.time()
        prof = self.prof = {}
        reasons = []

        def tick(k, t):
            prof[k] = prof.get(k, 0.0) + time.time() - t
            return time.time()
        t = time.time()
        gc_l, beta_r = self.setup(log)
        GW = self.GW = GpuWorld(self.gik, self, getattr(self, "screen_margin", None) or 0.002)
        self.b_local_ref = tool_R(0.0, beta_r).T @ [0.0, 0.0, 1.0]
        t = tick("setup (tube / beaker grasps)", t)
        if self.o.station is not None:
            stations = [(tuple(self.o.station), {})]
            self.consistency_q = []
        else:
            rows = self.search_batch(gc_l, beta_r, GW, log)
            stations = [(st, qi) for s_, st, qi in rows if np.isfinite(s_)][:GPU_STATIONS]
            if not stations:
                return None, None, False, ["no station passes the quick checks: " + "; ".join(
                    sorted({str(r[2])[:80] for r in rows})[:4])]
        t = tick("station search", t)
        pcs = self.left_pours_batch([st for st, _ in stations], gc_l)
        t = tick("left pours (transit / descend lines)", t)
        pref = dict(stations)
        # left segments per pc (pour_tube.Planner.segments: its down / approach / lift lines are the same for every
        # pc: memoised)
        L = []
        for st, _ in stations:
            plist = pcs.get(tuple(st), [])
            if "sign" in pref[st]:
                q_ = pref[st]
                plist.sort(key=lambda c: (c[1]["sign"] != q_["sign"], abs(D(c[1]["beta"]) - q_["beta"]) > 1e-6,
                                          abs((c[1]["psi"] - q_["psi_l"] + np.pi) % (2 * np.pi) - np.pi), c[0]))
            if not plist:
                reasons.append(f"station {st}: no left pour candidate")
            # --station (the --real re-plan of a searched station): EVERY left pour of the station (the search's
            # preference order is not known here, so the first GPU_PCS could miss the searched plan's pour)
            for _, pc in (plist if self.o.station is not None else plist[:GPU_PCS]):
                pl = self._station_planner(st, gc_l)
                try:
                    segsL, infoL = pl.segments(gc_l, pc)
                except PlanError as e:
                    reasons.append(f"station {st}: {e}")
                    continue
                L.append((st, pc, segsL, infoL))
        t = tick("left segments", t)
        # right: grasp lines once per free grasp
        grasps = self.free_grasps[:GPU_GRASPS]
        o, sc = self.o, self.sc
        Gb = np.r_[sc.beaker_xy, sc.table_z + o.beaker_grasp_h]
        gl = []
        for _, psi_g, pit, k in grasps:
            Rg = tool_R(psi_g, pit)
            Gpre = Gb - BEAKER_PRE_BACK * Rg[:, 0]
            gl.append(dict(Rg=Rg, Gpre=Gpre, k=k, psi=psi_g, beta=pit))
        if self.held:   # the right holds the beaker at H: no grasp lines, the carry starts at H (= its lift-top)
            q_h = np.asarray(self.start["right"], float)
            Gb = self.pl_R.g.tcp_R(q_h)[1] - [0.0, 0.0, o.beaker_lift]
            for g in gl:
                g.update(down=[], appr=[], lift=[q_h], t_down=None, t_appr=None, t_lift=None)
        for name, a_, b_, q0k in ([] if self.held else
                                  (("down", "up", "pre", None), ("appr", "pre", "b", "down"), ("lift", "b", "lift", "appr"))):
            pts = {"up": lambda g: g["Gpre"] + [0, 0, BEAKER_PRE_UP], "pre": lambda g: g["Gpre"], "b": lambda g: Gb,
                   "lift": lambda g: Gb + [0, 0, o.beaker_lift]}
            items = [((g["k"]["pre_up"] if q0k is None else g[q0k][-1]),) + t_cart(pts[a_](g), pts[b_](g), g["Rg"])
                     for g in gl]
            for g, (qs, why), it in zip(gl, self.lines_gpu("right", items), items):
                g[name] = qs
                g["t_" + name] = it[1:]
            gl = [g for g in gl if g[name] is not None]
        # carry / insert / rise for every combination
        combos = []
        for li, (st, pc, segsL, infoL) in enumerate(L):
            sx, sy, rz = st
            Grecv = recv_target(sc, o, (sx, sy, rz))
            Glow = Grecv - [0, 0, o.drop]
            for gi, g in enumerate(gl):
                for dd in RECV_REL_YAW_DEG:
                    psi_r = pc["psi"] + np.pi + pc["sign"] * R_(dd)
                    for sd in STAGE_DIRS_DEG:
                        ang = psi_r + R_(sd)
                        combos.append(dict(li=li, gi=gi, psi_r=psi_r, sd=sd, Grecv=Grecv, Glow=Glow,
                                           Gst=Glow + STAGE_BACK * np.r_[np.cos(ang), np.sin(ang), 0.0]))
        todo = list(range(len(combos)))
        for delay in CARRY_YAW_DELAYS:
            items = [(gl[combos[i]["gi"]]["lift"][-1],) + t_cart_yaw(Gb + [0, 0, o.beaker_lift], combos[i]["Gst"],
                                                                      gl[combos[i]["gi"]]["psi"], combos[i]["psi_r"],
                                                                      beta_r, delay) for i in todo]
            for i, (qs, _), it in zip(todo, self.lines_gpu("right", items), items):
                if qs is not None:
                    combos[i]["carry"], combos[i]["t_carry"] = qs, it[1:]
            todo = [i for i in todo if "carry" not in combos[i]]
        combos = [c for c in combos if "carry" in c]
        for name, a_, b_ in (("ins", "Gst", "Glow"), ("rise", "Glow", "Grecv")):
            q0k = "carry" if name == "ins" else "ins"
            items = [(c[q0k][-1],) + t_cart(c[a_], c[b_], tool_R(c["psi_r"], beta_r)) for c in combos]
            for c, (qs, _), it in zip(combos, self.lines_gpu("right", items), items):
                c[name], c["t_" + name] = qs, it[1:]
            combos = [c for c in combos if c[name] is not None]
        t = tick("right paths (grasp / carry / insert / rise lines)", t)
        log(f"[bimanual] candidates: {len(stations)} stations, {len(L)} left pours, {len(gl)} beaker grasps, "
            f"{len(combos)} combinations with every right path")
        if not combos:
            return None, None, False, reasons + ["no candidate with all right paths"]
        # S1: static key-pose pairs of every combination (GPU), ranked like the station score
        jobs, own = [], []
        grip = {"left": "closed", "right": "beaker"}
        for ci, c in enumerate(combos):
            pc = L[c["li"]][1]
            g = gl[c["gi"]]
            bl = tool_R(g["psi"], g["beta"]).T @ [0.0, 0.0, 1.0]
            c["bl"] = bl
            for name, ql_, qr_ in (("pour", pc["q_pour"], c["rise"][-1]), ("measure", pc["descend"][-1], c["rise"][-1]),
                                   ("r_rise", pc["q_tilt"], c["rise"][-1]), ("r_insert", pc["q_tilt"], c["ins"][-1]),
                                   ("pretilt", pc["q_tilt"], c["carry"][-1]), ("r_carry", pc["q_high"], c["carry"][-1])):
                mv = "left" if name in ("pour", "measure", "pretilt") else "right"
                jobs.append(dict(arm=mv, kind="joint", q0=ql_ if mv == "left" else qr_, wps=[],
                                 other_q=qr_ if mv == "left" else ql_, st=dict(grip), tube="held", beaker="held",
                                 straddle=False, near=name in NEAR_SEGS, ul=self.u_local, bl=bl, name=name))
                own.append(ci)
        res = GW.screen(jobs)
        s1 = [[np.inf, {}, []] for _ in combos]
        for ci, m, jb in zip(own, res, jobs):
            m = {k_: v for k_, v in m.items() if k_ not in ("margin", "j5")}
            s1[ci][2] += GW.violations(m, jb["name"], jb["near"])
            bmerge(s1[ci][1], m)
        for ci, c in enumerate(combos):
            pc, am = L[c["li"]][1], s1[ci][1]
            exc = min(am["links"] - MIN_ARM_DIST, am["pika_pika"] - CLR_PIKA_PIKA, am["link_pika"] - CLR_LINK_PIKA,
                      am["beaker"] - CLR_BEAKER, am["tube_right"] - CLR_TUBE_RIGHT, am["held_beaker"] - CLR_TUBE_BEAKER)
            mr = self.pl_R.margin_of(c["carry"] + c["ins"] + c["rise"])
            s1[ci][0] = min(D(pc["margin"]), D(mr), SCORE_DEG_PER_CM * exc * 100) if not s1[ci][2] else -np.inf
        order = sorted(range(len(combos)), key=lambda i: -s1[i][0])
        n1 = sum(np.isfinite(s1[i][0]) for i in order)
        hist = {}
        for i in order:
            for b_ in s1[i][2][:1]:
                hist[b_.split()[0]] = hist.get(b_.split()[0], 0) + 1
        t = tick("S1 static GPU screen", t)
        log(f"[bimanual] S1 static screen: {n1}/{len(combos)} combinations pass ({len(jobs)} GPU jobs); first "
            f"violations {dict(sorted(hist.items(), key=lambda x: -x[1])[:6])}")
        if not n1:
            return None, None, False, reasons + [f"S1: no combination passes the static GPU screen {hist}"]
        # S2: dense GPU screen of the best GPU_DENSE (more in further rounds while nothing passes)
        self.n_verdicts, done, pool = 0, 0, []
        while done < n1:
            batch = [i for i in order[done:done + GPU_DENSE] if np.isfinite(s1[i][0])]
            done += GPU_DENSE
            plans = []
            for ci in batch:
                c = combos[ci]
                st, pc, segsL, infoL = L[c["li"]]
                g = gl[c["gi"]]
                gc_r = (None, g["psi"], g["beta"], g["k"])
                rp = dict(down=g["down"], appr=g["appr"], lift=g["lift"], psi_r=c["psi_r"], sd=c["sd"],
                          carry=c["carry"], ins=c["ins"], rise=c["rise"], Gst=c["Gst"])
                try:
                    plan = self.assemble(st, segsL, infoL, pc, gc_r, rpaths=rp)
                except PlanError as e:
                    reasons.append(str(e))
                    continue
                plan.info["station_quick"] = (s1[ci][0], pref.get(st) or {})
                plan.info["targets"] = {"left": dict(pc["targets"]),
                                        "right": {"r_down_pre": g["t_down"], "r_approach": g["t_appr"],
                                                  "r_lift": g["t_lift"], "r_carry": c["t_carry"],
                                                  "r_insert": c["t_ins"], "r_rise": c["t_rise"]}}
                if self.held:   # no grasp lines
                    for k_ in ("r_down_pre", "r_approach", "r_lift"):
                        plan.info["targets"]["right"].pop(k_)
                plans.append(plan)
            env = {}   # the correction envelope is no pass criterion (decision A): not screened
            ranked = self.screen_dense(plans, env, GW, reasons)
            self.last_round = (plans, env)
            t = tick("S2 dense GPU screen + rank", t)
            pool += ranked
            n_rob = sum(p_.info.get("rim_vis_robust", 0.0) >= RIM_VIS_MIN for _, p_ in pool)
            log(f"[bimanual] S2 dense screen: {len(ranked)}/{len(plans)} candidates pass, {n_rob} pending with the rim "
                f"in view {RIM_ROBUST_SHIFT * 1000:.0f} mm off ({GW.n_samples} GPU samples so far)")
            if not n_rob and done < n1:   # keep screening for a candidate whose rim measurement tolerates offsets
                continue
            pool.sort(key=rim_rank)
            ranked, pool = pool, []
            if RIM_ROBUST_REQUIRED:   # e24: a pass criterion, not only the ranking
                drop = [p_ for _, p_ in ranked if p_.info.get("rim_vis_robust", 0.0) < RIM_VIS_MIN]
                ranked = [x for x in ranked if x[1].info.get("rim_vis_robust", 0.0) >= RIM_VIS_MIN]
                reasons += [f"station {p_.info['station']}: rim {p_.info.get('rim_vis_robust', 0.0) * 100:.0f} % in "
                            f"the left wrist view with the beaker {RIM_ROBUST_SHIFT * 1000:.0f} mm off (< "
                            f"{RIM_VIS_MIN * 100:.0f})" for p_ in drop]
            for score, plan in ranked:
                try:   # + the right-wrist look and the pour gate (part of the CPU verdict below)
                    plan = augment(self, plan, log=log)
                except PlanError as e:
                    reasons.append(f"station {plan.info['station']}: {e}")
                    log(f"[bimanual] candidate refused by the look / gate planning: {str(e)[:160]}")
                    continue
                finally:
                    t = tick("look pose + pour gate", t)
                self.n_verdicts += 1
                rows_, ok, why = final_verdict(plan, self, workers=getattr(self, "cpu_workers", 1))
                t = tick("CPU verdict", t)
                if ok:
                    if getattr(self, "report_envelope", False):   # report only (never a pass criterion)
                        e_ = self.envelope_batch([plan], ENV_REPORT_MAGS)[id(plan)]
                        plan.info["envelope_mags"] = ENV_REPORT_MAGS
                        plan.info["envelope"] = envelope_check(plan, self, e_, getattr(self, "cpu_workers", 1))[1]
                        t = tick("envelope report (--report-envelope)", t)
                    prof["total"] = time.time() - T0
                    return plan, rows_, ok, reasons
                reasons.append(f"CPU verdict {self.n_verdicts} station {plan.info['station']}: {why[:300]}")
                log(f"[bimanual] CPU verdict {self.n_verdicts} FAIL: {str(why)[:220]}")
        prof["total"] = time.time() - T0
        return None, None, False, reasons

    def _station_planner(self, st, gc_l):
        """pour_tube.Planner with the beaker at the station (left segments), its cart() memoised across stations"""
        scs = replace(self.sc, beaker_xy=tuple(st[:2]), beaker_rim_z=st[2])
        pl = PT.Planner(self.sl, scs, "left", self.popt, other_q=self.other_r, start=self.start["left"], gik=self.gik)
        pl.grasp_pitch = gc_l[2]
        pl.g.u_local = self.u_local.copy()
        cache = self.__dict__.setdefault("_cart_cache", {})
        orig = pl.cart

        def cart(q0, G0, G1, R, what):
            k = (what,) + tuple(np.round(np.asarray(x, float), 9).tobytes() for x in (q0, G0, G1, R))
            if k not in cache:
                try:
                    cache[k] = orig(q0, G0, G1, R, what)
                except PlanError as e:
                    cache[k] = e
            if isinstance(cache[k], PlanError):
                raise cache[k]
            return list(cache[k])
        pl.cart = cart
        return pl

    def envelope_batch(self, plans, mags=(CORR_MAX,)):
        """envelope_paths for many plans in three batched GPU marches (correct, lower, extract): {id(plan): paths};
        direction k % 8 (x 45 deg), magnitude mags[k // 8]"""
        items, own = [], []
        for plan in plans:
            inf = plan.info
            R = tool_R(inf["psi_recv"], inf["beaker_pitch"])
            for k in range(8 * len(mags)):
                e = mags[k // 8] * np.r_[np.cos(k * np.pi / 4), np.sin(k * np.pi / 4), 0.0]
                items.append(dict(R=R, G0=inf["G_recv"], G1=inf["G_recv"] + e, q0=inf["q_recv"], st=inf["G_stage"]))
                own.append((id(plan), k))
        res = {}
        for name in ("mv", "low", "ext"):
            live = [i for i, it in enumerate(items) if "err" not in it]
            batch = []
            for i in live:
                it = items[i]
                if name == "mv":
                    batch.append((it["q0"],) + t_cart(it["G0"], it["G1"], it["R"]))
                elif name == "low":
                    it["Gl"] = it["G1"] - [0, 0, self.o.drop]
                    batch.append((it["mv"][-1],) + t_cart(it["G1"], it["Gl"], it["R"]))
                else:
                    batch.append((it["low"][-1],) + t_cart(it["Gl"], np.r_[it["st"][:2], it["Gl"][2]], it["R"]))
            for i, (qs, why) in zip(live, self.lines_gpu("right", batch)):
                if qs is None:
                    items[i]["err"] = f"{ {'mv': 'correct', 'low': 'r_lower', 'ext': 'r_extract'}[name]}: {why}"
                else:
                    items[i][name] = qs
        for (pid, k), it in zip(own, items):
            res.setdefault(pid, []).append((k, it.get("err"), None if "err" in it else (it["mv"], it["low"], it["ext"])))
        return res

    def screen_dense(self, plans, env, GW, reasons):
        """S2: every segment of every plan (all plan_slow samples, the static arm at its q; identical jobs computed
        once) + its correction envelope + rim visibility + pour / flow, with the STRICTER GPU thresholds. Returns
        [(score, plan)] of the candidates that pass, best first (score = min(joint margin away from park of both
        arms incl. the envelope paths (deg), SCORE_DEG_PER_CM x the smallest clearance excess (cm)))"""
        jobs, key_of, own = [], {}, []

        def add(pi_, jb, tag):
            h = (jb["name"], jb["arm"], jb["kind"], jb["st"]["left"], jb["st"]["right"], jb["tube"], jb["beaker"],
                 jb["straddle"], jb["near"],
                 np.concatenate([np.ravel(jb["q0"]), np.ravel(jb["other_q"]), np.ravel(jb["bl"]),
                                 np.ravel(jb["bo"] if jb.get("bo") is not None else np.zeros(3))]
                                + [np.ravel(w) for w in jb.get("pts", jb["wps"])]).round(10).tobytes())
            if h not in key_of:
                key_of[h] = len(jobs)
                jobs.append(jb)
            own.append((pi_, key_of[h], tag))
        flow_need, hand_jobs = {}, []
        for pi_, plan in enumerate(plans):
            ul, bl = plan.info["u_local"], plan.info["b_local"]
            q = {a: np.asarray(plan.start[a], float) for a in ARMS}
            for i, seg in enumerate(plan.segs):
                grip = grip_states(plan.segs, i)
                mv, ot = seg.arm, OTHER[seg.arm]
                st = dict(grip)
                st[mv] = "open" if seg.open else st.get(mv, "closed")
                jb = dict(arm=mv, kind=seg.kind, q0=q[mv].copy(), wps=list(seg.wps), other_q=q[ot].copy(), st=st,
                          tube=seg.tube, beaker=seg.beaker, straddle=seg.straddle, near=seg.near, ul=ul, bl=bl,
                          name=seg.name)
                add(pi_, jb, seg.name)
                if hand_err_seg(plan, seg):   # the in-hand error cases (pre-measure): second pass, below
                    hand_jobs += [(pi_, dict(jb, bo=bo), f"{seg.name}@hand{deg}")
                                  for deg, bo in hand_err_offsets(plan.info)]
                if seg.name == "pour":
                    flow_need[pi_] = (q[mv].copy(), list(seg.wps), q[ot].copy())
                if seg.wps:
                    q[mv] = np.asarray(seg.wps[-1], float)
            inf = plan.info
            grip = {"left": "closed", "right": "beaker"}
            for k, err, paths in env.get(id(plan), []):
                if err is not None:
                    continue
                mvp, low, ext = paths
                for name, path, q0, ql in (("correct", mvp, inf["q_recv"], inf["q_measure"]),
                                           ("r_lower", low, mvp[-1], inf["q_measure"]),
                                           ("r_extract", ext, low[-1], inf["q_tilt"])):
                    add(pi_, dict(arm="right", kind="cart", q0=q0, wps=list(path), other_q=ql, st=dict(grip),
                                  tube="held", beaker="held", straddle=False, near=True, ul=ul, bl=bl,
                                  name="correct"), f"env{k}")
                for qr, qls in ((mvp[-1], [inf["q_measure"], inf["q_pour"]]),
                                (low[-1], [inf["q_tilt"]] + list(inf["pc"]["descend"]))):
                    for ql in qls:   # static poses (the CPU envelope checks these poses, no interpolation)
                        add(pi_, dict(arm="left", kind="joint", q0=ql, wps=[], other_q=qr, st=dict(grip), tube="held",
                                      beaker="held", straddle=False, near=True, ul=ul, bl=bl, name="pour"),
                            f"env{k}s")
        res = GW.screen(jobs)
        bad = [[] for _ in plans]
        acc = [dict() for _ in plans]
        env_acc = [{} for _ in plans]
        nom_bad = set()
        for pi_, j, tag in own:   # nominal violations first: the in-hand cases only for the candidates without
            if not tag.startswith("env") and GW.violations(res[j], jobs[j]["name"], jobs[j]["near"]):
                nom_bad.add(pi_)
        n0 = len(jobs)
        for pi_, jb, tag in hand_jobs:
            if pi_ not in nom_bad:
                add(pi_, jb, tag)
        if len(jobs) > n0:
            res = res + GW.screen(jobs[n0:])
        for pi_, j, tag in own:
            m = res[j]
            jb = jobs[j]
            if tag.startswith("env"):
                mm = {k_: v for k_, v in m.items() if k_ not in ("margin", "j5")}
                if tag.endswith("s"):
                    mm.pop("dry", None)
                bmerge(env_acc[pi_].setdefault(tag.rstrip("s"), {}), mm)
                bmerge(acc[pi_], {k_: v for k_, v in mm.items() if k_ in ("links", "pika_pika", "link_pika", "beaker",
                                                                          "tube_right", "held_beaker")})
                continue
            v = GW.violations(m, jb["name"], jb["near"],
                              HAND_ERR_SCREEN_MARGIN if jb.get("bo") is not None else None)
            if v:
                bad[pi_].append(f"{tag}: {v[0]}")
            bmerge(acc[pi_], m)
        for pi_, plan in enumerate(plans):
            for k, err, paths in env.get(id(plan), []):
                if err is not None:
                    bad[pi_].append(f"envelope {k * 45} deg: {err}")
                    continue
                v = GW.violations(env_acc[pi_].get(f"env{k}", {}), "correct", True)
                mg = self.pl_R.margin_of(paths[0] + paths[1] + paths[2])
                if mg < R_(0.1):
                    v.append(f"right margin {D(mg):.2f} deg")
                if v:
                    bad[pi_].append(f"envelope {k * 45} deg: {v[0]}")
        # rim visibility at the measure pose, pour / flow with the beaker at the receive pose
        P = [pi_ for pi_ in range(len(plans)) if not bad[pi_]]
        if P:
            vis, occ = GW.rim_visibility(np.array([plans[i].info["q_measure"] for i in P]),
                                         np.array([plans[i].info["q_recv"] for i in P]),
                                         np.array([plans[i].info["b_local"] for i in P]))
            for i, v_, o_ in zip(P, vis, occ):
                if v_ < RIM_VIS_MIN or o_ > RIM_OCC_MAX:
                    bad[i].append(f"measure: rim in view {v_:.2f} / hidden {o_:.2f} (GPU, stricter)")
            P = [i for i in P if not bad[i]]
        if P:   # ranking only: the rim still in view with the beaker RIM_ROBUST_SHIFT off its model (8 directions)
            dirs = np.array([[np.cos(k * np.pi / 4), np.sin(k * np.pi / 4), 0.0] for k in range(8)])
            rims = np.array([np.asarray(plans[i].info["station"], float) + RIM_ROBUST_SHIFT * d_ for i in P
                             for d_ in dirs])
            vr = GW.rim_vis_planned(np.repeat(np.array([plans[i].info["q_measure"] for i in P]), 8, 0), rims)
            for j, i in enumerate(P):
                plans[i].info["rim_vis_robust"] = float(vr[8 * j:8 * j + 8].min())
        if P:
            fq = []
            for i in P:
                q0, wps, _ = flow_need[i]
                sub = GW.samples([dict(arm="left", kind="tilt", q0=q0, wps=wps, near=True)])[0].cpu().numpy()
                fq.append(sub)
            pf = GW.pour_flow(np.array([plans[i].info["q_pour"] for i in P]), np.array([plans[i].info["q_recv"]
                                                                                        for i in P]),
                              np.array([plans[i].info["b_local"] for i in P]), fq)
            for i, b_ in zip(P, pf):
                if b_:
                    bad[i].append(f"pour: {b_[0]} (GPU, stricter)")
        hist = {}
        out = []
        for pi_, plan in enumerate(plans):
            em = {}
            for v_ in env_acc[pi_].values():
                bmerge(em, v_)
            plan.info["gpu_bad"], plan.info["gpu_env"] = list(bad[pi_]), em
            if bad[pi_]:
                k_ = bad[pi_][0].split(":")[0] + ": " + bad[pi_][0].split(":")[1].split()[0]
                hist[k_] = hist.get(k_, 0) + 1
                reasons.append(f"GPU screen station {plan.info['station']}: {bad[pi_][0]}")
                continue
            am = acc[pi_]
            exc = min(am["links"] - MIN_ARM_DIST, am["pika_pika"] - CLR_PIKA_PIKA, am["link_pika"] - CLR_LINK_PIKA,
                      am["beaker"] - CLR_BEAKER, am["tube_right"] - CLR_TUBE_RIGHT, am["held_beaker"] - CLR_TUBE_BEAKER)
            mg = min([margin_work(plan, self.sl)] + [self.pl_R.margin_of(p[0] + p[1] + p[2])
                                                     for _, e_, p in env.get(id(plan), []) if p is not None])
            score = min(D(mg), SCORE_DEG_PER_CM * exc * 100)
            plan.info["gpu_screen"] = dict(score=score, margin=mg, excess=exc, metrics=am)
            out.append((score, plan))
        tot = self.__dict__.setdefault("screen_hist", {})
        for k_, v_ in hist.items():
            tot[k_] = tot.get(k_, 0) + v_
        out.sort(key=rim_rank)
        return out

def rim_rank(x):
    """S2 ranking key of (score, plan): the rim visibility with the beaker RIM_ROBUST_SHIFT off (capped at RIM_VIS_MIN,
    1 % steps) first, then the score"""
    return -round(min(x[1].info.get("rim_vis_robust", 0.0), RIM_VIS_MIN), 2), -x[0]


# ---------------------------------------------------------------------------------------------- look pose / pour gate
def dirs8(mag):
    return [mag * np.r_[np.cos(k * np.pi / 4), np.sin(k * np.pi / 4), 0.0] for k in range(8)]


def look_candidates(bp, q_left, beaker_xyz, W, log=None):
    """[(rank key, q_look, info)] right-wrist look poses at the STANDING beaker (rim centre beaker_xyz), the left
    waiting at q_left (pour-high, tube upright): the wrist camera's optical axis through the rim centre, LOOK_DIST from
    it, depression LOOK_PITCHES_DEG (steep first), yaw around the base radial. Static checks of the pose (open
    fingers, beaker on the table also LOOK_MAX off), the rim in view (nominal + 8 x LOOK_MAX, RIM_VIS_MARGIN_PX), not
    hidden (nominal: 0 %; shifted <= RIM_OCC_MAX). Ranked: steepest view, then the joint margin"""
    spec, chain = bp.spec, bp.chain
    Wr = wrist_T(spec, "right")
    t6 = np.r_[spec.tcp_offset, 0.0, 0.0]
    rim = np.asarray(beaker_xyz, float)
    base = chain.base_T("right")[:3, 3]
    radial = np.arctan2(rim[1] - base[1], rim[0] - base[0])
    tg = []
    for dep in LOOK_PITCHES_DEG:
        for dd in LOOK_YAW_SPAN_DEG:
            R = tool_R(radial + R_(dd), R_(dep))
            a = R @ Wr[:3, 2]                         # optical axis (world)
            for d in LOOK_DIST:
                cam = rim - d * a
                tg.append((dep, dd, d, cam - R @ Wr[:3, 3] + R @ t6, R))
    if bp.gik is not None:   # one batched cuRobo call (every solution re-verified on the CPU below)
        Q, OK = bp.gik.solve_tcp("right", [t[3] for t in tg], [t[4] for t in tg], bp.park, "margin")
        sols = [q if k else None for q, k in zip(Q, OK)]
    else:
        sols = [bp.pl_R.ik(t[3], t[4], [bp.park]) for t in tg]
    seg = BSeg("r_look", "joint", [], "held", True, arm="right", beaker="table")
    grip = {"left": "closed", "right": "open"}
    out, why = [], {}
    for (dep, dd, d, G, R), q in zip(tg, sols):
        if q is None:
            why["no IK"] = why.get("no IK", 0) + 1
            continue
        T, tcp = bp.pl_R.g.tcp_R(q)
        if np.linalg.norm(tcp - G) > FK_PATH_TCP or bp.sl.margin_violations("right", q):
            why["IK off target / band"] = why.get("IK off target / band", 0) + 1
            continue
        qq = {"left": np.asarray(q_left, float), "right": q}
        bad = bviolations(W.metrics(qq, seg, grip), seg)
        if not bad and min(W.table_beaker_clear(qq, seg, grip, [rim[:2] + off[:2] for off in dirs8(LOOK_MAX)])) < CLR_BEAKER:
            bad = [f"beaker {LOOK_MAX * 1000:.0f} mm off"]
        if bad:
            k_ = bad[0].split()[0]
            why[k_] = why.get(k_, 0) + 1
            continue
        Tc = cam_T(spec, chain, "right", q)
        dist = float(np.linalg.norm(Tc[:3, 3] - rim))
        vis0, hid0 = rim_view(W, "right", qq, rim, grip)
        vs = [rim_view(W, "right", qq, rim + off, grip) for off in dirs8(LOOK_MAX)]
        if (not LOOK_DIST_RANGE[0] <= dist <= LOOK_DIST_RANGE[1] or vis0 < 1.0 or hid0 > 0.0
                or min(v for v, _ in vs) < RIM_VIS_MIN or max(h for _, h in vs) > RIM_OCC_MAX):
            why["rim view"] = why.get("rim view", 0) + 1
            continue
        mg = bp.pl_R.margin_of([q])
        out.append(((-dep, -mg), q, dict(depression=float(dep), yaw_off=float(dd), dist=dist, vis=vis0, hid=hid0,
                                         vis_shift=float(min(v for v, _ in vs)), hid_shift=float(max(h for _, h in vs)),
                                         margin=mg, cam=Tc[:3, 3].copy(), G=G)))
    out.sort(key=lambda c: c[0])
    if log:
        log(f"[bimanual] look poses: {len(out)}/{len(tg)} candidates ({why})")
    return out, why


def gate_pose(bp, plan, W):
    """(q_gate, info) on the planned pour roll (J6 only, q_measure -> q_pour, 0.25 deg steps): the LARGEST roll whose
    every sample from the measure pose keeps the mouth >= DRY_GATE above the tube bottom, with the rim (beaker at the
    receive pose) >= GATE_VIS_MIN in the left wrist view (RIM_VIS_MARGIN_PX, hidden <= RIM_OCC_MAX) and >= RIM_VIS_MIN
    in the right one (hidden <= RIM_OCC_MAX): if the driest-allowed angle hides the rim, the largest no-flow angle where
    both see it. Also: the camera-model visibility of the rim (both wrists) and of the mouth (right wrist) along the
    roll from the gate to the pour pose every MON_STEP_DEG (the monitor poses). PlanError if no angle qualifies"""
    inf, o = plan.info, bp.o
    q0, q1 = np.asarray(inf["q_measure"], float), np.asarray(inf["q_pour"], float)
    qr = np.asarray(inf["q_recv"], float)
    g = W.g["left"]
    grip = {"left": "closed", "right": "beaker"}
    rim = held_rim(W, qr)
    liq = liquid_info(bp.sc, o)
    if liq["dry_gate"] > PT.DRY_MIN:
        raise PlanError(f"liquid {liq['ml']:.1f} ml: the pretilted tube (mouth {PT.DRY_MIN * 1000:.0f} mm above its "
                        f"bottom) holds only {liq['cap_pretilt_ml']:.1f} ml with the margins (--liquid-ml)")
    n = max(1, int(np.ceil(abs(q1[5] - q0[5]) / R_(0.25))))
    dry_ok, j6_onset = [], None
    for k in range(n + 1):
        q = q0.copy()
        q[5] = q0[5] + (q1[5] - q0[5]) * k / n
        T, tcp = g.tcp_R(q)
        _, u, mouth, bot = g.held_tube(T, tcp, o.grasp_below_top)
        if mouth[2] - bot[2] < liq["dry_onset"]:
            j6_onset = float(q[5])
            break
        if mouth[2] - bot[2] >= liq["dry_gate"] + 1e-4 and len(dry_ok) == k:
            dry_ok.append((q, float(mouth[2] - bot[2])))
    if len(dry_ok) < 2:
        raise PlanError(f"pour gate: no roll beyond the measure pose keeps the mouth >= {liq['dry_gate'] * 1000:.1f} mm "
                        f"above the bottom (liquid {liq['ml']:.1f} ml)")
    first, q_g, why = None, None, ""
    for q, dry in reversed(dry_ok[1:]):
        qq = {"left": q, "right": qr}
        vl, hl = rim_view(W, "left", qq, rim, grip)
        vr, hr = rim_view(W, "right", qq, rim, grip)
        if first is None:
            first = (q, dry, vl, hl, vr, hr)
        if vl >= GATE_VIS_MIN and hl <= RIM_OCC_MAX and vr >= RIM_VIS_MIN and hr <= RIM_OCC_MAX:
            q_g = (q, dry, vl, hl, vr, hr)
            break
        why = f"rim left {vl:.2f} / hidden {hl:.2f}, right {vr:.2f} / hidden {hr:.2f}"
    if q_g is None:
        raise PlanError(f"pour gate: the rim is not in both wrist views at any no-flow roll ({why})")
    q, dry, vl, hl, vr, hr = q_g
    # the monitor poses: gate -> pour (camera model, both wrists; the mouth in the right wrist view)
    mon = []
    nm = max(1, int(np.ceil(abs(q1[5] - q[5]) / R_(MON_STEP_DEG))))
    for k in range(nm + 1):
        qm = q.copy()
        qm[5] = q[5] + (q1[5] - q[5]) * k / nm
        qq = {"left": qm, "right": qr}
        a_, b_ = rim_view(W, "left", qq, rim, grip, margin=0.0)
        c_, d_ = rim_view(W, "right", qq, rim, grip, margin=0.0)
        T, tcp = g.tcp_R(qm)
        mouth = g.held_tube(T, tcp, o.grasp_below_top)[2]
        mv, mh, _ = cam_view(W, "right", qq, mouth[None], grip, tube=False, margin=0.0)
        mon.append(dict(j6=float(qm[5]), roll_deg=float(D(abs(qm[5] - q0[5]))), left_vis=a_, left_hid=b_,
                        right_vis=c_, right_hid=d_, mouth_right=bool(mv[0] and not mh[0])))
    if j6_onset is not None:   # monitor checks between the gate and the liquid flow start (report)
        t_on = abs(j6_onset - q[5]) / VTILT_POUR
        liq.update(onset_roll_deg=float(D(abs(j6_onset - q0[5]))), t_gate_to_onset=float(t_on),
                   ticks_before_onset=int(np.floor(t_on * MON_HZ)))
    info = dict(q_gate=q, dry=dry, roll_deg=float(D(abs(q[5] - q0[5]))), pour_roll_deg=float(D(abs(q1[5] - q0[5]))),
                liquid=liq, roll_s=float(abs(q1[5] - q[5]) / VTILT_POUR),
                vis_left=vl, hid_left=hl, vis_right=vr, hid_right=hr,
                driest=dict(roll_deg=float(D(abs(first[0][5] - q0[5]))), dry=first[1], vis_left=first[2],
                            hid_left=first[3], vis_right=first[4], hid_right=first[5]),
                monitor=mon)
    return q, info


def mon_required(gate, j6, view):
    """does the camera model see the rim in this view at J6 = j6 (nearest monitor pose: >= RIM_VIS_MIN in the image,
    hidden <= RIM_OCC_MAX)? The run-time monitor requires a valid fit only there"""
    mon = (gate or {}).get("monitor") or []
    if not mon:
        return True
    m = min(mon, key=lambda x: abs(x["j6"] - j6))
    return m[f"{view}_vis"] >= RIM_VIS_MIN and m[f"{view}_hid"] <= RIM_OCC_MAX


def drain_wps(bp, q0, m6, u6, tilt_deg, az_deg, roll_deg):
    """joint waypoints of one drain rotation from the left q0 (the pour pose): the held tube (mouth m6 / axis u6,
    bottom -> mouth, virtual link6 frame) rotated ABOUT ITS MOUTH (the mouth stays where it is: over the rim) to the
    direction tilt_deg from straight down towards azimuth az_deg (world), with the gripper turned roll_deg about the
    tube; the orientation slerped every <= DRAIN_STEP_DEG, Planner.line (IK, no branch jump). PlanError if the arm
    cannot follow; [] if the tube already points there"""
    GR = drain_line(bp, q0, m6, u6, tilt_deg, az_deg, roll_deg)
    if GR is None:
        return []
    Gs, Rs = GR
    if bp.pl_L.ik(Gs[-1], Rs[-1], [np.asarray(q0, float)]) is None:   # cheap reject: no IK at the end pose at all
        raise PlanError(drain_noik(tilt_deg, az_deg, roll_deg))
    return bp.pl_L.line(np.asarray(q0, float), Gs, Rs, "drain")


def drain_noik(tilt_deg, az_deg, roll_deg):
    return f"drain {tilt_deg:g} deg from mouth-down (az {az_deg:g}, roll {roll_deg:g}): no IK at the end"


def drain_line(bp, q0, m6, u6, tilt_deg, az_deg, roll_deg):
    """drain_wps' TCP waypoints (Gs, Rs) of one drain rotation, None if the tube already points there"""
    from scipy.spatial.transform import Rotation as Ro
    from scipy.spatial.transform import Slerp
    T0 = bp.chain.fk("left", np.asarray(q0, float))
    R0 = T0[:3, :3]
    mouth = R0 @ m6 + T0[:3, 3]
    u0 = R0 @ (np.asarray(u6, float) / np.linalg.norm(u6))
    t, az = R_(tilt_deg), R_(az_deg)
    d = np.r_[np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), -np.cos(t)]
    ang = float(np.arccos(np.clip(u0 @ d, -1.0, 1.0)))
    if ang <= R_(DRAIN_TOL_DEG) and abs(roll_deg) < 1e-9:
        return None
    ax = np.cross(u0, d)
    ax = ax / np.linalg.norm(ax) if np.linalg.norm(ax) > 1e-9 else np.array([1.0, 0.0, 0.0])
    R1 = Ro.from_rotvec(d * R_(roll_deg)).as_matrix() @ Ro.from_rotvec(ax * ang).as_matrix() @ R0
    tot = float(np.linalg.norm((Ro.from_matrix(R0).inv() * Ro.from_matrix(R1)).as_rotvec()))
    n = max(1, int(np.ceil(tot / R_(DRAIN_STEP_DEG))))
    Rs = list(Slerp([0.0, 1.0], Ro.from_matrix([R0, R1]))(np.arange(1, n + 1) / n).as_matrix())
    to = bp.spec.tcp_offset
    return [mouth - Rk @ m6 + Rk[:, 0] * to for Rk in Rs], Rs


def drain_candidates(bp, q0, m6, u6):
    """(tilt, az, roll) of the drain end pose, the MOST vertical first: tilt from mouth-down 0, 5 .. DRAIN_MAX_TILT_DEG;
    per tilt the azimuths nearest the tube's current one first, the gripper roll about the tube 0, +-30 .. +-90 (at
    tilt 0 the azimuth is irrelevant and the roll spans the full turn)"""
    T0 = bp.chain.fk("left", np.asarray(q0, float))
    u0 = T0[:3, :3] @ (np.asarray(u6, float) / np.linalg.norm(u6))
    az0 = float(D(np.arctan2(u0[1], u0[0])))
    for tilt in np.arange(0.0, DRAIN_MAX_TILT_DEG + 1e-9, DRAIN_TILT_STEP_DEG):
        if tilt == 0:
            for roll in sorted(range(-180, 180, 30), key=abs):
                yield 0.0, az0, float(roll)
            continue
        azs = sorted(range(0, 360, 30), key=lambda x: abs((x - az0 + 180) % 360 - 180))
        for az in azs:
            for roll in (0, 30, -30, 60, -60, 90, -90):
                yield float(tilt), float(az), float(roll)


# r5 4: nearly every drain candidate of a search fails drain_wps' cheap reject (pol_r4 tube compensation, pours 1 / 3:
# 376 / 364 of 378 candidates had no IK at the end pose; one GPU IK call each, 5.7 / 3.5 s). The search keeps its
# order and its first-in-order choice; only that reject is computed ahead for a batch of candidates: the planner's
# GPU IK in ONE batch (the same call Planner.ik makes per candidate: seeded with q0, the max-margin solution), else
# the CPU IK mapped over the run-time pool (a fresh Planner, rng(0), per candidate). A candidate the prescreen passes
# runs drain_wps as before (which repeats the end IK); one it rejects gets drain_wps' PlanError text. Every chosen
# drain is still checked by the caller (check / the CPU verdict). DRAIN_PRESCREEN False: the serial search
DRAIN_PRESCREEN = True
DRAIN_PRE_N = 64   # candidates per GPU batch (the CPU pool: one per worker)


def _drain_end_task(a):
    key, blob, (q0, G, R) = a
    ctx, _ = _worker_ctx(key, blob)
    pl = getattr(ctx, "_pl_drain", None)
    if pl is None:
        pl = ctx._pl_drain = PT.Planner(ctx.sl, ctx.sc, "left", ctx.popt)
    pl.rng = np.random.default_rng(0)
    return pl.ik(G, R, [np.asarray(q0, float)]) is not None


def drain_prescreen(bp, q0, m6, u6, cands):
    """drain_wps' cheap reject (any IK at the end pose) of every (tilt, az, roll) in cands at once (see above): per
    candidate True / False (None: the tube already points there -> True, drain_wps returns []), or None (neither a
    GPU IK nor the pool: drain_wps decides each)"""
    gik = getattr(bp.pl_L, "gik", None)
    if gik is None and not _pool_on():
        return None
    ends = [drain_line(bp, q0, m6, u6, *c) for c in cands]
    idx = [k for k, e in enumerate(ends) if e is not None]
    out = [True] * len(cands)
    if not idx:
        return out
    if gik is not None:
        _, ok = gik.solve_tcp("left", [ends[k][0][-1] for k in idx], [ends[k][1][-1] for k in idx],
                              np.asarray(q0, float), "margin")
    else:
        ok = _pool_map(_drain_end_task, None, bp, [(np.asarray(q0, float), ends[k][0][-1], ends[k][1][-1])
                                                    for k in idx])
    for k, o_ in zip(idx, ok):
        out[k] = bool(o_)
    return out


def drain_select(bp, q0, m6, u6, check=None, first=None, tmax=None):
    """the most vertical drain the arm can follow (and check(wps) accepts, if given: the clearance / flow checks):
    (wps, dict(tilt, az, roll, tried)); PlanError when none of the candidates works (at most DRAIN_EVAL_MAX checked,
    DRAIN_TIME_MAX s of search)"""
    tried, last, budget, t0 = 0, "", DRAIN_EVAL_MAX, time.time()
    tmax = tmax or (DRAIN_TIME_MAX if DRAIN_REQUIRED is None else DRAIN_TIME_REQ)
    cands = drain_candidates(bp, q0, m6, u6)
    import itertools
    if first and "tilt" in first:   # e49: the run-time re-plan reuses the planned direction first (no 20 s search)
        t_, az_, ro_ = float(first["tilt"]), float(first["az"]), float(first["roll"])
        # the planned direction, then the same direction a little less vertical (e52: 0.5 mm short at 30 deg)
        near = [(t_ + dt, az_, ro_) for dt in (0.0, DRAIN_TILT_STEP_DEG, 2 * DRAIN_TILT_STEP_DEG)
                if t_ + dt <= DRAIN_MAX_TILT_DEG + 1e-9]
        cands = itertools.chain(near, cands)
    cands, pend = iter(cands), []
    while True:
        if not pend:   # r5 4: the next batch of candidates (in order) with the end-pose IK prescreen
            blk = list(itertools.islice(cands, DRAIN_PRE_N if getattr(bp.pl_L, "gik", None) is not None
                                        else max(1, _POOL_N)))
            if not blk:
                break
            pre = drain_prescreen(bp, q0, m6, u6, blk) if DRAIN_PRESCREEN else None
            pend = list(zip(blk, pre or [None] * len(blk)))
        (tilt, az, roll), end_ok = pend.pop(0)
        if time.time() - t0 > tmax:
            last = f"search time {tmax:g} s used up; {last}"
            break
        if DRAIN_REQUIRED is not None and tilt > DRAIN_REQUIRED + 1e-9:
            last = f"nothing within {DRAIN_REQUIRED:g} deg of mouth-down; {last}"
            break
        if end_ok is False:   # drain_wps' cheap reject, decided by the prescreen: the same PlanError text
            last = drain_noik(tilt, az, roll)
            continue
        try:
            wps = drain_wps(bp, q0, m6, u6, tilt, az, roll)
        except PlanError as e:
            last = str(e)
            continue
        tried += 1
        why = check(wps) if check is not None else []
        if not why:
            return wps, dict(tilt=tilt, az=az, roll=roll, tried=tried)
        last = f"{tilt:g} deg az {az:g} roll {roll:g}: {why[0]}"
        if tried >= budget:
            break
    raise PlanError(f"drain: no pose up to {DRAIN_MAX_TILT_DEG:g} deg from mouth-down passes ({tried} checked; {last})")


def drain_segs(wps, q_pour):
    """drain (pour pose -> tube vertical, mouth down, DRAIN_HOLD s) + undrain (the same path back to the pour pose)"""
    if not wps:
        return []
    wps = [np.asarray(w, float) for w in wps]
    back = wps[-2::-1] + [np.asarray(q_pour, float).copy()]
    kw = dict(arm="left", beaker="held", near=True, phase="L2")
    segs = [BSeg("drain", "cart", wps, "held", False, hold_s=0.0 if DRAIN_SHAKE_N else DRAIN_HOLD, **kw,
                 desc=f"drain: the tube rotated about its mouth (over the rim) towards mouth-down, {len(wps)} "
                      f"waypoints" + ("" if DRAIN_SHAKE_N else f", {DRAIN_HOLD:g} s hold (the last drops)"))]
    k = min(len(wps) - 1, max(1, int(round(DRAIN_SHAKE_DEG / DRAIN_STEP_DEG))))
    if DRAIN_SHAKE_N and k >= 1:   # the drain's own (checked) waypoints: k back towards the pour pose and forth
        swing = wps[-2:-k - 2:-1] + wps[-k:]
        segs.append(BSeg("drain_shake", "cart", swing * DRAIN_SHAKE_N, "held", False, hold_s=DRAIN_HOLD, **kw,
                         desc=f"drain shake: {DRAIN_SHAKE_N} x ~{k * DRAIN_STEP_DEG:g} deg back along the drain "
                              f"rotation and forth (mouth over the rim), then {DRAIN_HOLD:g} s hold"))
    return segs + [BSeg("undrain", "cart", back, "held", False, **kw,
                        desc="undrain: the same rotation back to the pour pose")]


def redrain(bp, plan, W, q_right=None, why="calibrated tube"):
    """after compensate_tube, the drain segments fail the check with the CALIBRATED tube (e52: pika_pika 2.45 < 2.5 cm
    in drain / drain_shake / undrain): other drain directions in that world (drain_select with the check of the drain
    segments from the pour pose, W = the calibrated nominal world), else the plan WITHOUT the drain (pour + shake as
    planned; the drain never fails a run unless --drain-max-deg). W: one World or a list (every one must pass: the
    correction loop's nominal + measured worlds); q_right: the right arm during the drain (default the planned receive
    pose; the correction loop passes the corrected one). Returns (plan2, drain info)"""
    inf = plan.info
    Wl = list(W) if isinstance(W, (list, tuple)) else [W]
    names = [s_.name for s_ in plan.segs]
    if "drain" not in names:
        return plan, inf.get("drain_choice")
    k0, k1 = names.index("drain"), names.index("undrain")
    base, tail = list(plan.segs[:k0]), list(plan.segs[k1 + 1:])
    m6, u6 = (np.asarray(v, float) for v in inf["tube_v6"])
    qp = np.asarray(inf["q_pour"], float)
    _, gL = _eval_ctx(plan, bp)
    gL.u_local = u6 / np.linalg.norm(u6)
    qd = {"left": qp, "right": np.asarray(inf["q_recv"] if q_right is None else q_right, float)}

    def chk(wps):
        tmp = BPlan(plan.start, base + drain_segs(wps, qp) + tail, inf)
        bad_ = []
        for Wx in Wl:
            q_ = {k_: v.copy() for k_, v in qd.items()}
            for k_ in range(k0, k0 + len(drain_segs(wps, qp))):
                row, _ = _eval_seg(tmp, bp, Wx, gL, k_, q_, hand=False)
                bad_ += [f"{getattr(Wx, 'tag', '')} {row[0].name}: {x}" for x in row[4]]
        return bad_
    try:
        wd, di = drain_select(bp, qp, m6, u6, chk, first=inf.get("drain_choice"), tmax=REDRAIN_TIME_MAX)
        segs = base + drain_segs(wd, qp) + tail
        di = dict(di, source=f"re-drain ({why})")
    except PlanError as e:
        if DRAIN_REQUIRED is not None:
            raise
        segs, di = base + tail, dict(none=f"{why}: {str(e)[:250]}")
    return BPlan(plan.start, segs, dict(inf, drain_choice=di)), di


def augment(bp, plan, look_q=None, log=None, drain_pref=None):
    """the plan + the right-wrist LOOK (r_look joint move + r_look_meas, after r_open, before r_above_pre) + the POUR
    GATE (the planned pour roll split: gate (J6 to the gate angle, no flow) + gate_meas + pour (the rest + hold)) + the
    abort path unroll (pour roll reversed to the measure pose, checked from the pour pose, never run in sequence).
    look_q: keep this look pose (the run-time re-plan: the arm is there). The look pose is the first candidate whose
    r_look (park -> look) and r_above_pre (look -> pre-grasp) pass the dense CPU checks (beaker also LOOK_MAX off for
    r_look). Returns a new BPlan; PlanError if no look pose / gate"""
    if any(s_.name in ("r_look", "gate") for s_ in plan.segs):
        return plan
    inf = plan.info
    names = [s_.name for s_ in plan.segs]
    held = bool(inf.get("held"))   # the right holds the beaker from the start: no look, r_hand_meas before r_carry
    i_open, i_pour = (None if held else names.index("r_open")), names.index("pour")
    q_wait = next(s_.wps[-1] for s_ in plan.segs if s_.name == "transit")   # the left at pour-high (tube upright)
    sc = bp.sc
    rim_t = np.r_[sc.beaker_xy, sc.beaker_rim_z]
    W = World(bp.sl, sc, bp.o, inf["u_local"], inf["b_local"])
    # gate
    q_g, ginfo = gate_pose(bp, plan, W)
    pour = plan.segs[i_pour]
    lq = ginfo["liquid"]
    gate = BSeg("gate", "tilt", [q_g], "held", False, arm="left", beaker="held", near=True, phase="L2",
                dry_min=lq["dry_gate"],
                desc=f"J6 ONLY {ginfo['roll_deg']:.1f} of the {ginfo['pour_roll_deg']:.1f} deg pour roll: mouth still "
                     f"{ginfo['dry'] * 1000:.0f} mm above the tube bottom (>= {lq['dry_gate'] * 1000:.1f}: "
                     f"{LIQ_VOL_FACTOR:g} x {lq['ml']:.0f} ml stay {LIQ_SURF_MARGIN * 1000:.0f} mm below the lowest lip, "
                     f"no flow), the POUR GATE angle")
    gmeas = BSeg("gate_meas", "vision", [], "held", False, arm="left", beaker="held", near=True, phase="L2",
                 dry_min=lq["dry_gate"],
                 desc=f"POUR GATE: {N_MEAS} static frames of BOTH wrists -> left residual |mouth at the pour - rim| "
                      f"<= {GATE_RES_MAX * 1000:.0f} mm, right rim moved in the right-TCP frame <= "
                      f"{RSELF_GATE_MAX * 1000:.0f} mm, both rims fully measured, left / right <= "
                      f"{LR_AGREE_MAX * 1000:.0f} mm (sanity), flow point over the rim; else unroll to the measure pose "
                      f"+ HALT")
    pour2 = replace(pour, vtilt=VTILT_POUR,
                    desc=pour.desc + f" (from the gate at J6 {VTILT_POUR} rad/s, {ginfo['roll_s']:.1f} s; both wrists "
                                     f"monitored at {MON_HZ:.0f} Hz: a lost rim (1 while rolling, {MON_MISS_MAX} in the "
                                     f"hold) / left residual > {MON_RES_MAX * 1000:.0f} mm / right rim moved > "
                                     f"{RSELF_MON_MAX * 1000:.0f} mm -> stop, unroll, HALT)")
    unroll = BSeg("unroll", "tilt", [np.asarray(inf["q_measure"], float).copy()], "held", False, arm="left",
                  beaker="held", near=True, phase="L2", abort=True,
                  desc="ABORT path (only on a monitor / gate refusal): J6 ONLY back to the measure pose (no flow)")
    shake = []
    if SHAKE_N > 0 and SHAKE_DEG > 0:
        qp = np.asarray(pour.wps[-1], float)
        sg = float(np.sign(qp[5] - float(np.asarray(inf["q_measure"], float)[5])) or 1.0)   # the pour roll direction
        wps = []
        for _ in range(SHAKE_N):
            w = qp.copy()
            w[5] += sg * R_(SHAKE_DEG)
            wps += [w, qp.copy()]
        shake = [BSeg("shake", "tilt", wps, "held", False, arm="left", beaker="held", near=True, phase="L2",
                      vtilt=SHAKE_V, hold_s=SHAKE_HOLD,
                      desc=f"shake: J6 pour pose <-> {SHAKE_DEG:g} deg MORE tilt x {SHAKE_N} at {SHAKE_V:g} rad/s (the "
                           f"last drops), ending at the pour pose, {SHAKE_HOLD:g} s hold; the flow stays over the rim")]
    drain, dinfo = [], None
    if DRAIN_HOLD > 0:
        u6 = np.asarray(inf["u_local"], float)
        m6 = np.r_[bp.spec.tcp_offset, 0.0, 0.0] + bp.o.grasp_below_top * u6
        qp = np.asarray(pour.wps[-1], float)
        base = list(plan.segs[:i_pour]) + [gate, gmeas, pour2] + shake
        Wd, gLd = _eval_ctx(BPlan(plan.start, base, inf), bp)
        qd = {"left": qp, "right": np.asarray(inf["q_recv"], float)}

        Wd2, _ = _eval_ctx(BPlan(plan.start, base, inf), bp)   # the held beaker DRAIN_PLAN_DZ lower (in-hand drop)
        Rr = Wd2.fk("right", qd["right"])[0][:3, :3]
        Wd2.b_off_local = Wd2.b_off_local + Rr.T @ np.r_[0.0, 0.0, -DRAIN_PLAN_DZ]

        def chk(wps):   # the CPU checks of drain + undrain from the pour pose (beaker at the receive pose), with margins
            global CLR_PIKA_PIKA
            tmp = BPlan(plan.start, base + drain_segs(wps, qp), inf)
            bad_, clr0, mcr0 = [], CLR_PIKA_PIKA, PT.MOUTH_CLEAR_RANGE
            CLR_PIKA_PIKA = clr0 + DRAIN_PLAN_PIKA
            PT.MOUTH_CLEAR_RANGE = (mcr0[0], mcr0[1] - DRAIN_PLAN_DZ)   # the lip vs the station rim: a beaker held
            try:                                                        # DRAIN_PLAN_DZ lower sees the lip that much higher
                for Wx, tg in ((Wd, ""), (Wd2, "in-hand drop: ")):
                    q_ = {k_: v.copy() for k_, v in qd.items()}
                    for k_ in range(len(base), len(tmp.segs)):
                        row, _ = _eval_seg(tmp, bp, Wx, gLd, k_, q_, hand=False)
                        bad_ += [f"{tg}{row[0].name}: {x}" for x in row[4]]
            finally:
                CLR_PIKA_PIKA, PT.MOUTH_CLEAR_RANGE = clr0, mcr0
            return bad_
        try:
            wd, dinfo = drain_select(bp, qp, m6, u6, chk, first=drain_pref)
            drain = drain_segs(wd, qp)
            if log:
                log(f"[bimanual] drain: tube {dinfo['tilt']:g} deg from mouth-down (az {dinfo['az']:g}, roll "
                    f"{dinfo['roll']:g}; {dinfo['tried']} candidate(s) checked)")
        except PlanError as e:
            if DRAIN_REQUIRED is not None:
                raise PlanError(f"drain within {DRAIN_REQUIRED:g} deg of mouth-down (--drain-max-deg): {e}") from None
            dinfo = dict(none=str(e)[:300])
            if log:
                log(f"[bimanual] drain: NONE at this station, the plan goes on without it ({str(e)[:200]})")
    segs = list(plan.segs[:i_pour]) + [gate, gmeas, pour2] + shake + drain + [unroll] + list(plan.segs[i_pour + 1:])
    # the in-hand offset, measured right after the lift (right wrist: the held rim is rigid in that camera); held
    # start: at H before the carry (while the left fetches the tube), against the carried offset (slip)
    i_lift = [s_.name for s_ in segs].index("r_carry" if held else "r_lift") - (1 if held else 0)
    hmeas = BSeg("r_hand_meas", "vision", [], "held", False, arm="right", beaker="held", phase="R1",
                 desc=f"right wrist camera: {N_MEAS} static frames -> the HELD rim -> the measured in-hand offset"
                      + (f" (moved <= {HELD_SLIP_MAX * 1000:.0f} mm from the carried one, else HALT: slipped)"
                         if held else "")
                      + f"; every held segment up to the measure re-checked with it (CPU) before the carry; else HALT "
                        f"(beaker held {bp.o.beaker_lift * 100:.0f} cm above its spot, the left at pour-high)")
    segs = segs[:i_lift + 1] + [hmeas] + segs[i_lift + 1:]
    if held:
        info = dict(inf, gate=ginfo, q_gate=q_g, drain_choice=dinfo)
        return BPlan(plan.start, segs, info)
    # look
    look = None
    if look_q is not None:
        look = (np.asarray(look_q, float), dict(fixed=True))
    else:
        cands, why = look_candidates(bp, q_wait, rim_t, W, log)
        i_ab = segs.index(next(s_ for s_ in segs if s_.name == "r_above_pre"))
        W2, gL = _eval_ctx(BPlan(plan.start, segs, inf), bp)
        last = f"no look pose ({why})"
        for _, q, li in cands[:LOOK_CANDS]:
            seg_l = BSeg("r_look", "joint", [q], "held", True, arm="right", beaker="table", phase="R1")
            tmp = BPlan(plan.start, segs[:i_ab] + [seg_l] + segs[i_ab:], inf)
            q_ = {a_: np.asarray(plan.start[a_], float).copy() for a_ in ARMS}
            for s_ in tmp.segs[:i_ab]:
                if s_.wps and not s_.abort:
                    q_[s_.arm] = np.asarray(s_.wps[-1], float)
            bad = []
            for i in (i_ab, i_ab + 1):   # r_look, r_above_pre
                row, _ = _eval_seg(tmp, bp, W2, gL, i, q_, hand=False)
                bad += [f"{row[0].name}: {b}" for b in row[4]]
                if bad:
                    break
            if not bad:
                look = (q, li)
                break
            last = bad[0]
        if look is None:
            raise PlanError(f"right look pose: {last}")
    q_l, li = look
    i_ab = segs.index(next(s_ for s_ in segs if s_.name == "r_above_pre"))
    seg_l = BSeg("r_look", "joint", [q_l], "held", True, arm="right", beaker="table", phase="R1",
                 desc=(f"right: joint move to the LOOK pose (wrist camera {li.get('dist', np.nan) * 100:.0f} cm from the "
                       f"standing beaker's rim, looking down {li.get('depression', np.nan):.0f} deg; nothing touched, "
                       f"also with the beaker {LOOK_MAX * 1000:.0f} mm off)") if not li.get("fixed")
                 else "right: the LOOK pose (already there)")
    seg_m = BSeg("r_look_meas", "vision", [], "held", True, arm="right", beaker="table", phase="R1",
                 desc=f"right wrist camera: {N_LOOK} static frames -> rim of the standing beaker; |measured - head| <= "
                      f"{LOOK_MAX * 1000:.0f} mm -> beaker xy / rim z replaced, right grasp + every later segment "
                      f"re-planned from here (CPU verdict before any motion); else HALT (nothing touched)")
    segs = segs[:i_ab] + [seg_l, seg_m] + segs[i_ab:]
    assert segs[i_open].name == "r_open"
    info = dict(inf, gate=ginfo, look=dict(q=q_l, **{k: v for k, v in li.items() if k != "G"}),
                q_gate=q_g, q_look=q_l, drain_choice=dinfo)   # NOT "drain": evaluate() stores the drain segment's
    # flow record under info["drain"] (e49 / e52: the choice was overwritten -> the run-time re-plan / compensation
    # searched from scratch and dropped or mis-aimed the drain)
    return BPlan(plan.start, segs, info)


# ---------------------------------------------------------------------------------------------- dense evaluation
def grip_states(segs, upto):
    """gripper state of each arm before segment index upto (open | closed | beaker)"""
    st = {"left": "closed", "right": "closed"}
    for s_ in segs[:upto]:
        if s_.kind == "grip":
            st[s_.arm] = "open" if s_.grip and s_.grip > 0 else ("beaker" if s_.arm == "right" else "closed")
    return st


def seg_samples(bp, seg, q, w, other):
    """plan_slow samples of one waypoint pair with the segment's safety layer (near: arm-arm capsule check off)"""
    from ultra_lavira_piper.calib.capture import plan_slow
    sl = bp.sl_near if seg.near else bp.sl
    vt = getattr(seg, "vtilt", None) or PT.seg_vtilt(seg.name)   # the segment's own (pour roll), its class (untilt)
    o = bp.o if vt is None else replace(bp.o, vtilt=vt)
    cls = PT.seg_speed(seg.name)   # the segment's speed class (PT.SEG_SPEED), None: --vmax / --vlin
    if cls is not None:
        o = replace(o, vmax=cls[0], vlin=cls[1])
    if seg.arm == "left" and seg.name in PT.HOLE_SEGS and seg.kind == "cart":   # Q3: slow only in the hole
        hs = PT.hole_speed(seg.name, *hole_geom(bp, q, w), o.vmax, o.vlin)
        if hs is not None:
            o = replace(o, vmax=hs[0], vlin=hs[1])
    v = PT.pair_vmax(bp.pl_L.g if seg.arm == "left" else bp.pl_R.g, seg, o, q, w)
    return plan_slow(seg.arm, q, w, sl, other, v, PT.HZ), v


def hole_geom(bp, q, w):
    """(dz, dz_exit, far) of a left lift / lower waypoint pair q -> w (PT.hole_speed): dz = the LOWER TCP height of the
    pair above the grasp height (--tube-top-z - --grasp-below-top), dz_exit = the height where the tube bottom is
    PT.HOLE_EXIT_CLEAR above the rack top, far = the grasp >= PT.FAR_REACH_XY from the left J1 axis (xy)"""
    sc, g = bp.sc, bp.pl_L.g
    z = min(float(g.tcp_R(np.asarray(q, float))[1][2]), float(g.tcp_R(np.asarray(w, float))[1][2]))
    dz_exit = max(0.0, sc.rack_top_z - (sc.tube_top_z - sc.tube_len)) + PT.HOLE_EXIT_CLEAR
    far = float(np.hypot(*(np.asarray(sc.tube_xy, float) - bp.sl.chain.base_T("left")[:2, 3]))) >= PT.FAR_REACH_XY   # sl: also in a _Ctx worker
    return z - (sc.tube_top_z - bp.o.grasp_below_top), dz_exit, far


def hand_err_seg(plan, seg):
    """segment checked with the in-hand error cases (held beaker, up to the measure)"""
    return seg.name in HAND_ERR_SEGS and seg.beaker == "held" and "b_local" in plan.info


def _hand_cases(plan, W, seg, grip, mv, ot, qs, q_oth, ks):
    """the in-hand error cases ks (indices of hand_err_offsets) on the samples qs of one segment (the other arm at
    q_oth): (violations, merged beaker clearances)"""
    bad, hw = [], {}
    cases = hand_err_offsets(plan.info)
    b0 = W.b_off_local.copy()   # the nominal offset (0, or the carried one of a held start): the cases around it
    for k in ks:
        deg, bo = cases[k]
        W.b_off_local = b0 + bo
        try:
            acc_h = {}
            for qq in qs:
                bmerge(acc_h, W.metrics({mv: qq, ot: q_oth}, seg, grip))
        finally:
            W.b_off_local = b0
        acc_h = {k_: v_ for k_, v_ in acc_h.items() if k_ not in ("margin", "j5", "margin_work")}
        bad += [f"in-hand error {deg} deg: {x}" for x in bviolations(acc_h, seg)]
        bmerge(hw, {k_: acc_h[k_] for k_ in ("beaker", "held_beaker", "b_table", "b_rack", "pika_pika") if k_ in acc_h})
    return bad, hw


def _hand_task_seg(plan, bp, W, i, q, ks):
    """the in-hand cases ks of segment i alone (pool task): the plan_slow samples again, then _hand_cases. A
    safety-layer refusal is the nominal task's violation (reported there)"""
    seg = plan.segs[i]
    grip = grip_states(plan.segs, i)
    mv, ot = seg.arm, OTHER[seg.arm]
    qs, qm = [np.asarray(q[mv], float).copy()], np.asarray(q[mv], float)
    try:
        for w in seg.wps:
            qs += seg_samples(bp, seg, qm, w, (ot, q[ot]))[0]
            qm = np.asarray(w, float)
    except RuntimeError:
        pass
    return _hand_cases(plan, W, seg, grip, mv, ot, qs, np.asarray(q[ot], float), ks)


def _eval_seg(plan, bp, W, gL, i, q, hand=True):
    """evaluate() for segment i from the joint state q (dict, moved to the segment end in place): (row, info) with
    row = (seg, metrics, duration, n, violations, end q dict) and the plan.info entries this segment produces. hand:
    also the in-hand error cases (False: they run as separate pool tasks, evaluate)"""
    seg, info = plan.segs[i], {}
    if seg.abort:   # an abort path: checked from the current state, the state does not advance
        q = {a: np.asarray(v, float).copy() for a, v in q.items()}
    grip = grip_states(plan.segs, i)
    acc, dur, n, bad = {}, 0.0, 0, []
    mv, ot = seg.arm, OTHER[seg.arm]
    bmerge(acc, W.metrics(q, seg, grip))
    flow_qs, q_in, q_oth = [q[mv].copy()], q[mv].copy(), q[ot].copy()
    for w in seg.wps:
        if np.max(np.abs(np.asarray(w) - R_(PARK_DEG))) > 1e-6:
            g = W.g[mv]
            bmerge(acc, {"margin_work": float(np.minimum(np.asarray(w) - g.lo, g.hi - np.asarray(w)).min())})
        try:
            qs, v = seg_samples(bp, seg, q[mv], w, (ot, q[ot]))
        except RuntimeError as e:
            bad.append(f"safety layer: {e}")
            break
        for qq in qs:
            bmerge(acc, W.metrics({mv: qq, ot: q[ot]}, seg, grip))
        flow_qs += qs
        n += len(qs)
        dur += len(qs) / PT.HZ
        q[mv] = np.asarray(w, float)
    dur += (1.0 if seg.wps else 0.0) + seg.hold_s + (2.0 if seg.kind == "grip" else 0.0)
    dur += 3.0 if seg.kind == "vision" else 0.0
    bad += bviolations(acc, seg)
    if hand and hand_err_seg(plan, seg):
        # the in-hand error cases (no rim measurement yet): every sample again with the beaker off its model
        b_, hw = _hand_cases(plan, W, seg, grip, mv, ot, flow_qs, q_oth, range(len(hand_err_offsets(plan.info))))
        bad += b_
        info["hand_err_" + seg.name] = hw
    if seg.name in ("pretilt", "pour"):
        info["roll_" + seg.name] = PT.roll_check(gL, q_in, q[mv])
    if seg.name in FLOW_SEGS:
        c, b, _ = W.beaker_pose(q["right"])
        top = c + bp.sc.beaker_h * b - bias3(bp.o)   # the receive bias: the expected TRUE rim under the mouth
        scp = replace(bp.sc, beaker_xy=(float(top[0]), float(top[1])), beaker_rim_z=float(top[2]))
        pr, pb = PT.pour_check(gL, q[mv], scp, bp.o.grasp_below_top)
        dry_on = ((plan.info.get("gate") or {}).get("liquid") or {}).get("dry_onset", 0.0)
        fl, fb = flow_check_liq(gL, flow_qs, scp, bp.popt, dry_on)
        pr.update(fl)
        info[seg.name] = pr
        bad += pb + fb
    if seg.name == "r_look":   # nothing touched also with the standing beaker LOOK_MAX off its head estimate
        xys = [np.asarray(bp.sc.beaker_xy, float) + off[:2] for off in dirs8(LOOK_MAX)]
        cl = np.min([W.table_beaker_clear({mv: qq, ot: q_oth}, seg, grip, xys) for qq in flow_qs], axis=0)
        info["look_beaker_off"] = float(cl.min())
        bad += [f"beaker {LOOK_MAX * 1000:.0f} mm off ({45 * k} deg): beaker {c_ * 100:.2f}cm < {CLR_BEAKER * 100:.1f}"
                for k, c_ in enumerate(cl) if c_ < CLR_BEAKER - 1e-9]
    if seg.name == "r_look_meas":
        rim_t = np.r_[bp.sc.beaker_xy, bp.sc.beaker_rim_z]
        vis, occ = rim_view(W, "right", q, rim_t, {"left": grip["left"], "right": "open"})
        Tc = cam_T(bp.sl.spec, bp.sl.chain, "right", q["right"])   # (bp may be the worker's _Ctx: no .spec)
        info["look_view"] = dict(vis=vis, hid=occ, dist=float(np.linalg.norm(Tc[:3, 3] - rim_t)))
        if vis < 1.0 or occ > 0.0 or not LOOK_DIST_RANGE[0] <= info["look_view"]["dist"] <= LOOK_DIST_RANGE[1]:
            bad.append(f"look: rim {vis:.2f} in the right wrist image / hidden {occ:.2f} / camera "
                       f"{info['look_view']['dist'] * 100:.1f} cm from the rim (need 1.0 / 0 / {LOOK_DIST_RANGE})")
    if seg.name == "measure":
        vis, occ = rim_visibility(W, q)
        info["rim_vis"] = (vis, occ)
        if vis < RIM_VIS_MIN or occ > RIM_OCC_MAX:
            bad.append(f"rim in the left wrist image {vis:.2f} (< {RIM_VIS_MIN}) / hidden {occ:.2f} "
                       f"(> {RIM_OCC_MAX})")
        if "gate" in plan.info:   # the right in-hand rim fit is part of the measurement (vision plans)
            vr, hr = rim_view(W, "right", q, held_rim(W, q["right"]), {"left": "closed", "right": "beaker"})
            info["rim_vis_right"] = (vr, hr)
            if vr < RIM_VIS_MIN or hr > RIM_OCC_MAX:
                bad.append(f"rim in the right wrist image {vr:.2f} (< {RIM_VIS_MIN}) / hidden {hr:.2f} (> {RIM_OCC_MAX})")
    if seg.name == "r_hand_meas":   # the held rim in the right wrist view, also with the in-hand error cases
        g_ = {"left": grip["left"], "right": "beaker"}
        vr, hr = rim_view(W, "right", q, held_rim(W, q["right"]), g_)
        worst = (vr, hr)
        b0 = W.b_off_local.copy()
        for _, bo in hand_err_offsets(plan.info):
            W.b_off_local = b0 + bo
            try:
                v_, h_ = rim_view(W, "right", q, held_rim(W, q["right"]), g_, margin=0.0)
            finally:
                W.b_off_local = b0
            worst = (min(worst[0], v_), max(worst[1], h_))
        info["hand_view"] = dict(vis=vr, hid=hr, vis_err=worst[0], hid_err=worst[1])
        if vr < RIM_VIS_MIN or hr > RIM_OCC_MAX or worst[0] < RIM_VIS_MIN or worst[1] > RIM_OCC_MAX:
            bad.append(f"r_hand_meas: held rim in the right wrist image {vr:.2f} / hidden {hr:.2f}, with the in-hand "
                       f"error {worst[0]:.2f} / {worst[1]:.2f} (need {RIM_VIS_MIN} / {RIM_OCC_MAX})")
    if seg.name == "gate_meas":
        rim = held_rim(W, q["right"])
        g_ = {"left": "closed", "right": "beaker"}
        vl, hl = rim_view(W, "left", q, rim, g_)
        vr, hr = rim_view(W, "right", q, rim, g_)
        info["gate_view"] = dict(vis_left=vl, hid_left=hl, vis_right=vr, hid_right=hr)
        if vl < GATE_VIS_MIN or hl > RIM_OCC_MAX or vr < RIM_VIS_MIN or hr > RIM_OCC_MAX:
            bad.append(f"gate: rim left {vl:.2f} / hidden {hl:.2f} (need {GATE_VIS_MIN} / {RIM_OCC_MAX}), right "
                       f"{vr:.2f} / {hr:.2f}")
    if seg.name in ("gate", "gate_meas") and "dry" in acc:
        info["dry_gate"] = acc["dry"]
    elif seg.name not in WET_B and "dry" in acc:
        info["dry_min"] = acc["dry"]
    return (seg, acc, dur, n, bad, {a: q[a].copy() for a in ARMS}), info


def _merge_info(plan, info):
    for k, v in info.items():
        plan.info[k] = min(plan.info.get(k, np.inf), v) if k == "dry_min" else v


def _eval_ctx(plan, bp):
    W = World(bp.sl, bp.sc, bp.o, plan.info["u_local"], plan.info["b_local"])
    gL = PT.Geo(bp.sl, replace(bp.sc, beaker_xy=tuple(plan.info["station"][:2]),
                               beaker_rim_z=plan.info["station"][2]), "left")
    gL.u_local = np.asarray(plan.info["u_local"], float)
    return W, gL


def evaluate(plan, bp, fail_fast=False, q0=None, workers=None):
    """dense check: rows [(seg, metrics, duration, n, violations, end q dict)], ok. workers > 1 (the CPU verdict,
    start_pool): the same _eval_seg per segment in worker processes, each from the planned segment start (= the
    serial chain whenever every segment passes; a FAIL stays a FAIL)"""
    q = {a: np.asarray((q0 or plan.start)[a], float) for a in ARMS}
    if (workers or 1) > 1 and _POOL is not None and not fail_fast:
        rows = _par_eval(plan, bp, range(len(plan.segs)), q)
        return rows, all(not r[4] for r in rows)
    W, gL = _eval_ctx(plan, bp)
    rows, ok = [], True
    for i in range(len(plan.segs)):
        row, info = _eval_seg(plan, bp, W, gL, i, q)
        _merge_info(plan, info)
        ok &= not row[4]
        rows.append(row)
        if row[4] and fail_fast:
            break
    return rows, ok


def _par_eval(plan, bp, idx, q0):
    """the CPU checks (_eval_seg) of the segments idx (ascending) in the worker pool, each from its start state: q0
    before idx[0], then every non-abort segment ends at its last planned waypoint (= the serial chain whenever every
    segment passes; a FAIL stays a FAIL); the in-hand error cases as separate tasks. Rows in idx order"""
    idx = list(idx)
    q = {a: np.asarray(q0[a], float).copy() for a in ARMS}
    starts = {}
    for i in idx:
        seg = plan.segs[i]
        starts[i] = {a: q[a].copy() for a in ARMS}
        if seg.wps and not seg.abort:
            q[seg.arm] = np.asarray(seg.wps[-1], float)
    args = [(i, starts[i], None) for i in idx]
    nh = len(hand_err_offsets(plan.info)) if "b_local" in plan.info else 0
    args += [(i, starts[i], k) for i in idx if hand_err_seg(plan, plan.segs[i]) for k in range(nh)]
    res = _pool_map(_eval_task, plan, bp, args, cost=[len(plan.segs[a_[0]].wps) for a_ in args])
    rows, hws = {}, {}
    for (i, _, k), r_ in zip(args, res):
        if k is None:
            row, info = r_
            _merge_info(plan, info)
            rows[i] = (plan.segs[i],) + tuple(row[1:])
        else:
            bmerge(hws.setdefault(i, {}), r_[1])
            rows[i][4].extend(r_[0])
    for i, hw in hws.items():
        plan.info["hand_err_" + plan.segs[i].name] = hw
    return [rows[i] for i in idx]


# ---------------------------------------------------------------------------------------------- CPU worker pool
# the CPU verdict of one plan (every plan_slow sample of ~45 segments + the envelope) runs the unchanged CPU checks
# segment by segment in forked worker processes. The pool is forked BEFORE CUDA is initialised (start_pool in main /
# run_real): the workers never touch the GPU; each task carries the pickled plan + the CPU context (spec, safety
# layers, scene, options)
_POOL, _POOL_N, _WCACHE = None, 1, {}


def start_pool(n):
    """fork n CPU worker processes (no CUDA initialised yet); n <= 1 or no fork (the Mac default): serial"""
    global _POOL, _POOL_N
    import multiprocessing as mp
    if n is None:
        n = 0 if sys.platform == "darwin" else min(16, max(1, (os.cpu_count() or 2) - 2))
    if n <= 1 or "fork" not in mp.get_all_start_methods():
        return 1
    if "torch" in sys.modules and getattr(sys.modules["torch"].cuda, "is_initialized", lambda: False)():
        raise RuntimeError("start_pool after CUDA init: the forked workers would inherit a CUDA context")
    _POOL, _POOL_N = mp.get_context("fork").Pool(n, initializer=_worker_signals), n
    return n


def start_runtime_pool(n):
    """the RUN-TIME CPU verdict workers (the re-plan after the LOOK, r_hand_meas, every correction check): a SPAWN pool
    = fresh interpreters (fork + exec: only the pool's own pipes are inherited, so no CUDA context, CAN socket, Pika
    serial port or camera handle of this process ever reaches a worker; a replaced worker is spawned the same way),
    the workers ignore SIGINT / SIGHUP (_worker_signals: only the parent soft-stops), stop_pool terminates them
    (run_real: in its finally). The CPU code is unchanged and decides (the same _eval_seg / seg_path per segment).
    n None: cores - 2 (max 16) on Linux, serial on the Mac; n <= 1: serial. Returns the worker count"""
    global _POOL, _POOL_N
    import multiprocessing as mp
    if n is None:
        n = 0 if sys.platform == "darwin" else min(16, max(1, (os.cpu_count() or 2) - 2))
    if n <= 1:
        return 1
    stop_pool()
    import signal
    import threading
    sigs = (signal.SIGINT, signal.SIGHUP)
    main = threading.current_thread() is threading.main_thread()
    old = {sig: signal.signal(sig, signal.SIG_IGN) for sig in sigs} if main else {}   # an ignored signal survives
    try:                                       # exec: the workers ignore Ctrl-C / SIGHUP from their first instruction
        _POOL, _POOL_N = mp.get_context("spawn").Pool(n, initializer=_worker_signals), n
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)
    return n


def _worker_signals():
    """worker processes: Ctrl-C / SIGHUP reach the whole foreground process group; only the parent reacts (soft
    stop). SIGTERM stays default: stop_pool's Pool.terminate ends the workers with it"""
    import signal
    for sig in (signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def stop_pool():
    """terminate the CPU workers (run_real: right after planning, before any port / camera is opened, so that no
    worker is ever re-forked from a process holding CUDA / CAN / serial / camera handles)"""
    global _POOL, _POOL_N
    if _POOL is not None:
        _POOL.terminate()
        _POOL.join()
    _POOL, _POOL_N = None, 1


class _Ctx:
    """the CPU context of evaluate / envelope_check (picklable; Geo rebuilt in the worker)"""

    def __init__(self, bp):
        self.sl, self.sl_near, self.sc, self.o, self.popt = bp.sl, bp.sl_near, bp.sc, bp.o, bp.popt
        self.u_local = getattr(bp, "u_local", None)
        self.spec = getattr(bp, "spec", None) or bp.sl.spec

    def build(self):
        from types import SimpleNamespace
        for arm in ARMS:   # the Planner attributes evaluate / _env_dir use: Geo + margin_of
            g = PT.Geo(self.sl, self.sc, arm)
            setattr(self, "pl_L" if arm == "left" else "pl_R",
                    SimpleNamespace(g=g, margin_of=lambda qs, g=g: float(min(np.minimum(q - g.lo, g.hi - q).min()
                                                                            for q in qs))))
        return self


POOL_STATS = dict(calls=0, tasks=0, t_pickle=0.0, bytes=0, t_wait=0.0)   # r5 1a: the pickle overhead (logged)


def _pool_map(fn, plan, bp, args, cost=None):
    """fn over args in the run-time pool, results in args order (cost: largest first). The (context, plan) blob is
    keyed by its CONTENT (blake2b): a worker keeps its unpickled context while the plan / scene do not change (the
    per-segment checks: one rebuild per worker per plan, not per call)"""
    import hashlib
    import pickle
    t0 = time.time()
    blob = pickle.dumps((_Ctx(bp), plan), protocol=pickle.HIGHEST_PROTOCOL)
    key = hashlib.blake2b(blob, digest_size=16).hexdigest()
    POOL_STATS["t_pickle"] += time.time() - t0
    POOL_STATS["bytes"] += len(blob) * len(args)
    POOL_STATS["calls"] += 1
    POOL_STATS["tasks"] += len(args)
    order = list(range(len(args))) if cost is None else sorted(range(len(args)), key=lambda i: -cost[i])
    out = [None] * len(args)
    t1 = time.time()
    for i, r in zip(order, _imap_timeout(fn, [(key, blob, args[i]) for i in order])):
        out[i] = r
    POOL_STATS["t_wait"] += time.time() - t1
    return out


POOL_TASK_TIMEOUT = 180.0   # s per result: a worker killed mid-task (OOM, native crash) never returns its task


def _imap_timeout(fn, items, timeout=None):
    """Pool.imap with a per-result timeout: no result within POOL_TASK_TIMEOUT (a dead worker: multiprocessing.Pool
    waits for its task forever) -> the pool is terminated (stop_pool) and Halt (run_real: HALT + the hold report;
    nothing is commanded while the verdict runs, so both arms still hold)"""
    import multiprocessing as mp
    timeout = POOL_TASK_TIMEOUT if timeout is None else timeout
    it = _POOL.imap(fn, items)
    out = []
    for k in range(len(items)):
        try:
            out.append(it.next(timeout=timeout))
        except mp.TimeoutError:
            stop_pool()
            raise Halt(f"CPU verdict: no result from the worker pool within {timeout:.0f} s (task {k + 1} of "
                       f"{len(items)}; a worker died?): pool stopped, nothing commanded, both arms hold") from None
    return out


def _worker_ctx(key, blob):
    import pickle
    if key not in _WCACHE:
        _WCACHE.clear()
        ctx, plan = pickle.loads(blob)
        _WCACHE[key] = (ctx.build(), plan)
    return _WCACHE[key]


def _worker_worlds(key, bp, plan, wrec):
    """the run-time worlds of wrec [(tag, recipe)] rebuilt once per worker context (measured_world is deterministic)"""
    import pickle
    wc = _WCACHE.setdefault(("worlds", key), {})
    out = []
    for tag, rec in wrec:
        k = (tag, pickle.dumps(rec))
        if k not in wc:
            wc[k] = _rt_world(bp, plan, tag, rec)
        out.append(wc[k])
    return out


def _eval_task(a):
    key, blob, (i, q, hand_k) = a
    bp, plan = _worker_ctx(key, blob)
    W, gL = _eval_ctx(plan, bp)
    q = {k: np.asarray(v, float) for k, v in q.items()}
    if hand_k is not None:
        return _hand_task_seg(plan, bp, W, i, q, [hand_k])
    row, info = _eval_seg(plan, bp, W, gL, i, q, hand=False)
    return (None,) + tuple(row[1:]), info


def envelope_paths(plan, bp):
    """the correction envelope's right paths: [(direction k, error or None, (correct, lower, extract) joint paths)]
    (Planner.cart: CPU DLS, or tools/gpu_ik on the robot)"""
    inf = plan.info
    R = tool_R(inf["psi_recv"], inf["beaker_pitch"])
    out = []
    for k in range(8):
        e = CORR_MAX * np.r_[np.cos(k * np.pi / 4), np.sin(k * np.pi / 4), 0.0]
        try:
            mv = bp.pl_R.cart(inf["q_recv"], inf["G_recv"], inf["G_recv"] + e, R, "correct")
            G_low = inf["G_recv"] + e - [0, 0, bp.o.drop]
            low = bp.pl_R.cart(mv[-1], inf["G_recv"] + e, G_low, R, "r_lower")
            ext = bp.pl_R.cart(low[-1], G_low, np.r_[inf["G_stage"][:2], G_low[2]], R, "r_extract")
        except PlanError as ex:
            out.append((k, str(ex), None))
            continue
        out.append((k, None, (mv, low, ext)))
    return out


def _env_dir(plan, bp, W, k, err, paths):
    """envelope_check of one direction: (k, violations text, numbers)"""
    if err is not None:
        return (k, err, {}), False
    inf = plan.info
    mv, low, ext = paths
    grip = {"left": "closed", "right": "beaker"}
    bad, acc = [], {}
    for name, path, q, ql in (("correct", mv, inf["q_recv"], inf["q_measure"]),
                              ("r_lower", low, mv[-1], inf["q_measure"]), ("r_extract", ext, low[-1], inf["q_tilt"])):
        seg = BSeg(name, "cart", path, "held", False, arm="right", beaker="held", near=True)
        for w in path:
            try:
                qs, _ = seg_samples(bp, seg, q, w, ("left", ql))
            except RuntimeError as ex:
                bad.append(str(ex))
                break
            for qq in qs:
                bmerge(acc, W.metrics({"left": ql, "right": qq}, seg, grip))
            q = w
    for ql, qr in ([(x, mv[-1]) for x in (inf["q_measure"], inf["q_pour"])]
                   + [(x, low[-1]) for x in [inf["q_tilt"]] + list(inf["pc"]["descend"])]):
        seg = BSeg("pour", "tilt", [], "held", False, arm="left", beaker="held", near=True)
        m_ = W.metrics({"left": ql, "right": qr}, seg, grip)
        m_.pop("dry", None)   # the left's own no-flow state (wet at q_pour) is checked in its segments
        bmerge(acc, m_)
    bad += bviolations({k_: v for k_, v in acc.items() if k_ not in ("margin", "j5")},
                       BSeg("correct", "cart", [], "held", False, arm="right", beaker="held", near=True))
    mg = bp.pl_R.margin_of(mv + low + ext)
    if mg < 0:
        bad.append(f"right margin {D(mg):.1f} deg")
    return (k, "; ".join(bad), dict(margin=mg, **{k_: acc.get(k_) for k_ in
                                                  ("pika_pika", "link_pika", "beaker", "held_beaker", "tube_right",
                                                   "links")})), not bad


def _env_task(a):
    key, blob, (k, err, paths) = a
    bp, plan = _worker_ctx(key, blob)
    W = World(bp.sl, bp.sc, bp.o, plan.info["u_local"], plan.info["b_local"])
    return _env_dir(plan, bp, W, k, err, paths)


def envelope_check(plan, bp, paths, workers=None):
    """correction envelope (CPU checks) of given paths (envelope_paths, or the GPU batch planner's): the receive pose
    shifted by CORR_MAX in 8 directions, in the order after the measurement. Dense: the correction move and the lower
    (left at the measure pose = after the unpour), the extract (left back at pour-high, pretilted). Static: the
    corrected beaker with the left at the measure / pour poses; the lowered beaker with the left at every descent
    (= ascent) waypoint and pour-high. (ok, rows)"""
    if (workers or 1) > 1 and _POOL is not None:
        res = _pool_map(_env_task, plan, bp, list(paths))
    else:
        W = World(bp.sl, bp.sc, bp.o, plan.info["u_local"], plan.info["b_local"])
        res = [_env_dir(plan, bp, W, k, err, p) for k, err, p in paths]
    return all(ok for _, ok in res), [r for r, _ in res]


def envelope(plan, bp):
    """correction envelope with its own paths (envelope_paths + envelope_check): (ok, rows)"""
    return envelope_check(plan, bp, envelope_paths(plan, bp))


def fk_check(plan, bp):
    """CPU FK of the planned Cartesian waypoints (the GPU batch planner's lines, plan.info["targets"]) against their
    TCP targets: Chain.fk position <= 1 mm, rotation <= 0.5 deg, inside the safety joint band. [violations]"""
    from ultra_lavira_piper.tools.gpu_ik import VERIFY_POS, VERIFY_ROT, rot_err
    tg = {a_: dict(v_) for a_, v_ in (plan.info.get("targets") or {}).items()}
    inf = plan.info
    S = {s_.name: s_ for s_ in plan.segs}
    if "G_grasp" in inf and "psi_grasp" in inf:   # the left grasp lines (pour_tube.Planner.segments: Planner.cart)
        R = tool_R(inf["psi_grasp"], inf["grasp_pitch"])
        G = np.asarray(inf["G_grasp"], float)
        Gpre = G - PT.PRE_BACK * R[:, 0]
        tg.setdefault("left", {}).update(down_pre=t_cart(Gpre + [0, 0, PT.PRE_UP], Gpre, R),
                                         approach=t_cart(Gpre, G, R), lift=t_cart(G, G + [0, 0, bp.o.lift], R))
    bad, n = [], 0
    for arm in ARMS:
        for name, (Gs, Rs) in (tg.get(arm) or {}).items():
            wps = S[name].wps if name in S else []
            if len(wps) != len(Gs):
                bad.append(f"fk {name}: {len(wps)} waypoints for {len(Gs)} targets")
                continue
            for q, G, R in zip(wps, Gs, Rs):
                T = bp.chain.fk(arm, q)
                n += 1
                pe = float(np.linalg.norm(T[:3, 3] + T[:3, 0] * bp.spec.tcp_offset - G))
                if pe > VERIFY_POS or rot_err(T[:3, :3], R) > VERIFY_ROT or bp.sl.margin_violations(arm, q):
                    bad.append(f"fk {name}: waypoint off its target by {pe * 1000:.2f} mm / outside the band")
                    break
    plan.info["fk_checked"] = n
    return bad


FK_PATH_TCP, FK_PATH_ROT = 0.003, R_(0.6)   # run-time paths: the IK contract at the TCP (Chain.ik DLS stops at 1 mm /
                                            # 0.57 deg at link6 = up to ~3 mm at the TCP; cuRobo + verify: 1 mm / 0.5)


def fk_path_check(bp, arm, path, Gs, Rs, what):
    """run-time paths (replan_right, the correction move): CPU Chain.fk of every waypoint against its TCP target
    (<= FK_PATH_TCP / FK_PATH_ROT: catches an unreached target / a wrong IK branch; the clearances of the actual q are
    the dense CPU checks) and inside the safety joint band; raises PlanError (-> HALT)"""
    from ultra_lavira_piper.tools.gpu_ik import rot_err
    if len(path) != len(Gs):
        raise PlanError(f"{what}: {len(path)} waypoints for {len(Gs)} targets")
    for i, (q, G, R) in enumerate(zip(path, Gs, Rs)):
        T = bp.chain.fk(arm, q)
        pe = float(np.linalg.norm(T[:3, 3] + T[:3, 0] * bp.spec.tcp_offset - G))
        re = float(rot_err(T[:3, :3], R))
        if pe > FK_PATH_TCP or re > FK_PATH_ROT or bp.sl.margin_violations(arm, q):
            raise PlanError(f"{what}: waypoint {i} off its target by {pe * 1000:.2f} mm / {D(re):.2f} deg / outside "
                            f"the band (CPU FK)")
    return path


def final_verdict(plan, bp, env_paths=None, workers=None):
    """THE verdict of one plan, CPU code only: evaluate (every plan_slow sample of every segment: SafetyLayer.filter +
    World.metrics + bviolations, pour / flow, rim visibility) + fk_check (CPU FK of the GPU-planned waypoints) of the
    NOMINAL plan. The correction envelope is NO pass criterion (user decision A, 2026-10-21: the actual correction
    move and the segments after it are CPU-verified at run time, post_correction_check); env_paths given: it is
    computed as a report only (plan.info["envelope"]). workers > 1: segments in the forked CPU pool. Returns (rows,
    ok, reasons text)"""
    t0 = time.time()
    plan.info.pop("dry_min", None)
    rows, ok = evaluate(plan, bp, workers=workers)
    if env_paths is not None:
        plan.info["envelope"] = envelope_check(plan, bp, env_paths, workers)[1]
    fk_bad = fk_check(plan, bp)
    why = [f"{r[0].name}: {b}" for r in rows for b in r[4]] + fk_bad
    ok = bool(ok and not fk_bad)
    plan.info["verdict"] = dict(ok=ok, t=time.time() - t0, workers=workers or 1,
                                n=int(sum(r[3] for r in rows)))
    return rows, ok, "; ".join(why)


# ---------------------------------------------------------------------------------------------- plan file
def _enc(x):
    if isinstance(x, np.ndarray):
        return {"__nd__": x.tolist()}
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, tuple):
        return {"__tu__": [_enc(v) for v in x]}
    if isinstance(x, list):
        return [_enc(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _enc(v) for k, v in x.items()}
    return x


def _dec(x):
    if isinstance(x, dict):
        if "__nd__" in x:
            return np.asarray(x["__nd__"], float)
        if "__tu__" in x:
            return tuple(_dec(v) for v in x["__tu__"])
        return {k: _dec(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_dec(v) for v in x]
    return x


def save_plan(plan, path, meta=None):
    """BPlan -> JSON (--save-plan; the offline tests replay the robot plan through the CPU verdict)"""
    from dataclasses import fields
    segs = [{f.name: _enc(getattr(s_, f.name)) for f in fields(BSeg)} for s_ in plan.segs]
    info = {k: v for k, v in plan.info.items() if k not in ("verdict",)}
    with open(path, "w") as fh:
        json.dump(dict(meta=_enc(meta or {}), start=_enc(plan.start), segs=segs, info=_enc(info)), fh)


def load_plan(path):
    """JSON (save_plan) -> (BPlan, meta)"""
    d = json.load(open(path))
    segs = [BSeg(**{k: _dec(v) for k, v in s_.items()}) for s_ in d["segs"]]
    for s_ in segs:
        s_.wps = [np.asarray(w, float) for w in s_.wps]
    return BPlan(_dec(d["start"]), segs, _dec(d["info"])), _dec(d.get("meta", {}))


# ---------------------------------------------------------------------------------------------- report
def cm(m, k):
    return "   -  " if k not in m else f"{m[k] * 100:6.1f}"


def print_plan(plan, rows, ok, bp, title=""):
    inf = plan.info
    sx, sy, rz = inf["station"]
    print(f"\n=== {title}bimanual pour: {'PASS' if ok else 'FAIL'} ===")
    print(f"  pour station: beaker rim centre ({sx:.3f}, {sy:.3f}) rim z {rz:.3f} | left: tube grasp yaw "
          f"{D(inf['psi_grasp']):.1f} pitch {D(inf['grasp_pitch']):.0f} deg, pour yaw {D(inf['psi_pour']):.1f} pitch "
          f"{D(inf['beta']):.0f} deg, J6 {inf['tilt_sign'] * bp.o.tilt_deg:+.0f} deg (pretilt "
          f"{inf['tilt_sign'] * D(inf['pre_roll']):+.1f}), pour TCP {np.round(inf['G_pour'], 3).tolist()} | right: "
          f"beaker grasp yaw {D(inf['psi_beaker']):.1f} pitch {D(inf['beaker_pitch']):.0f} deg at "
          f"{bp.o.beaker_grasp_h * 100:.1f} cm, receive yaw {D(inf['psi_recv']):.1f} deg, receive TCP "
          f"{np.round(inf['G_recv'], 3).tolist()}")
    sc_ = bp.sc
    if "b_local" in inf and hasattr(sc_, "beaker_body_d"):
        dcb = sc_.beaker_contact_d(bp.o.beaker_grasp_h)
        flo, wlo, whi = beaker_hold_w(dcb)
        clr, top = finger_lip_clear(bp.sl, sc_, bp.o, inf["b_local"])
        print(f"  beaker: body {sc_.beaker_body_d * 1000:.0f} mm (grasp), lip {sc_.beaker_d * 1000:.0f} mm in the top "
              f"{sc_.beaker_lip_h * 1000:.0f} mm (rim fit / pour / collision: 60 mm cylinder kept), h "
              f"{sc_.beaker_h * 1000:.0f} mm | right close: ramp to {(dcb + PT.CLOSE_GAP) * 1000:.0f}, squeeze target "
              f"{(dcb - bp.o.beaker_squeeze_max) * 1000:.1f}, floor {flo * 1000:.1f}, hold {wlo * 1000:.1f}.."
              f"{whi * 1000:.1f} mm | finger pads reach {top * 1000:.0f} mm up the beaker (pitch "
              f"{D(inf['beaker_pitch']):.0f} deg; lip starts {(sc_.beaker_h - sc_.beaker_lip_h) * 1000:.0f}: "
              f"{clr * 1000:.0f} mm clear, rigid in the hand -> the same at the carry / pour)")
    if any(getattr(bp.o, "receive_bias", (0.0, 0.0))):
        b3 = bias3(bp.o)
        print(f"  RECEIVE BIAS {np.round(b3[:2] * 1000, 1).tolist()} mm (world xy): the right holds the rim at the "
              f"landing point + bias = ({sx + b3[0]:.4f}, {sy + b3[1]:.4f}); pour / flow checked against the held rim "
              f"- bias (the expected mouth - rim offset at the measure step pre-compensated)")
    sq = inf.get("station_quick")
    if sq and sq[1]:
        print(f"  station quick score {sq[0]:.1f} (margins L {D(sq[1]['margin_l']):.1f} / R {D(sq[1]['margin_r']):.1f} "
              f"deg, clearance excess {sq[1]['excess'] * 100:.1f} cm ({sq[1]['lim']}), rim in view {sq[1]['vis']:.2f} hidden "
              f"{sq[1]['occ']:.2f})")
    if "pour" in inf:
        p = inf["pour"]
        print(f"  pour pose (FK, beaker at the planned receive pose): mouth {np.round(p['mouth'], 3).tolist()} | "
              f"{p['mouth_xy_err'] * 1000:.1f} mm from the rim centre | lowest lip {p['lip_above_rim'] * 100:.1f} cm "
              f"above the rim | flow starts with the lip {p.get('flow_lip_above_rim', np.nan) * 100:.1f} cm above "
              f"the rim | no flow elsewhere (mouth >= {inf.get('dry_min', np.nan) * 100:.1f} cm above the bottom)")
    if "rim_vis" in inf:
        rv = [rim_vis_left(bp, inf["q_measure"], np.asarray(inf["station"], float) + RIM_ROBUST_SHIFT *
                           np.r_[np.cos(k * np.pi / 4), np.sin(k * np.pi / 4), 0.0]) for k in range(8)]
        print(f"  measure pose: rim {inf['rim_vis'][0] * 100:.0f} % in the left wrist image (>= "
              f"{RIM_VIS_MARGIN_PX:.0f} px margin), {inf['rim_vis'][1] * 100:.0f} % hidden by the right Pika / tube; "
              f"beaker {RIM_ROBUST_SHIFT * 1000:.0f} mm off (0/45/../315 deg): "
              + "/".join(f"{v * 100:.0f}" for v in rv) + " % in view")
    if "rim_vis_right" in inf:
        print(f"  measure pose: rim {inf['rim_vis_right'][0] * 100:.0f} % in the RIGHT wrist image (in-hand fit), "
              f"{inf['rim_vis_right'][1] * 100:.0f} % hidden by the left Pika / tube")
    if "look" in inf:
        lk = inf["look"]
        lv = inf.get("look_view", {})
        print(f"  right LOOK pose: camera {lv.get('dist', lk.get('dist', np.nan)) * 100:.1f} cm from the standing rim, "
              f"looking down {lk.get('depression', np.nan):.0f} deg; rim {lv.get('vis', lk.get('vis', np.nan)) * 100:.0f} % "
              f"in view (>= {RIM_VIS_MARGIN_PX:.0f} px), hidden {lv.get('hid', lk.get('hid', np.nan)) * 100:.0f} %; with "
              f"the beaker {LOOK_MAX * 1000:.0f} mm off (8 dirs) >= {lk.get('vis_shift', np.nan) * 100:.0f} % in view, "
              f"<= {lk.get('hid_shift', np.nan) * 100:.0f} % hidden; q {fmt(lk['q'])} deg")
    if "gate" in inf:
        gt = inf["gate"]
        gv = inf.get("gate_view", {})
        dr = gt["driest"]
        print(f"  POUR GATE: J6 roll {gt['roll_deg']:.1f} of {gt['pour_roll_deg']:.1f} deg, mouth "
              f"{gt['dry'] * 1000:.1f} mm above the tube bottom (>= {gt.get('liquid', {}).get('dry_gate', DRY_GATE) * 1000:.1f}); rim left "
              f"{gv.get('vis_left', gt['vis_left']) * 100:.0f} % / hidden {gv.get('hid_left', gt['hid_left']) * 100:.0f} %, "
              f"right {gv.get('vis_right', gt['vis_right']) * 100:.0f} % / {gv.get('hid_right', gt['hid_right']) * 100:.0f} %"
              + ("" if abs(dr["roll_deg"] - gt["roll_deg"]) < 1e-6 else
                 f" (the driest-allowed roll {dr['roll_deg']:.1f} deg: rim left {dr['vis_left'] * 100:.0f} % / "
                 f"{dr['hid_left'] * 100:.0f} %, right {dr['vis_right'] * 100:.0f} % / {dr['hid_right'] * 100:.0f} %)"))
        lq = gt.get("liquid") or {}
        if lq:
            print(f"  LIQUID {lq['ml']:.1f} ml (inner radius {lq['ri'] * 1000:.1f} mm): gate needs the mouth >= "
                  f"{lq['dry_gate'] * 1000:.1f} mm above the bottom ({LIQ_VOL_FACTOR:g} x the fill, surface "
                  f"{LIQ_SURF_MARGIN * 1000:.0f} mm below the lowest lip); flow starts at {lq['dry_onset'] * 1000:.1f} "
                  f"mm" + (f" = roll {lq['onset_roll_deg']:.1f} deg, {lq['t_gate_to_onset']:.2f} s after the gate at "
                           f"{VTILT_POUR} rad/s (~{lq['ticks_before_onset']} monitor checks at {MON_HZ:.0f} Hz before)"
                           if "onset_roll_deg" in lq else "") +
                  f"; largest safe fill: pretilt / measure / unroll {lq['cap_pretilt_ml']:.1f} ml, a gate at "
                  f"{DRY_GATE * 1000:.0f} mm {lq['cap_drygate_ml']:.1f} ml; gate -> pour roll {gt.get('roll_s', 0):.1f} s")
        hv = inf.get("hand_view")
        if hv:
            print(f"  r_hand_meas: held rim in the right wrist view {hv['vis'] * 100:.0f} % / hidden {hv['hid'] * 100:.0f} %"
                  f" (with the in-hand error cases {hv['vis_err'] * 100:.0f} % / {hv['hid_err'] * 100:.0f} %)")
        print("  monitor poses (camera model, roll from the measure pose deg: rim in view / hidden %, left | right | "
              "mouth in the right view): " + "  ".join(
                  f"{m_['roll_deg']:.0f}: {m_['left_vis'] * 100:.0f}/{m_['left_hid'] * 100:.0f} | "
                  f"{m_['right_vis'] * 100:.0f}/{m_['right_hid'] * 100:.0f} | {'y' if m_['mouth_right'] else 'n'}"
                  for m_ in gt["monitor"]))
    hw = {k[len("hand_err_"):]: v for k, v in inf.items() if k.startswith("hand_err_") and v}
    if hw:
        he = inf.get("hand_err", (HAND_ERR_APP, HAND_ERR_FIN))
        print(f"  in-hand beaker error (before the rim measurement, {he[0] * 1000:.0f} mm along the approach / "
              f"{he[1] * 1000:.0f} mm across the fingers, 8 directions, all checked): worst " + ", ".join(
                  f"{n_} beaker {v['beaker'] * 100:.2f}" + (f" h_bkr {v['held_beaker'] * 100:.2f}" if "held_beaker" in v
                                                             else "") for n_, v in hw.items() if "beaker" in v)
              + " cm")
    for k in ("pretilt", "pour"):
        if "roll_" + k in inf:
            dr, ae, an = inf["roll_" + k]
            print(f"  J6 {k} (FK): {an:.1f} deg about an axis {ae:.3f} deg from the approach axis, TCP drift "
                  f"{dr * 1000:.2f} mm")
    if "envelope" in inf:   # --report-envelope: a REPORT, never a pass criterion (decision A)
        e, mags = inf["envelope"], inf.get("envelope_mags", (CORR_MAX,))
        print(f"  correction envelope REPORT (no pass criterion; the actual move is CPU-checked at run time): beaker "
              f"moved by {'/'.join(f'{m_ * 1000:.0f}' for m_ in mags)} mm in 8 directions (world, 0 = +x): "
              f"{sum(not r[1] for r in e)}/{len(e)} safe")
        for d_ in range(8):
            rr = sorted((r for r in e if r[0] % 8 == d_), key=lambda r: r[0])
            safe = [mags[r[0] // 8] for r in rr if not r[1]]
            lim = next((r[1] for r in rr if r[1]), "")
            print(f"    {d_ * 45:3d} deg: safe up to {max(safe) * 1000 if safe else 0:.0f} mm"
                  + (f" (all of {'/'.join(f'{m_ * 1000:.0f}' for m_ in mags)})" if len(safe) == len(rr) else
                     f"; first failure at {mags[next(r[0] for r in rr if r[1]) // 8] * 1000:.0f} mm: {lim[:120]}"))
    print("  cm: tcp / body = moving arm vs table; rack, beaker (Pika + links vs the beaker), tube (standing tube), "
          "h_tab / h_bkr / h_rck = held tube vs table / beaker / rack, t_R = held tube vs the right Pika + links, "
          "b_tab / b_rck = held beaker vs table / rack, full = safety capsules (* = NEAR segment, not enforced), "
          "links = link capsules, pika = Pika spheres L-R, l_pk = links vs the other Pika; margin / J5m (deg) of "
          "the moving arm")
    print(f"  {'segment':12s} {'arm':5s} {'n':>5s} {'t s':>5s} {'tcp':>6s} {'body':>6s} {'rack':>6s} {'beaker':>6s} "
          f"{'tube':>6s} {'h_tab':>6s} {'h_bkr':>6s} {'h_rck':>6s} {'t_R':>6s} {'b_tab':>6s} {'b_rck':>6s} "
          f"{'full':>7s} {'links':>6s} {'pika':>6s} {'l_pk':>6s} {'margin':>6s} {'J5m':>6s}  end q moving arm (deg)")
    tot = 0.0
    for seg, m, dur, n, bad, q in rows:
        tot += dur
        full = cm(m, "arm_arm") + ("*" if seg.near else " ")
        print(f"  {seg.name:12s} {seg.arm:5s} {n:5d} {dur:5.1f} {cm(m, 'table_tcp')} {cm(m, 'body_table')} "
              f"{cm(m, 'rack')} {cm(m, 'beaker')} {cm(m, 'tube_grip')} {cm(m, 'held_table')} {cm(m, 'held_beaker')} "
              f"{cm(m, 'held_rack')} {cm(m, 'tube_right')} {cm(m, 'b_table')} {cm(m, 'b_rack')} {full} "
              f"{cm(m, 'links')} {cm(m, 'pika_pika')} {cm(m, 'link_pika')} {D(m['margin']):6.1f} {D(m['j5']):6.1f}  "
              f"{fmt(q[seg.arm])} {'PASS' if not bad else 'FAIL ' + '; '.join(bad)}")
        if "b_lean" in m and seg.arm == "right" and seg.wps:
            print(f"  {'':12s} held beaker: max lean {D(m['b_lean']):.1f} deg (<= {BEAKER_LEAN_MAX_DEG})")
        if seg.name in PT.UPRIGHT_SEGS and "lean" in m:
            print(f"  {'':12s} upright held tube: max lean {D(m['lean']):.1f} deg (<= {PT.LEAN_MAX_DEG})")
    allm = {a: {} for a in ARMS}
    for r in rows:
        bmerge(allm[r[0].arm], r[1])
    every = {}
    for r in rows:
        bmerge(every, r[1])
    print(f"  total ~{tot:.0f} s (+ confirmations) | " + " | ".join(
        f"{a}: margin away from park {D(allm[a].get('margin_work', np.nan)):.2f} deg, J5 {D(allm[a]['j5']):.2f} deg"
        for a in ARMS) + f" | min links {every['links'] * 100:.1f} cm, Pika-Pika {every['pika_pika'] * 100:.1f} cm, "
        f"links-Pika {every['link_pika'] * 100:.1f} cm, full capsules outside NEAR "
        f"{min([r[1]['arm_arm'] for r in rows if not r[0].near] or [np.nan]) * 100:.1f} cm | "
        f"{'PLAN_PASS' if ok else 'PLAN_FAIL'}")
    return allm


# ---------------------------------------------------------------------------------------------- correction maths
def mouth_at(spec, chain, q_left, mouth_cam):
    """world mouth when the left arm is at q_left (the tube is rigid in the left wrist camera)"""
    T = cam_T(spec, chain, "left", q_left)
    return T[:3, :3] @ np.asarray(mouth_cam, float) + T[:3, 3]


def correction(rim_xyz, mouth_world, axis_world, tube_d):
    """dict(e = mouth - rim centre (xy, m), lip = lowest lip above the measured rim, dist |e|)"""
    e = np.asarray(mouth_world[:2], float) - np.asarray(rim_xyz[:2], float)
    uz = float(np.clip(axis_world[2], -1, 1))
    lip = float(mouth_world[2] - tube_d / 2 * np.sqrt(max(0.0, 1 - uz ** 2)) - rim_xyz[2])
    return dict(e=e, dist=float(np.linalg.norm(e)), lip=lip)


def correction_step(e, moved, corr_max=CORR_MAX):
    """(move vector or None, verdict): CORR_MIN dead band, corr_max (--corr-max-mm, default CORR_MAX) bound on the
    offset and the cumulative move"""
    d = float(np.linalg.norm(e))
    if d > corr_max:
        return None, f"HALT: offset {d * 1000:.1f} mm > {corr_max * 1000:.0f} mm (not a small correction: check " \
                     f"the rim fit / tube calibration images; --corr-max-mm raises the bound up to " \
                     f"{CORR_MAX_CAP * 1000:.0f} mm, user decision, the move still CPU-checked)"
    if np.linalg.norm(np.asarray(moved) + e) > corr_max + 1e-9:
        return None, f"HALT: cumulative beaker move {np.linalg.norm(np.asarray(moved) + e) * 1000:.1f} mm > " \
                     f"{corr_max * 1000:.0f} mm"
    if d <= CORR_MIN:
        return np.zeros(2), "no move"
    return np.asarray(e, float), "move"


# ---------------------------------------------------------------------------------------------- vision at run time
def calibrate_tube(frames, spec, info, tube_d, d_top, out_dir=None):
    """tube in the LEFT wrist camera from the pretilt frames (grey): pour_vision.tube_fit with the planned tube
    (grasped d_top below its mouth)"""
    pred = V.tube_pred(tcp_in_cam(spec, "left"), info["u_local"], d_top, tube_d)
    K = V.K_of(V_SIM_F["cam_left_wrist"])
    if len(frames) < V.TUBE_MIN_FRAMES:
        return dict(ok=False, why=[f"only {len(frames)} pretilt frames (< {V.TUBE_MIN_FRAMES})"], mouth=None), None
    G = V.tube_grad(frames)
    tf = V.tube_fit(G, pred, K, tube_d)
    tf["pred"] = pred
    if out_dir:
        _save_tube(out_dir, G, tf, K)
    return tf, G


def measure_rim(frames, spec, chain, q_left, prior_xyz, mask, r=None, partial=None, **kw):
    """rim in the left wrist camera (grey static frames at q_left): pour_vision.rim_measure with the rim radius r
    (= --beaker-d / 2, the planner's beaker; None: pour_vision.RIM_R). The fitted position depends strongly on r
    (run-2 video: 28 -> 30 mm moves the rim (6.1, 4.2, -5.9) mm), so it must be the measured beaker's"""
    Tc = cam_T(spec, chain, "left", q_left)
    # height band INHAND_DZ (not pour_vision's 6 mm): the held beaker sat 4-8 mm low in the hand in e14 (both wrists),
    # 3/10 frames of the decoded e14 video were refused at 6.6 mm
    return V.rim_measure(frames, Tc, V.K_of(V_SIM_F["cam_left_wrist"]), prior_xyz, r=V.RIM_R if r is None else r,
                         mask_static=mask, dz_max=INHAND_DZ, partial=partial, **kw)


def _rim_sum(m):
    """a rim measurement in a json-able summary (the A3a record of both left fits)"""
    sc_ = [f["score"] for f in m.get("fits") or []]
    return dict(ok=bool(m["ok"]), xyz=None if m["xyz"] is None else np.asarray(m["xyz"], float).tolist(), n=m["n"],
                score=float(np.median(sc_)) if sc_ else None, reasons=list(m.get("reasons") or [])[:1])


def measure_rim_left(frames, spec, chain, q_left, prior_xyz, z_pin, mask=None, r=None, partial=None, **kw):
    """A3a: the LEFT rim measurement free (measure_rim, today's fit) and, z_pin not None, PINNED to that height
    (prior z = z_pin, zband LEFT_ZPIN_BAND, RIGHT_STARTS starts; the same acceptance). The pinned one is used if it is
    accepted and its median score <= the free one's + LEFT_ZPIN_SCORE_TOL, else the free one ('left z-pin rejected').
    Returns (the chosen measurement, record: fit 'pinned' / 'free', z_pin, why, free / pinned summaries)"""
    mF = measure_rim(frames, spec, chain, q_left, prior_xyz, mask, r=r, partial=partial, **kw)
    rec = dict(fit="free", z_pin=None if z_pin is None else float(z_pin), free=_rim_sum(mF), pinned=None, why=None)
    if z_pin is None:
        rec["why"] = "no right-wrist rim height"
        return mF, rec
    pp = np.r_[np.asarray(prior_xyz, float)[:2], float(z_pin)]
    mP = measure_rim(frames, spec, chain, q_left, pp, mask, r=r, partial=partial, starts=RIGHT_STARTS,
                     zband=LEFT_ZPIN_BAND, **kw)
    rec["pinned"] = _rim_sum(mP)
    sF, sP = rec["free"]["score"], rec["pinned"]["score"]
    if not mP["ok"]:
        rec["why"] = f"left z-pin rejected: the pinned fit refused ({mP['reasons'][:1]})"
    elif sF is not None and sP is not None and sP - sF > LEFT_ZPIN_SCORE_TOL:
        rec["why"] = (f"left z-pin rejected: pinned score {sP:.2f} px > free {sF:.2f} + {LEFT_ZPIN_SCORE_TOL:g} (the "
                      f"right-wrist z {z_pin * 1000:.1f} mm does not fit this view)")
    else:
        rec["fit"] = "pinned"
        return mP, rec
    print(f"[bimanual] {rec['why']}: the free left fit "
          f"{np.round(np.asarray(mF['xyz']) * 1000, 1).tolist() if mF['xyz'] is not None else '-'} mm is used")
    return mF, rec


def zpin_note(rec):
    """one line of the A3a record (both left fits)"""
    parts = []
    for k in ("free", "pinned"):
        v = rec.get(k)
        if v:
            xyz = np.round(np.asarray(v["xyz"]) * 1000, 1).tolist() if v["xyz"] is not None else "refused"
            parts.append(f"{k} {xyz}" + (f" {v['score']:.2f} px" if v["score"] is not None else ""))
    return (f"left fit {rec['fit']} ({', '.join(parts)}"
            + (f"; z pin {rec['z_pin'] * 1000:.1f} mm" if rec.get("z_pin") is not None else "") + ")")


def measure_rim_cam(frames, spec, chain, arm, q, prior_xyz, r, **kw):
    """rim in the `arm` wrist camera (grey static frames at q): pour_vision.rim_measure, kw = its options"""
    Tc = cam_T(spec, chain, arm, q)
    return V.rim_measure(frames, Tc, V.K_of(V_SIM_F[f"cam_{arm}_wrist"]), prior_xyz, r=r, **kw)


def slip_search(frames, bp, W, q_right, prior):
    """after a refused r_hand_meas: the same right-wrist rim fit with the prior moved DOWN the held beaker's axis by
    SLIP_STEPS (xy window SLIP_XY_MAX), the first SLIP_FRAMES frames; the step whose accepted fits (>= 2, or all when
    fewer frames) score best (median px) wins. Diagnosis only (the caller HALTs either way): dict(slip (m, > 0 = the
    held rim below the model along the axis), xyz, score, n, step) or None (no step accepted)"""
    sc = bp.sc
    b = W.beaker_pose(q_right)[1]
    fr = list(frames)[:SLIP_FRAMES]
    need = min(2, len(fr))
    best = None
    for k in SLIP_STEPS:
        p = np.asarray(prior, float) - k * b
        m = measure_rim_cam(fr, bp.spec, bp.chain, "right", q_right, p, sc.beaker_d / 2, prior_max=SLIP_XY_MAX,
                            span=HAND_SPAN, dz_max=INHAND_DZ, zband=INHAND_DZ, starts=RIGHT_STARTS)
        acc = [f_ for f_ in m["fits"] if not f_["why"] and f_.get("xyz") is not None]
        if len(acc) < need:
            continue
        score = float(np.median([f_["score"] for f_ in acc]))
        xyz = np.median(np.array([f_["xyz"] for f_ in acc]), 0)
        if best is None or score < best["score"]:
            best = dict(slip=float(-(xyz - np.asarray(prior, float)) @ b), xyz=xyz, score=score, n=len(acc), step=k)
    return best


def look_rim(frames, bp, q_right):
    """the right-wrist LOOK at the standing beaker: rim fit (radius --beaker-d / 2, height free within +- LOOK_DZ of
    --beaker-rim-z, window LOOK_SPAN around the head estimate, LOOK_STARTS starts) -> (measurement, verdict dict:
    ok, delta (xy m), reason)"""
    sc = bp.sc
    head = np.r_[sc.beaker_xy, sc.beaker_rim_z]
    m = measure_rim_cam(frames, bp.spec, bp.chain, "right", q_right, head, sc.beaker_d / 2, prior_max=LOOK_SPAN,
                        dz_max=LOOK_DZ, span=LOOK_SPAN, starts=LOOK_STARTS, zband=LOOK_DZ, keep_min=LOOK_KEEP_MIN)
    v = dict(ok=False, delta=None, reason="", head=head)
    if not m["ok"]:
        v["reason"] = f"right-wrist rim measurement refused: {m['reasons']}"
        return m, v
    d = float(np.linalg.norm(m["xyz"][:2] - head[:2]))
    v["delta"] = d
    if d > LOOK_MAX:
        v["reason"] = (f"the beaker stands {d * 1000:.1f} mm from the head-camera estimate (> {LOOK_MAX * 1000:.0f} mm): "
                       f"not a small correction")
        return m, v
    v["ok"] = True
    return m, v


def evaluate_from(plan, bp, i0, q0, fail_fast=True, workers=None):
    """the CPU checks (_eval_seg: every plan_slow sample, in-hand cases, pour / flow, views) of segments i0.. from the
    joint state q0 (the run-time re-plan: from the measured q). workers > 1 and the run-time pool running: every
    segment in the worker processes (_par_eval, the same _eval_seg; no fail-fast). (rows, ok)"""
    if (workers or 1) > 1 and _POOL is not None:
        rows = _par_eval(plan, bp, range(i0, len(plan.segs)), q0)
        return rows, all(not r_[4] for r_ in rows)
    W, gL = _eval_ctx(plan, bp)
    q = {a: np.asarray(q0[a], float).copy() for a in ARMS}
    rows = []
    for i in range(i0, len(plan.segs)):
        row, info = _eval_seg(plan, bp, W, gL, i, q)
        _merge_info(plan, info)
        rows.append(row)
        if row[4] and fail_fast:
            break
    return rows, all(not r_[4] for r_ in rows)


def gpu_screen_from(bp, plan, i0, q0, GW):
    """GPU screen (tools/gpu_check.GpuWorld, every limit STRICTER by its margin; the in-hand error cases
    HAND_ERR_SCREEN_MARGIN) of the segments i0.. from q0 (the run-time re-plan), the same jobs as the planning screen
    (screen_dense): [violation text] (empty = passes the screen). Ranks / skips candidates only: the CPU verdict
    decides"""
    jobs, tags = [], []
    q = {a: np.asarray(q0[a], float).copy() for a in ARMS}
    ul, bl = plan.info["u_local"], plan.info["b_local"]
    for i in range(i0, len(plan.segs)):
        seg = plan.segs[i]
        grip = grip_states(plan.segs, i)
        mv, ot = seg.arm, OTHER[seg.arm]
        st = dict(grip)
        st[mv] = "open" if seg.open else st.get(mv, "closed")
        jb = dict(arm=mv, kind=seg.kind, q0=q[mv].copy(), wps=list(seg.wps), other_q=q[ot].copy(), st=st,
                  tube=seg.tube, beaker=seg.beaker, straddle=seg.straddle, near=seg.near, ul=ul, bl=bl, name=seg.name)
        jobs.append(jb)
        tags.append((seg.name, None))
        if hand_err_seg(plan, seg):
            for deg, bo in hand_err_offsets(plan.info):
                jobs.append(dict(jb, bo=bo))
                tags.append((seg.name, deg))
        if seg.wps and not seg.abort:
            q[mv] = np.asarray(seg.wps[-1], float)
    bad = []
    S = {s_.name: s_ for s_ in plan.segs[i0:]}
    for (name, deg), jb, m in zip(tags, jobs, GW.screen(jobs)):
        seg, m = S[name], dict(m)
        dry = m.pop("dry", None)   # the no-flow floor per segment as in bviolations (augment's gate / unroll: the
        v = GW.violations(m, name, jb["near"], HAND_ERR_SCREEN_MARGIN if deg is not None else None)   # liquid gate
        dmin = seg.dry_min if seg.dry_min is not None else (DRY_GATE if name in ("gate", "gate_meas") else None)
        if dry is not None and name not in WET_B:   # the gate sits AT its floor by design: no extra margin there
            lim = dmin if dmin is not None else PT.DRY_MIN + GW.margin
            if dry < lim - 1e-9:
                v.append(f"mouth {dry * 100:.1f} cm above the bottom (dry, < {lim * 100:.2f})")
        bad += [f"{name}{'' if deg is None else f'@hand{deg}'}: {x}" for x in v]
    return bad


def replan_after_look(bp, plan, rim_xyz, q_now, log=print):
    """the RE-PLAN after the right-wrist look (fixed station, the left waiting at pour-high, the right at the look
    pose): the beaker at the measured xy / rim z; the right grasp (beaker_grasps with the left at pour-high), carry,
    insert, rise, ... (assemble with the quick stage's receive yaw / stage direction first; Planner.cart / ik: GPU on
    the robot) and every left segment as planned (they do not depend on where the beaker stands, the table checks
    use the new position); the look segments kept (the arm is there), the gate re-derived. CPU verdict
    (evaluate_from: every segment after r_look_meas from the measured q, + CPU FK of the re-planned right
    waypoints against their TCP targets, fk_path_check) before any motion. Returns (bp2, plan2, rows); PlanError if
    nothing passes"""
    inf = plan.info
    sc2 = replace(bp.sc, beaker_xy=(float(rim_xyz[0]), float(rim_xyz[1])), beaker_rim_z=float(rim_xyz[2]))
    o2 = replace(bp.o, station=tuple(inf["station"]))
    bp2 = BiPlanner(bp.sl, bp.sl_near, sc2, o2, plan.start, bp.gik, end_held=bp.end_held)
    bp2.u_local = np.asarray(inf["u_local"], float)
    bp2.pl_L.grasp_pitch = inf["grasp_pitch"]
    bp2.pl_L.g.u_local = bp2.u_local.copy()
    bp2.pl_R.g.u_local = bp2.u_local.copy()
    S = {s_.name: s_ for s_ in plan.segs}
    q_wait = S["transit"].wps[-1]
    segsL = [s_ for s_ in plan.segs if s_.arm == "left" and s_.name in LEFT_SEG_NAMES]
    infoL = {k: v for k, v in inf.items() if k not in ("verdict", "targets", "gate", "look", "q_gate", "q_look",
                                                      "look_view", "gate_view", "envelope", "gpu_bad", "gpu_env",
                                                      "gpu_screen")}
    t0 = time.time()
    kseed = {k_: S[n_].wps[-1] for k_, n_ in (("pre_up", "r_above_pre"), ("pre", "r_down_pre"), ("grasp", "r_approach"),
                                               ("lift_top", "r_lift"))}
    gcs, why = bp2.beaker_grasps(q_wait, "closed", first=(inf["psi_beaker"], inf["beaker_pitch"], kseed))
    if not gcs:
        raise PlanError(f"re-plan: no beaker grasp at the measured position: {why[:3]}")
    i_next = [s_.name for s_ in plan.segs].index("r_look_meas") + 1
    names0 = [s_.name for s_ in plan.segs][:i_next]
    GW = None
    if bp2.gik is not None:   # GPU screen first (as in planning): the order of the CPU verdicts, never the verdict
        try:
            from ultra_lavira_piper.tools.gpu_check import GpuWorld
            GW = GpuWorld(bp2.gik, bp2, getattr(bp, "screen_margin", None) or 0.002)
        except Exception as e:   # noqa: BLE001 - no GPU screen: the CPU verdicts in the grasp order
            log(f"[bimanual] re-plan: no GPU screen ({type(e).__name__}: {e})")

    def cand(gc_r):
        p2 = bp2.assemble(inf["station"], segsL, infoL, inf["pc"], gc_r,
                          pref={"psi_r": inf["psi_recv"], "stage": inf["stage_dir"]})
        p2 = augment(bp2, p2, look_q=inf["q_look"], drain_pref=inf.get("drain_choice"),
                     log=lambda m_: log(m_) if "drain" in m_ else None)
        p2.start = {a_: np.asarray(plan.start[a_], float) for a_ in ARMS}
        p2.info["look"] = dict(inf["look"])
        p2.info["targets"] = {"left": dict((inf.get("targets") or {}).get("left") or {})}   # (unchanged left lines)
        if [s_.name for s_ in p2.segs][:i_next] != names0:
            raise PlanError("re-plan: the executed segments changed (internal)")
        return p2
    workers = _POOL_N if _POOL is not None else 1
    last = [""]

    def verdict(gc_r, p2, gbad, t_pl):
        t1 = time.time()
        rows, ok = evaluate_from(p2, bp2, i_next, q_now, workers=workers)
        fk_bad = []   # the re-planned right lines: CPU FK vs their TCP targets (the run-time contract, fk_path_check)
        if ok:
            S2 = {s_.name: s_ for s_ in p2.segs}
            for n_, (Gs, Rs) in (p2.info.get("targets_right") or {}).items():
                try:
                    fk_path_check(bp2, "right", S2[n_].wps, Gs, Rs, n_)
                except PlanError as e:
                    fk_bad.append(f"fk {e}")
        why2 = [f"{r_[0].name}: {b}" for r_ in rows for b in r_[4]] + fk_bad
        gtxt = "no GPU screen" if gbad is None else ("GPU screen PASS" if not gbad else f"GPU screen FAIL ({gbad[0]})")
        log(f"[bimanual] re-plan after the look: grasp yaw {D(gc_r[1]):.1f} pitch {D(gc_r[2]):.0f} deg, planning + "
            f"{gtxt} {t_pl:.1f} s, CPU verdict of {len(p2.segs) - i_next} segments from the measured q "
            f"{time.time() - t1:.1f} s ({workers} process{'es' if workers > 1 else ''}): "
            f"{'PASS' if ok and not fk_bad else 'FAIL ' + '; '.join(why2[:2])}")
        if ok and not fk_bad:
            p2.info["replanned"] = dict(rim=np.asarray(rim_xyz, float), t_plan=t_pl, t_verdict=time.time() - t1,
                                        n_samples=int(sum(r_[3] for r_ in rows)), workers=workers,
                                        gpu_screen=None if gbad is None else list(gbad[:3]))
            return bp2, p2, rows
        last[0] = "; ".join(why2[:3])
        return None
    # each candidate: assemble + GPU screen; screen PASS (or no GPU) -> CPU verdict now, screen FAIL -> deferred to the
    # end (the CPU verdict has the final say on every candidate, the screen only orders them)
    deferred = []
    for gc_r in gcs[:3]:
        t0 = time.time()
        try:
            p2 = cand(gc_r)
        except PlanError as e:
            if "internal" in str(e):
                raise
            last[0] = str(e)
            continue
        gbad = gpu_screen_from(bp2, p2, i_next, q_now, GW) if GW is not None else None
        if gbad:
            log(f"[bimanual] re-plan after the look: grasp yaw {D(gc_r[1]):.1f} pitch {D(gc_r[2]):.0f} deg: GPU screen "
                f"FAIL ({gbad[0]}; {time.time() - t0:.1f} s) -> its CPU verdict deferred")
            deferred.append((gc_r, p2, gbad, time.time() - t0))
            continue
        r_ = verdict(gc_r, p2, gbad, time.time() - t0)
        if r_ is not None:
            return r_
    for x in deferred:
        r_ = verdict(*x)
        if r_ is not None:
            return r_
    last = last[0]
    raise PlanError(f"re-plan after the look: no grasp passes the CPU verdict ({last[:300]})")


def rim_in_tcp(bp, q_right, xyz):
    """a world point in the right-TCP frame at q_right (the held rim is rigid there; the right wrist camera too, so a
    right-wrist rim mapped back through the same FK cancels the right hand-eye bias)"""
    T, tcp = bp.pl_R.g.tcp_R(np.asarray(q_right, float))
    return T[:3, :3].T @ (np.asarray(xyz, float) - tcp)


def rim_from_tcp(bp, q_right, p_tcp):
    T, tcp = bp.pl_R.g.tcp_R(np.asarray(q_right, float))
    return tcp + T[:3, :3] @ np.asarray(p_tcp, float)


def rim_ref(bp, q_right, left_xyz, right_xyz=None):
    """decision A reference of the two views: left = the LEFT rim (world; the alignment measurement), right = the
    RIGHT rim (world, as that camera sees it: biased by the right hand-eye), right_tcp = the right rim in the right-TCP
    frame (the self-consistency reference). right_xyz None: the left one (synthetic / legacy callers)"""
    left_xyz = np.asarray(left_xyz, float)
    right_xyz = left_xyz if right_xyz is None else np.asarray(right_xyz, float)
    return dict(left=left_xyz, right=right_xyz, right_tcp=rim_in_tcp(bp, q_right, right_xyz))


def lr_sanity(left_xyz, right_xyz, lr_max=LR_AGREE_MAX):
    """|left - right| (xy) and its verdict (None = ok, else the reason): the loose absolute sanity check only"""
    d = float(np.linalg.norm(np.asarray(left_xyz, float)[:2] - np.asarray(right_xyz, float)[:2]))
    return d, (None if d <= lr_max else f"left / right rims {d * 1000:.1f} mm apart (xy) > {lr_max * 1000:.0f} mm "
                                        f"(sanity bound --lr-agree-mm: wrong ring fit or a calibration far off)")


def gate_fit_vis(view):
    """the least fraction of the rim in the image of an accepted gate fit: the left view takes a tight partial rim
    (pour_vision.RIM_PARTIAL, user decision e24), the right one GATE_FIT_VIS"""
    return min(GATE_FIT_VIS, V.RIM_PARTIAL[0]) if view == "left" else GATE_FIT_VIS


def gate_eval(bp, plan, q, gl, gr, mouth_w, ref, Wm_fn, lr_max=LR_AGREE_MAX, res_max=GATE_RES_MAX, rim_kw=None):
    """THE pour-gate verdict (static frames of both wrists at the gate pose q; ref = rim_ref of the last measurement
    (an (3,) array: both views = it), the right has not moved since). Decision A: LEFT rim fit (pour_vision
    acceptance, every accepted fit >= GATE_FIT_VIS in the image), residual |mouth at the pour - left rim| (xy) <=
    GATE_RES_MAX, the predicted flow point over the left rim (pour_measured in Wm_fn(left rim): the measured world);
    RIGHT rim fit (in-hand band, around its own reference) fully in the image, its change in the right-TCP frame vs
    ref["right_tcp"] <= RSELF_GATE_MAX; |left - right| (xy) <= lr_max (sanity). The right residual (mouth - right rim)
    is reported only (biased by the right hand-eye). Returns (ok, record, left measurement, right measurement)"""
    sc = bp.sc
    if not isinstance(ref, dict):
        ref = rim_ref(bp, q["right"], ref)
    prior_l = np.asarray(ref["left"], float)
    prior_r = rim_from_tcp(bp, q["right"], ref["right_tcp"])
    mR = measure_rim_cam(gr, bp.spec, bp.chain, "right", q["right"], prior_r, sc.beaker_d / 2, dz_max=INHAND_DZ,
                         zband=INHAND_DZ, starts=RIGHT_STARTS, prior_max=RIGHT_REF_SPAN, span=RIGHT_REF_SPAN,
                         **RIGHT_SANITY)
    # A3a: the right rim first; the left fit pinned to its height (refused: the reference's right height)
    mL, zp = measure_rim_left(gl, bp.spec, bp.chain, q["left"], prior_l, (mR["xyz"] if mR["ok"] else prior_r)[2],
                              None, r=sc.beaker_d / 2, partial=V.RIM_PARTIAL, **(rim_kw or {}))
    rec = dict(left=None if mL["xyz"] is None else mL["xyz"].tolist(), right=None if mR["xyz"] is None else
               mR["xyz"].tolist(), why=[], prior=prior_l.tolist(), prior_right=prior_r.tolist(), left_fit=zp)
    for view, m_ in (("left", mL), ("right", mR)):
        if not m_["ok"]:
            rec["why"].append(f"{view} rim refused: {m_['reasons']}")
        elif min(f["vis"] for f in m_["fits"] if not f["why"]) < (vmin := gate_fit_vis(view)):
            rec["why"].append(f"{view} rim not fully in view ({min(f['vis'] for f in m_['fits'] if not f['why']):.2f}"
                              f" < {vmin})")
    if mL["ok"]:
        resL = float(np.linalg.norm(mouth_w[:2] - mL["xyz"][:2]))
        rec.update(res_left=resL, res_max=res_max)
        if resL > res_max:
            rec["why"].append(f"left residual {resL * 1000:.1f} mm > {res_max * 1000:.0f}")
    if mR["ok"]:
        dR = rim_in_tcp(bp, q["right"], mR["xyz"]) - np.asarray(ref["right_tcp"], float)
        rec.update(res_right=float(np.linalg.norm(mouth_w[:2] - mR["xyz"][:2])), right_self=float(np.linalg.norm(dR)),
                   right_self_tcp=dR.tolist())
        if rec["right_self"] > RSELF_GATE_MAX:   # report only (RIGHT_SANITY, user decision after e34)
            rec["right_self_note"] = (f"right rim moved {rec['right_self'] * 1000:.1f} mm in the right-TCP frame since "
                                      f"the measure (> {RSELF_GATE_MAX * 1000:.0f}; report only)")
    if mL["ok"] and mR["ok"]:
        agree, why_lr = lr_sanity(mL["xyz"], mR["xyz"], lr_max)
        rec.update(agree=agree)
        if why_lr:
            rec["why"].append(why_lr)
    if mL["ok"]:
        rec["ref_mon"] = dict(left=mL["xyz"].tolist(), right=(mR["xyz"] if mR["ok"] else prior_r).tolist(),
                              right_tcp=np.asarray(ref["right_tcp"], float).tolist())
        Wm = Wm_fn(mL["xyz"])
        i_p = [s_.name for s_ in plan.segs].index("pour")
        seg = plan.segs[i_p]
        qs, _ = seg_path(bp, plan, seg, q, Wm, {"left": "closed", "right": "beaker"})
        pr, pb = pour_measured(Wm, seg.wps[-1], [q["left"]] + qs, q["right"], bp.o.grasp_below_top, bp.o)
        rec.update(flow_xy=pr.get("flow_xy_err"), flow_lip=pr.get("flow_lip_above_rim"), pour_xy=pr.get("mouth_xy_err"))
        rec["why"] += [f"flow: {x}" for x in pb]
    rec["ok"] = not rec["why"]
    return rec["ok"], rec, mL, mR


class PourMonitor:
    """background check of the pour roll + hold at MON_HZ: each tick one frame of each wrist (through the recorder's
    lock), the left q read around the left frame (the camera rolls with J6), single-frame rim fits around the gate rim
    (MON_SPAN / MON_DZ, each view around its own gate rim: ref = gate_eval's ref_mon, or an (3,) array for both); a
    view whose camera model sees the rim at this J6 (mon_required) must keep a valid fit (MON_MISS_MAX consecutive
    misses -> abort, LEFT view only); decision A: every valid LEFT fit's residual |mouth at the pour - rim| (xy) <=
    MON_RES_MAX (else abort once MON_RES_N valid fits in a row exceed it, or one exceeds MON_RES_HARD); the RIGHT
    fit's change in the right-TCP frame vs the measure step (RSELF_MON_MAX) and
    |left - right| logged only (e30). abort = the reason (str) or None; log = per-tick records"""

    def __init__(self, bp, plan, cams, arms, ref, mouth_w, q_right, hz=MON_HZ):
        import threading
        self.bp, self.plan, self.cams, self.arms = bp, plan, cams, arms
        if not isinstance(ref, dict):
            ref = rim_ref(bp, q_right, ref)
        self.ref = {k: np.asarray(v, float) for k, v in ref.items()}
        self.c0 = {"left": self.ref["left"], "right": np.asarray(ref["right"], float)}
        self.mouth_w, self.q_right = np.asarray(mouth_w, float), q_right
        self.hz, self.abort, self.log, self.miss = hz, None, [], {"left": 0, "right": 0}
        self.over = 0   # consecutive valid left fits with the residual > MON_RES_MAX
        self.rolling = True   # stream_monitored clears it at the roll end: MON_MISS_ROLL while rolling, then MON_MISS_MAX
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def tick(self):
        bp, r = self.bp, self.bp.sc.beaker_d / 2
        q0 = np.asarray(self.arms["left"].read_q(), float)
        gl = V.to_gray(self.cams["cam_left_wrist"].read()["color"], rgb=True)
        q1 = np.asarray(self.arms["left"].read_q(), float)
        gr = V.to_gray(self.cams["cam_right_wrist"].read()["color"], rgb=True)
        ql = (q0 + q1) / 2
        rec = dict(t=time.time(), j6=float(ql[5]))
        for view, g, arm_q in (("left", gl, ql), ("right", gr, self.q_right)):
            need = mon_required(self.plan.info.get("gate"), float(ql[5]), view)
            Tc = cam_T(bp.spec, bp.chain, view, arm_q)
            c0 = self.c0[view]
            sp = MON_SPAN if view == "left" else min(MON_SPAN, RIGHT_REF_SPAN)   # right: its own held rim
            d = V.rim_fit(g, Tc, V.K_of(V_SIM_F[f"cam_{view}_wrist"]), c0, r, span=sp, zband=MON_DZ, starts=2)
            why = V.rim_accept(d, c0[2], c0[:2], prior_max=sp, dz_max=MON_DZ,
                               partial=V.RIM_PARTIAL if view == "left" else None)
            if view == "left":
                res, lim, what = float(np.linalg.norm(self.mouth_w[:2] - d["xyz"][:2])), MON_RES_MAX, "residual"
            else:   # decision A: the right view's own consistency (right hand-eye bias cancels)
                res = float(np.linalg.norm(rim_in_tcp(bp, self.q_right, d["xyz"]) - self.ref["right_tcp"]))
                lim, what = RSELF_MON_MAX, "rim moved in the right-TCP frame"
            rec[view] = dict(need=need, ok=not why, res=res, xyz=d["xyz"].tolist(), why=why[:1])
            # the RIGHT view is logged only (user decision after e30: the rolling tube hid part of the held rim in the
            # right wrist view, its fit drifted 0.1 -> 6.8 mm in the right-TCP frame while the left residual stayed
            # 1.0-1.6 mm -> a false abort; a real slip moves the rim under the mouth: the left residual sees it)
            stops = view == "left"
            if why:
                self.miss[view] = self.miss[view] + 1 if need else 0
                if stops and need and self.miss[view] >= (MON_MISS_ROLL if self.rolling else MON_MISS_MAX) \
                        and self.abort is None:
                    self.abort = f"{view} wrist: rim fit lost {self.miss[view]} times in a row ({why[0]})"
            else:
                self.miss[view] = 0
                if stops:
                    self.over = self.over + 1 if res > lim else 0
                    if (self.over >= MON_RES_N or res > MON_RES_HARD) and self.abort is None:
                        self.abort = (f"{view} wrist: {what} {res * 1000:.1f} mm > {lim * 1000:.0f} mm"
                                      + (f" ({self.over} frames in a row)" if res <= MON_RES_HARD else
                                         f" (> {MON_RES_HARD * 1000:.0f} mm at once)"))
        if rec["left"]["ok"] and rec["right"]["ok"]:
            rec["lr"] = lr_sanity(rec["left"]["xyz"], rec["right"]["xyz"])[0]   # logged only
        self.log.append(rec)
        return rec

    def _loop(self):
        while not self._stop.is_set():
            t = time.time()
            try:
                self.tick()
            except Exception as e:   # noqa: BLE001 - a camera / arm read error is a lost view
                if self.abort is None:
                    self.abort = f"monitor error {type(e).__name__}: {e}"
            self._stop.wait(max(0.0, 1.0 / self.hz - (time.time() - t)))

    def start(self):
        self._thr.start()
        return self

    def stop(self):
        self._stop.set()
        self._thr.join(timeout=5.0)
        return self.log


def stream_monitored(arm, qs, name, mon, hz=PT.HZ, tol=0.02):
    """pour_tube.stream_path with the monitor: the stream stops at the first sample after mon.abort is set (the arm
    holds the last sent q). Returns True when the segment end was reached, False on a monitor abort"""
    from ultra_lavira_piper.calib.capture import StopRequested
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    if stop_requested():
        raise StopRequested(f"stop file {STOP_FILE} present - nothing sent")
    for q in qs:
        if stop_requested():
            raise StopRequested(f"{name}: stop file seen - arm holds {np.round(q, 3).tolist()}")
        if mon.abort is not None:
            return False
        arm.send_q(q)
        time.sleep(1.0 / hz)
    mon.rolling = False   # the hold: MON_MISS_MAX
    time.sleep(1.0)
    if mon.abort is not None:
        return False
    err = float(np.max(np.abs(arm.read_q() - np.asarray(qs[-1], float))))
    if err > tol:
        raise RuntimeError(f"{name}: did not reach the segment end (max joint error {err:.3f} rad)")
    return True


def unroll_path(bp, plan, q, Ws):
    """the abort unroll from the measured q: J6 ONLY back to the measure pose's J6 (the other joints as measured: the
    pour is a J6-only roll), every plan_slow sample checked in every world of Ws (the samples are those of the planned
    pour roll in reverse). (samples, violations)"""
    qt = np.asarray(q["left"], float).copy()
    qt[5] = float(plan.info["q_measure"][5])
    seg = BSeg("unroll", "tilt", [qt], "held", False, arm="left", beaker="held", near=True, phase="L2", abort=True)
    try:   # r5 1a: in the run-time pool when it runs (the same samples / violations as seg_path per world)
        return seg_path_pool(bp, plan, seg, q, Ws, {"left": "closed", "right": "beaker"})
    except RuntimeError as e:
        return [], [f"{Wx.tag}: safety layer: {e}" for Wx in Ws]


def _save_tube(out, G, tf, K):
    import cv2
    os.makedirs(out, exist_ok=True)
    im = cv2.cvtColor(np.clip(G * 4, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if "lines" in tf:
        for p, col in zip(tf["lines"], ((0, 0, 255), (0, 255, 0))):
            cv2.line(im, (int(p[0] + p[1] * 0), 0), (int(p[0] + p[1] * V.H), V.H), col, 1)
        cv2.line(im, (0, tf["top"]), (V.W, tf["top"]), (0, 255, 255), 1)
    for k, col in (("mouth", (255, 0, 0)),):
        if tf.get(k) is not None:
            u, v = V.project_cam(K, tf[k])
            cv2.circle(im, (int(u), int(v)), 4, col, -1)
    u, v = V.project_cam(K, tf["pred"]["mouth"]) if "pred" in tf else (0, 0)
    cv2.circle(im, (int(u), int(v)), 4, (255, 0, 255), 1)
    png_write(os.path.join(out, "tube_grad_fit.png"), im)


# r5 6: the PNG writes of the measurements (frames + overlays, 4-8 per look / measure / gate) go to ONE background
# writer thread while run_real runs (png_writer_start; png_flush before every HALT / stop / error message and at exit,
# in order: a later write of the same file wins); the json records stay synchronous. Without the writer (handover,
# offline tools): written at once
_PNG = None


def png_write(path, im):
    import cv2
    q = _PNG
    if q is None:
        cv2.imwrite(path, im)
    else:
        q.put((path, im))


def png_writer_start():
    global _PNG
    import queue
    import threading
    q = queue.Queue()

    def loop():
        import cv2
        while True:
            it = q.get()
            try:
                if it is not None and not cv2.imwrite(*it):
                    print(f"[bimanual] image NOT written: {it[0]}")
            except Exception as e:   # noqa: BLE001 - an image is a record only
                print(f"[bimanual] image NOT written: {it[0]} ({type(e).__name__}: {e})")
            finally:
                q.task_done()
            if it is None:
                return
    threading.Thread(target=loop, daemon=True, name="png_writer").start()
    _PNG = q


def png_flush(stop=False):
    """wait until every queued image is written (stop: and end the writer; later writes are synchronous)"""
    global _PNG
    q = _PNG
    if q is None:
        return
    if stop:
        _PNG = None
        q.put(None)
    q.join()


def grab_lr(cams, n):
    """r5 6: n static frames of BOTH wrist cameras at once (one thread each; each camera its own device and, with
    the video recorder, its own lock): ((left colour, left grey), (right colour, right grey))"""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as ex:
        fl = ex.submit(grab_static, cams["cam_left_wrist"], n)
        fr = ex.submit(grab_static, cams["cam_right_wrist"], n)
        return fl.result(), fr.result()


def save_measure(out, tag, frames_rgb, gray, meas, Tc, mouth_world, planned_rim, extra=None, r=None):
    """frames + overlay (fitted rim green, planned rim red, predicted pour mouth blue) + numbers; returns the overlay
    (BGR) image"""
    import cv2
    os.makedirs(out, exist_ok=True)
    for name, im in (frames_rgb or {}).items():
        if im is not None:
            png_write(os.path.join(out, f"{tag}_{name}.png"), np.asarray(im)[:, :, ::-1])
    K = V.K_of(V_SIM_F["cam_left_wrist"])
    ov = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if meas.get("fits"):
        ov[meas["fits"][0]["edges"] > 0] = (0, 200, 200)
    for xyz, col in ((planned_rim, (0, 0, 255)), (meas.get("xyz"), (0, 255, 0))):
        if xyz is not None:
            uv, z = V.project(Tc, K, V.circle3(xyz[:2], V.RIM_R if r is None else r, xyz[2]))
            cv2.polylines(ov, [uv[z > 0].astype(np.int32)], True, col, 1)
    if mouth_world is not None:
        uv, z = V.project(Tc, K, np.asarray(mouth_world)[None])
        if z[0] > 0:
            cv2.circle(ov, tuple(int(x) for x in uv[0]), 5, (255, 0, 0), 2)
    png_write(os.path.join(out, f"{tag}_overlay.png"), ov)
    rec = dict(tag=tag, ok=meas.get("ok"), reasons=meas.get("reasons"), n=meas.get("n"),
               rim=None if meas.get("xyz") is None else np.asarray(meas["xyz"]).tolist(),
               sd=None if meas.get("sd") is None else np.asarray(meas["sd"]).tolist(),
               fits=[dict(xyz=np.asarray(f["xyz"]).tolist(), score=f["score"], vis=f["vis"], inlier=f["inlier"],
                          why=f.get("why")) for f in meas.get("fits", [])],
               mouth_world=None if mouth_world is None else np.asarray(mouth_world).tolist(), **(extra or {}))
    with open(os.path.join(out, f"{tag}.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    return ov


class FrameGrab:
    """background reader of one camera (through the recorder's lock): grey frames while running"""

    def __init__(self, cam, max_n=400):
        import threading
        self.cam, self.max_n, self.frames, self.err = cam, max_n, [], None
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set() and len(self.frames) < self.max_n:
            try:
                self.frames.append(V.to_gray(self.cam.read()["color"], rgb=True))
            except Exception as e:   # noqa: BLE001 - reported by the caller (too few frames)
                self.err = e
                time.sleep(0.05)

    def start(self):
        self._thr.start()
        return self

    def stop(self):
        self._stop.set()
        self._thr.join(timeout=3.0)
        return self.frames


def grab_static(cam, n):
    """n frames (colour, grey) read back to back"""
    col, gr = [], []
    for _ in range(n):
        c = np.asarray(cam.read()["color"])
        col.append(c)
        gr.append(V.to_gray(c, rgb=True))
    return col, gr


# ---------------------------------------------------------------------------------------------- real
def plan_bimanual(sl, sl_near, sc, o, start=None, log=print, gik=None, screen_margin=None, cpu_workers=1,
                  cpu_only=False, report_envelope=False, held=None, end_held=False):
    """(bp, plan, rows, ok, reasons). gik: GPU batch planner (plan_batch); the returned ok is always the CPU verdict.
    held / end_held: BiPlanner (long sequence)"""
    bp = BiPlanner(sl, sl_near, sc, o, start, gik, held=held, end_held=end_held)
    bp.screen_margin, bp.cpu_workers, bp.cpu_only = screen_margin, cpu_workers, cpu_only
    bp.report_envelope = report_envelope
    try:
        plan, rows, ok, reasons = bp.plan(log)
    except PlanError as e:
        return bp, None, None, False, [str(e)]
    return bp, plan, rows, ok, reasons


def seg_qs(bp, seg, q, wps=None):
    """the plan_slow samples of one segment from the measured q (dict): waypoint pair by pair (each from the previous
    waypoint; wps: a slice of seg.wps whose first pair starts at q[seg.arm]). RuntimeError: the safety layer refuses"""
    mv, ot = seg.arm, OTHER[seg.arm]
    qs, qm = [], np.asarray(q[mv], float)
    for w in (seg.wps if wps is None else wps):
        qq_, _ = seg_samples(bp, seg, qm, w, (ot, q[ot]))
        qs += qq_
        qm = np.asarray(w, float)
    return qs


def seg_path(bp, plan, seg, q, W, grip):
    """all plan_slow samples of one segment from the measured q (dict) + the extra checks -> (samples, violations)"""
    mv, ot = seg.arm, OTHER[seg.arm]
    qs, acc = seg_qs(bp, seg, q), {}
    for qq in qs:
        bmerge(acc, W.metrics({mv: qq, ot: q[ot]}, seg, grip))
    return qs, bviolations(acc, seg)


# r5 1a / 4: the run-time segment check split over the spawn pool BY SAMPLES (was: one task per segment, serial in
# the main process for the segment about to stream). The samples are the same plan_slow samples (seg_qs: the waypoint
# pairs of a long segment generated in the pool, each pair from its previous waypoint as in seg_qs, concatenated in
# order; a refused pair raises the first refusal in order = the serial RuntimeError); World.metrics per sample in
# chunks of SEG_POOL_CHUNK (+1 sample overlap) per world, merged with bmerge (min / max: chunking cannot change a
# merged value) -> bviolations: the same violations as seg_path. The worlds are rebuilt in the workers from their
# recipes; the parent compares the first sample's metrics per world with the worker's (a world that does not
# rebuild identically -> that check runs serially, logged). Below SEG_POOL_MIN samples: serial in the main process
# (the round trip + pickling cost more than it saves)
SEG_POOL_MIN = 200       # samples (r5 measurement: ~1.4 ms / sample / world serial, ~25 ms per pool round trip)
SEG_POOL_CHUNK = 64      # samples per metrics task
SEG_POOL_GEN_WPS = 4     # waypoint pairs: a segment with at least this many generates its samples in the pool
SEG_POOL_FALLBACK = []   # (segment, why) of the checks that fell back to serial (the world guard)
PRE_TOL = 0.002          # rad: r5 1b (a pre-check of segment k+1 reused when the measured end of k is this close to
#                          the planned one) is NOT enabled; run_real only logs |q - plan end| per segment (q_end_err)


def _pool_on():
    return _POOL is not None and _POOL_N > 1


def _gen_task(a):
    """seg_qs of a slice of waypoints from its start q in a worker: samples, or ('err', message) of the refusal"""
    key, blob, (seg, q, wps) = a
    bp, _ = _worker_ctx(key, blob)
    try:
        return seg_qs(bp, seg, {k: np.asarray(v, float) for k, v in q.items()}, wps)
    except RuntimeError as e:
        return ("err", str(e))


def _gen_jobs(bp, plan, jobs):
    """seg_qs of every job (seg, q dict, grip): the long segments' waypoint pairs in the pool (groups of consecutive
    pairs, each from its previous waypoint), the short ones here. Per job: samples, or the refusal message"""
    out, tasks, where = [None] * len(jobs), [], []
    for j, (seg, q, _) in enumerate(jobs):
        if len(seg.wps) < SEG_POOL_GEN_WPS:
            try:
                out[j] = seg_qs(bp, seg, q)
            except RuntimeError as e:
                out[j] = ("err", str(e))
            continue
        n_g = min(len(seg.wps), max(2, _POOL_N // max(1, len(jobs))))
        cut = np.linspace(0, len(seg.wps), n_g + 1).round().astype(int)
        for g0, g1 in zip(cut[:-1], cut[1:]):
            if g1 <= g0:
                continue
            q0 = dict(q)
            if g0 > 0:
                q0[seg.arm] = np.asarray(seg.wps[g0 - 1], float)
            tasks.append((seg, q0, list(seg.wps[g0:g1])))
            where.append(j)
    res = _pool_map(_gen_task, plan, bp, tasks, cost=[len(t[2]) for t in tasks]) if tasks else []
    for j, r in zip(where, res):
        if isinstance(out[j], tuple):   # an earlier pair of this job was refused: the serial loop stopped there
            continue
        if isinstance(r, tuple):
            out[j] = r
        else:
            out[j] = (out[j] or []) + r
    return [o_ if o_ is not None else [] for o_ in out]


def _metric_task(a):
    """World.metrics of a chunk of samples (global indices i0..) in every world: per world (merged metrics of all,
    merged metrics of every 10th global sample + the last (_check_item's rows), metrics of the chunk's first sample)"""
    key, blob, (seg, qs, q_oth, grip, wrec, i0, n) = a
    bp, plan = _worker_ctx(key, blob)
    mv, ot = seg.arm, OTHER[seg.arm]
    out = []
    for W in _worker_worlds(key, bp, plan, wrec):
        acc, acc10, m0 = {}, {}, None
        for k, qq in enumerate(qs):
            m = W.metrics({mv: qq, ot: q_oth}, seg, grip)
            m0 = m if m0 is None else m0
            bmerge(acc, m)
            if (i0 + k) % 10 == 0 or i0 + k == n - 1:
                bmerge(acc10, m)
        out.append((acc, acc10, m0))
    return out


def _same_metrics(a, b):
    return a.keys() == b.keys() and all(abs(a[k] - b[k]) <= 1e-9 or (a[k] == b[k]) for k in a)


def _metrics_jobs(bp, plan, jobs, qss, Ws):
    """the per-world merged metrics of every job's samples (qss[j], a list) in the pool, chunked by samples. Per job:
    [(acc, acc10) per world] or None when a world did not rebuild identically in the workers (the caller: serial)"""
    wrec = [(W.tag, getattr(W, "recipe", None)) for W in Ws]
    tasks, where = [], []
    for j, ((seg, q, grip), qs) in enumerate(zip(jobs, qss)):
        n = len(qs)
        for i0 in range(0, n, SEG_POOL_CHUNK):
            i1 = min(n, i0 + SEG_POOL_CHUNK + 1)   # +1: the next chunk's first sample (overlap)
            tasks.append((seg, qs[i0:i1], q[OTHER[seg.arm]], grip, wrec, i0, n))
            where.append(j)
    res = _pool_map(_metric_task, plan, bp, tasks, cost=[len(t[1]) for t in tasks]) if tasks else []
    out = [[({}, {}) for _ in Ws] for _ in jobs]
    first = {}
    for j, t, r in zip(where, tasks, res):
        for w, (acc, acc10, m0) in enumerate(r):
            bmerge(out[j][w][0], acc)
            bmerge(out[j][w][1], acc10)
            if t[5] == 0:
                first[j, w] = m0
    for j, ((seg, q, grip), qs) in enumerate(zip(jobs, qss)):   # the world guard: sample 0 here vs in the worker
        if not qs:
            continue
        mv, ot = seg.arm, OTHER[seg.arm]
        for w, W in enumerate(Ws):
            if not _same_metrics(W.metrics({mv: qs[0], ot: q[ot]}, seg, grip), first[j, w]):
                SEG_POOL_FALLBACK.append((seg.name, f"{W.tag} world rebuilt differently in the pool"))
                print(f"[bimanual] pool check of {seg.name}: the {W.tag} world does not rebuild identically in the "
                      f"workers -> checked serially here")
                out[j] = None
                break
    return out


def seg_path_pool(bp, plan, seg, q, Ws, grip):
    """r5 1a: seg_path of one segment in every world of Ws, the samples' checks split over the run-time pool (see
    above): (samples, violations '<world tag>: <violation>' in Ws order) = the serial `for W in Ws: seg_path(...)`
    loop's; a safety-layer refusal raises the same RuntimeError. Serial without the pool / below SEG_POOL_MIN"""
    def serial():
        qs, bad = [], []
        for Wx in Ws:
            qs, b_ = seg_path(bp, plan, seg, q, Wx, grip)
            bad += [f"{Wx.tag}: {x}" for x in b_]
        return qs, bad
    if not _pool_on() or not Ws or not seg.wps:
        return serial()
    qs = _gen_jobs(bp, plan, [(seg, q, grip)])[0]
    if isinstance(qs, tuple):
        raise RuntimeError(qs[1])
    mv, ot = seg.arm, OTHER[seg.arm]
    if len(qs) < SEG_POOL_MIN:
        accs = []
        for Wx in Ws:
            acc = {}
            for qq in qs:
                bmerge(acc, Wx.metrics({mv: qq, ot: q[ot]}, seg, grip))
            accs.append(acc)
    else:
        r = _metrics_jobs(bp, plan, [(seg, q, grip)], [qs], Ws)[0]
        if r is None:
            return serial()
        accs = [acc for acc, _ in r]
    return qs, [f"{Wx.tag}: {x}" for Wx, acc in zip(Ws, accs) for x in bviolations(acc, seg)]


def replan_right(bp, plan, seg, q_right, place_dz=0.0):
    """r_lower / r_extract / r_carry_back / r_place from the measured right q (Cartesian, beaker upright). r_place:
    straight down to the grasp TCP + place_dz (World.place_dz of the measured world: the beaker sits that much lower
    in the hand, its bottom lands on the table instead of being pushed into it)"""
    inf = plan.info
    T, tcp = bp.pl_R.g.tcp_R(q_right)
    beta = inf["beaker_pitch"]
    psi_now = float(np.arctan2(T[1, 0], T[0, 0]))
    if seg.name in ("r_lower", "r_extract"):
        G1 = tcp - [0, 0, bp.o.drop] if seg.name == "r_lower" else np.r_[inf["G_stage"][:2], tcp[2]]
        R = tool_R(psi_now, beta)
        return fk_path_check(bp, "right", bp.pl_R.cart(q_right, tcp, G1, R, seg.name), *t_cart(tcp, G1, R), seg.name)
    if seg.name == "r_carry_back":
        G1 = inf["G_beaker"] + [0, 0, bp.o.beaker_lift]
        path = bp.cart_yaw(q_right, tcp, G1, psi_now, inf["psi_beaker"], beta, "r_carry_back")
        fk_path_check(bp, "right", path, *t_cart_yaw(tcp, G1, psi_now, inf["psi_beaker"], beta), "r_carry_back")
        return path[:-1] + [inf["q_beaker_lift"]] if np.max(np.abs(path[-1] - inf["q_beaker_lift"])) < 0.02 else path
    if seg.name == "r_place":
        G1 = inf["G_beaker"] + [0, 0, float(place_dz)]
        R = tool_R(inf["psi_beaker"], beta)
        if np.linalg.norm(tcp - (inf["G_beaker"] + [0, 0, bp.o.beaker_lift])) > 0.005:
            raise PlanError(f"r_place: the right TCP is {np.linalg.norm(tcp - inf['G_beaker']) * 1000:.0f} mm from "
                            f"above its spot")
        path = fk_path_check(bp, "right", bp.pl_R.cart(q_right, tcp, G1, R, "r_place"), *t_cart(tcp, G1, R),
                             "r_place")
        qb = inf.get("q_beaker")
        if place_dz <= 1e-6 and qb is not None and np.max(np.abs(path[-1] - qb)) < 0.02:
            path = path[:-1] + [np.asarray(qb, float)]   # the planned grasp configuration exactly
        return path
    raise PlanError(f"no re-plan for {seg.name}")


def wrist_T(spec, arm):
    """virtual link6 <- OpenCV wrist camera (4x4): the cell hand-eye, else the drawing default (cam_T)"""
    T = spec.wrist_cam(arm)
    if T is None:
        from ultra_lavira_piper.robot_spec import pika_d405_T_vlink6_cv
        T = pika_d405_T_vlink6_cv()
    return np.asarray(T, float)


def measured_world(bp, plan, rim_xyz, q_right, tube=None):
    """World of the run-time checks after a rim measurement (decision A): the held beaker where the left wrist camera
    saw it (b_off = measured rim - modelled rim at the measured right q, stored in the right TCP frame: carried and
    rotated with the hand), set down after the place where that beaker lands (table_xy; r_place re-planned place_dz
    higher if the beaker sits lower in the hand) and, when the
    tube calibration passed, the held tube as calibrated (mouth / axis in the left wrist camera -> virtual link6
    frame: Geo.held_tube of this World follows them, the length stays tube_len). (World, info)"""
    W = World(bp.sl, bp.sc, bp.o, plan.info["u_local"], plan.info["b_local"])
    W.tag = "measured"
    W.lshift = np.zeros(3)   # the beaker where the left camera saw it: no receive-bias view shift
    W.recipe = (np.asarray(rim_xyz, float).copy(), np.asarray(q_right, float).copy(),
                None if tube is None else {k_: tube.get(k_) for k_ in ("ok", "mouth", "axis")})   # (_rt_world)
    c, b, _ = W.beaker_pose(q_right)
    b_off = np.asarray(rim_xyz, float) - (c + bp.sc.beaker_h * b)
    W.b_off_local = W.b_off_local + W.fk("right", q_right)[0][:3, :3].T @ b_off   # carried AND rotated with the TCP
    # (+ the nominal: 0, or the carried offset of a held start; b_off is relative to that model)
    # the place (r_place, re-planned): a beaker lower in the hand than modelled is set down that much higher (bottom
    # on the table, not pressed into it); higher (no physical slip: fit error) -> the planned place height
    qb = plan.info["q_beaker"] if "q_beaker" in plan.info else next(s_ for s_ in plan.segs
                                                                     if s_.name == "r_place").wps[-1]
    W.place_dz = max(0.0, -float(W.b_off_at(qb)[2]))
    cp, _, _ = W.beaker_pose(qb)
    W.table_xy = (float(cp[0]), float(cp[1]))   # where the measured beaker stands after the place
    info = dict(b_off=b_off, b_off_local=W.b_off_local.copy(), place_dz=W.place_dz, table_xy=W.table_xy,
                tube="planned")
    if tube is not None and tube.get("ok") and tube.get("mouth") is not None:
        m6, u6 = tube_v6(bp, tube)
        set_tube(W, bp, m6, u6)
        t6 = np.r_[bp.spec.tcp_offset, 0.0, 0.0]
        d_top = float((m6 - t6) @ u6)
        info.update(tube="calibrated", mouth_v6=m6, axis_v6=u6, d_top=d_top,
                    lateral=float(np.linalg.norm((m6 - t6) - d_top * u6)),
                    axis_err_deg=float(D(np.arccos(np.clip(u6 @ plan.info["u_local"], -1, 1)))))
    elif "tube_v6" in plan.info:   # no calibration passed in, but the plan was compensated for one (compensate_tube)
        set_tube(W, bp, *plan.info["tube_v6"])
        info["tube"] = "calibrated (plan)"
    return W, info


def tube_v6(bp, tube):
    """the calibrated tube (mouth / axis in the left wrist camera) in the virtual link6 frame: (mouth, unit axis)"""
    Wh = wrist_T(bp.spec, "left")
    m6 = Wh[:3, :3] @ np.asarray(tube["mouth"], float) + Wh[:3, 3]
    u6 = Wh[:3, :3] @ np.asarray(tube["axis"], float)
    return m6, u6 / np.linalg.norm(u6)


def set_tube(W, bp, m6, u6):
    """W's held tube = the calibrated one (mouth m6 / axis u6 in the virtual link6 frame, length tube_len; Geo.held_tube
    signature, d_top unused). Returns W"""
    g, L = W.g["left"], bp.sc.tube_len
    m6, u6 = np.asarray(m6, float), np.asarray(u6, float) / np.linalg.norm(u6)

    def held_tube(T, tcp, d_top, g=g, m6=m6, u6=u6, L=L):
        u = T[:3, :3] @ u6
        mouth = T[:3, :3] @ m6 + T[:3, 3]
        bot = mouth - L * u
        return bot + (mouth - bot) * g.t_n[:, None], u, mouth, bot
    g.held_tube = held_tube
    return W


# ---------------------------------------------------------------------------------------------- tube compensation
# the tube leans in its rack hole (wider than the tube) and the two flat Pika pads keep that lean about their closing
# axis: the calibrated axes of e14 / e17 / e20 / e22 were 2-8 deg from the planned one (e22: the mouth 2.2 cm above the
# bottom at the measure pose instead of 3.5 -> every later segment failed the no-flow rule in the measured world, HALT
# before the correction). After tube_cal every later left waypoint is re-targeted so the calibrated tube does what the
# planned tube did in the pour phase: J6 offsets (the planned tube's mouth height above its bottom at the same pose: the
# pour stays a J6-only roll, the gate is re-derived). The return (untilt .. lower) stays the pickup reversed: the tube
# goes back into its hole with the lean it stood there with (a full-pose re-target to an upright tube had no IK deep in
# the rack on e22: the gripper would have to be flatter than the reachable grasp pitches), so lower's in-rack tilt limit
# is that pickup lean (the calibrated tube at the grasp pose) + INRACK_LEAN_TOL
TUBE_COMP_MAX_DEG = 15.0     # a larger calibrated axis error is a bad grasp, not a lean: HALT
TUBE_COMP_J6_MAX = 20.0      # deg, largest J6 offset searched
TUBE_COMP_DRY_TOL = 0.0005   # m, the matched mouth height above the bottom (calibrated vs planned tube)
INRACK_LEAN_TOL = 1.0        # deg over the pickup lean (the same as PT.INRACK_TILT_DEG over upright)


def tube_dry(g, q, d_top):
    """mouth height above the tube bottom (m) of Geo g's held tube at the left q"""
    T, tcp = g.tcp_R(q)
    _, _, mouth, bot = g.held_tube(T, tcp, d_top)
    return float(mouth[2] - bot[2])


def j6_match(g_nom, g_cal, q, d_top, lim_deg=TUBE_COMP_J6_MAX):
    """the J6 offset (rad; the smallest |offset| on a 0.05 deg grid within +-lim_deg) at which the calibrated tube's
    mouth stands as high above its bottom as the planned tube's at q: (offset, residual m)"""
    q = np.asarray(q, float)
    target = tube_dry(g_nom, q, d_top)
    offs = R_(np.arange(-lim_deg, lim_deg + 1e-9, 0.05))
    err = np.empty(len(offs))
    for k, d in enumerate(offs):
        qq = q.copy()
        qq[5] += d
        err[k] = abs(tube_dry(g_cal, qq, d_top) - target)
    ok = np.nonzero(err <= TUBE_COMP_DRY_TOL)[0]
    k = int(ok[np.argmin(np.abs(offs[ok]))]) if len(ok) else int(np.argmin(err))
    return float(offs[k]), float(err[k])


def compensate_tube(bp, plan, tube):
    """the plan re-targeted to the calibrated tube (see above): a new BPlan (retilt inserted after tube_cal, descend /
    ascend J6 ramps, gate / pour / unroll / unpour on the matched roll, q_measure, q_pour, q_gate + gate re-derived,
    lower's tilt_max, tube_v6) and a report dict. PlanError: the axis error > TUBE_COMP_MAX_DEG, no J6 offset matches,
    a waypoint outside the joint margins or no gate on the new roll. Nothing is checked for clearances here: the caller
    runs the CPU verdict (post_correction_check) on the result"""
    inf, o = plan.info, bp.o
    m6, u6 = tube_v6(bp, tube)
    err = float(D(np.arccos(np.clip(u6 @ np.asarray(inf["u_local"], float), -1, 1))))
    if err > TUBE_COMP_MAX_DEG:
        raise PlanError(f"calibrated tube axis {err:.1f} deg from the planned one (> {TUBE_COMP_MAX_DEG:g}): not a lean "
                        f"in the rack, the grasp is wrong")
    g_nom = World(bp.sl, bp.sc, o, inf["u_local"], inf["b_local"]).g["left"]
    g_cal = set_tube(World(bp.sl, bp.sc, o, inf["u_local"], inf["b_local"]), bp, m6, u6).g["left"]
    d_top = o.grasp_below_top
    rep = dict(axis_err_deg=err)
    off = {}
    for k in ("q_tilt", "q_measure", "q_pour"):
        d, r = j6_match(g_nom, g_cal, inf[k], d_top)
        rep[f"j6_{k[2:]}_deg"], rep[f"res_{k[2:]}_mm"] = float(D(d)), r * 1000
        if r > TUBE_COMP_DRY_TOL:
            raise PlanError(f"no J6 offset within {TUBE_COMP_J6_MAX:g} deg gives the calibrated tube the planned mouth "
                            f"height at {k} (best {D(d):+.1f} deg, {r * 1000:.1f} mm off)")
        off[k] = d
    qm = np.asarray(inf["q_measure"], float).copy()
    qm[5] += off["q_measure"]
    qp = np.asarray(inf["q_pour"], float).copy()
    qp[5] += off["q_pour"]
    if np.max(np.abs(qm[:5] - qp[:5])) > 1e-6:
        raise PlanError("the planned pour is not a J6-only roll from the measure pose (internal)")
    # the pickup lean: the calibrated tube standing in its hole at the grasp pose (lower ends there)
    q_gr = next(s_ for s_ in plan.segs if s_.name == "approach").wps[-1]
    T, tcp = g_cal.tcp_R(q_gr)
    lean = float(D(np.arccos(np.clip(g_cal.held_tube(T, tcp, d_top)[1][2], -1.0, 1.0))))
    rep["pickup_lean_deg"] = lean
    # retilt (new, right after tube_cal): J6 from the pretilt pose to the matched one. The arm is AT the pretilt pose,
    # so its floor is the calibrated tube's height there (it only gets drier when the offset raises the mouth)
    qt = np.asarray(inf["q_tilt"], float).copy()
    qt[5] += off["q_tilt"]
    dry_now, dry_t = tube_dry(g_cal, inf["q_tilt"], d_top), tube_dry(g_cal, qt, d_top)
    rep.update(dry_pretilt_mm=dry_now * 1000, dry_retilt_mm=dry_t * 1000)
    segs = []
    for s in plan.segs:
        if s.name == "tube_cal":
            pre = next(s_ for s_ in plan.segs if s_.name == "pretilt")
            segs += [s, replace(pre, name="retilt", wps=[qt], dry_min=min(PT.DRY_MIN, dry_now - 0.002),
                                desc=f"J6 {D(off['q_tilt']):+.1f} deg: the calibrated tube's mouth as high above its "
                                     f"bottom as planned ({dry_now * 1000:.0f} -> {dry_t * 1000:.0f} mm)")]
            continue
        if s.arm != "left" or not s.wps:
            segs.append(s)
            continue
        wps = [np.asarray(w, float).copy() for w in s.wps]
        if s.name in ("descend", "ascend"):   # the J6 offset ramps between the pretilt and the measure pose
            a_, b_ = (off["q_tilt"], off["q_measure"]) if s.name == "descend" else (off["q_measure"], off["q_tilt"])
            for k, w in enumerate(wps):
                w[5] += a_ + (b_ - a_) * (k + 1) / len(wps)
        elif s.name in ("unroll", "unpour"):
            wps = [qm.copy()]
        elif s.name == "pour":
            wps = [qp.copy()]
        elif s.name == "shake":   # the swings around the (offset) pour pose
            for w in wps:
                w[5] += off["q_pour"]
        elif s.name == "drain":   # the CALIBRATED tube to the planned drain direction, from the offset pour pose
            di = inf.get("drain_choice") or {}
            try:
                wd = drain_wps(bp, qp, m6, u6, di.get("tilt", 0.0), di.get("az", 0.0), di.get("roll", 0.0))
                rep["drain"] = dict(di, source="plan")
            except PlanError:
                try:   # run time (both arms holding): the re-drain budget, not the plan-time DRAIN_TIME_REQ
                    wd, d2 = drain_select(bp, qp, m6, u6, tmax=REDRAIN_TIME_MAX)
                    rep["drain"] = dict(d2, source="search")
                except PlanError as e:   # the calibrated tube cannot drain: skip it (undrain is dropped below)
                    if DRAIN_REQUIRED is not None:   # --drain-max-deg (user 2026-10-28: the drain shake must run)
                        raise PlanError(f"calibrated tube: no drain within {DRAIN_REQUIRED:g} deg of mouth-down "
                                        f"(--drain-max-deg): {e}") from None
                    rep["drain"] = dict(none=str(e)[:300])
                    continue
            segs += drain_segs(wd, qp)
            continue
        elif s.name in ("drain_shake", "undrain"):
            continue
        elif s.name == "lower":
            segs.append(replace(s, tilt_max=max(PT.INRACK_TILT_DEG, lean + INRACK_LEAN_TOL)))
            continue
        segs.append(replace(s, wps=wps))
        if any(bp.sl.margin_violations("left", w) for w in wps):
            raise PlanError(f"{s.name}: a compensated waypoint is outside the joint margins")
    inf2 = dict(inf, q_measure=qm, q_pour=qp, tube_v6=(m6, u6))
    plan2 = BPlan(plan.start, segs, inf2)
    Wc = set_tube(World(bp.sl, bp.sc, o, inf["u_local"], inf["b_local"]), bp, m6, u6)
    q_g, ginfo = gate_pose(bp, plan2, Wc)
    inf2.update(q_gate=q_g, gate=ginfo)
    plan2.segs = [replace(s, wps=[q_g.copy()]) if s.name == "gate" and s.arm == "left" else s for s in segs]
    rep.update(gate_roll_deg=ginfo["roll_deg"], pour_roll_deg=ginfo["pour_roll_deg"],
               gate_roll_planned_deg=float(inf.get("gate", {}).get("roll_deg", np.nan)))
    return plan2, rep


def pour_measured(W, q_pour, flow_qs, q_right, d_top, o, dry_onset=None):
    """the pour in the measured world (the mouth from the calibrated tube, the rim from the measurement + the
    correction): (numbers, violations): mouth over the rim centre <= MOUTH_XY_TOL at the pour pose and <= FLOW_XY_TOL
    where the flow starts, lowest lip inside LIP_RANGE (the run-time lip window), mouth below the bottom"""
    c, b, _ = W.beaker_pose(q_right)
    top = c + W.sc.beaker_h * b
    scp = replace(W.sc, beaker_xy=(float(top[0]), float(top[1])), beaker_rim_z=float(top[2]))
    g = W.g["left"]
    pr, pb = PT.pour_check(g, q_pour, scp, d_top)
    if dry_onset is None:
        dry_onset = liquid_info(W.sc, o)["dry_onset"]
    fl, fb = flow_check_liq(g, flow_qs, scp, replace(o, mouth_clear=LIP_RANGE[1] - PT.FLOW_LIP_SLACK), dry_onset)
    pr.update(fl)
    bad = [x for x in pb if not x.startswith("lip")] + [x for x in fb if "lip" not in x]
    for k, v in (("lip_above_rim", pr.get("lip_above_rim")), ("flow_lip_above_rim", pr.get("flow_lip_above_rim"))):
        if v is not None and not LIP_RANGE[0] - 1e-9 <= v <= LIP_RANGE[1] + 1e-9:
            bad.append(f"{k} {v * 1000:.0f} mm outside {[x * 1000 for x in LIP_RANGE]} mm")
    return pr, bad


def place_dz_of(Ws):
    """the r_place height raise of the run-time worlds (the measured world's place_dz; 0 before the measurement)"""
    return max([0.0] + [float(getattr(W, "place_dz", 0.0)) for W in Ws])


def _rt_world(bp, plan, tag, recipe):
    """a run-time World rebuilt from its recipe (worker processes: measured_world's calibrated tube is a closure):
    None = the nominal model, else measured_world(rim, q_right, tube)"""
    if recipe is None:
        W = World(bp.sl, bp.sc, bp.o, plan.info["u_local"], plan.info["b_local"])
        if "tube_v6" in plan.info:   # compensate_tube ran: the nominal model holds the calibrated tube
            set_tube(W, bp, *plan.info["tube_v6"])
    else:
        W = measured_world(bp, plan, recipe[0], recipe[1], recipe[2])[0]
    W.tag = tag
    return W


def _check_item(bp, plan, seg, qq, grip, Ws, pour=False):
    """seg_path of one segment (from qq, dict) in every world of Ws: [(world tag, n samples, violations, metrics of
    every 10th sample + the last, measured pour (numbers, violations) or None)]"""
    out = []
    for W in Ws:
        try:
            qs, b_ = seg_path(bp, plan, seg, qq, W, grip)
        except RuntimeError as e:   # the safety layer refuses a sample
            qs, b_ = [], [f"safety layer: {e}"]
        acc = {}
        for qs_ in qs[::10] + qs[-1:]:
            bmerge(acc, W.metrics({seg.arm: qs_, OTHER[seg.arm]: qq[OTHER[seg.arm]]}, seg, grip))
        pm = None
        if pour and seg.name in FLOW_SEGS and W.tag == "measured":
            pm = pour_measured(W, seg.wps[-1], [qq["left"]] + qs, qq["right"], bp.o.grasp_below_top, bp.o)
        out.append((W.tag, len(qs), b_, acc, pm))
    return out


def _check_items(bp, plan, items, Ws, pour=False, workers=None):
    """_check_item of every (segment, start q, grip) in items: in the run-time worker pool when it runs (r5 4: split
    by SAMPLES, not one task per item: _gen_jobs + _metrics_jobs, the worlds rebuilt there from their recipes; the
    measured pour (pour_measured) here on the full samples), else serially. Same results either way"""
    if (workers or _POOL_N) > 1 and _POOL is not None and items:
        qss = _gen_jobs(bp, plan, items)
        ok_j = [j for j, qs in enumerate(qss) if not isinstance(qs, tuple)]
        mres = _metrics_jobs(bp, plan, [items[j] for j in ok_j], [qss[j] for j in ok_j], Ws)
        mres = dict(zip(ok_j, mres))
        out = []
        for j, (seg, qq, grip) in enumerate(items):
            if j in mres and mres[j] is None:   # the world guard: this item serially
                out.append(_check_item(bp, plan, seg, qq, grip, Ws, pour))
                continue
            qs = [] if isinstance(qss[j], tuple) else qss[j]
            rows = []
            for w, W in enumerate(Ws):
                if isinstance(qss[j], tuple):   # _check_item: the safety layer refused a sample
                    b_, acc10 = [f"safety layer: {qss[j][1]}"], {}
                else:
                    b_, acc10 = bviolations(mres[j][w][0], seg), mres[j][w][1]
                pm = None
                if pour and seg.name in FLOW_SEGS and W.tag == "measured":
                    pm = pour_measured(W, seg.wps[-1], [qq["left"]] + qs, qq["right"], bp.o.grasp_below_top, bp.o)
                rows.append((W.tag, len(qs), b_, acc10, pm))
            out.append(rows)
        return out
    return [_check_item(bp, plan, seg, qq, grip, Ws, pour) for seg, qq, grip in items]


def hand_check(bp, plan, q, Wh, i0):
    """r_hand_meas verdict (CPU): every segment after index i0 up to and including the measure, from the measured q
    (dict; planned waypoints, the right segments as planned), all plan_slow samples in the world Wh (the held beaker
    at the offset the right wrist measured). Segments in the run-time worker pool when it runs. (ok, violations,
    rows [(segment, min clearances cm)])"""
    qq = {a_: np.asarray(q[a_], float).copy() for a_ in ARMS}
    names = [s_.name for s_ in plan.segs]
    i_end = names.index("measure")
    items = []
    for i in range(i0 + 1, i_end + 1):
        seg = plan.segs[i]
        if seg.kind in ("grip", "vision") or not seg.wps or seg.abort:
            continue
        items.append((seg, {a_: v.copy() for a_, v in qq.items()}, grip_states(plan.segs, i)))
        qq[seg.arm] = np.asarray(seg.wps[-1], float)
    bad, rows = [], []
    for (seg, _, _), res in zip(items, _check_items(bp, plan, items, [Wh])):
        _, _, b_, acc, _ = res[0]
        bad += [f"{seg.name}: {x}" for x in b_]
        rows.append((seg.name, {k: round(acc[k] * 100, 2) for k in ("beaker", "held_beaker", "b_table", "b_rack",
                                                                     "pika_pika", "tube_right") if k in acc}))
    return not bad, bad, rows


def corr_dry_min(plan, i_meas):
    """no-flow floor of a correction move after plan.segs[i_meas]: the left tube does not move while the right corrects,
    so it is the floor of the pose it holds (the measure: None = PT.DRY_MIN; A3b at the gate_meas: the gate's dry_min /
    DRY_GATE, the tube rolled to just before the flow; PT.DRY_MIN there refused every gate correction: test r C)"""
    sm = plan.segs[i_meas]
    d = getattr(sm, "dry_min", None)
    return DRY_GATE if d is None and sm.name in ("gate", "gate_meas") else d


def post_correction_check(bp, plan, q, path, Ws, i_meas):
    """THE run-time verdict of one correction (decision A, CPU code only): the correction move `path` (right arm, from
    the measured q of both arms; [] = no move) and EVERY segment after the measurement from the corrected pose (left
    pour roll, hold, unpour, ascend, untilt, back, ...; the right segments marked replan (r_lower, r_extract,
    r_carry_back) re-planned from the simulated corrected right q, the others as planned), all plan_slow samples
    with SafetyLayer + World.metrics + bviolations in EVERY world of Ws (nominal = the plan's model moved by the
    correction; measured = measured_world) + the pour in the measured world (pour_measured). Nothing is commanded.
    The segment checks run in the run-time worker pool when it runs (the re-plans here, in order). Returns (ok,
    violations, rows [(segment, arm, n samples, min clearances cm)])"""
    qq = {a_: np.asarray(q[a_], float).copy() for a_ in ARMS}
    todo = []
    if path:
        todo.append((None, BSeg("correct", "cart", list(path), "held", False, arm="right", beaker="held", near=True,
                                phase="C", dry_min=corr_dry_min(plan, i_meas))))
    todo += [(i, plan.segs[i]) for i in range(i_meas + 1, len(plan.segs))]
    items, late = [], []
    for i, seg in todo:
        if seg.kind in ("grip", "vision") or not seg.wps:
            continue
        grip = {"left": "closed", "right": "beaker"} if i is None else grip_states(plan.segs, i)
        if seg.replan:
            try:
                seg = replace(seg, wps=replan_right(bp, plan, seg, qq["right"], place_dz_of(Ws)))
            except PlanError as e:
                late.append(f"{seg.name}: no re-plan from the corrected pose: {e}")
                break
        items.append((seg, {a_: v.copy() for a_, v in qq.items()}, grip))
        if not seg.abort:   # the abort path (unroll) is checked from here, the state does not advance
            qq[seg.arm] = np.asarray(seg.wps[-1], float)
    bad, rows = [], []
    for (seg, _, _), res in zip(items, _check_items(bp, plan, items, Ws, pour=True)):
        acc, n = {}, 0
        for tag, n_, b_, acc_, pm in res:
            bad += [f"{tag} {seg.name}: {x}" for x in b_]
            bmerge(acc, acc_)
            n = n_
            if pm is not None:
                pr, pb = pm
                bad += [f"measured {seg.name}: {x}" for x in pb]
                rows.append((f"{seg.name} (measured)", "left", 0, dict(xy_mm=pr["mouth_xy_err"] * 1000,
                                                                 lip_mm=pr["lip_above_rim"] * 1000)))
        rows.append((seg.name, seg.arm, n, {k: round(acc[k] * 100, 2) for k in
                                            ("beaker", "held_beaker", "tube_right", "pika_pika", "link_pika",
                                             "links", "rack") if k in acc}))
    bad += late
    return not bad, bad, rows


def hold_note(bp, plan, q):
    """what the operator finds at a HALT during C / L2: tube state (mouth above its bottom = no flow), beaker held"""
    g = bp.pl_L.g
    g.u_local = np.asarray(plan.info["u_local"], float)
    T, tcp = g.tcp_R(q["left"])
    _, u, mouth, bot = g.held_tube(T, tcp, bp.o.grasp_below_top)
    dry = float(mouth[2] - bot[2])
    return (f"both arms HOLD: the left keeps the tube {'pretilted' if u[2] < 0.97 else 'upright'} (axis "
            f"{D(np.arccos(np.clip(u[2], -1, 1))):.0f} deg from vertical, mouth {dry * 100:.1f} cm "
            f"{'above' if dry > 0 else 'BELOW'} its bottom: "
            f"{'no flow' if dry >= liquid_info(bp.sc, bp.o)['dry_gate'] - 1e-4 else 'CHECK FLOW'}), the "
            f"right keeps the beaker; nothing moves on its own")


# ---------------------------------------------------------------------------------------------- parallel blocks
# user request after e26: segments of the two arms that do not interact run AT THE SAME TIME. A block = the contiguous
# run of these segments in the plan (left list, right list); each arm runs its own list in order in its own thread
# (every segment still checked from the measured q as in the sequential run). Allowed only if the swept volumes of the
# two arms over the whole block (links, Pika incl. open fingers, held tube / beaker; every PAR_STEP-th plan_slow sample
# + the segment ends, voxelised at PAR_VOX_POUR with the voxel half-diagonal added) stay >= PAR_CLEAR apart: then any
# timing of the two is collision free. Else (or --no-parallel) the block runs sequentially as before. One confirmation
# per block; a HALT / error in one thread stops the other at its next sample
# (e26 plan: block 1 12.8 cm; block 2 with r_carry_back 2.8 cm (both arms start at the pour station), without it
# 14.3 cm: r_carry_back runs alone first)
# block 1 (user, minimise the task time): the right also measures the beaker, re-plans and grasps / lifts it while the
# left is still fetching the tube (the re-plan and the in-hand check use the left where the plan has it after its
# block; the re-planned right remainder is checked against the whole left block again, else it waits for the left)
_FETCH_L = ("open", "above_pre", "down_pre", "approach", "close", "lift", "transit")
_LOOK_R = ("r_open", "r_look", "r_look_meas", "r_above_pre", "r_down_pre", "r_approach", "r_close", "r_lift",
           "r_hand_meas")
PAR_BLOCKS = ((_FETCH_L, _LOOK_R),
              (("back", "lower", "release", "retreat", "up_pre", "park"),
               ("r_place", "r_release", "r_retreat", "r_up", "r_park")),
              # held start (long sequence): the right re-measures the held beaker at H while the left fetches the tube
              # (2026-10-28 pol_r3 scene, 1 cm voxels: + r_carry 2.7 cm, untilt || r_extract 0.5-1.3 cm: not added; r5:
              # + r_carry as PAR_FETCH_CARRY)
              (_FETCH_L, ("r_hand_meas",)))
# r5 item 8 (user 2026-10-28, Q2): PAR_VOX_POUR 1 cm -> 5 mm (PAR_CLEAR unchanged; the 1 cm half-diagonal cost up to
# 1.7 cm of clearance), the clearance = the MIN over every run-time world (par_clearance_ws: after the measure the
# measured beaker sits 10-13 mm from the model), each segment's swept spheres + half its largest kept inter-sample
# jump (kept samples further apart than the voxel half-diagonal are densified). New blocks, each ENABLED only if the
# offline par_report (par_scene_report) of the pol_r3 AND pol_r4 scenes, pour 1 and the held pours 2 / 3, cleared
# PAR_CLEAR in every world (else the flag stays False: the block is never tried, the plan order is the old one):
#   PAR_LOOK_CARRY  block 1 + r_carry (the right carries the beaker to the stage while the left still fetches)
#   PAR_FETCH_CARRY block 3 + r_carry (held start: the same)
#   PAR_TAIL        r_carry_back || untilt (+ back) (the larger block first). The planner's order r_extract, untilt,
#                   r_carry_back, back is ALREADY contiguous for both blocks (par_blocks takes the block at untilt), so
#                   the approved re-order r_extract -> r_carry_back -> untilt is not needed for them: it stays behind
#                   PAR_REORDER (False; par_reorder) and the sequential order / the resume points are the old ones
# r_carry after r_hand_meas: re-checked in the right's thread against the whole left block with the in-hand world
# (run_block: else it waits for the left), as the re-planned remainder after r_look_meas
# r5 offline (5 mm, min over nominal + in-hand / measured worlds, pol_r3 + pol_r4, pour1 pre-/post-look, pours 2 / 3
# run + ahead plans) on the OLD plans (bias 1,-21, every pour at station y -0.15): + r_carry block 1 4.25-4.26 cm,
# block 3 4.62 cm (1 cm voxels: 2.97 / 3.68-3.73), tail untilt (+ back) || r_carry_back 5.75-8.07 cm (1 cm: 4.56-7.11).
# r5 review (2026-10-29): re-run on the plans the INTEGRATED policy picks (bias 5,-11: pour 1 at y -0.15, held pours 2
# / 3 at (-0.02, -0.12, 0.90); policy dry runs pol_r5_dry2 = pol_r4 scene, pol_r5_dry2_r3 = pol_r3 scene.json): block
# 1 + r_carry 4.94-4.95 cm (both scenes, in-hand 5.53) -> PAR_LOOK_CARRY on; block 3 + r_carry pol_r3 6.76-6.77 but
# pol_r4 pours 2 / 3 2.93 cm (in-hand 3.31) -> PAR_FETCH_CARRY OFF; tail pour 1 4.92, pol_r3 pours 2 / 3 6.74, pol_r4
# pours 2 / 3 2.90 cm (nominal, from the planned q) -> PAR_TAIL OFF (user Q2: every enabled block >= PAR_CLEAR in both
# scenes). The run re-checks every enabled block from the measured q in its worlds (< PAR_CLEAR: the next smaller
# block / sequential)
PAR_LOOK_CARRY, PAR_FETCH_CARRY, PAR_TAIL, PAR_REORDER = True, False, False, False
PAR_CLEAR, PAR_STEP = 0.04, 4
PAR_VOX = 0.01        # handover.py's own swept clouds (B.PAR_VOX): unchanged there (not part of the r5 pour change)
PAR_VOX_POUR = 0.005  # the pour's parallel blocks (_par_cloud)


def par_defs():
    """PAR_BLOCKS + the r5 item 8 blocks the flags enable, the larger of two blocks with the same start first"""
    out = [(_FETCH_L, _LOOK_R + ("r_carry",))] if PAR_LOOK_CARRY else []
    out += [PAR_BLOCKS[0], PAR_BLOCKS[1]]
    out += [(_FETCH_L, ("r_hand_meas", "r_carry"))] if PAR_FETCH_CARRY else []
    out += [PAR_BLOCKS[2]]
    out += [(("untilt", "back"), ("r_carry_back",)), (("untilt",), ("r_carry_back",))] if PAR_TAIL else []
    return out


def par_reorder(segs, on=None):
    """PAR_REORDER (or on=True): ... r_extract, untilt, r_carry_back ... -> ... r_extract, r_carry_back, untilt ... (the
    planner's order; the offline report re-orders a saved plan the same way). Unchanged otherwise"""
    if not (PAR_REORDER if on is None else on):
        return segs
    names = [s_.name for s_ in segs]
    if "untilt" in names and "r_carry_back" in names and names.index("r_carry_back") == names.index("untilt") + 1:
        k = names.index("untilt")
        segs = segs[:k] + [segs[k + 1], segs[k]] + segs[k + 2:]
    return segs


def par_blocks(plan, i, defs=None):
    """every parallel block starting at plan index i: [(left segments, right segments, last index)], par_defs order
    (the larger one first: the caller takes the first whose swept volumes clear PAR_CLEAR)"""
    names = [s_.name for s_ in plan.segs]
    out = []
    for left, right in (par_defs() if defs is None else defs):
        want = set(left) | set(right)
        if names[i] not in want or not want <= set(names):
            continue
        idx = sorted(names.index(n_) for n_ in want)
        if idx[0] != i or idx[-1] - idx[0] + 1 != len(idx):
            continue
        segs = [plan.segs[k] for k in idx]
        if [s_.arm for s_ in segs if s_.name in left] != ["left"] * len(left) or \
                [s_.arm for s_ in segs if s_.name in right] != ["right"] * len(right):
            continue
        out.append(([s_ for s_ in segs if s_.name in left], [s_ for s_ in segs if s_.name in right], idx[-1]))
    return out


def par_report(bp, plan, log=print, Ws=None, defs=None, qs=None, rows=None):
    """offline: the swept-volume clearance of every parallel block from the planned q (qs: {plan index: {arm: q}}
    overrides it at a block start, e.g. the logged q of a run), the min over Ws (default the nominal world; the run
    time re-checks it from the measured q in its worlds; < PAR_CLEAR: that block runs sequentially, or the next
    smaller block). defs: the blocks to report (default par_defs()); rows: list <- dict per block"""
    Ws = Ws or [_rt_world(bp, plan, "nominal", None)]
    q = {k: np.asarray(plan.start[k], float) for k in ARMS}
    for i, s_ in enumerate(plan.segs):
        for blk in par_blocks(plan, i, defs):
            q0 = dict(q, **((qs or {}).get(i) or {}))
            per, t0 = [], time.time()
            try:
                clr = par_clearance_ws(bp, Ws, plan, blk, q0, grip_states(plan.segs, i), per=per)
            except (PlanError, RuntimeError) as e:
                clr, why = -np.inf, f" ({str(e)[:80]})"
            else:
                why = ""
            if rows is not None:
                rows.append(dict(left=[x.name for x in blk[0]], right=[x.name for x in blk[1]], clear=clr, per=per,
                                 t=time.time() - t0))
            log(f"[bimanual] parallel block left {[x.name for x in blk[0]]} || right {[x.name for x in blk[1]]}: "
                f"{clr * 100:.1f} cm" + (f" (min of {', '.join(f'{t_} {c_ * 100:.1f}' for t_, c_ in per)})"
                                         if len(per) > 1 else "")
                + f" -> {'PARALLEL' if clr >= PAR_CLEAR else 'not parallel'}{why}")
            if clr >= PAR_CLEAR and defs is None:
                break
        if s_.wps and not s_.abort:
            q[s_.arm] = np.asarray(s_.wps[-1], float)


def par_block(plan, i):
    """(left segments, right segments, last index) of the first parallel block starting at plan index i, or None"""
    return (par_blocks(plan, i) or [None])[0]


def _par_cloud(bp, W, plan, arm, segs, q, q_other, grip0, place_dz, stats=None, cache=None):
    """the swept spheres of one arm over its block segments from q: voxel centres (N, 3) and radii (N,). Every
    PAR_STEP-th sample + the ends; where two kept samples' points move more than the voxel half-diagonal apart the
    samples between are kept too, and each segment's radii grow by half its largest kept jump (the motion between
    kept samples). stats: list <- (segment, largest jump of the plain PAR_STEP samples, largest kept jump, kept,
    densified) (m). cache: dict shared by the worlds of one par_clearance_ws (the samples do not depend on W)"""
    cache = {} if cache is None else cache
    g = W.g[arm]
    st = grip0
    pts, rad = [], []
    hd = PAR_VOX_POUR * np.sqrt(3) / 2

    def pose(qq, st, seg):
        T, tcp, _ = W.fk(arm, qq)
        P, r = g.arm_pts(qq)
        p_, r_ = [P], [np.full(len(P), r)]
        S, rs, _ = g.spheres(T, st == "open")
        p_.append(S)
        r_.append(rs)
        if arm == "left" and st == "closed" and seg.tube in ("held", "held_in_rack"):
            tp = g.held_tube(T, tcp, bp.o.grasp_below_top)[0]
            p_.append(tp)
            r_.append(np.full(len(tp), bp.sc.tube_d / 2))
        if arm == "right" and st == "beaker" and seg.beaker == "held":
            c, b, rb = W.beaker_pose(qq)
            bp_ = c + np.linspace(0.0, bp.sc.beaker_h, 9)[:, None] * b
            p_.append(bp_)
            r_.append(np.full(len(bp_), rb))
        return np.concatenate(p_), np.concatenate(r_)

    def jump(P, Q):
        return float(np.max(np.linalg.norm(P - Q, axis=1)))
    qm = np.asarray(q, float)
    P0, r0 = pose(qm, st, segs[0])   # the start pose (a side that only measures, r_hand_meas: its whole volume)
    pts.append(P0)
    rad.append(r0)
    for seg in segs:
        if seg.kind == "grip":
            st = "open" if seg.grip and seg.grip > 0 else ("beaker" if arm == "right" else "closed")
            continue
        wps = seg.wps
        if seg.replan:
            kc = ("replan", seg.name, qm.tobytes(), place_dz)
            if kc not in cache:
                cache[kc] = replan_right(bp, plan, seg, qm, place_dz)
            wps = cache[kc]
        prev = pose(qm, st, seg)[0]
        kept, j_raw, j_kept, n_dense = [], 0.0, 0.0, 0
        for w in wps:
            kc = ("qs", seg.name, arm, qm.tobytes(), np.asarray(w, float).tobytes(), np.asarray(q_other).tobytes())
            if kc not in cache:
                cache[kc] = seg_samples(bp, seg, qm, w, (OTHER[arm], q_other))[0]
            qs = cache[kc]
            ks = list(range(0, len(qs), PAR_STEP))
            if qs and ks[-1] != len(qs) - 1:
                ks.append(len(qs) - 1)
            k0 = -1   # qs index of prev (-1: this waypoint's start)
            for k in ks:
                P, r = pose(qs[k], st, seg)
                j = jump(P, prev)
                j_raw = max(j_raw, j)
                if j > hd and k - k0 > 1:   # densify: every sample between the two kept ones
                    for kk in range(k0 + 1, k):
                        Pm, rm = pose(qs[kk], st, seg)
                        j_kept = max(j_kept, jump(Pm, prev))
                        kept.append((Pm, rm))
                        prev = Pm
                        n_dense += 1
                    j = jump(P, prev)
                j_kept = max(j_kept, j)
                kept.append((P, r))
                prev, k0 = P, k
            qm = np.asarray(w, float)
        for P, r in kept:
            pts.append(P)
            rad.append(r + j_kept / 2)
        if stats is not None:
            stats.append((seg.name, j_raw, j_kept, len(kept), n_dense))
    P, r = np.concatenate(pts), np.concatenate(rad)
    key = np.floor(P / PAR_VOX_POUR).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    rmax = np.zeros(len(uk))
    np.maximum.at(rmax, inv, r)
    return (uk + 0.5) * PAR_VOX_POUR, rmax + hd


def _sphere_gap(cl, rl, cr, rr):
    """min over pairs |cl_i - cr_j| - rl_i - rr_j, exact: a KD-tree nearest-neighbour bound, then only the pairs that
    can beat it (centres closer than bound + rl_i + max rr) are evaluated (r5: the 5 mm voxels' 4-8x more spheres)"""
    from scipy.spatial import cKDTree
    if not len(cl) or not len(cr):
        return np.inf
    tr = cKDTree(cr)
    d0, j0 = tr.query(cl, k=1)
    best = float(np.min(d0 - rl - rr[j0]))
    nb = tr.query_ball_point(cl, np.maximum(best + rl + rr.max(), 0.0) + 1e-9)
    n = np.fromiter((len(x) for x in nb), int, len(nb))
    if n.sum():
        I = np.repeat(np.arange(len(cl)), n)
        J = np.fromiter((j for x in nb for j in x), int, int(n.sum()))
        for k in range(0, len(I), 1 << 20):
            i_, j_ = I[k:k + (1 << 20)], J[k:k + (1 << 20)]
            best = min(best, float(np.min(np.linalg.norm(cl[i_] - cr[j_], axis=1) - rl[i_] - rr[j_])))
    return best


def par_clearance(bp, W, plan, block, q, grip, place_dz=0.0, stats=None, cache=None):
    """the least distance (m) between the two arms' swept volumes over the block (from the measured q, grip states)
    in world W. stats: dict <- {arm: _par_cloud stats}"""
    L, R, _ = block
    sl_, sr_ = ([], []) if stats is not None else (None, None)
    cache = {} if cache is None else cache
    cl, rl = _par_cloud(bp, W, plan, "left", L, q["left"], q["right"], grip["left"], place_dz, sl_, cache)
    cr, rr = _par_cloud(bp, W, plan, "right", R, q["right"], q["left"], grip["right"], place_dz, sr_, cache)
    if stats is not None:
        stats.update(left=sl_, right=sr_)
    return _sphere_gap(cl, rl, cr, rr)


def par_clearance_ws(bp, Ws, plan, block, q, grip, place_dz=0.0, per=None):
    """r5 item 8: the least par_clearance over EVERY world of Ws (nominal, in-hand / measured). per: list <- (world
    tag, clearance)"""
    best, cache = np.inf, {}
    for W in Ws:
        c = par_clearance(bp, W, plan, block, q, grip, place_dz, cache=cache)
        if per is not None:
            per.append((getattr(W, "tag", "?"), c))
        best = min(best, c)
    return best


def stream_path_ev(arm, qs, name, ev, hz=PT.HZ, tol=0.02, ramp_s=None, progress=None):
    """pour_tube.stream_path that also stops when ev (threading.Event: the other arm's thread failed) is set"""
    why = PT.stream_core(arm, qs, name, hz, tol, ramp_s,
                         stop=lambda: "the other arm's thread stopped" if ev.is_set() else None, progress=progress)
    if why:
        raise Halt(f"{name}: {why} - this arm holds")


# long sequence (user 2026-10-25): one beaker grasp, three pours into the HELD beaker, then the handover. Each step is
# its own process; the right holds the beaker at H (r_carry_back's end, above its spot) between them and the state
# file (--save-held / --held-state) carries what the next step needs
TUBE_CONTACT_WHY = ("contact", "stall")   # a left tube close must have touched the tube (not "floor")
HELD_Q_TOL_DEG = 1.0   # the right at the start of a held step vs the recorded hold pose (else it moved: refuse)


def load_held(path):
    with open(path) as fh:
        st = json.load(fh)
    for k_ in ("q_hold", "beaker_pitch", "beaker_xy", "beaker_rim_z", "beaker_grasp_h", "b_off_local"):
        if k_ not in st:
            raise SystemExit(f"[bimanual] {path}: no {k_} (not a held-state file)")
    return st


def held_left(st):
    """the left's start in a held step: where the previous step left it (park, or up_pre with --end-left up_pre);
    older state files without q_left: park"""
    return np.asarray(st["q_left"], float) if st.get("q_left") is not None else R_(PARK_DEG)


def held_scene(st, sc, o):
    """(sc, o) of a held step: the beaker as measured at the first step's LOOK, its grasp height and pitch, the
    carried in-hand offset (World's nominal model)"""
    sc = replace(sc, beaker_xy=tuple(st["beaker_xy"]), beaker_rim_z=float(st["beaker_rim_z"]))
    o = replace(o, beaker_grasp_h=float(st["beaker_grasp_h"]), beaker_pitches_deg=(float(D(st["beaker_pitch"])),),
                b_off0=tuple(float(v) for v in st["b_off_local"]))
    return sc, o


def save_held(path, held, plan, sc, o, q, log, Ws, w_right, poured=True):
    """the held-state file after a step that ends holding the beaker at H (the next step's --held-state)"""
    held = held or {}
    inh = log.get("inhand") or {}
    if inh.get("ok") and inh.get("b_off_local") is not None:
        # the right-wrist offset carried WITHOUT its world z at H (handover.py: that camera's z bias would become the
        # next step's nominal beaker height: checks at a beaker too high / a place pressed into the table)
        Rt = Ws[0].fk("right", np.asarray(q["right"], float))[0][:3, :3]
        d_w = Rt @ np.asarray(inh["b_off_local"], float)
        dz = float(inh.get("dz", d_w[2]))   # its measured z (the camera bias): the next step's slip check compares z
        d_w[2] = 0.0                        # against it, not against the zeroed carry
        b_off = (Rt.T @ d_w).tolist()
    else:
        b_off = held.get("b_off_local", list(o.b_off0))
        dz = held.get("inhand_dz")
    rc = (log.get("right_close") or {}).get("final_cmd")
    st = dict(version=1, t=time.strftime("%Y-%m-%d %H:%M:%S"), q_hold=np.asarray(q["right"], float).tolist(),
              q_left=np.asarray(q["left"], float).tolist(), beaker_pitch=float(plan.info["beaker_pitch"]),
              psi_beaker=float(plan.info["psi_beaker"]), beaker_xy=[float(v) for v in sc.beaker_xy],
              beaker_rim_z=float(sc.beaker_rim_z), beaker_grasp_h=float(o.beaker_grasp_h),
              q_beaker=np.asarray(plan.info["q_beaker"], float).tolist(), b_off_local=[float(v) for v in b_off],
              b_off_grasp=[float(v) for v in (held.get("b_off_grasp") or b_off)],   # the first step's: total slip ref
              inhand_dz=None if dz is None else float(dz),
              inhand_dz_grasp=held.get("inhand_dz_grasp", None if dz is None else float(dz)),
              b_off_left=Ws[-1].b_off_local.tolist() if Ws[-1].tag == "measured" else None,
              right_cmd_w=float(rc) if rc is not None else held.get("right_cmd_w"),
              right_w=None if w_right is None else float(w_right),
              tubes=list(held.get("tubes", [])) + ([[float(v) for v in sc.tube_xy]] if poured else []),
              liquid_ml=float(held.get("liquid_ml", 0.0)) + (float(o.liquid_ml) if poured else 0.0))
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(st, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())   # a host reboot / power loss never leaves an empty or half state file
    os.replace(tmp, path)
    dfd = os.open(os.path.dirname(os.path.abspath(path)) or ".", os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return dict(st, path=path, right_w=st["right_w"] or float("nan"))


RESUME_SEG_TOL_DEG = 1.0     # --resume-from: re-planned segment ends vs the halted run's logged ones (else refuse)
RESUME_Q_TOL_DEG = 2.0       # ... and the arms now vs where the halted run logged them last (else they moved: refuse)
RESUME_CORR_TOL = 0.002      # ... or the right TCP moved by the halted run's logged correction moves (unlogged q, before
RESUME_CORR_ROT_DEG = 1.0    # 2026-10-27 23:20) within this, rotation within this


def load_resume(a, held):
    """--resume-from: what the halted held step measured (run.json: segment ends, tube calibration, the left squeeze;
    inhand.json: the right-wrist rim at r_hand_meas). SystemExit when anything is missing"""
    if (held is None and not a.resume_plan) or not a.resume_at:
        raise SystemExit("[bimanual] --resume-from needs --held-state (that run's state) or --resume-plan (a first "
                         "step), and --resume-at")
    d = a.resume_from
    try:
        run = json.load(open(os.path.join(d, "run.json")))
        inh = json.load(open(os.path.join(d, "inhand.json")))
    except (OSError, ValueError) as e:
        raise SystemExit(f"[bimanual] --resume-from {d}: {e}")
    tc, lc = run.get("tube_cal") or {}, run.get("left_close") or {}
    if a.mouth_model:   # the halted run's tube calibration failed: go on with the planned mouth (rim-only correction)
        tc = dict(tc, ok=False)
    elif not (tc.get("ok") and tc.get("mouth_cam") is not None and (comp_ok(run.get("tube_comp"), a))):
        raise SystemExit(f"[bimanual] --resume-from {d}: no passed tube calibration / compensation in run.json")
    if not (inh.get("ok") and inh.get("rim") is not None and inh.get("q_right") is not None):
        raise SystemExit(f"[bimanual] --resume-from {d}: no accepted in-hand rim in inhand.json")
    if lc.get("final_cmd") is None:
        raise SystemExit(f"[bimanual] --resume-from {d}: no left close command in run.json (the tube squeeze)")
    if a.resume_backout and a.resume_at != "r_extract":
        raise SystemExit("[bimanual] --resume-backout goes on at r_extract (--resume-at r_extract)")
    plan_file, rcw = None, None
    if held is None:   # --resume-plan: the halted first step's own plan (re-planned after its LOOK), not a re-plan
        plan_file = os.path.join(d, "plan_after_look.json")
        rcw = (run.get("right_close") or {}).get("final_cmd")
        if not os.path.exists(plan_file) or not (run.get("look") or {}).get("replanned"):
            raise SystemExit(f"[bimanual] --resume-plan: no plan_after_look.json / LOOK re-plan in {d}")
        if rcw is None or not (run.get("inhand") or {}).get("ok"):
            raise SystemExit(f"[bimanual] --resume-plan: {d} has no right close command / in-hand offset (the right "
                             f"must hold the beaker)")
    # the halted run's correction moves (resume_corr, the CORR_MAX bound): the executed steps when logged (2026-10-28 on:
    # an A3b gate correction adds moves after the measure's last entry, whose own offset was never moved), else the
    # offsets of the accepted measurements (older logs: correction_step re-derives the moves)
    cl = [c for c in run.get("correction") or [] if c.get("ok") and c.get("corr")]
    corr = ([c["step"] for c in cl if c.get("step") is not None] if any("step" in c for c in cl)
            else [c["corr"]["e"] for c in cl])
    return dict(dir=d, at=a.resume_at, backout=bool(a.resume_backout), segs=run.get("segments") or [], tube_cal=tc,
                corr=corr,
                meas=([None] + [c for c in run.get("correction") or [] if c.get("ok") and c.get("rim") is not None
                                and c.get("rim_right") is not None])[-1],
                tube_comp=run.get("tube_comp"), mouth_model=bool(a.mouth_model),
                rim=np.asarray(inh["rim"], float), q_hand=np.asarray(inh["q_right"], float),
                left_cmd_w=float(lc["final_cmd"]), plan_file=plan_file, right_cmd_w=rcw,
                log0={k: run[k] for k in ("look", "left_contact_w", "left_close", "right_contact_w", "right_close",
                                          "inhand") if k in run})


def comp_ok(comp, a):
    """the halted run's tube compensation passed, or (--resume-plan --shake-n 0) failed only on its shake rows"""
    comp = comp or {}
    if comp.get("ok"):
        return True
    bad = comp.get("bad") or []
    return bool(a.resume_plan and SHAKE_N == 0 and bad
                and all(x.split(":")[0].split()[-1] == "shake" for x in bad))


PLAN_FILE_Q_TOL_DEG = 1.0   # --plan-file: the measured start vs the start the plan was made from (else re-plan)


PLAN_SIG_KEYS = ("--tube-xy", "--tube-top-z", "--tube-len", "--tube-d", "--grasp-below-top", "--rack-xy",
                 "--rack-yaw-deg", "--rack-top-z", "--beaker-xy", "--beaker-rim-z", "--beaker-d", "--beaker-body-d",
                 "--beaker-grasp-h", "--beaker-pitch-deg", "--obstacle-tube", "--station", "--tilt-deg", "--liquid-ml",
                 "--receive-bias-mm", "--beaker-yaw-deg", "--shake-n", "--shake-deg", "--drain-hold", "--cell",
                 "--end-held", "--end-left", "--drain-max-deg", "--drain-shake-n")


def scene_sig(argv):
    """the scene / pour options of a command line as '--key=value' tokens (what a --plan-file must have been made
    with)"""
    out, i = [], 0
    argv = list(argv)
    while i < len(argv):
        t = str(argv[i])
        k, v = (t.split("=", 1) + [None])[:2]
        if k in PLAN_SIG_KEYS:
            if v is None and k != "--end-held" and i + 1 < len(argv):
                v, i = str(argv[i + 1]), i + 1
            out.append(f"{k}={v}")
        i += 1
    return out


def plan_file_load(sl, sl_near, sc, o, path, gik, held, end_held, q0, argv_now):
    """--plan-file: (bp, plan) = a plan made ahead (policy_pour pre-plans step k+1 while step k runs; its start = the
    previous plan's end), no planning here. None (the caller re-plans) when the measured start is not the plan's
    start, the plan is for another scene / end, or it did not pass its CPU verdict. The CPU check of every segment
    from the measured q runs before the first motion (plan_file_check)"""
    try:
        plan, meta = load_plan(path)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"[bimanual] --plan-file {path}: unreadable ({e}): re-planning")
        return None
    inf = plan.info
    why = []
    if not (meta or {}).get("ok"):
        why.append("it did not pass its CPU verdict")
    if bool(inf.get("end_held")) != bool(end_held):
        why.append(f"end_held {inf.get('end_held')} != --end-held {end_held}")
    elif end_held and inf.get("end_left", "park") != END_LEFT:
        why.append(f"end_left {inf.get('end_left', 'park')} != --end-left {END_LEFT}")
    if bool(inf.get("held")) != (held is not None):
        why.append(f"held {bool(inf.get('held'))} != --held-state {held is not None}")
    d_ = sorted(set(scene_sig((meta or {}).get("argv") or [])) ^ set(scene_sig(argv_now)))
    if d_:
        why.append(f"made for another scene / options (differs: {d_[:4]})")
    for arm in ARMS:
        e = float(D(np.max(np.abs(np.asarray(q0[arm], float) - np.asarray(plan.start[arm], float)))))
        if e > PLAN_FILE_Q_TOL_DEG:
            why.append(f"the {arm} is {e:.1f} deg from the plan's start (> {PLAN_FILE_Q_TOL_DEG:g})")
    if why:
        print(f"[bimanual] --plan-file {path} not used: {'; '.join(why)} -> re-planning")
        return None
    o2 = replace(o, station=tuple(inf["station"]))
    bp = BiPlanner(sl, sl_near, sc, o2, plan.start, gik, held=held, end_held=end_held)
    bp.u_local = np.asarray(inf["u_local"], float)
    bp.pl_L.grasp_pitch = inf["grasp_pitch"]
    bp.pl_L.g.u_local = bp.u_local.copy()
    bp.pl_R.g.u_local = bp.u_local.copy()
    print(f"[bimanual] PLAN FILE {path}: {len(plan.segs)} segments, station {list(inf['station'])} (made ahead, "
          f"no planning here; checked from the measured q before any motion)")
    return bp, plan


PF_Q_SAME = 1e-4   # rad: r5 3, the background check's q is the measured start only if no joint moved more (else re-check)


class _Bg:
    """fn(*a) in a DAEMON thread (a run halted meanwhile never waits for it at exit); result() joins and re-raises"""

    def __init__(self, fn, *a):
        import threading
        self.t0, self.t1, self._r, self._e = time.time(), None, None, None
        self._th = threading.Thread(target=self._run, args=(fn, a), daemon=True)
        self._th.start()

    def _run(self, fn, a):
        try:
            self._r = fn(*a)
        except BaseException as e:   # noqa: BLE001 - re-raised by result()
            self._e = e
        self.t1 = time.time()

    def result(self):
        t_w = time.time()
        self._th.join()
        self.t_wait = time.time() - t_w
        if self._e is not None:
            raise self._e
        return self._r


def plan_file_verdict(bp, plan, q, W):
    """--plan-file: the CPU check of EVERY segment from q (post_correction_check from the start, the nominal world),
    nothing printed (r5 3: runs in the background during the camera / Pika init): (ok, violations, seconds)"""
    t0 = time.time()
    ok, bad, _ = post_correction_check(bp, plan, q, [], [W], -1)
    return ok, bad, time.time() - t0


def plan_file_check(bp, plan, q, W, log, bg=None):
    """--plan-file: the CPU check of EVERY segment from the measured q; Halt (nothing moved) on a violation. bg (r5 3):
    (_Bg of plan_file_verdict, the q it checked from: read with the arms read-only before the camera / Pika init): its
    result is used when no joint moved more than PF_Q_SAME since, else the check runs again here from q"""
    how = ""
    if bg is not None:
        dq = max(float(np.max(np.abs(np.asarray(q[x], float) - np.asarray(bg[1][x], float)))) for x in ARMS)
        if dq <= PF_Q_SAME:
            ok, bad, t = bg[0].result()
            how = f", in the background during the camera / Pika init; waited {bg[0].t_wait:.1f} s for it"
        else:
            how = f"; the arms moved {dq * 1000:.2f} mrad since the background check -> checked again here"
            ok, bad, t = plan_file_verdict(bp, plan, q, W)
    else:
        ok, bad, t = plan_file_verdict(bp, plan, q, W)
    log["plan_file"] = dict(ok=ok, bad=bad[:8], t=t, bg=how)
    print(f"[bimanual] PLAN FILE CPU check of every segment from the measured q ({t:.1f} s{how}): "
          + ("PASS" if ok else "FAIL " + "; ".join(bad[:3])))
    if not ok:
        raise Halt(f"--plan-file: the plan fails the CPU check from the measured q ({bad[:3]}); nothing moved")


def resume_plan_load(sl, sl_near, sc, o, rs, gik, end_held):
    """--resume-plan: (bp, plan) = the halted first step's plan_after_look.json (the plan it ran, CPU-checked after its
    LOOK) with its LOOK-measured beaker; the shake dropped with --shake-n 0. Every later check (resume_match against the
    logged segment ends, compensate_tube, the CPU check of every remaining segment from the measured q) as a resume"""
    plan, meta = load_plan(rs["plan_file"])
    rp = rs["log0"]["look"]["replanned"]
    inf = plan.info
    sc2 = replace(sc, beaker_xy=tuple(float(v) for v in rp["beaker_xy"]), beaker_rim_z=float(rp["rim_z"]))
    o2 = replace(o, station=tuple(inf["station"]))
    bp = BiPlanner(sl, sl_near, sc2, o2, plan.start, gik, end_held=end_held)
    bp.u_local = np.asarray(inf["u_local"], float)
    bp.pl_L.grasp_pitch = inf["grasp_pitch"]
    bp.pl_L.g.u_local = bp.u_local.copy()
    bp.pl_R.g.u_local = bp.u_local.copy()
    if SHAKE_N == 0:
        plan.segs = [s_ for s_ in plan.segs if s_.name != "shake"]
    if bool(inf.get("end_held")) != bool(end_held):
        raise SystemExit(f"[bimanual] --resume-plan: the saved plan's end_held {inf.get('end_held')} != --end-held "
                         f"{end_held}")
    print(f"[bimanual] RESUME PLAN {rs['plan_file']}: {len(plan.segs)} segments (shake "
          f"{'dropped' if SHAKE_N == 0 else 'kept'}), beaker {np.round(sc2.beaker_xy, 4).tolist()} rim z "
          f"{sc2.beaker_rim_z:.3f} (the LOOK), station {list(inf['station'])}")
    return bp, plan


def resume_corr(bp, rs, ql, qn):
    """(tcp move mm, rot deg, matched): the right TCP from ql to qn vs the cumulative moves of the halted run's logged
    correction steps (correction_step dead band: no move), xy within RESUME_CORR_TOL, z / rotation unchanged"""
    Ta, Tb = bp.chain.fk("right", np.asarray(ql, float)), bp.chain.fk("right", np.asarray(qn, float))
    d = (Tb[:3, 3] + Tb[:3, 0] * bp.spec.tcp_offset) - (Ta[:3, 3] + Ta[:3, 0] * bp.spec.tcp_offset)
    rot = float(np.degrees(np.arccos(np.clip((np.trace(Ta[:3, :3].T @ Tb[:3, :3]) - 1) / 2, -1, 1))))
    cum, sums = np.zeros(2), []
    for e in rs.get("corr") or []:
        st, _ = correction_step(np.asarray(e, float), cum)
        if st is None:
            break
        cum = cum + st
        sums.append(cum.copy())
    ok = rot <= RESUME_CORR_ROT_DEG and abs(d[2]) <= RESUME_CORR_TOL and any(
        np.linalg.norm(d[:2] - c_) <= RESUME_CORR_TOL for c_ in sums)
    return d * 1000, rot, ok


def resume_match(plan, rs, q_now, bp=None):
    """the re-planned step must be the halted one: every logged segment end before the tube calibration (the plan as
    it ran then; later ones are re-targeted by compensate_tube, checked in resume_state) within RESUME_SEG_TOL_DEG, and
    the arms now where the halted run logged them last. SystemExit (nothing enabled or moved) otherwise"""
    names = [s_.name for s_ in plan.segs]
    i_cal = names.index("tube_cal") if "tube_cal" in names else len(names)
    worst, last, start = [], {}, None
    i_at = names.index(rs["at"]) if rs["at"] in names else len(names)
    for n_, arm, ql in rs["segs"]:
        if start is None and n_ in names and names.index(n_) >= i_at:
            start = dict(last)   # the arms at the start of --resume-at (an abort unroll returns there unlogged; a
                                 # vision segment such as the measure logs no end of its own)
        last[arm] = np.asarray(ql, float)
        if n_ not in names or names.index(n_) > i_cal:
            continue
        seg = plan.segs[names.index(n_)]
        if not seg.wps:
            continue
        e = float(D(np.max(np.abs(np.asarray(seg.wps[-1], float) - np.asarray(ql, float)))))
        worst.append((e, n_))
    if not worst:
        raise SystemExit("[bimanual] --resume-from: no logged segment to compare the re-plan with")
    # r5 PAR_REORDER (par_reorder): the re-plan may run r_carry_back BEFORE the untilt; a run halted in the old order
    # between the two never carried the beaker back: a resume past a reordered segment the halted run never ran would
    # skip it -> refuse (the halted run's order: --resume-at the first one it did not run)
    ran = {n_ for n_, _, _ in rs["segs"]}
    miss = [n_ for n_ in ("r_extract", "r_carry_back", "untilt") if rs["at"] in names and n_ in names[:i_at]
            and n_ not in ran]
    if miss:
        raise SystemExit(f"[bimanual] --resume-from: --resume-at {rs['at']} skips {miss}, which the halted run never "
                         f"ran (plan order {names[i_at - 3:i_at + 1]}): resume at {miss[0]}; nothing enabled or moved")
    bad = [(e, n_) for e, n_ in worst if e > RESUME_SEG_TOL_DEG]
    print("[bimanual] RESUME: re-planned segment ends vs the halted run: "
          + ", ".join(f"{n_} {e:.2f}" for e, n_ in worst) + " deg")
    if bad:
        raise SystemExit(f"[bimanual] --resume-from: the re-plan is not the halted run's plan ({bad[:3]} deg > "
                         f"{RESUME_SEG_TOL_DEG:g}): nothing enabled or moved")
    for arm, ql in last.items():
        e = float(D(np.max(np.abs(np.asarray(q_now[arm], float) - ql))))
        print(f"[bimanual] RESUME: the {arm} arm now {e:.2f} deg from its last logged segment end")
        if e > RESUME_Q_TOL_DEG and start and arm in start:
            e = float(D(np.max(np.abs(np.asarray(q_now[arm], float) - start[arm]))))
            print(f"[bimanual] RESUME: the {arm} arm now {e:.2f} deg from the start of {rs['at']} (its logged "
                  f"end before it: an abort unroll back there)")
        if e > RESUME_Q_TOL_DEG and arm == "right" and bp is not None and rs.get("corr"):
            d, rot, ok = resume_corr(bp, rs, ql, q_now[arm])
            print(f"[bimanual] RESUME: the right TCP moved {np.round(d, 1).tolist()} mm, rotated {rot:.2f} deg since its "
                  f"last logged end; the halted run's correction moves {np.round(np.asarray(rs['corr']) * 1000, 1).tolist()}"
                  f" mm: {'matched (the correction, unlogged q)' if ok else 'NOT matched'}")
            if ok:
                e = 0.0
        if e > RESUME_Q_TOL_DEG:
            raise SystemExit(f"[bimanual] --resume-from: the {arm} arm is {e:.1f} deg from where the halted run left "
                             f"it (> {RESUME_Q_TOL_DEG:g}): moved since? nothing enabled or moved")


def resume_axis(bp, plan, tube, old, step_deg=2.0, tol_deg=0.3):
    """a halted run that did not log its calibrated tube axis (before 2026-10-26 17:20): the axis tilted by its logged
    axis_err_deg from the planned one, the azimuth found from its three logged J6 offsets (tilt / measure / pour: three
    constraints, one unknown). Halt when no azimuth reproduces all three within tol_deg"""
    inf, d_top = plan.info, bp.o.grasp_below_top
    u0 = np.asarray(tube["axis"], float) / np.linalg.norm(tube["axis"])
    e1 = np.cross(u0, [1.0, 0, 0] if abs(u0[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u0, e1)
    g_nom = World(bp.sl, bp.sc, bp.o, inf["u_local"], inf["b_local"]).g["left"]
    tilt = np.radians(old["axis_err_deg"])
    best = (np.inf, None, None)
    for az in np.radians(np.arange(0.0, 360.0, step_deg)):
        u = np.cos(tilt) * u0 + np.sin(tilt) * (np.cos(az) * e1 + np.sin(az) * e2)
        m6, u6 = tube_v6(bp, dict(tube, axis=u))
        g_cal = set_tube(World(bp.sl, bp.sc, bp.o, inf["u_local"], inf["b_local"]), bp, m6, u6).g["left"]
        d = [float(D(j6_match(g_nom, g_cal, inf[k], d_top)[0])) - old[f"j6_{k[2:]}_deg"]
             for k in ("q_tilt", "q_measure", "q_pour")]
        e = max(abs(x) for x in d)
        if e < best[0]:
            best = (e, u, float(np.degrees(az)))
    print(f"[bimanual] RESUME: the halted run's tube axis (not logged) rebuilt: {old['axis_err_deg']:.1f} deg from the "
          f"plan at azimuth {best[2]:.0f} deg reproduces its J6 offsets within {best[0]:.2f} deg (<= {tol_deg:g})")
    if best[0] > tol_deg:
        raise Halt(f"resume: no tube axis {old['axis_err_deg']:.1f} deg from the plan reproduces the halted run's J6 "
                   f"offsets (best {best[0]:.2f} deg > {tol_deg:g}): nothing moved")
    return best[1]


def resume_state(bp, plan, rs, q, log):
    """the halted run's state at --resume-at: its tube calibration (mouth as the left wrist camera measured it; the
    axis = the planned one: the fit's axis was not logged) -> compensate_tube, the in-hand world (its r_hand_meas rim),
    then the CPU check of every remaining segment from the measured q in both worlds. (plan, W, Ws, tube, i_start);
    Halt on a refusal (nothing moved)"""
    pred = V.tube_pred(tcp_in_cam(bp.spec, "left"), plan.info["u_local"], bp.o.grasp_below_top, bp.sc.tube_d)
    if rs["mouth_model"]:   # no calibrated tube: the planned one (pour_mouth falls back to it), no compensation
        names = [s_.name for s_ in plan.segs]
        if rs["at"] not in names or names.index(rs["at"]) <= names.index("tube_cal"):
            raise Halt(f"resume --mouth-model: --resume-at must be a segment after tube_cal ({names}); nothing moved")
        tube = dict(ok=False, why=["--mouth-model (resume)"], pred=pred)
        print("[bimanual] RESUME --mouth-model: the planned tube mouth, no tube compensation (rim-only correction)")
        return resume_checks(bp, plan, rs, q, log, tube, names.index(rs["at"]), None)
    tube = dict(ok=True, why=[], mouth=np.asarray(rs["tube_cal"]["mouth_cam"], float), axis=pred["u"], pred=pred)
    if rs["tube_cal"].get("axis_cam") is not None:
        tube["axis"] = np.asarray(rs["tube_cal"]["axis_cam"], float)
    elif rs["tube_comp"]["axis_err_deg"] > 0.5:
        tube["axis"] = resume_axis(bp, plan, tube, rs["tube_comp"])
    if np.linalg.norm(pred["mouth"] - np.asarray(rs["tube_cal"]["planned"], float)) > 1e-3:
        raise Halt(f"resume: the planned mouth {np.round(pred['mouth'] * 1000, 1).tolist()} mm is not the halted run's "
                   f"{np.round(np.asarray(rs['tube_cal']['planned']) * 1000, 1).tolist()}: nothing moved")
    try:
        plan, crep = compensate_tube(bp, plan, tube)
    except PlanError as e:
        raise Halt(f"resume: tube compensation: {e}; nothing moved")
    names = [s_.name for s_ in plan.segs]
    if rs["at"] not in names:
        raise Halt(f"resume: no segment {rs['at']} in the plan ({names}); nothing moved")
    i0 = names.index(rs["at"])
    if rs["backout"]:   # the skipped pour must leave both arms where they are now
        for n_, arm in (("ascend", "left"), ("r_lower", "right")):
            e = float(D(np.max(np.abs(np.asarray(plan.segs[names.index(n_)].wps[-1], float)
                                      - np.asarray(q[arm], float)))))
            print(f"[bimanual] RESUME back-out: the {arm} arm {e:.2f} deg from the end of {n_} (the skipped pour)")
            if e > RESUME_SEG_TOL_DEG * 1.5:
                raise Halt(f"resume back-out: the {arm} arm is {e:.1f} deg from the end of {n_} (> "
                           f"{RESUME_SEG_TOL_DEG * 1.5:g}): the pour cannot be skipped from here; nothing moved")
    old = rs["tube_comp"]
    print(f"[bimanual] RESUME tube compensation (mouth as measured, planned axis): J6 {crep['j6_tilt_deg']:+.2f} / "
          f"{crep['j6_measure_deg']:+.2f} / {crep['j6_pour_deg']:+.2f} deg, gate roll {crep['gate_roll_deg']:.1f} "
          f"(halted run: {old['j6_tilt_deg']:+.2f} / {old['j6_measure_deg']:+.2f} / {old['j6_pour_deg']:+.2f}, "
          f"{old['gate_roll_deg']:.1f}; its axis {old['axis_err_deg']:.1f} deg from the plan)")
    for k_ in ("j6_measure_deg", "j6_pour_deg"):
        if abs(crep[k_] - old[k_]) > 1.0:
            raise Halt(f"resume: tube compensation {k_} {crep[k_]:+.2f} vs the halted run's {old[k_]:+.2f} deg (> 1): "
                       f"nothing moved")
    return resume_checks(bp, plan, rs, q, log, tube, i0, crep)


def resume_checks(bp, plan, rs, q, log, tube, i0, crep):
    """resume_state's tail: the nominal + in-hand worlds and the CPU check of every remaining segment from q"""
    names = [s_.name for s_ in plan.segs]
    W = _rt_world(bp, plan, "nominal", None)
    Wh = measured_world(bp, plan, rs["rim"], rs["q_hand"])[0]
    Wh.tag = "in-hand (right wrist)"
    Ws = [W, Wh]
    rs["rim_f"] = None
    if "measure" in names and i0 > names.index("measure"):   # past the measure: its last accepted rims (correct_loop's
        m = rs.get("meas")                                    # ref and measured world; the right not moved since)
        if m is None:
            raise Halt(f"resume at {rs['at']} (after the measure): the halted run logged no accepted measurement; "
                       f"nothing moved. {hold_note(bp, plan, q)}")
        Wm = measured_world(bp, plan, m["rim"], q["right"], tube)[0]
        Ws = [W, Wm]
        rs["rim_f"] = rim_ref(bp, q["right"], m["rim"], m["rim_right"])
        print(f"[bimanual] RESUME after the measure: the halted run's measure{m['it']} rims (left "
              f"{np.round(np.asarray(m['rim']) * 1000, 1).tolist()} / right "
              f"{np.round(np.asarray(m['rim_right']) * 1000, 1).tolist()} mm) -> gate reference + measured world")
    ok_c, bad_c, rows_c = post_correction_check(bp, plan, q, [], Ws if rs["rim_f"] is not None else [W], i0 - 1)
    ok_h, bad_h = True, []
    if rs["rim_f"] is None:
        ok_h, bad_h, _ = hand_check(bp, plan, q, Wh, i0 - 1)
    ok_c, bad_c = ok_c and ok_h, bad_c + [f"{Wh.tag}: {x}" for x in bad_h]
    log["resume"] = dict(dir=rs["dir"], at=rs["at"], tube_comp=crep, ok=ok_c, bad=bad_c[:8])
    print(f"[bimanual] RESUME at {rs['at']} (segment {i0 + 1}/{len(names)}): CPU check of every remaining segment "
          f"from the measured q (nominal + {'measured' if rs['rim_f'] is not None else 'in-hand'} worlds): " + ("PASS" if ok_c else "FAIL " + "; ".join(bad_c[:3])))
    if not ok_c:
        raise Halt(f"resume: the remaining segments fail the CPU check from the measured q ({bad_c[:3]}); nothing "
                   f"moved. {hold_note(bp, plan, q)}")
    return plan, W, Ws, tube, i0


def run_real(a, sc, o):
    from ultra_lavira_piper import real_env as RE
    from ultra_lavira_piper.calib import capture
    from ultra_lavira_piper.calib.capture import StopRequested
    from ultra_lavira_piper.calib.hw_arm import LogArm
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    if not os.path.exists(a.cell):
        raise SystemExit(f"--real needs the robot cell file ({a.cell} not found)")
    cell, spec, sl, sl_near = load_bi(a.cell, a.spec)
    workers = start_pool(a.cpu_workers)          # forked before CUDA: the CPU verdict's worker processes
    from ultra_lavira_piper.tools import gpu_ik
    gik = gpu_ik.make(sl, a.ik, a.ik_seeds)      # offline computation only: proposes / screens, the CPU checks decide
    for arm in ARMS:
        g = (cell.get("grippers") or {}).get(arm) or {}
        if g.get("driver", "serial") != "ros" and not g.get("port"):
            raise SystemExit(f"[bimanual] cell grippers.{arm}.port missing: refusing the unverified DEFAULT_PIKA_PORT "
                             f"fallback (set both Pika ports in cell.json)")
    if stop_requested():
        raise SystemExit(f"{STOP_FILE} present -> refusing (python -m ultra_lavira_piper.calib.estop --clear)")
    arms = capture.open_arms(cell, list(ARMS), control=False)        # both read-only until their first segment
    q0 = {x: arms[x].read_q() for x in ARMS}
    held = load_held(a.held_state) if a.held_state else None
    rs = load_resume(a, held) if a.resume_from else None
    q_plan = q0 if rs is None or held is None else {"left": held_left(held), "right": np.asarray(held["q_hold"], float)}
    if held is not None:   # long sequence: the right holds the beaker at H since the last step
        dq = float(D(np.max(np.abs(np.asarray(q0["right"], float) - np.asarray(held["q_hold"], float)))))
        if rs is not None:   # resume: the arms are where the halted run left them (checked against its log below)
            dq = 0.0
        if dq > HELD_Q_TOL_DEG:
            raise SystemExit(f"[bimanual] --held-state {a.held_state}: the right is {dq:.1f} deg from its hold pose "
                             f"(> {HELD_Q_TOL_DEG:g}): moved since? nothing enabled or moved")
        done_t = [t_ for t_ in held.get("tubes", []) if np.hypot(*(np.asarray(t_, float) - sc.tube_xy)) < 0.01]
        if done_t:
            raise SystemExit(f"[bimanual] --held-state {a.held_state}: tube {list(sc.tube_xy)} was already poured "
                             f"({held.get('tubes')}): refusing to pour it again; nothing enabled or moved")
        sc, o = held_scene(held, sc, o)
        print(f"[bimanual] HELD START ({a.held_state}): the right holds the beaker at H ({dq:.2f} deg from the "
              f"recorded pose), carried in-hand offset {np.round(np.asarray(o.b_off0) * 1000, 1).tolist()} mm, "
              f"tubes already poured {held.get('tubes', [])}")
    pf = None
    if rs is None and a.plan_file:   # made ahead (policy_pour): no planning unless it does not fit the measured start
        pf = plan_file_load(sl, sl_near, sc, o, a.plan_file, gik, held, a.end_held, q_plan, a.argv)
    if rs is not None and rs["plan_file"]:   # a halted first step: its own plan (checked from the measured q below)
        bp, plan = resume_plan_load(sl, sl_near, sc, o, rs, gik, a.end_held)
        sc, ok = bp.sc, True
        stop_pool()
    elif pf is not None:
        (bp, plan), ok = pf, True
        stop_pool()
    else:
        try:
            bp, plan, rows, ok, reasons = plan_bimanual(sl, sl_near, sc, o, start=q_plan, gik=gik,
                                                        screen_margin=a.gpu_screen_margin, cpu_workers=workers,
                                                        cpu_only=a.cpu_planner, held=held, end_held=a.end_held)
        finally:
            stop_pool()   # no FORKED worker outlives the planning (the run-time checks: a spawn pool, below)
        if plan is None:
            raise SystemExit("[bimanual] no plan, nothing enabled or moved: " + "; ".join(reasons[:4]))
        print_plan(plan, rows, ok, bp, title="REAL (measured start) ")
    if not ok:   # ok = the CPU verdict (final_verdict / evaluate + envelope), never a GPU result
        raise SystemExit("[bimanual] plan FAIL (CPU verdict) -> nothing enabled or moved")
    if not all(n_ in [s_.name for s_ in plan.segs] for n_ in (("r_hand_meas",) if held else ("r_look_meas",))
               + ("gate_meas", "unroll")):
        raise SystemExit("[bimanual] the plan has no right-wrist look / pour gate (augment) -> nothing enabled or moved")
    if rs is not None:
        resume_match(plan, rs, q0, bp)   # SystemExit (nothing enabled / moved) unless the plan reproduces the halted run
    out = a.out or os.path.join("logs_bringup", time.strftime("pour_bimanual_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    try:   # a record (and what a later --resume-from compares with)
        save_plan(plan, os.path.join(out, "plan.json"))
    except Exception:   # noqa: BLE001
        pass
    W = World(sl, sc, o, plan.info["u_local"], plan.info["b_local"])
    Ws = [W]   # + the measured world after the rim measurement (correct_loop)
    grs, enabled, cams, vid, grab, pf_bg = {}, {x: False for x in ARMS}, None, None, None, None
    log = dict(station=plan.info["station"], tube_d=sc.tube_d, segments=[], receive_bias=list(o.receive_bias))
    if rs is not None and rs["plan_file"]:   # the halted step's grasps / in-hand offset (save_held reads them)
        log.update(rs["log0"])
    d_beaker = sc.beaker_contact_d(o.beaker_grasp_h)   # the right close / hold window (--beaker-body-d at the grasp)
    try:
        png_writer_start()   # r5 6: the measurement images in the background (flushed before any HALT / at exit)
        rt_workers = start_runtime_pool(a.cpu_workers)   # spawn (fresh interpreters), terminated in the finally
        POOL_STATS.update(calls=0, tasks=0, t_pickle=0.0, bytes=0, t_wait=0.0)   # the run-time pool's own numbers
        del SEG_POOL_FALLBACK[:]
        print(f"[bimanual] run-time CPU verdicts (re-plan after the LOOK, r_hand_meas, corrections): {rt_workers} "
              f"spawned worker process(es)" if rt_workers > 1 else "[bimanual] run-time CPU verdicts: serial")
        if rs is None and pf is not None:   # r5 3: the plan-file check from the measured q (both arms read-only, not
            q_pf = {x: arms[x].read_q() for x in ARMS}   # enabled) in the background during the camera / Pika / video
            pf_bg = (_Bg(plan_file_verdict, bp, plan, q_pf, W), q_pf)   # init; awaited before the first motion
        cams = RE.make_real_cams(cell)
        if a.video:
            from ultra_lavira_piper.tools.video_rec import VideoRec

            class _Env:   # VideoRec only needs .cams (it wraps them with its lock)
                pass
            _Env.cams = cams
            vid = VideoRec(_Env, out, a.video_fps)
            vid.start()
        # both Pikas first (port from the cell only, width feedback, identification), the arms after
        cellg = dict(cell, grippers=dict(cell.get("grippers") or {}))
        for arm, cur in (("left", a.grip_current), ("right", a.beaker_grip_current)):
            if cellg["grippers"].get(arm) is not None:
                cellg["grippers"][arm] = dict(cellg["grippers"][arm], current_a=float(cur))
        if rs is not None and cellg["grippers"].get("left") is not None:
            # the left still holds the tube: its Pika starts on the halted run's last squeeze command
            cellg["grippers"]["left"] = dict(cellg["grippers"]["left"], init_width=float(rs["left_cmd_w"]))
        # the right holds the beaker: a held step, or a resumed first step (--resume-plan) that halted holding it
        rcw = held.get("right_cmd_w") if held is not None else (rs or {}).get("right_cmd_w")
        r_holds = held is not None or (rs is not None and rs["plan_file"] is not None)
        if r_holds and cellg["grippers"].get("right") is not None and rcw is not None:
            # the held beaker: the right Pika starts on the last squeeze command (never relaxed to the measured width)
            cellg["grippers"]["right"] = dict(cellg["grippers"]["right"], init_width=float(rcw))
        lo_w, hi_w = beaker_hold_w(d_beaker)[1:]
        # held: the right (holding the beaker) FIRST, so a swapped port is caught before the left's identify move
        for arm in (("right", "left") if r_holds else ARMS):
            gr, port, w0 = open_pika(cellg, arm)
            grs[arm] = gr
            if r_holds and arm == "right":   # holding the beaker: no +-5 mm identification move
                if not lo_w <= w0 <= hi_w:
                    raise Halt(f"held start: the right Pika reads {w0 * 1000:.1f} mm, outside the beaker hold window "
                               f"{lo_w * 1000:.1f}..{hi_w * 1000:.1f} mm: is it holding the beaker? (ports swapped?)")
                ci = getattr(gr, "init_cmd_w", None)
                if rcw is None or ci is None or ci > float(rcw) + 1e-4:
                    raise Halt(f"held start: the right Pika squeeze command was not restored (state "
                               f"{rcw}, commanded {ci}, measured {w0 * 1000:.1f} mm): the beaker "
                               f"may be held loosely; nothing moved")
                print(f"[bimanual] right Pika {port}: {w0 * 1000:.1f} mm, holding the beaker (identified in the first "
                      f"step; command {ci * 1000:.1f} mm, state {float(rcw) * 1000:.1f} mm)")
                continue
            if rs is not None and arm == "left":   # resume: holding the tube, no identification move
                if not TUBE_HOLD_W[0] <= w0 <= TUBE_HOLD_W[1]:
                    raise Halt(f"resume: the left Pika reads {w0 * 1000:.1f} mm, outside the tube hold window "
                               f"{TUBE_HOLD_W[0] * 1000:.0f}..{TUBE_HOLD_W[1] * 1000:.0f} mm: is it holding the tube? "
                               f"nothing moved")
                print(f"[bimanual] left Pika {port}: {w0 * 1000:.1f} mm, holding the tube (command "
                      f"{getattr(gr, 'init_cmd_w', None)})")
                continue
            if held is not None and arm == "left" and str(port).startswith("/dev/serial/by-path/"):
                # the port is the PHYSICAL USB port (cell, verified 2026-10-20): it cannot swap with the right's on a
                # reboot; the left released its tube at ~50 mm in the previous step, inside the hold window (ls1b
                # 2026-10-26: a false 'ports swapped?' halt). No +-5 mm move: if it were the right's port anyway it
                # would loosen the held beaker
                print(f"[bimanual] left Pika {port}: {w0 * 1000:.1f} mm (physical port, identified in the first step; "
                      f"no identification move while the right holds the beaker)")
                continue
            if (held is not None or arm == "right") and lo_w <= w0 <= hi_w:
                # a Pika closed like on the beaker: the left in a held step (ports swapped?) or the right before a
                # step that grasps (still holding the beaker?): never the +-5 mm identification move on it
                raise Halt(f"the {arm} Pika ({port}) reads {w0 * 1000:.1f} mm, inside the beaker hold window "
                           f"{lo_w * 1000:.1f}..{hi_w * 1000:.1f} mm: " + ("ports swapped?" if held is not None else
                           "is the right still holding the beaker? (resume with --held-state)") + " nothing moved")
            identify_pika(gr, arm, port, w0, capture.confirm, len(plan.segs))
        if held is not None and rs is None:   # consumed before the first arm motion: a halt from here on leaves no
            os.replace(a.held_state, a.held_state + ".inprogress")   # state for the next step (save_held rewrites it)
        q = {x: arms[x].read_q() for x in ARMS}
        tube, moved, rim_f, gate_ok = None, np.zeros(2), None, None
        i_start = 0
        if rs is not None:
            plan, W, Ws, tube, i_start = resume_state(bp, plan, rs, q, log)
            rim_f = rs.get("rim_f")
            for e_ in rs.get("corr") or []:   # the halted run's correction moves count toward the cumulative bound
                st_, _ = correction_step(np.asarray(e_, float), moved)
                moved = moved + (st_ if st_ is not None else 0.0)
            if np.any(moved):
                print(f"[bimanual] RESUME: the halted run moved the beaker {np.round(moved * 1000, 1).tolist()} mm "
                      f"(counts toward the {CORR_MAX * 1000:.0f} mm correction bound)")
        elif pf is not None:   # before any arm is enabled: a FAIL halts with nothing moved
            plan_file_check(bp, plan, q, W, log, bg=pf_bg)

        def open_check(seg, k, q):
            """before a grip OPENS at the measured q: the open fingers vs the rack / beaker / standing + obstacle tubes
            in every current world (the plan checked them only at the planned pose); Halt on a violation"""
            keys = ("rack", "beaker", "tube_grip", "obst", "obst_fing", "obst_held", "obst_beaker")
            so = replace(seg, open=True)
            for Wx in Ws:
                m_ = Wx.metrics(q, so, grip_states(plan.segs, k))
                bad_ = [b_ for b_ in bviolations({k_: v_ for k_, v_ in m_.items() if k_ in keys}, so)]
                if bad_:
                    raise Halt(f"{seg.name}: the gripper would open too close at the measured pose ({Wx.tag} world: "
                               f"{bad_[:3]}); it stays closed. {hold_note(bp, plan, q)}")

        def do_look(k, q):
            """the right-wrist LOOK at plan index k (q: the right measured; the left measured, or where the plan has
            it when it still moves in a parallel block): measure, re-plan, CPU verdict; Halt on a refusal"""
            nonlocal bp, plan, sc, W, Ws
            # the right-wrist LOOK: nothing grasped yet, the right holds the look pose
            rc, rg = grab_static(cams["cam_right_wrist"], N_LOOK)
            lm, lv = look_rim(rg, bp, q["right"])
            Tc = cam_T(spec, bp.chain, "right", q["right"])
            save_measure(out, "look", {"right": rc[0]}, rg[0], lm, Tc, None, lv["head"],
                         extra=dict(q_right=q["right"].tolist(), head=lv["head"].tolist(), delta=lv["delta"],
                                    verdict=lv["reason"] or "ok", n_frames=len(rg)), r=sc.beaker_d / 2)
            log["look"] = dict(ok=lv["ok"], rim=None if lm["xyz"] is None else lm["xyz"].tolist(),
                               head=lv["head"].tolist(), delta=lv["delta"], reason=lv["reason"])
            print(f"[bimanual] LOOK (right wrist, {len(rg)} frames): rim "
                  f"{np.round(lm['xyz'] * 1000, 1).tolist() if lm['xyz'] is not None else '-'} mm (sd "
                  f"{np.round(lm['sd'] * 1000, 2).tolist() if lm['sd'] is not None else '-'}, {lm['n']} accepted) vs "
                  f"the head estimate {np.round(lv['head'] * 1000, 1).tolist()} mm: "
                  + (f"{lv['delta'] * 1000:.1f} mm (xy)" if lv["delta"] is not None else "no measurement"))
            hold = ("nothing touched: the beaker stands where it was, the right holds the look pose (gripper open), the "
                    "left holds where it is (in the parallel block 1 it may still be fetching the tube: see its q below; "
                    "else upright at pour-high). To go on: re-measure / re-place the beaker, "
                    "park the right (calib.hw_arm goto), then re-run (--beaker-xy / --beaker-rim-z from look.json "
                    f"if the fit is good). Images / numbers: {out}/look*")
            if not lv["ok"]:
                raise Halt(f"LOOK: {lv['reason']}. {hold}")
            try:
                bp, plan, _ = replan_after_look(bp, plan, lm["xyz"], q, log=print)
            except PlanError as e:
                raise Halt(f"LOOK: {e}. {hold}")
            sc = bp.sc
            W = World(sl, sc, o, plan.info["u_local"], plan.info["b_local"])
            Ws = [W]
            log["look"]["replanned"] = dict(beaker_xy=list(sc.beaker_xy), rim_z=sc.beaker_rim_z,
                                            psi_beaker=float(plan.info["psi_beaker"]),
                                            beaker_pitch=float(plan.info["beaker_pitch"]))
            try:
                save_plan(plan, os.path.join(out, "plan_after_look.json"), meta=dict(look=log["look"]))
            except Exception:   # noqa: BLE001 - a record only
                pass
            print(f"[bimanual] beaker now ({sc.beaker_xy[0]:.4f}, {sc.beaker_xy[1]:.4f}) rim z {sc.beaker_rim_z:.4f};"
                  f" the right grasp and every later segment re-planned + CPU-checked from the measured q")
            return

        def do_hand(k, q):
            """r_hand_meas at plan index k (q as do_look): the in-hand offset + the CPU check of every held segment up
            to the measure; Halt on a refusal"""
            nonlocal Ws
            # the in-hand offset right after the lift (right wrist, held rim rigid in that camera); the left waits
            rc, rg = grab_static(cams["cam_right_wrist"], N_MEAS)
            prior = held_rim(W, q["right"])
            # the majority lip mode as the look / gate (ls1b pour 2, 2026-10-26: 7 frames on one edge + 3 on the other,
            # 3.2 mm apart, -> the 0.8 rule HALTed with no slip): keep_min 0.6, the 3 mm outlier rule unchanged
            hm = measure_rim_cam(rg, spec, bp.chain, "right", q["right"], prior, sc.beaker_d / 2,
                                 prior_max=HAND_SPAN, span=HAND_SPAN, dz_max=INHAND_DZ, zband=INHAND_DZ,
                                 starts=RIGHT_STARTS, keep_min=RIGHT_SANITY["keep_min"])
            hold_h = (f"the right holds the beaker {o.beaker_lift * 100:.0f} cm above its spot "
                      f"({'H' if held else 'r_lift'}), the left holds the tube upright at pour-high (or still fetches "
                      f"it in the parallel block); nothing else moves. Images / numbers: {out}/inhand*")
            rec_h = dict(ok=hm["ok"], reasons=hm["reasons"], prior=prior.tolist(),
                         rim=None if hm["xyz"] is None else hm["xyz"].tolist())
            if hm["ok"]:
                Wh, hinfo = measured_world(bp, plan, hm["xyz"], q["right"])
                Wh.tag = "in-hand (right wrist)"
                off_w = hm["xyz"] - prior
                u_a = hand_err_offsets(plan.info, 1.0, 0.0)[0][1]   # right-TCP frame: along the approach (table)
                u_f = hand_err_offsets(plan.info, 0.0, 1.0)[2][1]   # across the fingers
                along = float(hinfo["b_off_local"] @ u_a)
                across = float(hinfo["b_off_local"] @ u_f)
                t0 = time.time()
                ok_h, bad_h, rows_h = hand_check(bp, plan, q, Wh, k)
                rec_h.update(off_world=off_w.tolist(), b_off_local=hinfo["b_off_local"].tolist(), along=along,
                             across=across, dz=float(off_w[2]), check_ok=ok_h, check_bad=bad_h[:6], rows=rows_h,
                             t=time.time() - t0, right_tcp=rim_in_tcp(bp, q["right"], hm["xyz"]).tolist())
            log["inhand"] = rec_h
            Tc = cam_T(spec, bp.chain, "right", q["right"])
            save_measure(out, "inhand", {"right": rc[0]}, rg[0], hm, Tc, None, prior,
                         extra=dict(inhand=rec_h, q_right=q["right"].tolist()), r=sc.beaker_d / 2)
            if not hm["ok"]:
                t0 = time.time()
                ss = slip_search(rg, bp, W, q["right"], prior)
                rec_h["slip_search"] = None if ss is None else dict(ss, xyz=ss["xyz"].tolist(), t=time.time() - t0)
                if ss is not None and ss["slip"] > SLIP_MIN:
                    raise Halt(f"the beaker slipped down in the hand (or was not lifted): the held rim is "
                               f"~{ss['slip'] * 1000:.0f} mm below the model along its axis (right wrist slip "
                               f"search, {ss['n']} frames at {ss['score']:.2f} px; the normal in-hand fit refused: "
                               f"{hm['reasons'][:1]}; the right Pika width {grs['right'].read_width()}). {hold_h}")
                raise Halt(f"in-hand rim (right wrist, after the lift) refused: {hm['reasons'][:2]} (slip search: "
                           + ("nothing found" if ss is None else f"best {ss['slip'] * 1000:.0f} mm below the model, "
                              f"<= {SLIP_MIN * 1000:.0f}: no slip") + f"). {hold_h}")
            he = plan.info.get("hand_err", (HAND_ERR_APP, HAND_ERR_FIN))
            if held is not None:   # vs the carried offset (the model includes it): a slip since the last step
                # the carried offset has no world z (save_held): z against the last step's measured z (the right
                # camera's z bias, ~-7 mm), xy against the carry; no stored z (older state) -> xy only
                d_s = off_w.copy()
                dz0 = held.get("inhand_dz")
                d_s[2] = 0.0 if dz0 is None else off_w[2] - float(dz0)
                rec_h["slip"] = float(np.linalg.norm(d_s))
                if rec_h["slip"] > HELD_SLIP_MAX:
                    raise Halt(f"the held beaker moved {np.round(d_s * 1000, 1).tolist()} mm in the hand since the "
                               f"last step (> {HELD_SLIP_MAX * 1000:.0f} mm; z vs the last measured "
                               + ("none" if dz0 is None else f"{float(dz0) * 1000:.1f}") + f" mm): slipped? {hold_h}")
                g0 = held.get("b_off_grasp")
                if g0 is not None:
                    Rt = W.fk("right", q["right"])[0][:3, :3]
                    d_t = Rt @ (np.asarray(hinfo["b_off_local"], float) - np.asarray(g0, float))
                    dzg = held.get("inhand_dz_grasp")   # (the carried offsets have no world z: z vs the first measure)
                    d_t[2] = 0.0 if dzg is None else off_w[2] - float(dzg)
                    rec_h["slip_total"] = float(np.linalg.norm(d_t))
                    if rec_h["slip_total"] > HELD_SLIP_TOTAL_MAX:
                        raise Halt(f"the held beaker moved {rec_h['slip_total'] * 1000:.1f} mm in the hand since the "
                                   f"first grasp (> {HELD_SLIP_TOTAL_MAX * 1000:.0f} mm, a creep over the steps). "
                                   f"{hold_h}")
            print(f"[bimanual] IN-HAND (right wrist, {hm['n']} frames, sd "
                  f"{np.round(hm['sd'] * 1000, 2).tolist()} mm): held rim {np.round(off_w * 1000, 1).tolist()} mm "
                  f"from the model = {along * 1000:.1f} along the approach / {across * 1000:.1f} across the fingers "
                  f"/ {off_w[2] * 1000:.1f} z (planned cases {he[0] * 1000:.0f} / {he[1] * 1000:.0f} mm); CPU check "
                  f"of every held segment up to the measure with it ({rec_h['t']:.1f} s): "
                  + ("PASS " + ", ".join(f"{n_} {r_.get('beaker', np.nan):.2f}" for n_, r_ in rows_h
                                          if "beaker" in r_) + " cm" if ok_h else "FAIL " + "; ".join(bad_h[:3])))
            if not ok_h:
                raise Halt(f"in-hand offset {np.round(off_w * 1000, 1).tolist()} mm (right wrist): the carry / "
                           f"insert / rise / descend fail the CPU check with it ({bad_h[:2]}). {hold_h}")
            Ws = [W, Wh]   # until the rim measurement (correct_loop replaces it with nominal + measured)
            return

        def q_end_err(seg, arm):
            """r5 1b (LOGGED ONLY, not enabled): |q measured - the segment's planned end| (max over the joints) after
            a streamed segment -> log q_end_err (the hit rate of a pre-check reused within PRE_TOL); ' (...)' text"""
            if not seg.wps:
                return ""
            e = float(np.max(np.abs(arms[arm].read_q() - np.asarray(seg.wps[-1], float))))
            log.setdefault("q_end_err", []).append((seg.name, arm, round(e * 1000, 3)))
            return f" (|q - plan end| {e * 1000:.2f} mrad{' <= PRE_TOL' if e <= PRE_TOL else ''})"

        def planned_q(arm, k):
            """where the sequential plan has `arm` before plan index k (its last waypoint before k, else the start)"""
            return np.asarray(next((s_.wps[-1] for s_ in reversed(plan.segs[:k]) if s_.arm == arm and s_.wps
                                    and not s_.abort), plan.start[arm]), float)

        def par_exec(name, ev):
            """one segment (by name, looked up in the CURRENT plan: the look re-plans) of a parallel block: grip,
            move or the right's vision steps (the sequential loop's code without its prompt)"""
            k = [s_.name for s_ in plan.segs].index(name)
            seg = plan.segs[k]
            arm = seg.arm
            if seg.kind == "vision":   # the other arm where the plan has it (it is still moving)
                q_v = {arm: arms[arm].read_q(), OTHER[arm]: planned_q(OTHER[arm], k)}
                {"r_look_meas": do_look, "r_hand_meas": do_hand}[name](k, q_v)
                return
            if not enabled[arm]:
                enabled[arm] = True
                arms[arm].enable()
                arms[arm] = LogArm(arms[arm], arm)
            gr = grs[arm]
            if seg.kind == "grip":
                lo_w, hi_w = TUBE_HOLD_W if arm == "left" else beaker_hold_w(d_beaker)[1:]
                if seg.grip == 0:
                    gi = {}
                    if arm == "left":
                        w, wc = PT.grip_close_slow(gr, sc.tube_d, a.grip_squeeze, w_floor=tube_close_floor(sc.tube_d),
                                                   info=gi)
                    else:
                        w, wc = PT.grip_close_slow(gr, d_beaker, a.grip_squeeze, w_floor=beaker_hold_w(d_beaker)[0],
                                                   w_stop=d_beaker - a.beaker_squeeze_max, stall=True, info=gi)
                    print(f"[bimanual] {seg.name}: slow close, contact {'-' if wc is None else f'{wc * 1000:.1f}'} "
                          f"mm ({gi.get('why')}) -> measured {'-' if w is None else f'{w * 1000:.1f}'} mm")
                    log[f"{arm}_contact_w"] = wc
                    log[f"{arm}_close"] = dict(why=gi.get("why"), final_cmd=gi.get("final_cmd"), measured=w,
                                               hard_floor=gi.get("hard_floor"), window=[lo_w, hi_w],
                                               trace=[[c_, m_] for c_, m_ in gi.get("trace", [])])
                    if arm == "right":
                        hold_ok, hold_why = beaker_holding(w, gi.get("why"), d_beaker)
                        if not hold_ok:
                            raise Halt(f"right: NOT HOLDING the beaker ({hold_why})")
                    elif w is None or not lo_w <= w <= hi_w:
                        raise Halt(f"{arm}: NOT HOLDING (width {w}; expected {lo_w * 1000:.0f}..{hi_w * 1000:.0f} mm)")
                    elif gi.get("why") not in TUBE_CONTACT_WHY:
                        raise Halt(f"{arm}: the close never touched the tube ({gi.get('why')}, measured {w * 1000:.1f} "
                                   f"mm): off-centre / missing tube, nothing lifted")
                else:
                    open_check(seg, k, {arm: arms[arm].read_q(), OTHER[arm]: planned_q(OTHER[arm], k)})
                    w = grip_open_slow(gr, seg.grip)
                    print(f"[bimanual] {seg.name}: slow open -> measured {'-' if w is None else f'{w * 1000:.1f}'} mm")
                    if w is None or w < PT.open_min_w(seg.grip):
                        raise Halt(f"{arm}: gripper did not open (width {w})")
                return
            # the moving arm from its measured q, the OTHER arm where the sequential plan has it at this segment (its
            # live pose is mid-motion; the two arms' interaction is the block's swept-volume check): the same check
            # as in the sequential run
            q_ = {arm: arms[arm].read_q(), OTHER[arm]: planned_q(OTHER[arm], k)}
            if seg.replan:
                try:
                    seg = replace(seg, wps=replan_right(bp, plan, seg, q_["right"], place_dz_of(Ws)))
                except PlanError as e:
                    raise Halt(f"{seg.name}: no re-plan from the measured pose: {e}. {hold_note(bp, plan, q_)}")
            t_c = time.time()   # r5 1a: the samples' checks in the run-time pool (this thread waits, GIL released)
            qs, bad = seg_path_pool(bp, plan, seg, q_, Ws, grip_states(plan.segs, k))
            log.setdefault("t_check", []).append((seg.name, len(qs), round(time.time() - t_c, 3)))
            if bad:
                raise Halt(f"{seg.name}: measured-start path fails the checks: {bad}")
            if qs:
                stream_path_ev(arms[arm], qs, f"{arm} {seg.name}", ev, ramp_s=PT.seg_ramp(seg.name))
            t_end = time.time() + (seg.hold_s or 0.0)
            while time.time() < t_end:
                if stop_requested() or ev.is_set():
                    raise Halt(f"{seg.name}: stopped during the hold")
                time.sleep(0.05)
            if seg.name in ("lift", "r_lift", "r_carry", "r_carry_back"):   # (as the sequential run; r5 PAR_TAIL)
                lo_w, hi_w = TUBE_HOLD_W if arm == "left" else beaker_hold_w(d_beaker)[1:]
                wl = gr.read_width()
                if wl is None or not lo_w <= wl <= hi_w:
                    raise Halt(f"{arm}: object lost during {seg.name} (width {wl})")
            log["segments"].append((seg.name, arm, arms[arm].read_q().tolist()))
            print(f"[bimanual] {seg.name} done: {arm} q {fmt(arms[arm].read_q(), 2)} deg{q_end_err(seg, arm)}")

        def run_block(blk, clr):
            import threading
            L, R, j = blk
            if not capture.confirm(
                    f"PARALLEL SEGMENTS {i + 1}..{j + 1}: left {[s_.name for s_ in L]} || right {[s_.name for s_ in R]} "
                    f"AT THE SAME TIME (swept volumes {clr * 100:.1f} cm apart >= {PAR_CLEAR * 100:.0f}); every segment "
                    f"checked from the measured q; a HALT / stop in one arm stops the other. Soft stop: python -m "
                    f"ultra_lavira_piper.calib.estop / Ctrl-C"):
                raise Halt(f"not confirmed: parallel block {[s_.name for s_ in L + R]}")
            ev, errs, left_done = threading.Event(), [], threading.Event()
            qL0 = arms["left"].read_q()
            namesL, namesR = [s_.name for s_ in L], [s_.name for s_ in R]

            def worker(names, side):
                try:
                    for j, n_ in enumerate(names):
                        if ev.is_set():   # the other arm's thread halted: no further segment (grips included)
                            raise Halt(f"{n_}: the other arm's thread stopped - this arm holds")
                        par_exec(n_, ev)
                        if side == "right" and n_ in ("r_look_meas", "r_hand_meas") and j + 1 < len(names) and \
                                not left_done.is_set():
                            # the re-planned right remainder (r_look_meas) / the carry with the in-hand world just
                            # measured (r_hand_meas, PAR_*_CARRY) vs the WHOLE left part of the block (from its start),
                            # the min over every world (Ws: + the in-hand world after r_hand_meas)
                            rest = [s_ for s_ in plan.segs if s_.name in names[j + 1:]]
                            Ls = [s_ for s_ in plan.segs if s_.name in namesL]
                            kr = [s_.name for s_ in plan.segs].index(rest[0].name)
                            try:
                                c2 = par_clearance_ws(bp, Ws, plan, (Ls, rest, 0),
                                                      {"left": qL0, "right": arms["right"].read_q()},
                                                      {"left": "open", "right": grip_states(plan.segs, kr)["right"]},
                                                      place_dz_of(Ws))
                            except (PlanError, RuntimeError):
                                c2 = -np.inf
                            what = "re-planned" if n_ == "r_look_meas" else "in-hand checked"
                            if c2 < PAR_CLEAR:
                                print(f"[bimanual] parallel: the {what} right {names[j + 1:]} {c2 * 100:.1f} cm from "
                                      f"the left's block (< {PAR_CLEAR * 100:.0f}) -> waits for the left")
                                while not left_done.wait(0.1):
                                    if ev.is_set():
                                        raise Halt("the other arm's thread stopped")
                            else:
                                print(f"[bimanual] parallel: the {what} right {names[j + 1:]} {c2 * 100:.1f} cm from "
                                      f"the left's block -> continues")
                    if side == "left":
                        left_done.set()
                except BaseException as e:   # noqa: BLE001 - re-raised in the main thread
                    errs.append(e)
                    ev.set()
            th = [threading.Thread(target=worker, args=(x, sd), daemon=True)
                  for x, sd in ((namesL, "left"), (namesR, "right"))]
            t0 = time.time()
            for t_ in th:
                t_.start()
            for t_ in th:
                t_.join()
            if errs:
                raise errs[0]
            log.setdefault("parallel", []).append(dict(left=[s_.name for s_ in L], right=[s_.name for s_ in R],
                                                       clear=clr, t=time.time() - t0))
            print(f"[bimanual] parallel block done in {time.time() - t0:.1f} s")
        i = i_start - 1
        while i + 1 < len(plan.segs):
            i += 1
            seg = plan.segs[i]
            if stop_requested():
                raise Halt(f"{STOP_FILE} present")
            if seg.abort or seg.name == "r_held" or (seg.kind not in ("grip", "vision") and not seg.wps):
                continue
            grip = grip_states(plan.segs, i)
            ran = False
            blks = [] if a.no_parallel else par_blocks(plan, i)
            for kb, blk in enumerate(blks):
                q = {x: arms[x].read_q() for x in ARMS}
                try:
                    clr = par_clearance_ws(bp, Ws, plan, blk, q, grip, place_dz_of(Ws))   # r5: every world
                except (PlanError, RuntimeError) as e:
                    clr = -np.inf
                    print(f"[bimanual] parallel block {[s_.name for s_ in blk[0] + blk[1]]}: {e}")
                if clr >= PAR_CLEAR:
                    run_block(blk, clr)
                    i = blk[2]
                    q = {x: arms[x].read_q() for x in ARMS}
                    ran = True
                    break
                print(f"[bimanual] parallel block {[s_.name for s_ in blk[0] + blk[1]]}: swept volumes "
                      f"{clr * 100:.1f} cm apart < {PAR_CLEAR * 100:.0f} -> " + ("the next block" if kb + 1 < len(blks)
                                                                     else "sequential"))
            if ran:
                continue
            if seg.kind == "vision" and seg.name == "r_look_meas":
                do_look(i, {x: arms[x].read_q() for x in ARMS})
                continue
            if seg.kind == "vision" and seg.name == "r_hand_meas":
                do_hand(i, {x: arms[x].read_q() for x in ARMS})
                continue
            if seg.kind == "vision" and seg.name == "gate_meas":
                # A3b: gate_step corrects at the gate pose (bounded) on a residual-only refusal; refreshes the worlds
                # and the reference the pour monitor follows; unroll + HALT otherwise
                gate_ok, grec, moved, Ws, rim_f = gate_step(a, bp, plan, arms, cams, tube, W, Ws, rim_f, moved, out,
                                                            log, capture.confirm, enabled, i)
                q = {x: arms[x].read_q() for x in ARMS}
                continue
            if seg.kind == "vision":
                if seg.name == "tube_cal":
                    frames = grab.stop() if grab is not None else []
                    grab = None
                    tube, _ = calibrate_tube(frames, spec, plan.info, sc.tube_d, o.grasp_below_top, out)
                    log["tube_cal"] = dict(ok=tube["ok"], why=tube["why"], n_frames=len(frames),
                                           mouth_cam=None if tube.get("mouth") is None else tube["mouth"].tolist(),
                                           axis_cam=None if tube.get("axis") is None else
                                           np.asarray(tube["axis"], float).tolist(),
                                           planned=tube["pred"]["mouth"].tolist() if "pred" in tube else None)
                    print(f"[bimanual] tube calibration ({len(frames)} frames): ok {tube['ok']} {tube['why']} mouth "
                          f"(camera) {np.round(np.asarray(tube.get('mouth') if tube.get('mouth') is not None else [np.nan] * 3) * 1000, 1).tolist()} mm, planned "
                          f"{np.round(tube['pred']['mouth'] * 1000, 1).tolist() if 'pred' in tube else '-'} mm")
                    if not tube["ok"] and not a.mouth_model:
                        raise Halt(f"tube calibration failed: {tube['why']} (images in {out}; --mouth-model uses the "
                                   f"planned mouth, rim-only correction)")
                    if tube["ok"] and not a.no_tube_comp:
                        # every later left waypoint re-targeted to the calibrated tube, then THE CPU verdict of all
                        # remaining segments from the measured q (nominal + in-hand worlds, both with that tube)
                        q = {x: arms[x].read_q() for x in ARMS}
                        hold_t = (f"the left holds the tube pretilted, the right the beaker beside it; nothing moves. "
                                  f"{hold_note(bp, plan, q)}")
                        t0 = time.time()
                        try:
                            plan, crep = compensate_tube(bp, plan, tube)
                        except PlanError as e:
                            log["tube_comp"] = dict(ok=False, why=str(e))
                            raise Halt(f"tube compensation: {e}. {hold_t}")
                        W = _rt_world(bp, plan, "nominal", None)
                        Ws = [W] + [set_tube(Wx, bp, *plan.info["tube_v6"]) for Wx in Ws[1:]]
                        # every remaining segment in the nominal world (calibrated tube); up to the measure also in
                        # the in-hand world (r_hand_meas: the held beaker where the right wrist saw it)
                        ok_c, bad_c, rows_c = post_correction_check(bp, plan, q, [], [W], i)
                        for Wx in Ws[1:]:
                            ok_h, bad_h, _ = hand_check(bp, plan, q, Wx, i)
                            ok_c, bad_c = ok_c and ok_h, bad_c + [f"{Wx.tag}: {x}" for x in bad_h]
                        if not ok_c and bad_c and all("drain" in x for x in bad_c):
                            # only the drain fails with the calibrated tube: another drain direction, else no drain
                            try:
                                plan, dre = redrain(bp, plan, W)
                            except PlanError as e:   # --drain-max-deg: the drain shake must run
                                log["tube_comp"] = dict(crep, ok=False, why=str(e)[:300])
                                raise Halt(f"tube compensation: no drain with the calibrated tube (--drain-max-deg): "
                                           f"{str(e)[:200]}. {hold_t}")
                            print(f"[bimanual] TUBE COMPENSATION: the drain failed with the calibrated tube "
                                  f"({bad_c[:2]}) -> " + (f"re-drained: {dre['tilt']:g} deg from mouth-down (az "
                                                          f"{dre['az']:g}, roll {dre['roll']:g})" if "tilt" in dre
                                                          else f"NO DRAIN this run ({dre.get('none', '')[:160]})"))
                            crep["redrain"] = dre
                            ok_c, bad_c, rows_c = post_correction_check(bp, plan, q, [], [W], i)
                            for Wx in Ws[1:]:
                                ok_h, bad_h, _ = hand_check(bp, plan, q, Wx, i)
                                ok_c, bad_c = ok_c and ok_h, bad_c + [f"{Wx.tag}: {x}" for x in bad_h]
                        crep.update(ok=ok_c, bad=bad_c[:8], rows=rows_c, t=time.time() - t0)
                        log["tube_comp"] = crep
                        print(f"[bimanual] TUBE COMPENSATION: calibrated axis {crep['axis_err_deg']:.1f} deg from the "
                              f"plan -> J6 {crep['j6_tilt_deg']:+.1f} (pretilt) / {crep['j6_measure_deg']:+.1f} (measure)"
                              f" / {crep['j6_pour_deg']:+.1f} (pour) deg, gate roll {crep['gate_roll_deg']:.1f} deg "
                              f"(planned {crep['gate_roll_planned_deg']:.1f}), return = the pickup reversed (lean "
                              f"{crep['pickup_lean_deg']:.1f} deg); CPU verdict of every remaining segment "
                              f"({crep['t']:.1f} s): " + ("PASS" if ok_c else "FAIL " + "; ".join(bad_c[:3])))
                        if not ok_c:
                            raise Halt(f"tube compensation: the re-targeted plan fails the CPU check ({bad_c[:3]}). "
                                       f"{hold_t}")
                    continue
                # measure + correct (C): the right arm is the only one commanded; from here on every segment is
                # checked in the nominal AND the measured world (post_correction_check already passed on them)
                moved, Ws, rim_f = correct_loop(a, bp, plan, arms, cams, tube, W, out, log, capture.confirm, enabled,
                                                moved, i_meas=i)
                q = {x: arms[x].read_q() for x in ARMS}
                continue
            lines = [f"SEGMENT {i + 1}/{len(plan.segs)} {seg.name} ({seg.arm} arm, {seg.phase}): {seg.desc}"]
            if seg.wps:
                o_ = o if PT.seg_speed(seg.name) is None else replace(o, vmax=PT.seg_speed(seg.name)[0],
                                                                       vlin=PT.seg_speed(seg.name)[1])
                lines.append(f"  {len(seg.wps)} waypoint(s), last {fmt(seg.wps[-1])} deg; "
                             + {"joint": f"vmax {o_.vmax} rad/s",
                                "tilt": f"J6 only at {seg.vtilt or PT.seg_vtilt(seg.name) or o.vtilt} rad/s",
                                "cart": f"TCP <= {o_.vlin * 100:.1f} cm/s"}[seg.kind]
                             + (f" in the hole, {PT.SPEED_CLASSES['carry'][1] * 100:.1f} cm/s out of it (Q3)"
                                if seg.arm == "left" and seg.name in PT.HOLE_SEGS and PT.SPEED_MODE == "classes"
                                else ""))
            lines.append(f"  the {OTHER[seg.arm]} arm is not commanded (holds). Soft stop: python -m "
                         f"ultra_lavira_piper.calib.estop / Ctrl-C")
            if not capture.confirm("\n".join(lines)):
                raise Halt(f"not confirmed at {seg.name}")
            if stop_requested():
                raise Halt(f"{STOP_FILE} present (raised during the {seg.name} prompt)")
            if not enabled[seg.arm]:
                enabled[seg.arm] = True        # set first: a failing enable still reports "motors on?"
                arms[seg.arm].enable()
                arms[seg.arm] = LogArm(arms[seg.arm], seg.arm)
            gr = grs[seg.arm]
            if seg.kind == "grip":
                lo_w, hi_w = TUBE_HOLD_W if seg.arm == "left" else beaker_hold_w(d_beaker)[1:]
                d_obj = sc.tube_d if seg.arm == "left" else d_beaker
                if seg.grip == 0:
                    gi = {}
                    if seg.arm == "left":   # the tube: lag contact, floor below the tube (tube_close_floor)
                        w, wc = PT.grip_close_slow(gr, d_obj, a.grip_squeeze, w_floor=tube_close_floor(d_obj), info=gi)
                    else:                   # the beaker: lag OR stall contact, squeeze limit, hard floor
                        w, wc = PT.grip_close_slow(gr, d_obj, a.grip_squeeze, w_floor=beaker_hold_w(d_obj)[0],
                                                   w_stop=d_obj - a.beaker_squeeze_max, stall=True, info=gi)
                    print(f"[bimanual] {seg.name}: slow close, contact {'-' if wc is None else f'{wc * 1000:.1f}'} "
                          f"mm ({gi.get('why')}, last command {gi.get('final_cmd', np.nan) * 1000:.1f} mm) -> measured "
                          f"{'-' if w is None else f'{w * 1000:.1f}'} mm")
                    log[f"{seg.arm}_contact_w"] = wc
                    log[f"{seg.arm}_close"] = dict(why=gi.get("why"), final_cmd=gi.get("final_cmd"), measured=w,
                                                   hard_floor=gi.get("hard_floor"), window=[lo_w, hi_w],
                                                   trace=[[c_, m_] for c_, m_ in gi.get("trace", [])])
                    if seg.arm == "right":   # the beaker: window AND a close that never touched it is refused
                        hold_ok, hold_why = beaker_holding(w, gi.get("why"), d_obj)
                        log["right_close"]["holding"] = dict(ok=hold_ok, why=hold_why)
                        if not hold_ok:
                            raise Halt(f"right: NOT HOLDING the beaker ({hold_why}; body {d_obj * 1000:.1f} mm, window "
                                       f"{lo_w * 1000:.1f}..{hi_w * 1000:.1f} mm): nothing lifted")
                    elif w is None or not lo_w <= w <= hi_w:
                        raise Halt(f"{seg.arm}: NOT HOLDING (width {w}; expected {lo_w * 1000:.0f}.."
                                   f"{hi_w * 1000:.0f} mm)")
                    elif gi.get("why") not in TUBE_CONTACT_WHY:
                        # pol_r1 pour 2 (2026-10-26): an off-centre grasp (fingers on a chord) closed to the floor
                        # without a contact, passed the width window, and was only caught by the tube calibration
                        raise Halt(f"{seg.arm}: the close never touched the tube ({gi.get('why')}, measured "
                                   f"{w * 1000:.1f} mm): off-centre / missing tube, nothing lifted")
                else:
                    open_check(seg, i, {x: arms[x].read_q() for x in ARMS})
                    w = grip_open_slow(gr, seg.grip)
                    print(f"[bimanual] {seg.name}: slow open -> measured {'-' if w is None else f'{w * 1000:.1f}'} mm")
                    if w is None or w < PT.open_min_w(seg.grip):
                        raise Halt(f"{seg.arm}: gripper did not open (width {w})")
                continue
            q = {x: arms[x].read_q() for x in ARMS}
            if seg.replan:
                try:
                    seg = replace(seg, wps=replan_right(bp, plan, seg, q["right"], place_dz_of(Ws)))
                except PlanError as e:
                    raise Halt(f"{seg.name}: no re-plan from the measured pose: {e}. {hold_note(bp, plan, q)}")
            t_c = time.time()   # nominal (+ measured after C): every world must pass (r5 1a: split over the pool)
            qs, bad = seg_path_pool(bp, plan, seg, q, Ws, grip)
            log.setdefault("t_check", []).append((seg.name, len(qs), round(time.time() - t_c, 3)))
            if bad:
                raise Halt(f"{seg.name}: measured-start path fails the checks: {bad}"
                           + (f". {hold_note(bp, plan, q)}" if seg.phase in ("C", "L2", "R2") else ""))
            if seg.name == "pretilt":
                grab = FrameGrab(cams["cam_left_wrist"]).start()     # the roll = moving background for the tube
            if seg.name == "pour":
                if not gate_ok:
                    raise Halt("pour without a passed POUR GATE (internal)")
                mon = PourMonitor(bp, plan, cams, arms, log["gate"].get("ref_mon") or rim_f, gate_mouth(bp, plan, tube),
                                  q["right"]).start()
                try:
                    reached = stream_monitored(arms["left"], qs, "pour", mon)
                    t_end = time.time() + seg.hold_s
                    while reached and time.time() < t_end and mon.abort is None:
                        if stop_requested():
                            raise Halt(f"{STOP_FILE} present during the hold")
                        time.sleep(0.05)
                finally:
                    mlog = mon.stop()
                    rate = (len(mlog) - 1) / max(1e-6, mlog[-1]["t"] - mlog[0]["t"]) if len(mlog) > 1 else 0.0
                    log["monitor"] = dict(abort=mon.abort, n=len(mlog), rate_hz=rate, ticks=mlog[-60:],
                                          j6_stop=float(arms["left"].read_q()[5]),
                                          j6_gate=float(plan.info["q_gate"][5]))
                print(f"[bimanual] pour monitor: {len(mlog)} checks ({log['monitor']['rate_hz']:.1f} Hz), "
                      f"{'ABORT: ' + mon.abort if mon.abort else 'both views confirmed the alignment'}")
                if mon.abort is not None:
                    q = {x: arms[x].read_q() for x in ARMS}
                    qs_u, bad_u = unroll_path(bp, plan, q, Ws)
                    if bad_u:
                        raise Halt(f"pour monitor: {mon.abort}; the unroll path FAILS the checks ({bad_u[:2]}): holding "
                                   f"(CHECK FLOW). {hold_note(bp, plan, q)}")
                    print(f"[bimanual] pour monitor: {mon.abort} -> roll stopped, unrolling to the measure pose (no "
                          f"flow) NOW (CPU-checked, J6 only)")
                    stream_path(arms["left"], qs_u, "unroll")
                    q = {x: arms[x].read_q() for x in ARMS}
                    raise Halt(f"pour monitor: {mon.abort}; unrolled. {hold_note(bp, plan, q)}. Numbers: {out}/run.json")
                log["segments"].append((seg.name, seg.arm, arms[seg.arm].read_q().tolist()))
                print(f"[bimanual] {seg.name} done: {seg.arm} q {fmt(arms[seg.arm].read_q(), 2)} deg"
                      f"{q_end_err(seg, seg.arm)}")
                continue
            if qs:
                stream_path(arms[seg.arm], qs, seg.arm, ramp_s=PT.seg_ramp(seg.name))
            if seg.hold_s:
                t_end = time.time() + seg.hold_s
                while time.time() < t_end:
                    if stop_requested():
                        raise Halt(f"{STOP_FILE} present during the hold")
                    time.sleep(0.05)
            if seg.name in ("lift", "r_lift", "r_carry", "r_carry_back"):
                lo_w, hi_w = TUBE_HOLD_W if seg.arm == "left" else beaker_hold_w(d_beaker)[1:]
                wl = gr.read_width()
                if wl is None or not lo_w <= wl <= hi_w:
                    raise Halt(f"{seg.arm}: object lost during {seg.name} (width {wl})")
            log["segments"].append((seg.name, seg.arm, arms[seg.arm].read_q().tolist()))
            print(f"[bimanual] {seg.name} done: {seg.arm} q {fmt(arms[seg.arm].read_q(), 2)} deg"
                  f"{q_end_err(seg, seg.arm)}")
        if plan.info.get("end_held"):
            q = {x: arms[x].read_q() for x in ARMS}
            left_at = "parked" if plan.info.get("end_left", "park") == "park" else "above the returned tube (up_pre)"
            st = save_held(a.save_held or os.path.join(out, "held_state.json"), held, plan, sc, o, q, log, Ws,
                           grs["right"].read_width(), poured=rs is None or not rs["backout"])
            if held is not None and os.path.exists(a.held_state + ".inprogress"):
                os.remove(a.held_state + ".inprogress")   # this step's input, superseded by the new state
            if (held is not None and a.held_state.endswith(".inprogress") and os.path.exists(a.held_state)
                    and os.path.abspath(a.held_state) != os.path.abspath(st["path"])):
                os.remove(a.held_state)   # r5 A4.5: a resumed held step's input (.inprogress), else left stale
            print(f"[bimanual] POUR_BIMANUAL_DONE (left {left_at}, the RIGHT HOLDS the beaker at H, right Pika "
                  f"{st['right_w'] * 1000:.1f} mm; state {st['path']}: tubes {st['tubes']})")
            return 0
        print("[bimanual] POUR_BIMANUAL_DONE (both arms parked, enabled, holding)")
        return 0
    except StopRequested as e:
        png_flush()   # r5 6: the images the message points to are on disk first
        print(f"[bimanual] STOPPED by the stop file: {e}")
    except KeyboardInterrupt as e:
        png_flush()
        print(f"[bimanual] INTERRUPTED ({e})")
    except Halt as e:
        png_flush()
        print(f"[bimanual] HALT: {e}")
    except RuntimeError as e:
        png_flush()
        print(f"[bimanual] MOVE REFUSED / NOT REACHED: {e}")
    except Exception as e:   # noqa: BLE001 - serial / camera / value errors: still report the hold state
        png_flush()
        print(f"[bimanual] ERROR {type(e).__name__}: {e}")
        traceback.print_exc(file=sys.stdout)
    finally:
        png_flush(stop=True)
        print(f"[bimanual] run-time pool: {POOL_STATS['calls']} map(s), {POOL_STATS['tasks']} task(s), pickling "
              f"{POOL_STATS['t_pickle']:.2f} s, {POOL_STATS['bytes'] / 1e6:.1f} MB sent, waited "
              f"{POOL_STATS['t_wait']:.1f} s" + (f"; serial fallbacks {SEG_POOL_FALLBACK[:4]}" if SEG_POOL_FALLBACK
                                                 else ""))
        log["pool"] = dict(POOL_STATS, fallback=list(SEG_POOL_FALLBACK))
        stop_pool()   # the run-time workers (they never held a port / camera)
        if grab is not None:
            grab.stop()
        for gr in grs.values():
            gr.close()
        if vid is not None:
            vid.stop()
        try:
            with open(os.path.join(out, "run.json"), "w") as fh:
                json.dump(log, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
        except Exception:   # noqa: BLE001
            pass
    for arm in ARMS:
        try:
            print(f"[bimanual] the {arm} arm HOLDS its last target (motors {'on' if enabled[arm] else 'never enabled'}),"
                  f" now {fmt(arms[arm].read_q(), 2)} deg; gripper keeps its last command")
        except Exception as e:   # noqa: BLE001
            print(f"[bimanual] {arm} arm state unreadable ({type(e).__name__}: {e})")
    print(f"[bimanual] inspect; continue by hand with calib.hw_arm goto (estop --clear first if the stop file was "
          f"used). Images / numbers: {out}")
    return 1


def pour_mouth(bp, plan, tube):
    """(mouth, axis) in the world at the planned pour pose q_pour: the calibrated tube (rigid in the left wrist camera)
    through FK(q_pour) @ hand-eye; without a calibration (--mouth-model) the planned tube"""
    spec, inf, sc, o = bp.spec, plan.info, bp.sc, bp.o
    if tube is not None and tube.get("mouth") is not None and tube.get("ok"):
        mouth_cam, axis_cam = np.asarray(tube["mouth"], float), np.asarray(tube["axis"], float)
    else:
        pred = V.tube_pred(tcp_in_cam(spec, "left"), inf["u_local"], o.grasp_below_top, sc.tube_d)
        mouth_cam, axis_cam = pred["mouth"], pred["u"]
    Tp = cam_T(spec, bp.chain, "left", inf["q_pour"])
    return Tp[:3, :3] @ mouth_cam + Tp[:3, 3], Tp[:3, :3] @ axis_cam


def gate_mouth(bp, plan, tube):
    return pour_mouth(bp, plan, tube)[0]


def mouth_view_right(gray, bp, plan, q, tube):
    """REPORT ONLY (no pass criterion): the calibrated tube end in the RIGHT wrist image at q. The glass tube does not
    come out of one frame reliably (pour_vision: 4/186 single-frame fits in the left wrist), so the right view's
    contribution to the gate is its rim (self-consistency in the right-TCP frame + the left / right sanity bound); this only scores how well the predicted
    mouth ellipse + silhouette lines sit on image edges (mean chamfer px) for the predicted tube and for the tube
    shifted 2-8 mm in the camera's image plane (best shift reported) and draws them"""
    spec = bp.spec
    T = cam_T(spec, bp.chain, "left", q["left"])
    if tube is not None and tube.get("ok") and tube.get("mouth") is not None:
        m_c, u_c = np.asarray(tube["mouth"], float), np.asarray(tube["axis"], float)
    else:
        pred = V.tube_pred(tcp_in_cam(spec, "left"), plan.info["u_local"], bp.o.grasp_below_top, bp.sc.tube_d)
        m_c, u_c = pred["mouth"], pred["u"]
    mouth, u = T[:3, :3] @ m_c + T[:3, 3], T[:3, :3] @ u_c
    Tr = cam_T(spec, bp.chain, "right", q["right"])
    K = V.K_of(V_SIM_F["cam_right_wrist"])
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    e1 = e1 / max(np.linalg.norm(e1), 1e-9)
    e2 = np.cross(u, e1)
    rt = bp.sc.tube_d / 2
    ph = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    dt, _ = V.edge_dt(gray)

    def score(off):
        ring = mouth + off + rt * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
        side = [mouth + off - t * u + sg * rt * e1 for t in np.linspace(0.005, 0.05, 10) for sg in (-1, 1)]
        uv, z = V.project(Tr, K, np.r_[ring, np.asarray(side)])
        ok = V.in_image(uv) & (z > 0.03)
        if ok.mean() < 0.5:
            return np.inf, uv
        return float(np.minimum(V._bilinear(dt, uv[ok]), V.TRUNC).mean()), uv
    s0, uv0 = score(np.zeros(3))
    ex, ey = Tr[:3, 0], Tr[:3, 1]
    best = (s0, 0.0, np.zeros(3))
    for mag in (0.002, 0.004, 0.006, 0.008):
        for k in range(8):
            off = mag * (np.cos(k * np.pi / 4) * ex + np.sin(k * np.pi / 4) * ey)
            sc_, _ = score(off)
            if sc_ < best[0]:
                best = (sc_, mag, off)
    uvm, zm = V.project(Tr, K, mouth[None])
    return dict(score=s0, best_score=best[0], best_shift_mm=best[1] * 1000, in_view=bool(V.in_image(uvm)[0] and zm[0] > 0),
                uv_mouth=uvm[0].tolist(), uv=uv0)


def gate_kw(a):
    """the pour gate's left-rim bounds: the defaults, or a user decision (--gate-res-mm / --gate-agree-mm /
    --gate-scatter-mm, capped: GATE_RES_CAP = the roll monitor's MON_RES_MAX, the rest GATE_AGREE_CAP / GATE_SCATTER_CAP)"""
    res, agree, scat = a.gate_res_mm / 1000, a.gate_agree_mm / 1000, a.gate_scatter_mm / 1000
    if res > GATE_RES_CAP + 1e-9 or agree > GATE_AGREE_CAP + 1e-9 or scat > GATE_SCATTER_CAP + 1e-9:
        raise SystemExit(f"[bimanual] --gate-res-mm / --gate-agree-mm / --gate-scatter-mm above their caps "
                         f"{GATE_RES_CAP * 1000:g} / {GATE_AGREE_CAP * 1000:g} / {GATE_SCATTER_CAP * 1000:g} mm")
    return dict(res_max=res, rim_kw=dict(outlier=agree, scatter_max=scat))


def gate_check(bp, plan, q, cams, tube, rim_f, out, lr_max=LR_AGREE_MAX, gate_kw=None, tag="gate"):
    """POUR GATE at run time (left at the gate angle, no flow): N_MEAS frames of both wrists -> gate_eval; images,
    overlays (<tag>_overlay.png left, <tag>_R_overlay.png right incl. the report-only predicted mouth) and <tag>.json
    (tag: 'gate', the A3b re-gates 'gate_retry<n>'). Returns (ok, record)"""
    import cv2
    (cl, gl), (cr, gr) = grab_lr(cams, N_MEAS)   # r5 6: both wrists at once
    mouth_w = gate_mouth(bp, plan, tube)
    ok, rec, mL, mR = gate_eval(bp, plan, q, gl, gr, mouth_w, rim_f,
                                lambda rim: measured_world(bp, plan, rim, q["right"], tube)[0], lr_max=lr_max,
                                **(gate_kw or {}))
    rim_l = rim_f["left"] if isinstance(rim_f, dict) else rim_f
    try:
        mv = mouth_view_right(gr[0], bp, plan, q, tube)
        rec["mouth_right_report"] = {k: v for k, v in mv.items() if k != "uv"}
    except Exception as e:   # noqa: BLE001 - report only
        mv, rec["mouth_right_report"] = None, f"unavailable ({type(e).__name__}: {e})"
    rec["tag"] = tag
    extra = dict(gate=rec, q_left=q["left"].tolist(), q_right=q["right"].tolist())
    save_measure(out, tag, {"left": cl[0], "right": cr[0]}, gl[0], mL, cam_T(bp.spec, bp.chain, "left", q["left"]),
                 mouth_w, rim_l, extra=extra, r=bp.sc.beaker_d / 2)
    ovR = save_measure(out, tag + "_R", {}, gr[0], mR, cam_T(bp.spec, bp.chain, "right", q["right"]), mouth_w,
                       np.asarray(rec["prior_right"], float), extra=extra, r=bp.sc.beaker_d / 2)
    if mv is not None:
        try:   # the overlay as save_measure drew it (r5 6: its file may still be queued) + the predicted mouth
            im = ovR.copy()
            for u_, v_ in np.asarray(mv["uv"]):
                if 0 <= u_ < V.W and 0 <= v_ < V.H:
                    cv2.circle(im, (int(u_), int(v_)), 1, (255, 0, 255), -1)
            png_write(os.path.join(out, tag + "_R_overlay.png"), im)
        except Exception:   # noqa: BLE001 - report only
            pass
    # A7: the right view is report only here AND in the roll monitor (PourMonitor: only the left view stops the roll)
    print(f"[bimanual] POUR GATE{'' if tag == 'gate' else ' (' + tag + ')'}: left rim "
          f"{np.round(np.asarray(rec['left']) * 1000, 1).tolist() if rec['left'] else '-'}"
          f" | right rim {np.round(np.asarray(rec['right']) * 1000, 1).tolist() if rec['right'] else '-'} mm | "
          f"{zpin_note(rec['left_fit'])} | residual "
          f"left {rec.get('res_left', np.nan) * 1000:.1f} mm (<= {rec.get('res_max', GATE_RES_MAX) * 1000:g}; right "
          f"{rec.get('res_right', np.nan) * 1000:.1f} report only) | right rim moved "
          f"{rec.get('right_self', np.nan) * 1000:.1f} mm in the right-TCP frame (report only > "
          f"{RSELF_GATE_MAX * 1000:.0f}; the roll monitor logs it, only its left view stops the roll) | "
          f"left / right {rec.get('agree', np.nan) * 1000:.1f} mm apart (sanity <= {lr_max * 1000:.0f}) | flow point "
          f"{(rec.get('flow_xy') or np.nan) * 1000:.1f} mm from the rim centre | mouth in the right view (report only): "
          f"{rec['mouth_right_report'] if isinstance(rec['mouth_right_report'], str) else 'chamfer %.2f px, best shift %.0f mm' % (rec['mouth_right_report']['score'], rec['mouth_right_report']['best_shift_mm'])}"
          f" -> {'PASS' if ok else 'REFUSED: ' + '; '.join(rec['why'])}")
    return ok, rec


def correct_loop(a, bp, plan, arms, cams, tube, W, out, log, confirm, enabled, moved, i_meas=None, tag0=""):
    """C: measure -> (move the beaker with the RIGHT arm -> re-measure) x <= CORR_ITERS. Decision A (2026-10-21): no
    planning-time envelope; each move (beaker translated by the measured offset, <= CORR_MAX in total) is executed
    only after post_correction_check passed on it AND on every segment after it from the corrected pose, in the
    nominal and the measured world; the pour starts only after the check passed on the final measured pose (also when
    no move was needed). Each measurement: BOTH wrists. Decision A: the LEFT rim drives the correction, the measured
    world and the collision checks (the in-hand offset along the view from the view consistent with the mouth; the
    right one reported, the biased pair never averaged); the RIGHT rim must be fitted, its right-TCP-frame position
    must not move between the iterations by more than RSELF_GATE_MAX (a slip during the correction move), |left -
    right| (xy) <= --lr-agree-mm (sanity) else HALT. Returns (cumulative move, the worlds for the remaining segments,
    rim_ref of the final measurement: left rim, right rim, right rim in the right-TCP frame). Raises Halt on any
    refusal (images + numbers saved first; hold_note: tube pretilted with its mouth above the bottom, beaker held).
    i_meas: the plan index the check starts after (the measure; A3b: the gate_meas, the left at the gate angle);
    tag0: the file / segment prefix of an A3b gate correction ('gate<n>_': gate1_measure0.json, gate1_correct1)"""
    from ultra_lavira_piper.calib.hw_arm import LogArm
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    spec, chain, inf, sc, o = bp.spec, bp.chain, plan.info, bp.sc, bp.o
    if i_meas is None:
        i_meas = next(i for i, s_ in enumerate(plan.segs) if s_.name == "measure")
    mouth_w, axis_w = pour_mouth(bp, plan, tube)
    mask = None
    R = tool_R(inf["psi_recv"], inf["beaker_pitch"])
    lr_max = float(getattr(a, "lr_agree_mm", LR_AGREE_MAX * 1000)) / 1000
    corr_max = float(getattr(a, "corr_max_mm", None) or CORR_MAX * 1000) / 1000
    rtcp0 = None   # the right rim in the right-TCP frame at the first measurement (slip check over the iterations)

    def verify(it, q, path, Ws, what):
        """post_correction_check + its record (post_check<it>.json); Halt if it fails"""
        t0 = time.time()
        ok, bad, rows = post_correction_check(bp, plan, q, path, Ws, i_meas)
        if not ok and bad and all("drain" in x for x in bad):
            # only the drain fails from the corrected pose (e55: pika_pika 2.36 < 2.5 cm after a 6 mm move): another
            # drain direction checked in EVERY world from the corrected right q (redrain: the planned one less vertical
            # first), else this run goes on WITHOUT the drain. plan.segs is replaced in place (the caller's loop
            # reads plan.segs live)
            qr = np.asarray(path[-1] if len(path) else q["right"], float)
            if "tube_v6" in plan.info:
                try:
                    p2, dre = redrain(bp, plan, Ws, q_right=qr, why=f"corrected pose at {what}")
                except PlanError as e:   # --drain-max-deg: no drain is not allowed -> the failed check stands (Halt)
                    p2, dre = plan, None
                    bad = bad + [f"re-drain (--drain-max-deg): {str(e)[:200]}"]
            elif DRAIN_REQUIRED is not None:
                p2, dre = plan, None
                bad = bad + ["--drain-max-deg: no calibrated tube to re-drain"]
            else:
                p2 = BPlan(plan.start, [s_ for s_ in plan.segs if s_.name not in ("drain", "drain_shake", "undrain")],
                           plan.info)
                dre = dict(none=f"corrected pose at {what}: no calibrated tube")
            if dre is not None:
                plan.segs[:] = p2.segs
                plan.info["drain_choice"] = dre
                print(f"[bimanual] {what}: only the drain fails the check ({bad[:2]}) -> "
                      + (f"re-drained: {dre['tilt']:g} deg from mouth-down (az {dre['az']:g}, roll {dre['roll']:g})"
                         if "tilt" in dre else f"NO DRAIN this run ({dre.get('none', '')[:160]})") + "; re-checking")
                log.setdefault("redrain", []).append(dict(what=what, bad=bad[:4], drain=dre))
                ok, bad, rows = post_correction_check(bp, plan, q, path, Ws, i_meas)
        rec = dict(it=it, what=what, ok=ok, bad=bad, rows=rows, t=time.time() - t0, worlds=[w.tag for w in Ws],
                   b_off_local=Ws[-1].b_off_local.tolist(), place_dz=Ws[-1].place_dz, at=tag0 or "measure",
                   i_from=i_meas + 1)
        log.setdefault("post_check", []).append(rec)
        try:
            with open(os.path.join(out, f"{tag0}post_check{it}.json"), "w") as fh:
                json.dump(rec, fh, indent=1, default=float)
        except OSError:
            pass
        print(f"[bimanual] CPU check of {what} + every segment after it from that pose ({', '.join(rec['worlds'])} "
              f"world, {time.time() - t0:.1f} s): {'PASS' if ok else 'FAIL'}"
              + ("" if ok else " -> " + "; ".join(bad[:4])))
        if not ok:
            raise Halt(f"{what} refused by the CPU check: {bad[:3]}. {hold_note(bp, plan, q)}. Images / numbers in "
                       f"{out}")

    for it in range(CORR_ITERS + 1):
        if stop_requested():
            raise Halt(f"{STOP_FILE} present before the measurement")
        q = {x: arms[x].read_q() for x in ARMS}
        c, b, _ = W.beaker_pose(q["right"])
        prior = c + sc.beaker_h * b
        (cols, grays), (rcols, rgrays) = grab_lr(cams, N_MEAS)   # r5 6: both wrists at once
        # the RIGHT wrist sees the held rim ~10 cm in front of it (rigid in that camera): the in-hand offset directly.
        # Fitted FIRST (A3a): its rim height pins the left fit
        ref_t = (log.get("inhand") or {}).get("right_tcp")
        if ref_t is not None:   # around the rim the right wrist measured after the lift (RIGHT_REF_SPAN)
            rmeas = measure_rim_cam(rgrays, spec, chain, "right", q["right"], rim_from_tcp(bp, q["right"], ref_t),
                                    sc.beaker_d / 2, dz_max=INHAND_DZ, zband=INHAND_DZ, starts=RIGHT_STARTS,
                                    prior_max=RIGHT_REF_SPAN, span=RIGHT_REF_SPAN, **RIGHT_SANITY)
        else:
            rmeas = measure_rim_cam(rgrays, spec, chain, "right", q["right"], prior, sc.beaker_d / 2, dz_max=INHAND_DZ,
                                    zband=INHAND_DZ, starts=RIGHT_STARTS)
        # the LEFT fit window around where the left camera expects the rim: the held rim moved by -receive bias (the
        # landing point, World.lshift; no bias: the held rim)
        # pre-correction measure: a partly visible rim (>= 70 %, tighter fit) is accepted (V.RIM_PARTIAL; e17 HALTed at
        # 75 % with a tight fit and a reachable 10-11 mm correction); the pour gate keeps the full 0.9 rule.
        # A3a: also pinned to the right rim height (no right rim: the free fit only; the run halts on it below)
        meas, zp = measure_rim_left(grays, spec, chain, q["left"], prior + getattr(W, "lshift", np.zeros(3)),
                                    rmeas["xyz"][2] if rmeas["ok"] else None, mask, r=sc.beaker_d / 2,
                                    partial=V.RIM_PARTIAL)
        tag = f"{tag0}measure{it}"
        both = meas["ok"] and rmeas["ok"]
        agree, why_lr = lr_sanity(meas["xyz"], rmeas["xyz"], lr_max) if both else (None, None)
        rtcp = rim_in_tcp(bp, q["right"], rmeas["xyz"]) if rmeas["ok"] else None
        rslip = None if rtcp is None or rtcp0 is None else float(np.linalg.norm(rtcp - rtcp0))
        cr = crL = correction(meas["xyz"], mouth_w, axis_w, sc.tube_d) if meas["ok"] else None
        Rr = W.fk("right", q["right"])[0][:3, :3]
        inhand = {k_: None if m_["xyz"] is None else dict(world=(m_["xyz"] - prior).tolist(),
                                                        tcp=(Rr.T @ (m_["xyz"] - prior)).tolist())
                  for k_, m_ in (("left", meas), ("right", rmeas))}
        Tc = cam_T(spec, chain, "left", q["left"])
        ext = dict(q_left=q["left"].tolist(), q_right=q["right"].tolist(), moved=np.asarray(moved).tolist(),
                   rim_r=sc.beaker_d / 2, left=None if meas["xyz"] is None else meas["xyz"].tolist(),
                   right=None if rmeas["xyz"] is None else rmeas["xyz"].tolist(), agree=agree, lr_max=lr_max,
                   right_tcp=None if rtcp is None else rtcp.tolist(), right_moved=rslip, in_hand=inhand,
                   drives="left (decision A)", left_fit=zp, at=tag0 or "measure",
                   correction=None if cr is None else dict(e=cr["e"].tolist(), dist=cr["dist"], lip=cr["lip"]))
        save_measure(out, tag, {"left": cols[0], "right": rcols[0]}, grays[0], meas, Tc, mouth_w, prior, extra=ext,
                     r=sc.beaker_d / 2)
        save_measure(out, tag + "_R", {}, rgrays[0], rmeas, cam_T(spec, chain, "right", q["right"]), mouth_w, prior,
                     extra=ext, r=sc.beaker_d / 2)
        # step: the move this measurement led to (set after it ran; None = none): load_resume counts executed moves
        log.setdefault("correction", []).append(dict(it=it, ok=both, rim=None if meas["xyz"] is None else
                                                     meas["xyz"].tolist(), rim_right=ext["right"], agree=agree,
                                                     right_tcp=ext["right_tcp"], right_moved=rslip,
                                                     corr=None if cr is None else dict(e=cr["e"].tolist(), lip=cr["lip"]),
                                                     at=tag0 or "measure", step=None,
                                                     left_fit={k_: zp[k_] for k_ in ("fit", "z_pin", "why")}))
        print(f"[bimanual] {tag}: LEFT wrist rim {np.round(meas['xyz'] * 1000, 1).tolist() if meas['ok'] else 'refused'}"
              f" ({zpin_note(zp)})"
              f" | RIGHT wrist rim {np.round(rmeas['xyz'] * 1000, 1).tolist() if rmeas['ok'] else 'refused'} mm"
              + (f" | in-hand offset (world, from the model) left {np.round(np.asarray(inhand['left']['world']) * 1000, 1).tolist()} "
                 f"right {np.round(np.asarray(inhand['right']['world']) * 1000, 1).tolist()} mm (right TCP frame "
                 f"{np.round(np.asarray(inhand['right']['tcp']) * 1000, 1).tolist()}) | left / right {agree * 1000:.1f} mm "
                 f"apart (xy; sanity <= {lr_max * 1000:.0f}, the left drives)"
                 + (f" | right rim moved {rslip * 1000:.1f} mm in the right-TCP frame since measure0" if rslip is not None
                    else "") if both else ""))
        if not meas["ok"]:
            raise Halt(f"left-wrist rim measurement refused: {meas['reasons']}. {hold_note(bp, plan, q)}. Images in "
                       f"{out}")
        if not rmeas["ok"] and crL["dist"] > corr_max:   # the left alone already exceeds the bound: say so first
            raise Halt(f"offset {crL['dist'] * 1000:.1f} mm > {corr_max * 1000:.0f} mm from the left wrist alone (the "
                       f"right-wrist rim refused: {rmeas['reasons'][:1]}): not a small correction. "
                       f"{hold_note(bp, plan, q)}. Images in {out}")
        if not rmeas["ok"]:
            raise Halt(f"right-wrist rim measurement refused: {rmeas['reasons']}. {hold_note(bp, plan, q)}. Images in "
                       f"{out} ({tag}_R_overlay.png)")
        if why_lr:
            raise Halt(f"the two wrist cameras disagree beyond the sanity bound: left rim "
                       f"{np.round(meas['xyz'] * 1000, 1).tolist()}, right rim {np.round(rmeas['xyz'] * 1000, 1).tolist()}"
                       f" mm: {why_lr} (compare {tag}_overlay.png / {tag}_R_overlay.png). {hold_note(bp, plan, q)}")
        if rslip is not None and rslip > RSELF_GATE_MAX:   # logged only (RIGHT_SANITY): the left rim drives
            print(f"[bimanual] {tag}: note: the right-wrist rim moved {rslip * 1000:.1f} mm in the right-TCP frame since "
                  f"measure0 (> {RSELF_GATE_MAX * 1000:.0f} mm; report only, the left drives)")
        if rtcp0 is None:
            rtcp0 = rtcp
        # decision A: the measured world (in-hand offset for the collision checks) from the LEFT rim
        Wm, minfo = measured_world(bp, plan, meas["xyz"], q["right"], tube)
        Ws = [W, Wm]
        ref = rim_ref(bp, q["right"], meas["xyz"], rmeas["xyz"])
        print(f"[bimanual] {tag}: left rim {np.round(meas['xyz'] * 1000, 1).tolist()} mm drives (sd left "
              f"{np.round(meas['sd'] * 1000, 2).tolist()} / right {np.round(rmeas['sd'] * 1000, 2).tolist()}; "
              f"{np.linalg.norm(minfo['b_off']) * 1000:.1f} mm from the modelled rim), mouth at the pour "
              f"{np.round(mouth_w * 1000, 1).tolist()} mm -> offset {np.round(cr['e'] * 1000, 1).tolist()} mm "
              f"|{cr['dist'] * 1000:.1f}|, lowest lip {cr['lip'] * 1000:.0f} mm above the rim")
        if not LIP_RANGE[0] <= cr["lip"] <= LIP_RANGE[1]:
            raise Halt(f"lowest lip {cr['lip'] * 1000:.0f} mm above the measured rim outside "
                       f"{[x * 1000 for x in LIP_RANGE]} mm. {hold_note(bp, plan, q)}. Images in {out}")
        if it > 0 and cr["dist"] <= CORR_RES_OK:
            print(f"[bimanual] residual {cr['dist'] * 1000:.1f} mm <= {CORR_RES_OK * 1000:.0f} mm")
            verify(it, q, [], Ws, f"the corrected pose (residual {cr['dist'] * 1000:.1f} mm)")
            return moved, Ws, ref
        if it == CORR_ITERS:
            raise Halt(f"residual {cr['dist'] * 1000:.1f} mm > {CORR_RES_OK * 1000:.0f} mm after {CORR_ITERS} moves. "
                       f"{hold_note(bp, plan, q)}. Images in {out}")
        step, verdict = correction_step(cr["e"], moved, corr_max)
        if step is None:
            raise Halt(f"{verdict.removeprefix('HALT: ')}. {hold_note(bp, plan, q)}. Images in {out}")
        if verdict == "no move":
            print(f"[bimanual] offset {cr['dist'] * 1000:.1f} mm <= {CORR_MIN * 1000:.0f} mm: no move")
            verify(it, q, [], Ws, "the measured pose (no move)")
            return moved, Ws, ref
        # the move: right arm only, Cartesian xy, fixed orientation, from the measured q of both arms
        T, tcp = bp.pl_R.g.tcp_R(q["right"])
        try:
            G1 = tcp + np.r_[step, 0.0]
            path = fk_path_check(bp, "right", bp.pl_R.cart(q["right"], tcp, G1, R, "correct"), *t_cart(tcp, G1, R),
                                 "correct")
        except PlanError as e:
            raise Halt(f"no correction path for {np.round(step * 1000, 1).tolist()} mm: {e}. {hold_note(bp, plan, q)}")
        desc = f"right: move the beaker {np.round(step * 1000, 1).tolist()} mm (Cartesian, <= {o.vlin * 100:.1f} cm/s)"
        verify(it, q, path, Ws, f"correction move {it + 1} ({np.round(step * 1000, 1).tolist()} mm)")
        seg = BSeg("correct", "cart", path, "held", False, arm="right", beaker="held", near=True, phase="C", desc=desc,
                   dry_min=corr_dry_min(plan, i_meas))
        qs, _ = seg_path(bp, plan, seg, q, W, {"left": "closed", "right": "beaker"})
        if not confirm(f"SEGMENT correct{it + 1} (right arm, C{f', {tag0[:-1]}: at the POUR GATE angle, no flow' if tag0 else ''}"
                       f"): {seg.desc}; CPU-checked with every following "
                       f"segment; then re-measure. The left arm is not commanded. Soft stop: python -m "
                       f"ultra_lavira_piper.calib.estop / Ctrl-C"):
            raise Halt(f"correction move not confirmed. {hold_note(bp, plan, q)}")
        if stop_requested():
            raise Halt(f"{STOP_FILE} present (raised during the correction prompt)")
        if not enabled["right"]:
            enabled["right"] = True
            arms["right"].enable()
            arms["right"] = LogArm(arms["right"], "right")
        stream_path(arms["right"], qs, "right")
        log["segments"].append((f"{tag0}correct{it + 1}", "right", arms["right"].read_q().tolist()))   # (resume_match)
        log["correction"][-1]["step"] = np.asarray(step, float).tolist()
        moved = np.asarray(moved, float) + step
    raise Halt("correction loop ended without a verdict (internal)")


def gate_res_only(grec):
    """the gate refused ONLY on the left residual (A3b correction / the fallback); any other reason halts"""
    return bool(grec.get("why")) and grec.get("res_left") is not None and all(
        w.startswith("left residual") for w in grec["why"])


def gate_step(a, bp, plan, arms, cams, tube, W, Ws, rim_f, moved, out, log, confirm, enabled, i_gate):
    """THE POUR GATE at plan index i_gate (gate_meas: the left at the gate angle, no flow): gate_check; refused ONLY
    on the left residual (and the residual within what is left of the CORR_MAX bound) -> A3b: correct_loop at the
    gate pose (i_meas = i_gate: the move + every segment after the gate checked in every world, CORR_RES_OK, the
    cumulative bound) and a fresh gate_check (tag gate_retry<n>, the same res_max), at most GATE_RETRY times; a Halt
    inside -> the unroll from the measured q, then that Halt. Still refused only on the left residual <=
    GATE_FALLBACK_RES (and res_max below it) -> accepted ONCE (user 2026-10-28: logged loudly, recorded in the gate
    json and run.json). Anything else -> unroll (CPU-checked, confirmed) + HALT. Returns (True, the final gate record,
    moved, Ws, rim_f: the corrected pose's worlds / reference for the monitor)"""
    from ultra_lavira_piper.calib.capture import StopRequested
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    gkw = gate_kw(a)
    lr_max = a.lr_agree_mm / 1000
    corr_max = float(getattr(a, "corr_max_mm", None) or CORR_MAX * 1000) / 1000
    q = {x: arms[x].read_q() for x in ARMS}
    gate_ok, grec = gate_check(bp, plan, q, cams, tube, rim_f, out, lr_max=lr_max, gate_kw=gkw)
    log["gate"] = grec

    def unroll(why, Ws_):
        """the abort unroll from the measured q (J6 only, CPU-checked in Ws_, confirmed), then HALT (why)"""
        q_ = {x: arms[x].read_q() for x in ARMS}
        if stop_requested():
            raise Halt(f"{why}; {STOP_FILE} present: holding at the gate (no unroll). {hold_note(bp, plan, q_)}")
        qs_u, bad_u = unroll_path(bp, plan, q_, Ws_)
        if bad_u:
            raise Halt(f"{why}; the unroll path fails the checks ({bad_u[:2]}): holding at the gate. "
                       f"{hold_note(bp, plan, q_)}")
        if not confirm(f"{why}\n  unroll: left J6 ONLY back to the measure pose (no flow), CPU-checked; anything else "
                       f"holds at the gate (no flow)"):
            raise Halt(f"{why}; unroll not confirmed. {hold_note(bp, plan, q_)}")
        stream_path(arms["left"], qs_u, "unroll")
        q_ = {x: arms[x].read_q() for x in ARMS}
        raise Halt(f"{why}; unrolled to the measure pose. {hold_note(bp, plan, q_)}. Images / numbers: {out}/gate*")

    n = 0
    try:
        while not gate_ok and gate_res_only(grec) and n < GATE_RETRY:
            room = corr_max - float(np.linalg.norm(moved))
            if grec["res_left"] > room + 1e-9:
                print(f"[bimanual] POUR GATE: left residual {grec['res_left'] * 1000:.1f} mm > the {room * 1000:.1f} mm "
                      f"left of the {corr_max * 1000:.0f} mm correction bound: no correction at the gate")
                break
            n += 1
            print(f"[bimanual] POUR GATE: refused on the left residual only ({grec['res_left'] * 1000:.1f} mm > "
                  f"{grec['res_max'] * 1000:g}) -> correction AT THE GATE POSE {n}/{GATE_RETRY} (A3b: right arm only, "
                  f"<= {CORR_ITERS} moves, CPU-checked with every segment after the gate, cumulative <= "
                  f"{corr_max * 1000:.0f} mm; then a fresh gate check)")
            moved, Ws, rim_f = correct_loop(a, bp, plan, arms, cams, tube, W, out, log, confirm, enabled, moved,
                                            i_meas=i_gate, tag0=f"gate{n}_")
            q = {x: arms[x].read_q() for x in ARMS}
            gate_ok, grec = gate_check(bp, plan, q, cams, tube, rim_f, out, lr_max=lr_max, gate_kw=gkw,
                                       tag=f"gate_retry{n}")
            grec["retry"] = n
            log.setdefault("gate_retries", []).append(grec)
            log["gate"] = grec
    except StopRequested:   # the operator's stop: hold where the arms are (no unroll)
        raise
    except Halt as e:
        unroll(f"POUR GATE correction {n}/{GATE_RETRY} halted: {e}", Ws)
    except Exception as e:   # noqa: BLE001 - r5 review: a not-reached correction stream (RuntimeError), a camera /
        # fit / ValueError in the re-gate: the tube must not stay at the gate pose either -> the same unroll (re-reads
        # q, stop file, CPU check, confirm) then Halt
        unroll(f"POUR GATE correction {n}/{GATE_RETRY} failed: {type(e).__name__}: {e}", Ws)
    if not gate_ok and gate_res_only(grec) and gkw["res_max"] < GATE_FALLBACK_RES - 1e-9 \
            and grec["res_left"] <= GATE_FALLBACK_RES + 1e-9:
        fb = dict(res_left=grec["res_left"], res_max=GATE_FALLBACK_RES, refused=list(grec["why"]), retries=n,
                  note="GATE FALLBACK 5 mm (user-approved 2026-10-28)")
        grec.update(ok=True, why=[], res_max=GATE_FALLBACK_RES, fallback=fb)
        gate_ok = True
        log["gate"] = grec
        log["gate_fallback"] = fb
        try:   # the gate json of this capture carries the fallback too
            pj = os.path.join(out, f"{grec.get('tag', 'gate')}.json")
            with open(pj) as fh:
                gj = json.load(fh)
            gj["gate"] = dict(gj.get("gate") or {}, ok=True, why=[], res_max=GATE_FALLBACK_RES, fallback=fb)
            gj["fallback"] = fb
            with open(pj, "w") as fh:
                json.dump(gj, fh, indent=1, default=float)
        except (OSError, ValueError) as e:
            print(f"[bimanual] gate json not updated with the fallback ({e}); run.json has it")
        print("[bimanual] " + "!" * 100 + f"\n[bimanual] GATE FALLBACK 5 mm (user-approved 2026-10-28): left residual "
              f"{fb['res_left'] * 1000:.1f} mm <= {GATE_FALLBACK_RES * 1000:g} mm accepted ONCE after {n} gate "
              f"correction(s) (refused at {gkw['res_max'] * 1000:g}: {fb['refused']}); the monitor still stops at "
              f"{MON_RES_MAX * 1000:g} mm\n[bimanual] " + "!" * 100)
    if not gate_ok:
        unroll(f"POUR GATE refused: {grec['why']}" + (f" (after {n} correction(s) at the gate)" if n else ""), Ws)
    return gate_ok, grec, moved, Ws, rim_f


# ---------------------------------------------------------------------------------------------- GPU tests
def gpu_tests(bp, plan, log=print):
    """robot PC (--gpu-consistency): (1) GPU vs CPU metrics on random joint samples near the best stations (every
    state signature): max |GPU - CPU| must be <= 0.5 mm; (2) a candidate that PASSES the GPU screen but FAILS the CPU
    check is rejected: the planner is re-run at the found station with the CPU limit CLR_PIKA_PIKA raised above the
    first GPU-ranked candidate's Pika-Pika clearance for its CPU verdict only (the GPU screen keeps the official limit
    and passes it); that candidate must not be returned. Returns (ok, text)"""
    from ultra_lavira_piper.tools import gpu_check
    global final_verdict
    keys = getattr(bp, "consistency_q", None) or ([] if plan is None else [
        {"left": plan.info["q_measure"], "right": plan.info["q_recv"]},
        {"left": plan.info["pc"]["q_high"], "right": plan.info["q_stage"]}])
    err, worst = gpu_check.consistency(bp, bp.gik, log=log, keys=keys)
    ok1 = worst <= 5e-4
    log(f"[gpu_tests] (1) consistency max distance error {worst * 1000:.4f} mm {'<=' if ok1 else '>'} 0.5 mm")
    if plan is None:
        return ok1, "no plan: rejection test skipped"
    real, seen = final_verdict, []

    def forced(plan_, bp_, env_paths=None, workers=None):
        global CLR_PIKA_PIKA
        if not seen:
            saved = CLR_PIKA_PIKA
            CLR_PIKA_PIKA = plan_.info["gpu_screen"]["metrics"]["pika_pika"] + 0.005
            try:   # serial: the forked CPU workers keep their own copy of the module limit
                r = real(plan_, bp_, env_paths, 1)
            finally:
                CLR_PIKA_PIKA = saved
            seen.append((id(plan_), r[1], r[2][:160], plan_.info["gpu_screen"]["score"]))
            return r
        seen.append((id(plan_), None, "", plan_.info["gpu_screen"]["score"]))
        return real(plan_, bp_, env_paths, workers)
    final_verdict = forced
    try:
        o2 = replace(bp.o, station=tuple(plan.info["station"]))
        bp2 = BiPlanner(bp.sl, bp.sl_near, bp.sc, o2, bp.start, bp.gik)
        bp2.screen_margin, bp2.cpu_workers = bp.screen_margin, bp.cpu_workers
        p2, _, ok2, _ = bp2.plan(lambda *x: None)
    finally:
        final_verdict = real
    first_id, first_ok, first_why, _ = seen[0] if seen else (None, None, "", None)
    ok2_ = bool(seen) and first_ok is False and "pika_pika" in first_why and (p2 is None or id(p2) != first_id)
    log(f"[gpu_tests] (2) GPU-pass / CPU-fail: first GPU-ranked candidate CPU verdict "
        f"{'FAIL' if first_ok is False else first_ok} ({first_why[:100]}) -> "
        f"{'rejected' if (p2 is None or id(p2) != first_id) else 'RETURNED (BUG)'}; CPU verdicts {len(seen)}, "
        f"returned {'none' if p2 is None else 'candidate ' + str(len(seen)) + ' (CPU ' + ('PASS' if ok2 else 'FAIL') + ')'}")
    ok = ok1 and ok2_
    log("GPU_TESTS_OK" if ok else "GPU_TESTS_FAIL")
    return ok, f"consistency {worst * 1000:.4f} mm, rejection {'ok' if ok2_ else 'FAIL'}"


# ---------------------------------------------------------------------------------------------- main
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--plan", action="store_true", help="offline (default): station search, plan + checks")
    m.add_argument("--real", action="store_true", help="robot PC: execute segment by segment (typed yes each)")
    ap.add_argument("--cell", default="config/cell.json")
    ap.add_argument("--spec", default="piper_riser01")
    xy = lambda s: tuple(float(v) for v in s.split(","))   # noqa: E731
    ap.add_argument("--tube-xy", type=xy, default=TUBE_XY)
    ap.add_argument("--tube-top-z", type=float, default=TUBE_TOP_Z)
    ap.add_argument("--tube-d", type=float, default=TUBE_D, help="tube OUTER diameter m")
    ap.add_argument("--tube-open-mm", type=float, default=PT.OPEN_W * 1000,
                    help="the LEFT Pika's opening around the tube (open / release, its finger model), mm (tube d + "
                         ">= 20 .. 90)")
    ap.add_argument("--obstacle-tube", action="append", default=[], metavar="X,Y,TOP_Z[,D]",
                    help="another tube standing in the rack (m; D default --tube-d), repeatable: checked as an "
                         "obstacle against both arms, the held tube and the held beaker in every segment")
    ap.add_argument("--tube-len", type=float, default=TUBE_LEN)
    ap.add_argument("--grasp-min-above-rack", type=float, default=PT.GRASP_MIN_ABOVE_RACK,
                    help="the tube grasp's quick pre-check: TCP >= this above the rack top, m (default 0.06; the "
                         "multi-tube task's short tube 3 protrudes only 7 cm: lower it, the dense finger / Pika vs "
                         "rack check decides)")
    ap.add_argument("--rack-xy", type=xy, default=RACK_C, help="rack box centre x,y")
    ap.add_argument("--rack-yaw-deg", type=float, default=RACK_YAW_DEG)
    ap.add_argument("--rack-top-z", type=float, default=RACK_TOP_Z)
    ap.add_argument("--beaker-xy", type=xy, default=BEAKER_XY)
    ap.add_argument("--beaker-rim-z", type=float, default=BEAKER_RIM_Z)
    ap.add_argument("--beaker-d", type=float, default=BEAKER_D,
                    help="LIP / rim outer diameter m (rim fit radius, pour target, collision cylinder)")
    ap.add_argument("--beaker-body-d", type=float, default=BEAKER_BODY_D,
                    help="straight BODY outer diameter m below the lip (the right grasp: close / squeeze / floor / hold)")
    ap.add_argument("--beaker-lip-h", type=float, default=BEAKER_LIP_H, help="lip band height m (top of the beaker)")
    ap.add_argument("--beaker-h", type=float, default=BEAKER_H)
    ap.add_argument("--grasp-below-top", type=float, default=GRASP_BELOW_TOP)
    ap.add_argument("--beaker-grasp-h", type=float, default=BEAKER_GRASP_H, help="right TCP above the table")
    ap.add_argument("--beaker-lift", type=float, default=BEAKER_LIFT)
    ap.add_argument("--drop", type=float, default=DROP)
    ap.add_argument("--station", type=xy, default=None, help="x,y,rim_z of the held beaker (skips the search)")
    ap.add_argument("--hand-err", type=xy, default=(HAND_ERR_APP, HAND_ERR_FIN),
                    help="in-hand beaker error before the rim measurement: along the approach, across the fingers (m); "
                         "every held segment up to the measure must pass with the beaker that far off (8 directions)")
    ap.add_argument("--lift", type=float, default=PT.LIFT)
    ap.add_argument("--tilt-deg", type=float, default=PT.TILT_DEG)
    ap.add_argument("--mouth-clear", type=float, default=MOUTH_CLEAR)
    ap.add_argument("--hold", type=float, default=PT.HOLD_S)
    ap.add_argument("--pre-axis-deg", type=float, default=PRE_AXIS_DEG)
    ap.add_argument("--grasp-pitch-deg", default=",".join(f"{v:g}" for v in PT.GRASP_PITCHES_DEG))
    ap.add_argument("--beaker-pitch-deg", default=",".join(f"{v:g}" for v in BEAKER_PITCHES_DEG))
    ap.add_argument("--beaker-yaw-deg", default=",".join(f"{v:g}" for v in BEAKER_YAW_SPAN_DEG),
                    help="right beaker grasp yaw offsets from radial (deg, tried in order); the long sequence: one "
                         "yaw that every tube's station passes with (the beaker is grasped once)")
    ap.add_argument("--grip-current", type=float, default=PT.GRIP_CURRENT_A, help="left Pika current A (<= 1.5)")
    ap.add_argument("--beaker-grip-current", type=float, default=BEAKER_GRIP_CURRENT_A,
                    help=f"right Pika current A (default {BEAKER_GRIP_CURRENT_A}: the compliant pads on glass)")
    ap.add_argument("--beaker-squeeze-max", type=float, default=BEAKER_SQUEEZE_MAX,
                    help=f"right close squeeze target body - this (the ramp end, also after a contact) (m, "
                         f"{BEAKER_SQUEEZE_RANGE[0]}..{BEAKER_SQUEEZE_RANGE[1]}; never below body - "
                         f"{BEAKER_FLOOR_BELOW})")
    ap.add_argument("--receive-bias-mm", type=xy, default=(0.0, 0.0),
                    help="world xy (mm): the right receives the beaker with its rim centre this far from the planned "
                         "mouth landing point (the expected systematic mouth - rim offset of the measure step, "
                         "pre-compensated in the PLAN, CPU-checked like everything else; the run-time correction "
                         "then handles the rest within --corr-max-mm)")
    ap.add_argument("--grip-squeeze", type=float, default=PT.GRIP_SQUEEZE, help="m below the contact width")
    ap.add_argument("--vmax", type=float, default=PT.VMAX)
    ap.add_argument("--vtilt", type=float, default=PT.VTILT)
    ap.add_argument("--vlin", type=float, default=PT.VLIN, help="Cartesian TCP m/s incl. the beaker carry (<= 0.02)")
    ap.add_argument("--classic-speed", action="store_true",
                    help="every segment at --vmax / --vlin (no pour_tube.SPEED_CLASSES: free 0.40 rad/s 0.05 m/s, "
                         "carry 0.20 rad/s 0.03 m/s)")
    ap.add_argument("--lr-agree-mm", type=float, default=LR_AGREE_MAX * 1000,
                    help="sanity bound |left - right wrist rim| (xy, mm) at the measure / gate (decision A: the left "
                         "drives, the right checks its own consistency in the right-TCP frame)")
    ap.add_argument("--liquid-ml", type=float, default=None,
                    help=f"liquid in the tube (ml; REQUIRED with --real): the pour gate angle (the fill x "
                         f"{LIQ_VOL_FACTOR:g} stays {LIQ_SURF_MARGIN * 1000:.0f} mm below the lowest lip) and the flow "
                         f"start; --plan default {LIQUID_ML_PLAN:g}")
    ap.add_argument("--gate-res-mm", type=float, default=GATE_RES_MAX * 1000,
                    help=f"pour gate: left residual bound (mm, default {GATE_RES_MAX * 1000:g}, at most "
                         f"{GATE_RES_CAP * 1000:g}; user decision)")
    ap.add_argument("--gate-agree-mm", type=float, default=V.RIM_OUTLIER * 1000,
                    help=f"pour gate: left rim frames within this of their median (mm, default "
                         f"{V.RIM_OUTLIER * 1000:g}, at most {GATE_AGREE_CAP * 1000:g}; user decision)")
    ap.add_argument("--gate-scatter-mm", type=float, default=V.RIM_SCATTER_MAX * 1000,
                    help=f"pour gate: left rim frame sd bound (mm, default {V.RIM_SCATTER_MAX * 1000:g}, at most "
                         f"{GATE_SCATTER_CAP * 1000:g}; user decision)")
    ap.add_argument("--corr-max-mm", type=float, default=CORR_MAX * 1000,
                    help=f"bound of the run-time beaker correction (mm, default {CORR_MAX * 1000:.0f}, at most "
                         f"{CORR_MAX_CAP * 1000:.0f}; user decision: every move is still CPU-checked)")
    ap.add_argument("--mouth-model", action="store_true",
                    help="tube calibration failed: use the PLANNED mouth (rim-only correction)")
    ap.add_argument("--rim-robust-mm", type=float, default=0.0,
                    help=f"plan only stations whose rim stays >= {RIM_VIS_MIN * 100:.0f} %% in the left wrist view with the "
                         f"beaker this far off (8 directions; default 0: ranking only at {RIM_ROBUST_SHIFT * 1000:.0f} mm, "
                         f"no pass criterion)")
    ap.add_argument("--shake-deg", type=float, default=SHAKE_DEG, help="after the pour: J6 swing amplitude (deg)")
    ap.add_argument("--shake-n", type=int, default=SHAKE_N, help="after the pour: swings (0: no shake)")
    ap.add_argument("--drain-max-deg", type=float, default=None,
                    help="REQUIRE the drain to bring the tube within this many deg of mouth-down (a candidate that "
                         "cannot is refused); default: the most vertical pose found, or no drain")
    ap.add_argument("--drain-shake-n", type=int, default=DRAIN_SHAKE_N,
                    help="swings at the drain pose (about the mouth, DRAIN_SHAKE_DEG back and forth; 0: none)")
    ap.add_argument("--drain-hold", type=float, default=DRAIN_HOLD,
                    help="after the shake: the tube rotated about its mouth to vertical (mouth down) and held this long "
                         "(s), then back (0: no drain)")
    ap.add_argument("--no-parallel", action="store_true",
                    help="run every segment sequentially (no parallel blocks of the two arms)")
    ap.add_argument("--no-tube-comp", action="store_true",
                    help="do not re-target the left waypoints to the calibrated tube (compensate_tube; the e22 behaviour)")
    ap.add_argument("--held-state", default=None,
                    help="long sequence: the right already holds the beaker at H (this state file, written by the "
                         "previous step's --end-held): no look / grasp, the plan starts with the carry (needs --station)")
    ap.add_argument("--end-held", action="store_true",
                    help="long sequence: end with the right holding the beaker at H (no place / release / park)")
    ap.add_argument("--end-left", choices=("park", "up_pre"), default="park",
                    help="--end-held: where the left ends (up_pre: above the returned tube, the next step grasps "
                         "from there without parking)")
    ap.add_argument("--save-held", default=None, help="--end-held: the state file (default <out>/held_state.json)")
    ap.add_argument("--resume-from", default=None,
                    help="held step halted mid-way (ls1b pour 3, 2026-10-26: a USB hub reset dropped both CAN "
                         "adapters during r_rise): that run's --out dir (run.json, inhand.json). Re-plans the step from "
                         "the recorded start (the plan must reproduce every logged segment end), re-applies its tube "
                         "calibration and in-hand offset, checks every remaining segment from the measured q and goes "
                         "on at --resume-at. --held-state = that run's state (the .inprogress file)")
    ap.add_argument("--resume-at", default=None, help="--resume-from: the segment to go on with (e.g. r_rise)")
    ap.add_argument("--plan-file", default=None,
                    help="--real: a plan made ahead for this step (policy_pour, --save-plan of a --plan run from the "
                         "start this step will have): no planning, the CPU check of every segment from the measured q "
                         "before any motion; re-plans when the measured start is not the plan's (> 1 deg)")
    ap.add_argument("--resume-plan", action="store_true",
                    help="--resume-from a FIRST step (no --held-state) halted after its LOOK with the right holding "
                         "the beaker: its plan_after_look.json as the plan (no re-plan; must reproduce the logged "
                         "segment ends), both Pikas on their last squeeze commands (no identification); with "
                         "--shake-n 0 a compensation that failed only on the shake is accepted (the shake dropped)")
    ap.add_argument("--resume-backout", action="store_true",
                    help="--resume-from: NO pour - go on at --resume-at r_extract as if the pour had run (the left "
                         "must be at the ascend's end, the right at r_lower's: refused otherwise): the beaker back to "
                         "H, the tube back in its hole; with --end-held the state keeps this tube un-poured")
    ap.add_argument("--out", default=None, help="log dir (images, numbers, video)")
    ap.add_argument("--video", dest="video", action="store_true", default=True)
    ap.add_argument("--no-video", dest="video", action="store_false")
    ap.add_argument("--video-fps", type=float, default=10.0)
    ap.add_argument("--ik", default="auto", choices=["auto", "gpu", "cpu"],
                    help="backend: auto = GPU (tools/gpu_ik.py cuRobo + batched DLS lines, tools/gpu_check.py "
                         "screening / ranking) when torch / CUDA / curobo are available, else the CPU planner. The "
                         "verdict of the chosen plan is always the CPU code")
    ap.add_argument("--ik-seeds", type=int, default=32, help="cuRobo seeds per target (GPU IK)")
    ap.add_argument("--gpu-screen-margin", type=float, default=0.002,
                    help="GPU screening: every distance limit this much STRICTER (m, >= 0.001)")
    ap.add_argument("--cpu-workers", type=int, default=None,
                    help="worker processes of the CPU verdict (default: cores - 2, max 16, on Linux; 1 on the Mac)")
    ap.add_argument("--cpu-planner", action="store_true",
                    help="the CPU station-by-station planner even with a GPU (GPU IK only; reference / timing)")
    ap.add_argument("--save-plan", default=None, help="--plan: write the chosen plan (JSON, load_plan)")
    ap.add_argument("--report-envelope", action="store_true",
                    help="also report the correction envelope of the chosen plan (8 directions x CORR_MAX: which "
                         "correction directions are safe). A REPORT only, never a pass criterion (decision A)")
    ap.add_argument("--gpu-consistency", action="store_true",
                    help="--plan, GPU: also run the GPU-vs-CPU distance consistency test and the GPU-pass / "
                         "CPU-fail rejection test (gpu_tests)")
    argv = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(argv) - 1, -1, -1):           # "--tube-xy -0.224,-0.022" (see pour_tube.parse)
        if argv[i] in ("--tube-xy", "--beaker-xy", "--rack-xy", "--station", "--hand-err", "--receive-bias-mm") \
                and i + 1 < len(argv):
            argv[i:i + 2] = [f"{argv[i]}={argv[i + 1]}"]
    a = ap.parse_args(argv)
    PT.SPEED_MODE = "classic" if a.classic_speed else "classes"
    if a.vmax > PT.VMAX_CAP or a.vtilt > PT.VTILT_CAP or a.vlin > PT.VLIN_CAP:
        ap.error(f"speed caps: --vmax <= {PT.VMAX_CAP}, --vtilt <= {PT.VTILT_CAP}, --vlin <= {PT.VLIN_CAP}")
    for k in ("tube_xy", "beaker_xy", "rack_xy"):
        if len(getattr(a, k)) != 2:
            ap.error(f"--{k.replace('_', '-')}: x,y")
    obst = []
    for t in a.obstacle_tube:   # review 2026-10-23: a wrong unit / relative height would silently drop the obstacle
        try:
            v = [float(x) for x in t.split(",")]
        except ValueError:
            ap.error(f"--obstacle-tube {t!r}: X,Y,TOP_Z[,D] in m")
        if len(v) not in (3, 4):
            ap.error(f"--obstacle-tube {t!r}: 3 or 4 values (X,Y,TOP_Z[,D]), got {len(v)}")
        if len(v) == 3:
            v.append(a.tube_d)
        if not (abs(v[0]) <= 0.6 and abs(v[1]) <= 0.6):
            ap.error(f"--obstacle-tube {t!r}: X,Y must be world metres (|x|, |y| <= 0.6), not mm")
        if not (PT.TABLE_Z + 0.02 < v[2] <= PT.TABLE_Z + 0.35):
            ap.error(f"--obstacle-tube {t!r}: TOP_Z is the ABSOLUTE world z of the tube top (table "
                     f"{PT.TABLE_Z:.3f} + 0.02 .. + 0.35 m)")
        if not 0.005 <= v[3] <= 0.05:
            ap.error(f"--obstacle-tube {t!r}: D (outer diameter) 0.005..0.05 m")
        obst.append(tuple(v))
    a.obstacle_tube = obst
    if not 0.03 <= a.grasp_min_above_rack <= 0.08:
        ap.error(f"--grasp-min-above-rack {a.grasp_min_above_rack:g}: 0.03 .. 0.08 m")
    PT.GRASP_MIN_ABOVE_RACK = a.grasp_min_above_rack   # read by Planner.validate at call time
    if not a.tube_d * 1000 + 20 <= a.tube_open_mm <= PT.OPEN_W * 1000:
        ap.error(f"--tube-open-mm {a.tube_open_mm:g}: {a.tube_d * 1000 + 20:.0f} .. {PT.OPEN_W * 1000:.0f} mm")
    if a.station is not None and len(a.station) != 3:
        ap.error("--station: x,y,rim_z")
    if len(a.hand_err) != 2 or min(a.hand_err) < 0:
        ap.error("--hand-err: along,across (m, >= 0)")
    if a.real and a.liquid_ml is None:
        ap.error("--real needs --liquid-ml (the fill of the tube, ml: it sets the pour gate angle)")
    if a.liquid_ml is not None and not 0.0 <= a.liquid_ml <= 40.0:
        ap.error("--liquid-ml must be in [0, 40] ml")
    if not 5.0 <= a.corr_max_mm <= CORR_MAX_CAP * 1000 + 1e-9:
        ap.error(f"--corr-max-mm must be in [5, {CORR_MAX_CAP * 1000:.0f}] mm")
    for k in ("grip_current", "beaker_grip_current"):
        if not 0.2 <= getattr(a, k) <= 1.5:
            ap.error(f"--{k.replace('_', '-')} must be in [0.2, 1.5] A")
    if not BEAKER_BODY_D_RANGE[0] - 1e-12 <= a.beaker_body_d <= min(BEAKER_BODY_D_RANGE[1], a.beaker_d) + 1e-12:
        ap.error(f"--beaker-body-d must be in [{BEAKER_BODY_D_RANGE[0]}, min({BEAKER_BODY_D_RANGE[1]}, --beaker-d)] m")
    if not BEAKER_LIP_H_RANGE[0] - 1e-12 <= a.beaker_lip_h <= BEAKER_LIP_H_RANGE[1] + 1e-12:
        ap.error(f"--beaker-lip-h must be in {list(BEAKER_LIP_H_RANGE)} m")
    if not BEAKER_SQUEEZE_RANGE[0] - 1e-12 <= a.beaker_squeeze_max <= BEAKER_SQUEEZE_RANGE[1] + 1e-12:
        ap.error(f"--beaker-squeeze-max must be in {list(BEAKER_SQUEEZE_RANGE)} m")
    if len(a.receive_bias_mm) != 2 or np.hypot(*a.receive_bias_mm) > RECEIVE_BIAS_MAX * 1000 + 1e-9:
        ap.error(f"--receive-bias-mm: dx,dy (mm), |bias| <= {RECEIVE_BIAS_MAX * 1000:.0f}")
    if not 0.0 <= a.grip_squeeze <= 0.005:
        ap.error("--grip-squeeze must be in [0, 0.005] m")
    if a.gpu_screen_margin < 0.001 - 1e-12:
        ap.error("--gpu-screen-margin must be >= 0.001 m (the GPU screen is stricter than every limit)")
    return a


def scene_opts(a):
    sc = BScene(tube_xy=a.tube_xy, tube_top_z=a.tube_top_z, tube_d=a.tube_d, tube_len=a.tube_len, rack_c=tuple(a.rack_xy),
                rack_yaw_deg=a.rack_yaw_deg, rack_top_z=a.rack_top_z, beaker_xy=a.beaker_xy,
                beaker_rim_z=a.beaker_rim_z, beaker_d=a.beaker_d, beaker_body_d=a.beaker_body_d,
                beaker_lip_h=a.beaker_lip_h, beaker_h=a.beaker_h,
                obst_tubes=tuple(a.obstacle_tube), tube_open_w=a.tube_open_mm / 1000)   # validated in parse: (x, y, top_z, d)
    o = BOpts(grasp_below_top=a.grasp_below_top, lift=a.lift, tilt_deg=a.tilt_deg, mouth_clear=a.mouth_clear,
              hold_s=a.hold, pre_axis_deg=a.pre_axis_deg, vmax=a.vmax, vtilt=a.vtilt, vlin=a.vlin,
              grasp_pitches_deg=tuple(float(v) for v in a.grasp_pitch_deg.split(",")),
              beaker_grasp_h=a.beaker_grasp_h, beaker_lift=a.beaker_lift, drop=a.drop,
              beaker_pitches_deg=tuple(float(v) for v in a.beaker_pitch_deg.split(",")),
              beaker_yaws_deg=tuple(float(v) for v in a.beaker_yaw_deg.split(",")),
              station=None if a.station is None else tuple(a.station), hand_err=tuple(a.hand_err),
              liquid_ml=LIQUID_ML_PLAN if a.liquid_ml is None else float(a.liquid_ml),
              beaker_squeeze_max=float(a.beaker_squeeze_max),
              receive_bias=tuple(float(v) / 1000 for v in a.receive_bias_mm))
    return sc, o


def main(argv=None):
    global RIM_ROBUST_SHIFT, RIM_ROBUST_REQUIRED, SHAKE_DEG, SHAKE_N, DRAIN_HOLD, DRAIN_REQUIRED, DRAIN_SHAKE_N, END_LEFT
    PT._signals_soft_stop()
    a = parse(argv)
    a.argv = list(sys.argv[1:] if argv is None else argv)
    SHAKE_DEG, SHAKE_N, DRAIN_HOLD, DRAIN_REQUIRED = a.shake_deg, a.shake_n, a.drain_hold, a.drain_max_deg
    DRAIN_SHAKE_N = a.drain_shake_n
    if a.end_left != "park" and not a.end_held:
        raise SystemExit("[bimanual] --end-left up_pre needs --end-held")
    END_LEFT = a.end_left
    sc, o = scene_opts(a)
    if a.rim_robust_mm > 0:
        RIM_ROBUST_SHIFT, RIM_ROBUST_REQUIRED = a.rim_robust_mm / 1000, True
    else:
        RIM_ROBUST_SHIFT, RIM_ROBUST_REQUIRED = 0.010, False
    if a.real:
        return run_real(a, sc, o)
    T0 = time.time()
    cell, spec, sl, sl_near = load_bi(a.cell, a.spec)
    workers = start_pool(a.cpu_workers)          # forked before CUDA
    from ultra_lavira_piper.tools import gpu_ik
    gik = gpu_ik.make(sl, a.ik, a.ik_seeds)
    print(f"[bimanual] spec {spec.name} ({'cell ' + a.cell if cell else 'measured cell stand-in, no cell.json'}) | "
          f"tube {sc.tube_xy} top {sc.tube_top_z} d {sc.tube_d} | rack {sc.rack_c} yaw {sc.rack_yaw_deg} top "
          f"{sc.rack_top_z} | beaker {sc.beaker_xy} rim {sc.beaker_rim_z} lip d {sc.beaker_d} body d {sc.beaker_body_d} | both arms start parked | "
          f"{'GPU batch planner, screen margin ' + f'{a.gpu_screen_margin * 1000:.1f} mm' if gik and not a.cpu_planner else 'CPU planner'}"
          f", CPU verdict on {workers} process(es)")
    t_init = time.time() - T0
    t0 = time.time()
    held, start = None, None
    if a.held_state:   # offline: the left parked, the right at the recorded hold pose
        held = load_held(a.held_state)
        sc, o = held_scene(held, sc, o)
        start = {"left": held_left(held), "right": np.asarray(held["q_hold"], float)}
    bp, plan, rows, ok, reasons = plan_bimanual(sl, sl_near, sc, o, start=start, gik=gik,
                                                screen_margin=a.gpu_screen_margin, cpu_workers=workers,
                                                cpu_only=a.cpu_planner, report_envelope=a.report_envelope,
                                                held=held, end_held=a.end_held)
    t_plan = time.time() - t0
    if gik:
        print(f"[bimanual] GPU: {gik.report()}" + (f" | screen {bp.GW.n_samples} samples in {bp.GW.n_calls} calls "
                                                   f"{bp.GW.t_gpu:.1f} s" if getattr(bp, "GW", None) else ""))
    prof = dict(getattr(bp, "prof", {}) or {})
    prof.pop("total", None)
    print(f"[bimanual] phases (s): init {t_init:.1f} | " + " | ".join(f"{k} {v:.1f}" for k, v in prof.items())
          + f" | planning total {t_plan:.1f} | CPU verdicts needed {getattr(bp, 'n_verdicts', '-')}")
    if a.gpu_consistency and gik and getattr(bp, "GW", None):
        gpu_tests(bp, plan, log=print)
    if plan is None:
        print(f"\n[bimanual] NO PLAN ({time.time() - T0:.1f} s):\n  " + "\n  ".join(reasons[:8]))
        if getattr(bp, "screen_hist", None):
            print(f"  GPU screen (S2) first violations: {dict(sorted(bp.screen_hist.items(), key=lambda x: -x[1]))}")
        return 1
    print_plan(plan, rows, ok, bp)
    par_report(bp, plan)
    if a.save_plan:
        save_plan(plan, a.save_plan, meta=dict(ok=ok, argv=list(sys.argv[1:] if argv is None else argv),
                                              cell=a.cell if cell else None, spec=spec.name,
                                              scene=dict(vars(sc)), opts={k: v for k, v in vars(o).items()}))
        print(f"[bimanual] plan written to {a.save_plan}")
    if reasons:
        print(f"  rejected before ({len(reasons)}): " + "\n    ".join(reasons[:4]))
    st = plan.info["station"]
    print(f"\n[bimanual] planned in {time.time() - T0:.1f} s (wall, incl. init). Run on the robot PC: python -m "
          f"ultra_lavira_piper.tools.pour_bimanual --real --cell config/cell.json "
          f"--station={st[0]:.3f},{st[1]:.3f},{st[2]:.3f}"
          + (f" --receive-bias-mm={o.receive_bias[0] * 1000:g},{o.receive_bias[1] * 1000:g}" if any(o.receive_bias) else "")
          + f" --liquid-ml <the fill, ml; planned with {o.liquid_ml:g}>"
          + "".join(f" --obstacle-tube={x:.3f},{y:.3f},{z:.3f},{d_:.3f}" for x, y, z, d_ in sc.obst_tubes)
          + " (+ the same scene arguments)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
