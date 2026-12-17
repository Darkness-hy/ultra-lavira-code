"""Beaker handover (task 2026-10-24, after the three pours): the RIGHT arm picks the beaker standing on the table
(right-wrist LOOK first, the pour_bimanual grasp), carries it upright to a handover point between the arms, the LEFT
arm grasps it from the opposite side LOW on the body (user decision: mid-air handover), the right opens and leaves,
the left carries it upright to the give point at the table's left side and HOLDS until the operator confirms that the
person holds the beaker (user decision: a confirmation, never an automatic release), then opens slowly and parks.

Checks (CPU, every streamed sample, World of pour_bimanual + the holder of the beaker): both arms' joint band, Pika
spheres / links vs table, rack, the three tubes standing in the rack (--obstacle-tube, + the --tube-xy one), arm-arm
(links, Pika-Pika, links-Pika), the held beaker vs the arm that does NOT hold it, the table, the rack and the tubes.
While both grippers are at the beaker (the left's final approach, close, right open / retreat) neither holding hand is
checked against it and Pika-Pika is HANDOVER_PIKA (0.5 cm, user decision) instead of 2.5 cm. After the lift the right
wrist measures the beaker in the hand and the rest is re-planned with it (the left opens only 10 mm per side).

--plan: the plan + checks only (no hardware). --real: the plan from the measured start, a typed yes, then segment by
segment, each re-sampled and re-checked from the measured q right before it is streamed. The release waits for the
file --confirm-file (touch it when the person holds the beaker) or a typed yes when stdin is a terminal."""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import itertools
import json
import os
import pickle
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ultra_lavira_piper.tools import pour_bimanual as B
from ultra_lavira_piper.tools import pour_tube as PT
from ultra_lavira_piper.tools.pour_tube import R_, D, Halt, PlanError

ARMS = B.ARMS
# the right's beaker close at the handover grasp (4 cm, pitch 40: the pads reach 67 mm up the beaker, onto its widening
# upper body; hr4 2026-10-24: stall contact at 53.9 mm, rigid): holding up to this width WITH a detected contact (user
# decision 2026-10-24, instead of pour_bimanual's 52.5 mm), then the in-hand rim tilt (gross) check below
HANDOVER_HOLD_HI = 0.055
HAND_TILT_MAX_DEG = 6.0   # median in-hand rim tilt over the accepted right-wrist frames (pour_vision.rim_tilt: single-
# frame resolution ~4.5 deg worst on 19 upright frames -> a gross "the beaker turned in the fingers" check)
HANDOVER_PIKA = 0.005          # Pika-Pika while both grippers are on the beaker (user decisions 2026-10-24: mid-air
# handover, then 1 -> 0.5 cm: the best candidates reach 0.52-0.79 cm on the left's final approach; the sphere model
# envelopes the Pika bodies)
PLAN_PIKA_EXTRA = 0.001   # the plan needs HANDOVER_PIKA + this (0.6 cm); the run-time checks from the measured joints
# keep 0.5 cm (user 2026-10-25, hr16: a plan at 0.5x cm fell to 0.43 cm from the measured start of l_approach: HALT
# with the beaker held mid-air; hr17: +2 mm refused the hr14 plan (~0.7 cm) too -> +1 mm, and the widest gap wins:)
BEST_EXTRA_S = 6.0   # after the first passing candidate the rest of its (grasp, handover point) group is checked for
# up to this long; the candidate with the largest handover Pika-Pika gap (that has a give point) is taken
LEFT_GRASP_H = (0.016, 0.014)   # left TCP above the beaker bottom: pads ~0.7..3.1 cm at pitch 10 (hr6 2026-10-24: the right
# grasped too LOW (40 mm, pitch 40) and the left sat under it, ~10 mm lower still from the in-hand z, user), the
# right's pads above; --left-grasp-mm overrides
LEFT_OPEN = 0.072              # left Pika opening around the beaker body (52 mm + 2 x 10 mm; 80 mm: the open fingers
# pass the right's within 1 cm on the final approach). Needs the measured in-hand beaker (r_hand_meas) for the target
PRE_BACK, PRE_UP = 0.08, 0.06  # pre-grasp: 8 cm back along the approach, entered from 6 cm above
PRE_UP_L = 0.0                 # the left's pre-grasp at the handover: level with its grasp (see plan_handover)
PRE_BACK_L = (0.12, 0.16)      # ... and this far back: Pika-Pika >= 2.5 cm there (8 cm: 2.24 cm), the final approach
# (l_approach) is the handover's 1 cm part
RETREAT = 0.08
# the handover point (beaker BOTTOM centre, world) between the arms and the give point at the table's left side:
# candidate grids, first passing wins
# (reach map h_reach 2026-10-24: the left reaches the low grasp best at y -0.02..-0.10, pitched 20-40 deg)
# (h_pair2 2026-10-24: a HIGH handover, bottom 20-24 cm above the table, lets the left come in horizontally under the
# right (pitched 40 deg): Pika-Pika 2.2 cm, link-Pika 9.5 cm; lower handovers need the left pitched down -> 0.8 cm)
HAND_XY = [(x, y) for y in (-0.18, -0.12, -0.06) for x in (0.0, -0.05, 0.05)]
HAND_Z = (0.20, 0.24, 0.16)    # beaker bottom above the table
# the give point (beaker bottom) on the table's left, far enough from the left base for a level wrist (h_give
# 2026-10-24: at ~0.32 m from the base 142 / 144 give poses had no IK at pitch 10)
GIVE_XY = [(x, y) for y in (0.0, -0.05, 0.05, -0.10, -0.15) for x in (-0.40, -0.45, -0.35)]
GIVE_VIA_CLEAR = 0.075   # the via point: this far in front of the nearest tube (beaker radius 3 + 1.5 cm + margin)
GIVE_PATH_CLEAR = 0.07   # give points whose straight path from the handover passes the standing tubes closer than
# this (beaker radius 3 cm + 1.5 cm + the joint move's bow) are reached via GIVE_VIA (2026-10-26: the rack 4 cm nearer
# the robot, l_give swept the beaker through tube 1: obst_beaker < 0)
GIVE_Z = (0.10, 0.13, 0.07, 0.16, 0.20)   # 16 / 20 cm: hand height for the person, and reachable by a left pitched
# 20 deg (v1 2026-10-24: 2 passing handovers had no give IK at 7..13 cm)
GIVE_YAW_DEG = (0, -20, 20)   # the left's yaw at the give point around ITS base radial (h1: the handover yaw held
# along a straight line to the table's left side: 912 / 912 give lines without IK)
LEFT_YAW_DEG = (0, -30, 30)   # around the left base -> handover point radial (the far
# side, opposite the right's approach, is out of the left's reach: 2772 / 2772 no IK, h1); the grips are separated in
# height (left low, right above), the Pika-Pika check decides
LEFT_PITCH_DEG = (0, 10, 20)
RIGHT_YAW_DEG = (0, -30, 30)   # the right's yaw at the handover around ITS base radial (h_pair 2026-10-24: opposite
# the left is out of the right's reach; both near their radials = ~90 deg apart, links 16 cm, link-Pika 6 cm)
BOTH = ("l_approach", "l_close", "r_hopen", "r_hretreat")   # both grippers at the beaker
# held start (pour 3 ends holding the beaker at H, user 2026-10-28 "no place / re-grasp before the handover"): the pours
# grasp the beaker 10 deg off radial (--beaker-yaw-deg 10), the table handovers at radial: the r_carry from H may first
# turn the held beaker about the vertical in place (TCP fixed, upright) by these yaws, tried after the direct carry
UNYAW_DEG = (-10.0, 10.0, -20.0, 20.0)


class HWorld(B.World):
    """pour_bimanual.World + who holds the beaker: None (standing on the table), "right", "left" or "both"; the
    left's grasp (R_L.T z = the beaker axis in the left TCP frame, its TCP height above the bottom)"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.holder, self.bL_local, self.hL = None, None, None
        self.straddle = ()   # arms whose finger spheres are not checked against the beaker (around it)
        self.pika_extra = 0.0   # plan_handover: PLAN_PIKA_EXTRA on the handover Pika-Pika limit (violations)

    def left_beaker(self, q_left):
        T, tcp, _ = self.fk("left", q_left)
        b = T[:3, :3] @ self.bL_local
        return tcp - self.hL * b, b

    def metrics(self, q, seg, grip):
        seg = replace(seg, tube="none")   # no tube is held in the handover (look_candidates passes "held")
        if self.holder is None:   # standing on the table: pour_bimanual's own beaker block
            return super().metrics(q, replace(seg, beaker="table"), grip)
        txy = self.table_xy
        self.table_xy = (10.0, 10.0)   # no standing beaker: its metric is dropped below
        try:
            m = super().metrics(q, replace(seg, beaker="table", straddle=False), grip)
        finally:
            self.table_xy = txy
        m.pop("beaker", None)
        sc, lr = self.sc, self.sl.cfg.link_radius
        if self.holder == "left":
            c, b = self.left_beaker(q["left"])
        else:
            c, b, _ = self.beaker_pose(q["right"])
        rb, h1 = sc.beaker_d / 2, sc.beaker_h
        mv = seg.arm
        st = dict(grip)
        st[mv] = "open" if seg.open else st.get(mv, "closed")
        vals = []
        for a in ARMS:
            if a == self.holder or self.holder == "both":
                continue                                   # the holding hand: never checked against its beaker
            T, _, caps = self.fk(a, q[a])
            P, r, f = self.spheres(a, T, st[a])
            keep = ~f if a in self.straddle else np.ones(len(r), bool)
            vals += [(B.cyl_axis_dist(P[keep], c, b, rb, 0.0, h1) - r[keep]).min(),
                     (B.cyl_axis_dist(self.link_pts(caps), c, b, rb, 0.0, h1) - lr).min()]
        if vals:
            m["beaker"] = float(min(vals))
        lean = float(np.arccos(np.clip(b[2], -1.0, 1.0)))
        m["b_lean"] = lean
        m["b_table"] = float(c[2] - rb * np.sin(lean) - sc.table_z)
        ax = c + np.linspace(0.0, h1, 9)[:, None] * b
        lo, hi = self.g["left"].box
        m["b_rack"] = float((PT.box_dist(sc.rack_local(ax), lo, hi) - rb).min())
        zax = np.array([0.0, 0.0, 1.0])
        for ox, oy, oz, od in getattr(sc, "obst_tubes", ()):
            oc = np.r_[ox, oy, sc.table_z]
            m["obst_beaker"] = float(min(m.get("obst_beaker", np.inf),
                                         (B.cyl_axis_dist(ax, oc, zax, od / 2, 0.0, oz - sc.table_z) - rb).min()))
        return m


def violations(m, seg, pika_extra=0.0):
    """pika_extra: added to HANDOVER_PIKA (plan_handover: PLAN_PIKA_EXTRA; the run-time checks: 0)"""
    bad = B.bviolations(m, seg)
    if seg.name in BOTH:   # both grippers on the beaker: Pika-Pika HANDOVER_PIKA instead of CLR_PIKA_PIKA
        bad = [x for x in bad if not x.startswith("pika_pika")]
        lim = HANDOVER_PIKA + pika_extra
        if m.get("pika_pika", np.inf) < lim - 1e-9:
            bad.append(f"pika_pika {m['pika_pika'] * 100:.2f}cm < {lim * 100:.1f} (handover)")
    if m.get("b_lean", 0.0) > R_(3.0):
        bad.append(f"beaker lean {D(m['b_lean']):.1f} deg > 3 (liquid)")
    return bad


GONE = ("l_back", "l_up", "l_park")   # the beaker is in the person's hand: nothing to check it against
# two Cartesian segments of one arm streamed as ONE path (no stop-and-go at the corner): each still checked on its own
# (the second from the first's planned end, where the streamed samples end); hr11: ~1.6 s idle between them
CHAIN_STREAM = (("r_hretreat", "r_hup"), ("l_back", "l_up"))
PRE_TOL = 2e-3   # rad: a segment checked during a gripper action is used only if no joint moved more than this since


def seg(name, arm, kind, wps, open_, holder, near=False, grip=None, straddle=(), desc=""):
    s = B.BSeg(name, kind, wps, "none", open_, grip=grip, arm=arm, beaker="table", near=near, desc=desc,
               straddle=arm in straddle and holder is None)
    s.holder, s.straddle_arms = holder, tuple(straddle)
    return s


def grip_after(segs, k, g0):
    """gripper states before segment k: g0 then every grip segment's result (open / beaker)"""
    st = dict(g0)
    for s_ in segs[:k]:
        if s_.kind == "grip":
            st[s_.arm] = "open" if s_.grip else "beaker"
    return st


W_LOCK = threading.RLock()   # check_seg / _static / plan_handover set W.holder / straddle / table_xy: one at a time
#                              (run_real's prechecks run in a thread; review 2026-10-25)


def _w_locked(f):
    @functools.wraps(f)
    def g(*a, **k):
        with W_LOCK:
            return f(*a, **k)
    return g


@_w_locked
def check_seg(bp, W, s_, q, grip, acc_out=None):
    """plan_slow samples of segment s_ from the joint state q (dict) + every sample's checks -> (samples, bad);
    acc_out (dict): filled with the merged metrics"""
    acc = {} if acc_out is None else acc_out
    W.holder, W.straddle = s_.holder, s_.straddle_arms
    W.table_xy = (10.0, 10.0) if s_.name in GONE else None
    mv, ot = s_.arm, B.OTHER[s_.arm]
    if s_.kind in ("grip", "vision"):   # no motion: the pose itself
        B.bmerge(acc, W.metrics(q, s_, grip))
        return [], violations(acc, s_, W.pika_extra)
    qs, qm = [], np.asarray(q[mv], float)
    try:
        for w in s_.wps:
            qq_, _ = B.seg_samples(bp, s_, qm, w, (ot, q[ot]))
            qs += qq_
            qm = np.asarray(w, float)
    except RuntimeError as e:   # SafetyLayer.filter refused a sample
        return [], [f"safety layer: {e}"]
    for qq in qs:
        B.bmerge(acc, W.metrics({mv: qq, ot: q[ot]}, s_, grip))
    return qs, violations(acc, s_, W.pika_extra)


@_w_locked
def _static(bp, W, s_, q, grip):
    """the checks of one pose (no motion): violations"""
    W.holder, W.straddle = s_.holder, s_.straddle_arms
    W.table_xy = None
    return violations(W.metrics(q, s_, grip), s_, W.pika_extra)


def _first(seq, v, tol=1e-4):
    """seq with the element equal to v (within tol) moved to the front (v None / absent: unchanged)"""
    seq = list(seq)
    if v is None:
        return seq
    for i, x in enumerate(seq):
        if np.allclose(np.asarray(x, float), np.asarray(v, float), atol=tol):
            return [seq[i]] + seq[:i] + seq[i + 1:]
    return seq


HELD_RIM_XY_TOL = 0.010   # held start: the model rim (held_rim at q_hold) within this of the held beaker_xy (pol_r4
#                           1.6 / 1.0 mm), else the held state / b_local is wrong: halt before r_hand_meas
HINT_FILE = os.path.expanduser(os.environ.get("HANDOVER_HINT_FILE", "~/.cache/lavira-piper-pour/handover_hint.json"))   # the last executed plan's choices: tried
#                                                                               first (hr11: the search took 40.9 s)


def load_hint():
    try:
        with open(HINT_FILE) as fh:
            h = json.load(fh)
    except (OSError, ValueError):
        return None
    return h if isinstance(h, dict) else None


def save_hint(info):
    try:
        os.makedirs(os.path.dirname(HINT_FILE), exist_ok=True)
        with open(HINT_FILE, "w") as fh:
            json.dump(info, fh, default=float)
    except OSError as e:
        print(f"[handover] plan hint not saved: {e}")


def held_start(bp, W, q0, held):
    """long sequence (2026-10-25): the right holds the beaker at H (q0["right"], after the three pours): ([r_hand_meas],
    the "first plan" info the fixed re-plan starts from: the executed grasp attitude at H, the handover point / yaws
    of the last run's hint (load_hint), else the first HAND_XY / HAND_Z / RIGHT_YAW_DEG)"""
    T = bp.pl_R.g.tcp_R(q0["right"])[0]
    psi_r, beta_r = float(np.arctan2(T[1, 0], T[0, 0])), float(held["beaker_pitch"])
    if B.rot_err_deg(T, B.tool_R(psi_r, beta_r)) > 1.0:
        raise PlanError(f"held start: the right at H is {B.rot_err_deg(T, B.tool_R(psi_r, beta_r)):.1f} deg from yaw "
                        f"{D(psi_r):.1f} / pitch {D(beta_r):.1f} deg")
    hint = load_hint() or {}
    hand = hint.get("hand") or [HAND_XY[0][0], HAND_XY[0][1], bp.sc.table_z + HAND_Z[0]]
    bR = bp.chain.base_T("right")[:3, 3]
    psi_h = hint.get("psi_h", float(np.arctan2(hand[1] - bR[1], hand[0] - bR[0])) + R_(RIGHT_YAW_DEG[0]))
    info = dict(hint, hand=[float(v) for v in hand], psi_r=psi_r, beta_r=beta_r, psi_h=float(psi_h))
    # the held beaker's axis in the right TCP frame (upright, the grasp pitch; plan_handover sets it per candidate):
    # r_hand_meas's prior (held_rim) needs it before the first plan (pol_r4: b_local None -> crash at r_hand_meas;
    # set here so the offline held path runs the same code)
    W.b_local = B.tool_R(psi_r, beta_r).T @ [0.0, 0.0, 1.0]
    rim = np.asarray(B.held_rim(W, q0["right"]), float)
    d_xy = float(np.linalg.norm(rim[:2] - np.asarray(held["beaker_xy"], float)[:2])) if np.all(np.isfinite(rim)) \
        else float("nan")
    print(f"[handover] held_rim prior {np.round(rim * 1000, 1).tolist()} mm ({d_xy * 1000:.1f} mm from the held "
          f"beaker_xy)", flush=True)
    if not d_xy <= HELD_RIM_XY_TOL:   # nan fails too
        raise PlanError(f"held start: the held rim model {np.round(rim * 1000, 1).tolist()} mm is {d_xy * 1000:.1f} mm "
                        f"from the held beaker_xy (> {HELD_RIM_XY_TOL * 1000:.0f} mm): wrong state file / pose")
    return [seg("r_hand_meas", "right", "vision", [], False, "right")], info


@_w_locked
def plan_handover(bp, W, q0, log=print, grip0=None, tmax=900.0, fixed=None, prefer=None):
    """_plan_handover with the handover Pika-Pika limit raised by PLAN_PIKA_EXTRA (the run-time checks keep
    HANDOVER_PIKA)"""
    W.pika_extra = PLAN_PIKA_EXTRA
    try:
        return _plan_handover(bp, W, q0, log, grip0, tmax, fixed, prefer)
    finally:
        W.pika_extra = 0.0


def _plan_handover(bp, W, q0, log=print, grip0=None, tmax=900.0, fixed=None, prefer=None):
    """the full handover from the joint state q0 (beaker standing at sc.beaker_xy): ([segment], info). Candidates:
    the right's beaker grasps x HAND_XY x HAND_Z x the left's grasp (yaw, pitch, height); static key-pose checks
    first, then every sample of the handover part, then the give points. PlanError if none passes.
    fixed (the re-plan after the in-hand measurement, the right holding the beaker at q0["right"] after r_lift):
    the executed grasp / handover point / handover yaw (info of the first plan); W.b_off_local = the measured in-hand
    offset: the left grasps the beaker where it really is; the plan starts at r_carry.
    prefer: an earlier plan's info (load_hint / the first plan): its choices are tried first, the search order is the
    only change (every candidate passes the same checks)"""
    sc, o = bp.sc, bp.o
    pf = prefer or {}
    grip0 = grip0 or {"left": "open", "right": "open"}
    W.holder, W.straddle, W.table_xy = None, (), None
    if fixed is None:
        gr, why = bp.beaker_grasps(q0["left"], grip0["left"], tube_state="none")
        if not gr:
            raise PlanError(f"no right beaker grasp: {why[:3]}")
        hands, hzs = HAND_XY, HAND_Z
        if pf.get("hand"):
            hands = _first(hands, pf["hand"][:2])
            hzs = _first(hzs, round(pf["hand"][2] - sc.table_z, 4), 2e-3)
    else:
        # only the executed grasp is fixed: the planned handover point first, then the others (hr5 2026-10-24: the
        # beaker 9.7 mm low in the hand moved the left's grasp out of reach at the planned point; 18 / 18 failed)
        gr = [(None, fixed["psi_r"], fixed["beta_r"], None)]
        hz0 = fixed["hand"][2] - sc.table_z
        dz = float((B.tool_R(fixed["psi_h"], fixed["beta_r"]) @ W.b_off_local)[2])   # the in-hand drop (< 0: low)
        hands = list(dict.fromkeys([tuple(fixed["hand"][:2])] + list(HAND_XY)))
        hzs = list(dict.fromkeys([round(hz0, 4), round(hz0 - dz, 4)] + list(HAND_Z)))
    reasons, t0 = {}, time.time()

    def count(k_):
        reasons[k_] = reasons.get(k_, 0) + 1

    Gb = np.r_[sc.beaker_xy, sc.table_z + o.beaker_grasp_h]
    bL = bp.chain.base_T("left")[:3, 3]
    gr = sorted(gr, key=lambda c: -c[2])   # the steepest right grasp first (pitched 40: above the left's hand)
    if fixed is None and pf.get("psi_r") is not None:
        i = next((i for i, c in enumerate(gr[:4]) if abs(c[1] - pf["psi_r"]) < 1e-3 and abs(c[2] - pf["beta_r"]) < 1e-3),
                 None)
        if i is not None:
            gr = [gr[i]] + gr[:i] + gr[i + 1:]
    yaws_l, pitches_l = _first(LEFT_YAW_DEG, pf.get("left_dyaw")), _first(LEFT_PITCH_DEG, pf.get("left_pitch"))
    hs_l, pbs_l = _first(LEFT_GRASP_H, pf.get("left_h")), _first(PRE_BACK_L, pf.get("pre_back"))
    yaws_r = _first(RIGHT_YAW_DEG, pf.get("right_dyaw"))
    left_c = {}
    unyaw = {}   # held start: (start q, start yaw, in-place turn waypoints) of the r_carry, the direct one first

    def carry_starts(q_s, G_s, psi_s, beta_s):
        if fixed is None:
            return [(q_s, psi_s, [])]
        if not unyaw:
            unyaw[None] = [(q_s, psi_s, [])]
            for d_ in UNYAW_DEG:
                try:
                    turn = bp.cart_yaw(q_s, G_s, G_s, psi_s, psi_s + R_(d_), beta_s, "r_carry (turn in place)")
                    unyaw[None].append((turn[-1], psi_s + R_(d_), turn))
                except PlanError:
                    count("right turn in place: IK")
        return unyaw[None]
    for (_, psi_r, beta_r, kq), (hx, hy), hz in itertools.product(gr[:4], hands, hzs):
        if time.time() - t0 > tmax:
            break
        R_r = B.tool_R(psi_r, beta_r)
        a_r = R_r[:, 0]
        W.b_local = R_r.T @ [0.0, 0.0, 1.0]   # = (-sin beta, 0, cos beta): the same for every yaw (upright beaker)
        Hc = np.r_[hx, hy, sc.table_z + hz]   # the MODEL beaker bottom at the handover (right TCP G_H)
        G_H = Hc + [0.0, 0.0, o.beaker_grasp_h]
        if fixed is not None:   # the right holds the beaker after r_lift: carry from there
            lift, right0 = [np.asarray(q0["right"], float)], []
            G_lift = bp.pl_R.g.tcp_R(q0["right"])[1]
        else:
            G_lift = Gb + [0.0, 0.0, o.beaker_lift]
            try:
                down = bp.pl_R.cart(kq["pre_up"], Gb - B.BEAKER_PRE_BACK * a_r + [0, 0, B.BEAKER_PRE_UP],
                                    Gb - B.BEAKER_PRE_BACK * a_r, R_r, "r_down_pre")
                appr = bp.pl_R.cart(down[-1], Gb - B.BEAKER_PRE_BACK * a_r, Gb, R_r, "r_approach")
                lift = bp.pl_R.cart(appr[-1], Gb, G_lift, R_r, "r_lift")
            except PlanError:
                count("right lines")
                continue
            right0 = [seg("r_open", "right", "grip", [], True, None, grip=0.088),
                      seg("r_above_pre", "right", "joint", [kq["pre_up"]], True, None),
                      seg("r_down_pre", "right", "cart", down, True, None),
                      seg("r_approach", "right", "cart", appr, True, None, straddle=("right",)),
                      seg("r_close", "right", "grip", [], False, None, grip=0, straddle=("right",)),
                      seg("r_lift", "right", "cart", lift, False, "right"),
                      seg("r_hand_meas", "right", "vision", [], False, "right")]   # the right wrist: no motion
        psi_l0 = float(np.arctan2(Hc[1] - bL[1], Hc[0] - bL[0]))
        cands, t_first = [], None   # the passing candidates of this (grasp, handover point): the widest gap wins
        for dyaw, pdeg, hL in itertools.product(yaws_l, pitches_l, hs_l):
            if time.time() - t0 > tmax or (t_first is not None and time.time() - t_first > BEST_EXTRA_S):
                break
            psi_l = psi_l0 + R_(dyaw)
            R_l = B.tool_R(psi_l, R_(pdeg))
            a_l = R_l[:, 0]
            G_L = Hc + [0.0, 0.0, hL]   # (re-planned below with the measured in-hand offset at the handover yaw)
            # the left's approach does not depend on the right's grasp: solved once per plan (hr15: 4450 left IK
            # calls, 44 s of a 103 s search, the same poses for each of the 4 right grasps)
            lk = (hx, hy, hz, dyaw, pdeg, hL)
            if lk not in left_c:
                left_c[lk] = _left_lines(bp, G_L, R_l, a_l, pbs_l)
            if isinstance(left_c[lk], str):
                count(left_c[lk])
                continue
            pb, pre, pre_up, q_pu, dn, ap = left_c[lk]
            W.bL_local, W.hL = R_l.T @ [0.0, 0.0, 1.0], hL
            # the right turns the beaker about the vertical during the carry (it stays upright) to its handover yaw
            bR = bp.chain.base_T("right")[:3, 3]
            # in-hand re-plan: (yaw, comp) - comp: the RIGHT carries the beaker to the planned spot (its TCP target
            # minus the in-hand offset) and the left's lines stay as planned (w3_replay 2026-10-24: shifting the
            # left's lines by +-6 mm failed 5 / 6 offsets near its reach limit); else the left follows the beaker
            drs = ([(None, True), (None, False)] + [(d, c) for d in RIGHT_YAW_DEG for c in (True, False)]
                   if fixed is not None else [(d, False) for d in yaws_r])
            for dr, comp in drs:
                if t_first is not None and time.time() - t_first > BEST_EXTRA_S:
                    break
                psi_h = (fixed["psi_h"] if dr is None
                         else float(np.arctan2(Hc[1] - bR[1], Hc[0] - bR[0])) + R_(dr))
                R_h = B.tool_R(psi_h, beta_r)
                a_h = R_h[:, 0]
                off = R_h @ W.b_off_local   # the measured in-hand offset at the handover (0 before the measurement)
                q_pu_, G_L_, dn_, ap_, G_H_ = q_pu, G_L, dn, ap, G_H   # this candidate's (no carry-over)
                if comp:
                    if np.linalg.norm(off) < 1e-6:
                        continue
                    G_H_ = G_H - off
                elif np.linalg.norm(off) > 1e-6:
                    G_L_ = G_L + off
                    try:
                        q_pu_ = bp.pl_L.ik(pre_up + off, R_l, [q_pu])
                        if q_pu_ is None:
                            raise PlanError("no IK")
                        dn_ = bp.pl_L.cart(q_pu_, pre_up + off, pre + off, R_l, "l_down_pre")
                        ap_ = bp.pl_L.cart(dn_[-1], pre + off, G_L_, R_l, "l_approach")
                    except PlanError:
                        count("left lines (measured beaker)")
                        continue
                try:
                    stage = "carry"
                    carry = None
                    for q_s, psi_s, turn in carry_starts(lift[-1], G_lift, psi_r, beta_r):
                        for delay in B.CARRY_YAW_DELAYS:   # the yaw turn later along the line (the pour's r_carry:
                            try:                           # the grasp yaw 10 deg off radial has IK only with the turn late)
                                carry = turn + bp.cart_yaw(q_s, G_lift, G_H_, psi_s, psi_h, beta_r, "r_carry", delay)
                                break
                            except PlanError as e_:
                                err_ = e_
                        if carry is not None:
                            break
                    if carry is None:
                        raise err_
                    stage = "retreat"
                    try:   # back along the approach, then up
                        rr = bp.pl_R.cart(carry[-1], G_H_, G_H_ - RETREAT * a_h, R_h, "r_hretreat")
                        ru = bp.pl_R.cart(rr[-1], G_H_ - RETREAT * a_h, G_H_ - RETREAT * a_h + [0, 0, PRE_UP], R_h,
                                          "r_hup")
                    except PlanError:   # the open fingers (88 mm) straight up past the lip (60 mm), then back
                        up_ = G_H_ + [0.0, 0.0, RETREAT]
                        rr = bp.pl_R.cart(carry[-1], G_H_, up_, R_h, "r_hretreat")
                        ru = bp.pl_R.cart(rr[-1], up_, up_ - PRE_UP * a_h, R_h, "r_hup")
                except PlanError as e:
                    count(f"right {stage} line: {str(e).split(':')[1].split()[0] if ':' in str(e) else e}")
                    continue
                qRH = carry[-1]
                hand = [seg("r_carry", "right", "cart", carry, False, "right"),
                        seg("l_open", "left", "grip", [], True, "right", grip=LEFT_OPEN),
                        seg("l_above_pre", "left", "joint", [q_pu_], True, "right", near=True),
                        seg("l_down_pre", "left", "cart", dn_, True, "right", near=True),
                        seg("l_approach", "left", "cart", ap_, True, "right", near=True, straddle=("left",)),
                        seg("l_close", "left", "grip", [], False, "both", near=True, grip=0),
                        seg("r_hopen", "right", "grip", [], True, "both", near=True, grip=0.088),
                        seg("r_hretreat", "right", "cart", rr, True, "left", near=True, straddle=("right",)),
                        seg("r_hup", "right", "cart", ru, True, "left", near=True)]
                if PRE_UP_L == 0.0:   # pre_up == pre: l_down_pre would not move (hr11: the same q before and after)
                    hand = [x for x in hand if x.name != "l_down_pre"]
                hs = {x.name: x for x in hand}
                bad = (_static(bp, W, hs["l_close"], {"left": ap_[-1], "right": qRH},
                               {"left": "beaker", "right": "beaker"})
                       + _static(bp, W, hs["l_above_pre"], {"left": q_pu_, "right": qRH},
                                 {"left": "open", "right": "beaker"}))
                if bad:
                    count("left grasp: " + bad[0].split()[0])
                    best = reasons.setdefault("_closest", {})
                    for x in bad:
                        k_, v_ = x.split()[0], float(x.split()[1].rstrip("cm"))
                        best[k_] = max(best.get(k_, -9), v_)
                    continue
                segs = right0 + hand
                accs = []
                bad = check_all(bp, W, segs, q0, grip0 if fixed is None else {"left": grip0["left"],
                                                                               "right": "beaker"}, stop_first=True,
                                acc_out=accs)
                if bad:
                    count("dense " + bad[0].split(":")[0] + ": " + bad[0].split(":")[1].split()[0])
                    if os.environ.get("HANDOVER_DIAG"):
                        print("[diag]", np.round(Hc, 3).tolist(), "L yaw", round(D(psi_l)), "pitch", pdeg, "hL", hL,
                              "R yaw", round(D(psi_h)), "pitch", round(D(beta_r)), "->", bad[:2], flush=True)
                    continue
                gap = min((m.get("pika_pika", np.inf) for x, m in zip(segs, accs) if x.name in BOTH),
                          default=np.inf)
                cands.append(dict(gap=gap, segs=segs, G_L=G_L_, psi_l=psi_l, pdeg=pdeg, hL=hL, bL=W.bL_local,
                                  psi_h=psi_h, comp=comp, off=off, dyaw=dyaw, pb=pb, dr=dr))
                t_first = time.time() if t_first is None else t_first
        for c in sorted(cands, key=lambda c: -c["gap"]):   # the widest handover gap with a give point
            W.bL_local, W.hL = c["bL"], c["hL"]
            segs, psi_l, pdeg, hL = c["segs"], c["psi_l"], c["pdeg"], c["hL"]
            gv = _give(bp, W, segs, c["G_L"], psi_l, R_(pdeg), hL, grip0, count, q0, prefer=pf)
            if gv is None:
                if os.environ.get("HANDOVER_DIAG"):
                    print("[diag]", np.round(Hc, 3).tolist(), "L yaw", round(D(psi_l)), "pitch", pdeg, "hL", hL,
                          "R yaw", round(D(c["psi_h"])), "pitch", round(D(beta_r)), "-> handover OK, no give point",
                          flush=True)
                continue
            give, psi_h, off = gv[0], c["psi_h"], c["off"]
            info = dict(hand=Hc.tolist(), give=give, psi_r=float(psi_r), psi_h=float(psi_h), beta_r=float(beta_r),
                        right_comp=bool(c["comp"]), right_comp_mm=np.round(off * 1000, 1).tolist() if c["comp"] else None,
                        left_yaw=float(D(psi_l)), left_pitch=float(pdeg), left_h=float(hL), t=time.time() - t0,
                        left_dyaw=float(c["dyaw"]), pre_back=float(c["pb"]),
                        right_dyaw=None if c["dr"] is None else float(c["dr"]), give_xy=list(gv[1]),
                        give_z=float(gv[2]), give_dyaw=float(gv[3]), pika_gap=float(c["gap"]), n_passing=len(cands))
            log(f"[handover] plan: handover point {np.round(Hc, 3).tolist()} (beaker bottom), right yaw "
                f"{D(psi_r):.0f} -> {D(psi_h):.0f} deg during the carry, left yaw {D(psi_l):.0f} pitch {pdeg:g} "
                f"grasp {hL * 1000:.0f} mm above the bottom, give point {np.round(give, 3).tolist()}, handover "
                f"Pika-Pika {c['gap'] * 100:.2f} cm (widest of {len(cands)} passing) ({time.time() - t0:.1f} s)")
            return segs, info
    closest = reasons.pop("_closest", {})
    top = dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8])
    if closest:
        top["closest static (cm)"] = closest
    raise PlanError(f"no handover passes the checks ({time.time() - t0:.0f} s): {top}")


def _left_lines(bp, G_L, R_l, a_l, pbs_l):
    """the left's approach to the grasp G_L: (pre-back, pre, pre_up, q_pu, l_down_pre, l_approach) or the failure"""
    # no "from above" for the left: above its grasp is the right's hand (pitched down onto the beaker)
    for pb in pbs_l:
        pre, pre_up = G_L - pb * a_l, G_L - pb * a_l + [0.0, 0.0, PRE_UP_L]
        q_pu = bp.pl_L.ik(pre_up, R_l, [bp.park])
        if q_pu is not None:
            break
    if q_pu is None:
        return "left no IK"
    try:
        dn = bp.pl_L.cart(q_pu, pre_up, pre, R_l, "l_down_pre")
        ap = bp.pl_L.cart(dn[-1], pre, G_L, R_l, "l_approach")
    except PlanError:
        return "left lines"
    return pb, pre, pre_up, q_pu, dn, ap


def _give(bp, W, segs, G_L, psi_l, beta_l, hL, grip0, count, q0, prefer=None):
    """append the left's give / release / back / park for the first give point whose segments pass from the end
    state of segs; returns (the give point (beaker bottom), give xy, z, yaw) or None (segs unchanged). The give line
    turns the yaw psi_l -> the give yaw about the vertical only (the beaker stays upright). prefer: an earlier plan's
    give choices first"""
    pf = prefer or {}
    sc = bp.sc
    base = bp.chain.base_T("left")[:3, 3]
    q = {a: np.asarray(q0[a], float) for a in ARMS}
    for s_ in segs:
        if s_.wps:
            q[s_.arm] = np.asarray(s_.wps[-1], float)
    g_end = grip_after(segs, len(segs), grip0)
    tubes = [np.asarray(sc.tube_xy, float)] + [np.r_[t_[0], t_[1]] for t_ in getattr(sc, "obst_tubes", ())]

    def path_clear(p):   # min distance of the standing tubes to the line handover -> give point (xy)
        a_, b_ = np.asarray(G_L[:2], float), np.asarray(p, float)
        ab = b_ - a_
        return min(np.linalg.norm(a_ + np.clip(np.dot(t_ - a_, ab) / max(np.dot(ab, ab), 1e-12), 0, 1) * ab - t_)
                   for t_ in tubes)
    gxy = list(GIVE_XY)
    for (gx, gy), gz, dyaw in itertools.product(_first(gxy, pf.get("give_xy")), _first(GIVE_Z, pf.get("give_z")),
                                                _first(GIVE_YAW_DEG, pf.get("give_dyaw"))):
        P = np.r_[gx, gy, sc.table_z + gz]
        G_P = P + [0.0, 0.0, hL]
        psi_g = np.arctan2(G_P[1] - base[1], G_P[0] - base[0]) + R_(dyaw)
        psi_g = psi_l + (psi_g - psi_l + np.pi) % (2 * np.pi) - np.pi   # the short way round
        R_l = B.tool_R(psi_g, beta_l)
        a_l = R_l[:, 0]
        # a joint-space move, not a line: at the handover the wrist is near its singularity (a straight line's first
        # step jumps ~9 deg); seeded from the handover q the wrist stays level, the dense check bounds the lean
        give = []
        if path_clear((gx, gy)) < GIVE_PATH_CLEAR:   # via a point in front of the nearest standing tube (the side
            a_, ab = np.asarray(G_L[:2], float), np.r_[gx, gy] - np.asarray(G_L[:2], float)   # of the handover)
            t_ = min(tubes, key=lambda t_: np.linalg.norm(
                a_ + np.clip(np.dot(t_ - a_, ab) / max(np.dot(ab, ab), 1e-12), 0, 1) * ab - t_))
            ya = np.radians(sc.rack_yaw_deg)
            n_ = np.r_[-np.sin(ya), np.cos(ya)]
            n_ = n_ * (np.sign(np.dot(a_ - t_, n_)) or -1.0)
            G_V = np.r_[t_ + GIVE_VIA_CLEAR * n_, max(G_L[2], G_P[2])]
            psi_v = psi_l + ((np.arctan2(G_V[1] - base[1], G_V[0] - base[0]) - psi_l + np.pi) % (2 * np.pi) - np.pi)
            q_v = bp.pl_L.ik(G_V, B.tool_R(psi_v, beta_l), [q["left"]])
            if q_v is None:
                count("give via no IK")
                continue
            give = [q_v]
        q_g = bp.pl_L.ik(G_P, R_l, [give[-1] if give else q["left"]])
        if q_g is None:
            count("give no IK")
            continue
        give = give + [q_g]
        try:
            back = bp.pl_L.cart(give[-1], G_P, G_P - RETREAT * a_l, R_l, "l_back")
            up = bp.pl_L.cart(back[-1], G_P - RETREAT * a_l, G_P - RETREAT * a_l + [0, 0, PRE_UP], R_l, "l_up")
        except PlanError:
            count("give lines")
            continue
        # the right parks only after the left has carried the beaker away (at the handover the arms are within
        # the coarse capsule distance: r_park first failed arm_arm)
        tail = [seg("l_give", "left", "joint", give, False, "left", near=True),
                seg("r_park", "right", "joint", [bp.park], True, "left"),
                seg("l_release", "left", "grip", [], True, "left", grip=LEFT_OPEN),
                seg("l_back", "left", "cart", back, True, None),
                seg("l_up", "left", "cart", up, True, None),
                seg("l_park", "left", "joint", [bp.park], True, None)]
        bad = check_all(bp, W, tail, q, g_end, stop_first=True)
        if bad:
            count("give " + bad[0].split(":")[0] + ": " + bad[0].split(":")[1].split()[0])
            continue
        segs += tail
        return P.tolist(), (gx, gy), gz, dyaw
    return None


# plan-time dense checks in parallel (user 2026-10-25, hr15: the plan at the LOOK pose and the in-hand re-plan idled
# 42 / 14 s; a passing candidate spends ~85 % in check_seg, segment after segment on one core): check_all's segments
# (Cartesian ones in CHECK_CHUNK-waypoint pieces, each from its previous waypoint) run the UNCHANGED check_seg in spawn
# workers; the metrics merge (min / max) and the violations are the serial ones (check_eq: identical). Only the plan
# verdict: run_seg re-checks every segment serially before it streams it, no streamed sample comes from a worker. No
# pool (Mac, not started yet, failed): serial as before
CHECK_WORKERS = 12
CHECK_CHUNK = 4
CHECK_TIMEOUT = 60.0   # s for one check_all; then the pool is dropped and the check runs serially
_CHK = {"pool": None}
_CHK_CACHE = {}   # worker: context key -> (bp, W, pour_tube.SPEED_MODE of the parent)


def _chk_task(a):
    key, blob, s_, q, grip = a
    if key not in _CHK_CACHE:
        _CHK_CACHE.clear()
        _CHK_CACHE[key] = pickle.loads(blob)
    bp, W, PT.SPEED_MODE = _CHK_CACHE[key]   # (review 2026-10-25: a spawn worker never ran parse: --classic-speed)
    acc = {}
    _, bad = check_seg(bp, W, s_, q, grip, acc)
    return acc, [x for x in bad if x.startswith("safety layer")]


@_w_locked
def _check_par(bp, W, segs, q0, grip0, acc_out=None):
    """check_all's violations per segment from the worker pool; None: no pool. acc_out (list): the merged metrics per
    segment"""
    pool = _CHK["pool"]
    if pool is None:
        return None
    w2 = copy.copy(W)
    w2._fk = {}
    ns = SimpleNamespace(sl=bp.sl, sl_near=bp.sl_near, o=bp.o, pl_L=SimpleNamespace(g=bp.pl_L.g),
                         pl_R=SimpleNamespace(g=bp.pl_R.g))   # what seg_samples reads
    blob = pickle.dumps((ns, w2, PT.SPEED_MODE), protocol=pickle.HIGHEST_PROTOCOL)
    key = hashlib.blake2b(blob, digest_size=16).hexdigest()
    q = {a: np.asarray(q0[a], float) for a in ARMS}
    tasks, owner = [], []
    for k, s_ in enumerate(segs):
        g = grip_after(segs, k, grip0)
        n = CHECK_CHUNK if s_.kind == "cart" else max(1, len(s_.wps))
        for i in range(0, max(1, len(s_.wps)), n):
            c = copy.copy(s_)
            c.wps = list(s_.wps[i:i + n])
            qc = dict(q)
            if i:
                qc[s_.arm] = np.asarray(s_.wps[i - 1], float)
            tasks.append((key, blob, c, qc, g))
            owner.append(k)
        if s_.wps:
            q[s_.arm] = np.asarray(s_.wps[-1], float)
    cost = [len(t[2].wps) if t[2].kind == "cart" else 8 * len(t[2].wps) for t in tasks]   # joint ~ 8 cart waypoints
    order = sorted(range(len(tasks)), key=lambda i: -cost[i])   # the longest first
    try:
        res = pool.map_async(_chk_task, [tasks[i] for i in order], chunksize=1).get(CHECK_TIMEOUT)
    except Exception as e:   # noqa: BLE001 - a dead / stuck worker: serial from now on (slower, the same verdict)
        print(f"[handover] check pool failed ({e!r}): serial checks")
        _CHK["pool"] = None
        pool.terminate()
        return None
    out = [None] * len(tasks)
    for i, r in zip(order, res):
        out[i] = r
    acc, saf = [{} for _ in segs], [[] for _ in segs]
    for k, (m, sb) in zip(owner, out):   # task order = sample order within a segment
        B.bmerge(acc[k], m)
        if sb and not saf[k]:
            saf[k] = sb
    if acc_out is not None:
        acc_out[:] = acc
    return [saf[k] or violations(acc[k], s_, W.pika_extra) for k, s_ in enumerate(segs)]


def _chk_warm(_=None):
    import scipy.spatial   # noqa: F401
    return os.getpid()


def _start_check_pool():
    """spawn CHECK_WORKERS workers in a thread (as the fit pool: no handle of this process reaches them); _CHK["pool"]
    once warm"""
    import multiprocessing as mp
    if sys.platform == "darwin" or CHECK_WORKERS <= 1 or _CHK["pool"] is not None:
        return

    def mk():
        pool = None
        try:
            pool = mp.get_context("spawn").Pool(CHECK_WORKERS, initializer=B._worker_signals)
            pool.map(_chk_warm, range(CHECK_WORKERS))
            _CHK["pool"] = pool
        except Exception as e:   # noqa: BLE001
            print(f"[handover] check pool not started ({e!r}): serial checks")
            if pool is not None:
                pool.terminate()
    threading.Thread(target=mk, daemon=True).start()


def _stop_check_pool():
    pool, _CHK["pool"] = _CHK["pool"], None
    if pool is not None:
        pool.terminate()


def check_all(bp, W, segs, q0, grip0, stop_first=False, acc_out=None):
    """every segment from q0 in order (the state advances along the planned waypoints) -> violations. acc_out (list):
    the merged metrics per checked segment"""
    per = _check_par(bp, W, segs, q0, grip0, acc_out)
    if per is not None:
        bad = []
        for s_, b_ in zip(segs, per):
            bad += [f"{s_.name}: {x}" for x in b_]
            if bad and stop_first:
                break
        return bad
    q = {a: np.asarray(q0[a], float) for a in ARMS}
    bad = []
    for k, s_ in enumerate(segs):
        acc = {}
        _, b_ = check_seg(bp, W, s_, q, grip_after(segs, k, grip0), acc)
        if acc_out is not None:
            acc_out.append(acc)
        bad += [f"{s_.name}: {x}" for x in b_]
        if bad and stop_first:
            return bad
        if s_.wps:
            q[s_.arm] = np.asarray(s_.wps[-1], float)
    return bad


# ---------------------------------------------------------------------------------------------- parallel moves
# user 2026-10-24: "move both arms together whenever possible; after the handover the right goes straight to the face".
# A pair of joint chains runs in two threads only if every segment passes check_seg with the other arm static at BOTH
# its chain's start and end, and the swept volumes of the two chains (links, Pika spheres, the held beaker) stay
# >= B.PAR_CLEAR apart (pour_bimanual's rule: then any timing is collision free). Else sequential, as before
PAR_HANDOVER = True   # --no-par-handover


def _swept(W, arm, chain, open_, holder):
    """voxelised swept spheres (centres, radii) of one arm over its sample lists; holder: who holds the beaker"""
    g = W.g[arm]
    pts, rad = [], []
    for qs in chain:
        for qq in list(qs[::B.PAR_STEP]) + list(qs[-1:]):
            T, _, _ = W.fk(arm, qq)
            P, r = g.arm_pts(qq)
            pts.append(P)
            rad.append(np.full(len(P), r))
            S, rs, _ = g.spheres(T, open_)
            pts.append(S)
            rad.append(rs)
            if holder == arm:
                c, b = W.left_beaker(qq) if arm == "left" else W.beaker_pose(qq)[:2]
                ax = c + np.linspace(0.0, W.sc.beaker_h, 9)[:, None] * b
                pts.append(ax)
                rad.append(np.full(len(ax), W.sc.beaker_d / 2))
    P, r = np.concatenate(pts), np.concatenate(rad)
    key = np.floor(P / B.PAR_VOX).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    rmax = np.zeros(len(uk))
    np.maximum.at(rmax, inv.reshape(-1), r)
    return (uk + 0.5) * B.PAR_VOX, rmax + B.PAR_VOX * np.sqrt(3) / 2


def swept_clearance(W, left_chain, right_chain, open_, holder):
    """least distance (m) between the two arms' swept volumes; open_: {arm: fingers open}"""
    cl, rl = _swept(W, "left", left_chain, open_["left"], holder)
    cr, rr = _swept(W, "right", right_chain, open_["right"], holder)
    best = np.inf
    for k in range(0, len(cl), 512):
        d = np.linalg.norm(cl[k:k + 512, None] - cr[None], axis=2) - rl[k:k + 512, None] - rr[None]
        best = min(best, float(d.min()))
    return best


def check_chain(bp, W, segs, q, other_qs, grip):
    """one arm's segments from q (dict) in order, each checked with the other arm static at every q in other_qs ->
    (sample lists, violations)"""
    arm = segs[0].arm
    ot = B.OTHER[arm]
    out, bad, qa = [], [], np.asarray(q[arm], float)
    for s_ in segs:
        qs_ = None
        for qo in other_qs:
            qq, b_ = check_seg(bp, W, s_, {arm: qa, ot: np.asarray(qo, float)}, grip)
            bad += [f"{s_.name} (other at {np.round(D(qo), 0).tolist()}): {x}" for x in b_]
            qs_ = qq if qs_ is None else qs_
        if bad:
            return out, bad
        out.append(qs_)
        if s_.wps:
            qa = np.asarray(s_.wps[-1], float)
    return out, bad


GATE_LAG_S = 0.3   # a gated start waits this much longer than the planned index: the arm lags its command; and the
#                    leader's MEASURED q must be nearest a sample >= i (review 2026-10-24: a lagging arm)


def gate_index(W, lead_qs, follow_chain, open_, holder, lead):
    """smallest index i into the leader's samples such that the leader's REST (lead_qs[i:]) and the follower's chain
    keep the swept clearance >= B.PAR_CLEAR (bisection: the clearance only grows with i), or None. The follower then
    starts once the leader commanded sample i (+ GATE_LAG_S): until then it stands where the leader's path was checked
    against it, after that any timing is collision free"""
    def ok(i):
        ch = [lead_qs[i:]]
        L, R = (ch, follow_chain) if lead == "left" else (follow_chain, ch)
        return swept_clearance(W, L, R, open_, holder) >= B.PAR_CLEAR
    hi = len(lead_qs) - 1
    if not ok(hi):
        return None
    lo = 0
    if ok(lo):
        return 0
    while hi - lo > B.PAR_STEP:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def run_par(arms, enable, jobs, log, gate=None):
    """stream {arm: [(name, samples), ...]} in one thread per arm; a failure / the stop file in one stops the other
    at its next sample (pour_bimanual.stream_path_ev). gate (leader arm, i): the other arm starts only once the
    leader's FIRST segment commanded sample i + GATE_LAG_S (gate_index)"""
    import threading
    ev, go, errs = threading.Event(), threading.Event(), []
    if gate is None:
        go.set()
    for arm in jobs:   # enable (LogArm wrap) before the threads read arms[arm]
        enable(arm)

    def worker(arm, lst):
        try:
            if gate is not None and arm != gate[0]:
                while not go.wait(0.01):
                    if ev.is_set():
                        return
                print(f"[handover] {arm} starts (gated on the {gate[0]} at sample {gate[1]})", flush=True)
            for j, (name, qs) in enumerate(lst):
                prog = None
                if gate is not None and arm == gate[0] and j == 0:
                    i_go, Q = gate[1] + GATE_LAG_S * PT.HZ, np.asarray(qs, float)

                    def prog(u, arm=arm, i_go=i_go, Q=Q):
                        if u >= i_go and not go.is_set():
                            qm = np.asarray(arms[arm].read_q(), float)
                            if int(np.argmin(np.linalg.norm(Q - qm, axis=1))) >= gate[1]:
                                go.set()
                B.stream_path_ev(arms[arm], qs, name, ev, ramp_s=PT.seg_ramp(name), progress=prog)
                go.set()
                print(f"[handover] {name} done: {arm} q {np.round(D(arms[arm].read_q()), 2).tolist()}", flush=True)
                log["segments"].append(dict(name=name, arm=arm, n=len(qs), parallel=True))
        except BaseException as e:   # noqa: BLE001
            errs.append(e)
            ev.set()
    th = [threading.Thread(target=worker, args=(arm, lst), daemon=True) for arm, lst in jobs.items()]
    t0 = time.time()
    for t in th:
        t.start()
    try:
        for t in th:
            t.join()
    except BaseException:   # Ctrl-C in the main thread: stop both streams too
        ev.set()
        for t in th:
            t.join(2.0)
        raise
    if errs:
        raise errs[0]
    return time.time() - t0


# ---------------------------------------------------------------------------------------------- real
def wait_release(path, gr):
    """hold until the operator confirms that the person holds the beaker: the file path appears (or a typed yes on a
    terminal); the stop file aborts (nothing released)"""
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    if os.path.exists(path):
        os.remove(path)
    print(f"[handover] HOLDING the beaker at the give point. When the person HOLDS it: touch {path}"
          + (" or type yes" if sys.stdin.isatty() else ""), flush=True)
    import select
    while True:
        if stop_requested():
            raise Halt(f"{STOP_FILE} present while waiting for the person (beaker still held)")
        if os.path.exists(path):
            os.remove(path)
            return
        if sys.stdin.isatty():
            r, _, _ = select.select([sys.stdin], [], [], 0.2)
            if r and sys.stdin.readline().strip().lower() == "yes":
                return
        else:
            time.sleep(0.2)


class _Stamped:
    """a stdout wrapper: each line starts with the seconds since run_real started"""

    def __init__(self, f):
        self.f, self.t0, self.bol = f, time.time(), True

    def write(self, x):
        out = []
        for ch in x.splitlines(keepends=True):
            if self.bol:
                out.append(f"[t={time.time() - self.t0:7.1f}] ")
            out.append(ch)
            self.bol = ch.endswith("\n")
        return self.f.write("".join(out))

    def flush(self):
        self.f.flush()

    def __getattr__(self, k):
        return getattr(self.f, k)


def close_io(grs, cams):
    """run_real's exit: the Pika serial ports (gr.close(): reader thread + port only, NEVER a jaw command: the jaws
    keep their last command) and the camera pipelines (VideoRec's _LockedCam -> SimIntrinsics -> the raw cam's
    .pipe.stop(); real_env has no camera close). Every call guarded: a failing close never hides the halt report.
    Call it after vid.stop() (the recorder reads the cams)"""
    for arm, gr in list((grs or {}).items()):
        try:
            gr.close()
        except Exception as e:   # noqa: BLE001
            print(f"[handover] {arm} Pika close failed ({type(e).__name__}: {e})", flush=True)
    for n, c in list((cams or {}).items()):
        raw = c
        for _ in range(4):   # unwrap _LockedCam / SimIntrinsics (both keep the wrapped camera in .cam)
            if getattr(raw, "cam", None) is None:
                break
            raw = raw.cam
        try:
            if callable(getattr(raw, "close", None)):
                raw.close()
            elif getattr(raw, "pipe", None) is not None:
                raw.pipe.stop()
        except Exception as e:   # noqa: BLE001
            print(f"[handover] {n} stop failed ({type(e).__name__}: {e})", flush=True)


FIT_WORKERS = 8


def _warm(_=None):
    from ultra_lavira_piper.tools import pour_vision   # noqa: F401 (scipy / cv2 imported once per worker)
    import scipy.optimize   # noqa: F401
    return os.getpid()


def _start_fit_pool():
    """spawn (fresh interpreters: no CUDA / CAN / serial / camera handle reaches them) FIT_WORKERS workers in a thread,
    pour_vision.FIT_POOL once they are warm; until then (or on any failure) the fits run serially as before"""
    import multiprocessing as mp
    import threading
    if sys.platform == "darwin" or FIT_WORKERS <= 1:
        return

    def mk():
        pool = None
        try:
            pool = mp.get_context("spawn").Pool(FIT_WORKERS, initializer=B._worker_signals)
            pool.map(_warm, range(FIT_WORKERS))
            B.V.FIT_POOL = pool
        except Exception as e:   # noqa: BLE001
            print(f"[handover] fit pool not started ({e!r}): serial fits")
            if pool is not None:
                pool.terminate()
    threading.Thread(target=mk, daemon=True).start()


def run_real(a, bp, W, sc, o, cell):
    from ultra_lavira_piper import real_env as RE
    from ultra_lavira_piper.calib import capture
    from ultra_lavira_piper.calib.hw_arm import LogArm
    from ultra_lavira_piper.real_env import STOP_FILE, stop_requested
    if stop_requested():
        raise SystemExit(f"{STOP_FILE} present -> refusing")
    sys.stdout = _Stamped(getattr(sys.stdout, "f", sys.stdout) if isinstance(sys.stdout, _Stamped) else sys.stdout)   # every line "[t=  12.3] ..." (s since the start): the idle gaps, per step
    _start_check_pool()   # the plan's dense checks (the LOOK plan, the in-hand re-plan) in parallel workers
    _start_fit_pool()   # the rim fits (LOOK, in-hand, tilt) in parallel workers, warmed while the arms are still
    out = a.out or os.path.join("logs_bringup", time.strftime("handover_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    log = dict(segments=[])
    arms = capture.open_arms(cell, list(ARMS), control=False)
    q0 = {x: np.asarray(arms[x].read_q(), float) for x in ARMS}
    grip0 = {"left": "open", "right": "open"}
    g0 = [grip0]   # the gripper states at the start of the current segment list (run_seg)
    held = B.load_held(a.held_state) if a.held_state else None
    W.holder = None
    W.straddle, W.table_xy = (), None
    if held is not None:   # long sequence (2026-10-25): the right holds the beaker at H after the three pours
        dq = float(D(np.max(np.abs(q0["right"] - np.asarray(held["q_hold"], float)))))
        if dq > B.HELD_Q_TOL_DEG:
            raise SystemExit(f"[handover] --held-state: the right is {dq:.1f} deg from its hold pose: nothing moved")
        q_look, qs = None, []
        print(f"[handover] HELD START: the right holds the beaker at H ({dq:.2f} deg from the recorded pose; tubes "
              f"poured {held.get('tubes', [])}, ~{held.get('liquid_ml', 0):g} ml): in-hand measurement, then the "
              f"handover re-planned from there")
        try:   # b_local + the held_rim sanity check before any camera / Pika opens (and before r_hand_meas)
            held_segs = held_start(bp, W, q0, held)
        except PlanError as e:
            raise SystemExit(f"[handover] {e}: nothing moved")
    else:
        # 1. the right-wrist LOOK at the standing beaker (pour_bimanual's look pose + rim fit)
        rim0 = np.r_[sc.beaker_xy, sc.beaker_rim_z]
        looks, why = B.look_candidates(bp, q0["left"], rim0, W, log=print)
        if not looks:
            raise SystemExit(f"[handover] no right-wrist look pose ({why}): nothing moved")
        q_look = looks[0][1]
        s_look = seg("r_look", "right", "joint", [q_look], True, None)
        qs, bad = check_seg(bp, W, s_look, q0, grip0)
        if bad:
            raise SystemExit(f"[handover] look move fails the checks: {bad}")
    if a.release_mode == "la":   # before anything moves: the LA's key and the detector
        if not os.environ.get("DEEPSEEK_API_KEY"):
            raise SystemExit("[handover] --release-mode la needs DEEPSEEK_API_KEY (export DEEPSEEK_API_KEY=<your-key>, "
                             "or pass --release-mode confirm): nothing moved")
        import mediapipe   # noqa: F401
    cams, vid, grs, enabled = {}, None, {}, {x: False for x in ARMS}

    def release_io():   # pools, recorder, Pika ports, camera pipelines: each guarded (never a jaw / arm command)
        _stop_check_pool()
        if B.V.FIT_POOL is not None:
            B.V.FIT_POOL.terminate()
            B.V.FIT_POOL = None
        if vid is not None:
            try:
                vid.stop()
            except Exception as e:   # noqa: BLE001
                print(f"[handover] video stop failed ({type(e).__name__}: {e})", flush=True)
        close_io(grs, cams)

    try:   # a refusal before the confirm (Pika width, not confirmed, a camera error) still closes what opened
        cams = RE.make_real_cams(cell)
        if a.video:   # pour_bimanual's recorder: one mp4 per camera + the combined view in out
            from ultra_lavira_piper.tools.video_rec import VideoRec

            class _Env:   # VideoRec only needs .cams (it wraps them with its lock)
                pass
            _Env.cams = cams
            vid = VideoRec(_Env, out, a.video_fps)
            vid.start()
        cellg = dict(cell, grippers=dict(cell.get("grippers") or {}))
        for arm in ARMS:
            if cellg["grippers"].get(arm) is not None:
                cellg["grippers"][arm] = dict(cellg["grippers"][arm], current_a=float(a.beaker_grip_current))
                if held is not None and arm == "right" and held.get("right_cmd_w") is not None:
                    # the held beaker: the right Pika starts on the last squeeze command (never relaxed in between)
                    cellg["grippers"][arm]["init_width"] = float(held["right_cmd_w"])
            gr, port, w0 = PT.open_pika(cellg, arm)
            grs[arm] = gr
            print(f"[handover] {arm} Pika {port}: {w0 * 1000:.1f} mm")
            if arm == "right":
                d_b = sc.beaker_contact_d(o.beaker_grasp_h)
                in_hold = B.beaker_hold_w(d_b)[1] - 1e-9 <= w0 <= HANDOVER_HOLD_HI + 1e-9
                band = f"{B.beaker_hold_w(d_b)[1] * 1000:.1f}..{HANDOVER_HOLD_HI * 1000:.0f} mm"
                if held is not None and not in_hold:
                    raise SystemExit(f"[handover] held start: the right Pika reads {w0 * 1000:.1f} mm, outside "
                                     f"{band}: holding the beaker? nothing moved")
                if held is None and in_hold:   # A4.2: the standing-beaker path (r_look) while the right holds it
                    raise SystemExit(f"[handover] no --held-state but the right Pika reads {w0 * 1000:.1f} mm, inside "
                                     f"the beaker-hold band {band}: the right may HOLD the beaker (a halted pour 3 / a "
                                     f"stale held_state.json.inprogress?); refusing the standing-beaker path: nothing "
                                     f"moved")
        if not capture.confirm((f"[handover] right arm to the look pose ({len(qs)} samples), then the plan from the "
                                f"measured beaker." if held is None else
                                "[handover] the held beaker measured in the right hand at H, then the handover planned "
                                "from there.") + f" The arms move together only where the swept volumes stay >= "
                               f"{B.PAR_CLEAR * 100:.0f} cm apart. Stop: touch {STOP_FILE}"):
            raise SystemExit("[handover] not confirmed: nothing moved")
    except BaseException:
        release_io()
        raise

    def enable(arm):
        if not enabled[arm]:
            enabled[arm] = True
            arms[arm].enable()
            arms[arm] = LogArm(arms[arm], arm)

    cur = {}   # the current plan's give point (beaker bottom), for the watch

    def precheck(k, segs, q):
        """check segs[k] in a thread from q while a gripper action runs (neither arm moves then); run_seg uses it if
        the measured q is still within PRE_TOL (else it checks as before)"""
        import threading
        if k >= len(segs) or segs[k].kind not in ("joint", "cart") or segs[k].name in ("l_give", "r_park") + GONE:
            return
        box = {}

        def job():
            try:
                box["r"] = check_seg(bp, W, segs[k], q, grip_after(segs, k, g0[0]))
            except Exception as e:   # noqa: BLE001 (run_seg checks synchronously instead)
                box["e"] = e
        th = threading.Thread(target=job, daemon=True)
        th.start()
        cur["pre"] = (k, segs[k], q, th, box)

    def checked(s_, k, segs, q):
        """check_seg of segs[k] from q, or the precheck made from (nearly) the same q"""
        pre = cur.pop("pre", None)
        if pre is not None and pre[0] == k and pre[1] is s_:
            pre[3].join()
            if "r" in pre[4] and all(np.max(np.abs(q[x] - pre[2][x])) <= PRE_TOL for x in ARMS):
                return pre[4]["r"]
        return check_seg(bp, W, s_, q, grip_after(segs, k, g0[0]))

    def run_seg(s_, k, segs):
        q = {x: np.asarray(arms[x].read_q(), float) for x in ARMS}
        grip = grip_after(segs, k, g0[0])
        if s_.kind == "grip":
            gr = grs[s_.arm]
            if s_.grip == 0:   # slow close on the beaker body (pour_bimanual's right beaker close)
                d_obj = sc.beaker_contact_d(o.beaker_grasp_h if s_.arm == "right" else W.hL)
                gi = {}
                precheck(k + 1, segs, q)   # the next move checked while the fingers close (neither arm moves)
                w, wc = PT.grip_close_slow(gr, d_obj, a.grip_squeeze, w_floor=B.beaker_hold_w(d_obj)[0],
                                           w_stop=d_obj - a.beaker_squeeze_max, stall=True, info=gi)
                ok_h, why_h = B.beaker_holding(w, gi.get("why"), d_obj)
                if (not ok_h and s_.arm == "right" and w is not None and gi.get("why") in ("contact", "stall")
                        and B.beaker_hold_w(d_obj)[1] - 1e-9 <= w <= HANDOVER_HOLD_HI + 1e-9):
                    ok_h, why_h = True, (f"held at {w * 1000:.1f} mm: above the body window, contact detected "
                                         f"({gi.get('why')}), <= {HANDOVER_HOLD_HI * 1000:.0f} mm (handover rule)")
                print(f"[handover] {s_.name}: slow close, contact {wc}, {gi.get('why')} -> {w} ({why_h})")
                log["segments"].append(dict(name=s_.name, close=w, why=gi.get("why"), holding=ok_h))
                if not ok_h:
                    raise Halt(f"{s_.arm}: NOT HOLDING the beaker ({why_h})")
            else:
                _, bad_ = check_seg(bp, W, s_, q, grip)
                if bad_:
                    raise Halt(f"{s_.name}: open check fails at the measured q: {bad_}")
                watched = False
                if s_.name == "l_release" and a.release_mode == "la":
                    # the right follows the face, the LA decides (user decisions 2026-10-24): opens automatically
                    from ultra_lavira_piper.tools import handover_watch as HW
                    ctx = make_ctx()
                    ctx.give, ctx.per = tuple(cur["give"]), ctx.per or per_box.get("per")
                    rec = HW.watch_release(ctx)
                    watched = log["watch"]["moved"]
                    print(f"[handover] RELEASE decided: {rec.get('reason')} (conf {rec.get('confidence', '-')})",
                          flush=True)
                    q = {x: np.asarray(arms[x].read_q(), float) for x in ARMS}
                    _, bad_ = check_seg(bp, W, s_, q, grip)
                    if bad_:   # the right moved while watching
                        raise Halt(f"{s_.name}: open check fails after the watch: {bad_} (beaker still held)")
                elif s_.name == "l_release":
                    wait_release(a.confirm_file, gr)
                precheck(k + 1, segs, q)   # after this segment's own checks (W_LOCK), q after the watch
                w = PT.grip_open_slow(gr, s_.grip)
                print(f"[handover] {s_.name}: slow open -> {w}")
                if w is None or w < PT.open_min_w(s_.grip):
                    raise Halt(f"{s_.arm}: gripper did not open ({w})")
                if watched:   # the right parks with the left's back / up / park (unwatch, at the next segment)
                    cur["unwatch"] = True
            return
        qs_, bad_ = checked(s_, k, segs, q)
        if bad_:
            raise Halt(f"{s_.name}: measured-start path fails the checks: {bad_}")
        if (k + 1 < len(segs) and (s_.name, segs[k + 1].name) in CHAIN_STREAM and segs[k + 1].arm == s_.arm
                and segs[k + 1].wps):   # the next segment checked from this one's planned end, one stream
            q2 = dict(q, **{s_.arm: np.asarray(s_.wps[-1], float)})
            qs2, bad2 = check_seg(bp, W, segs[k + 1], q2, grip_after(segs, k + 1, g0[0]))
            if bad2:
                raise Halt(f"{segs[k + 1].name}: path fails the checks: {bad2}")
            qs_ = list(qs_) + list(qs2)   # plan_slow leaves out the start: qs2[0] is the first step after wps[-1]
            cur["chained"] = k + 1
            log["segments"].append(dict(name=segs[k + 1].name, arm=s_.arm, n=len(qs2), chained_to=s_.name))
        if stop_requested():
            raise Halt(f"{STOP_FILE} present")
        enable(s_.arm)
        PT.stream_path(arms[s_.arm], qs_, s_.name)
        print(f"[handover] {s_.name} done: {s_.arm} q {np.round(D(arms[s_.arm].read_q()), 2).tolist()}")
        log["segments"].append(dict(name=s_.name, arm=s_.arm, n=len(qs_)))

    per_box = {}

    def make_ctx():
        from ultra_lavira_piper.tools import handover_watch as HW
        if cur.get("ctx") is None:
            cur["ctx"] = HW.Ctx(H=sys.modules[__name__], bp=bp, W=W, sc=W.sc, spec=bp.spec, chain=bp.chain,
                                cell=cell, arms=arms, cams=cams, grip_left=grs["left"], give=tuple(cur["give"]),
                                enable=enable, confirm_file=a.confirm_file, person_xyz=a.person_xyz,
                                track=a.track, log=log, per=per_box.get("per"))
        return cur["ctx"]

    def watch_direct(s_, k, segs):
        """l_give and the right's move from the r_hup end STRAIGHT to the face-watch pose (user 2026-10-24: no park
        in between), together when check_chain + the swept clearance allow, else one after the other. Returns
        "both" (the right watches), "give" (only l_give ran: the old r_park + watch from park follow) or None"""
        if not (PAR_HANDOVER and a.release_mode == "la" and a.track):
            return None
        from ultra_lavira_piper.tools import handover_watch as HW
        wt = HW.Watcher(make_ctx())
        q = {x: np.asarray(arms[x].read_q(), float) for x in ARMS}
        grip = grip_after(segs, k, g0[0])
        ql, bad = check_chain(bp, W, [s_], q, [q["right"]], grip)
        if bad:
            raise Halt(f"{s_.name}: measured-start path fails the checks: {bad}")
        q_give = np.asarray(s_.wps[-1], float)
        person = np.asarray(a.person_xyz, float)
        seq = None
        for p in HW.WATCH_CAM_XYZ:
            p = np.asarray(p, float)
            qw = wt.ik_cam(p, person - p, q["right"])
            if qw is None:
                continue
            # r_watch with the full checks, the left at the give pose; the left's earlier samples are covered by the
            # gate: the right starts once the rest of l_give is >= PAR_CLEAR from the whole r_watch sweep
            qr, bad = check_chain(bp, W, [seg("r_watch", "right", "joint", [qw], True, "left")], q, [q_give], grip)
            if bad:
                continue
            if seq is None:
                seq = (p, qw)
            i0 = gate_index(W, ql[0], qr, {"left": False, "right": True}, "left", "left")
            if i0 is None:
                print(f"[handover] r_watch at {np.round(p, 3).tolist()}: no gate (swept clearance < "
                      f"{B.PAR_CLEAR * 100:.0f} cm even from the give pose)", flush=True)
                continue
            dt = run_par(arms, enable, {"left": [("l_give", ql[0])], "right": [("r_watch", qr[0])]}, log,
                         gate=("left", i0))
            print(f"[handover] l_give || r_watch (straight from the handover, the right starts at l_give sample "
                  f"{i0}/{len(ql[0])}) in {dt:.1f} s", flush=True)
            cur["ctx"].ready, cur["watch_q"] = p, qw
            return "both"
        run_seg(s_, k, segs)
        if seq is None:
            print("[handover] no direct watch pose: the right parks first", flush=True)
            return "give"
        q = {x: np.asarray(arms[x].read_q(), float) for x in ARMS}
        qs_, bad = check_seg(bp, W, seg("r_watch", "right", "joint", [seq[1]], True, "left"), q,
                             grip_after(segs, k + 1, g0[0]))
        if bad:
            print(f"[handover] direct r_watch fails from the measured q ({bad[:2]}): the right parks first", flush=True)
            return "give"
        enable("right")
        PT.stream_path(arms["right"], qs_, "r_watch")
        print(f"[handover] r_watch done (after l_give): right q {np.round(D(arms['right'].read_q()), 2).tolist()}")
        log["segments"].append(dict(name="r_watch", arm="right", n=len(qs_)))
        cur["ctx"].ready, cur["watch_q"] = seq
        return "both"

    def unwatch(segs, k):
        """after the release: the right watch -> park together with the left's l_back, l_up, l_park when the checks
        allow (returns the index after them), else the right parks first (returns k: the left's segments follow)"""
        q = {x: np.asarray(arms[x].read_q(), float) for x in ARMS}
        grip = {"left": "open", "right": "open"}
        s_p = seg("r_unwatch", "right", "joint", [bp.park], True, None)
        lefts = []
        for s_ in segs[k:]:
            if s_.name not in GONE or s_.arm != "left":
                break
            lefts.append(s_)
        if PAR_HANDOVER and lefts:
            l_ends = [q["left"]] + [np.asarray(s_.wps[-1], float) for s_ in lefts if s_.wps]
            ql, bad = check_chain(bp, W, lefts, q, [q["right"], bp.park], grip)
            qr, bad2 = check_chain(bp, W, [s_p], q, l_ends, grip)
            if not bad and not bad2:
                clr = swept_clearance(W, ql, qr, {"left": True, "right": True}, None)
                jl = [(s_.name, list(x)) for s_, x in zip(lefts, ql)]
                for i in range(len(jl) - 1, 0, -1):   # CHAIN_STREAM: one path (check_chain checked each from the
                    if (jl[i - 1][0], jl[i][0]) in CHAIN_STREAM:   # previous one's planned end, where it ends)
                        jl[i - 1:i + 1] = [(jl[i - 1][0], jl[i - 1][1] + jl[i][1])]
                if clr >= B.PAR_CLEAR:
                    dt = run_par(arms, enable, {"left": jl, "right": [("r_unwatch", qr[0])]}, log)
                    print(f"[handover] {[s_.name for s_ in lefts]} || r_unwatch (swept clearance {clr * 100:.1f} cm) "
                          f"in {dt:.1f} s", flush=True)
                    return k + len(lefts)
                print(f"[handover] after the release: swept clearance {clr * 100:.1f} cm < {B.PAR_CLEAR * 100:.0f}: "
                      f"one after the other", flush=True)
            else:
                print(f"[handover] after the release: no parallel ({(bad + bad2)[:2]}): one after the other",
                      flush=True)
        qs_, bad_ = check_seg(bp, W, s_p, q, grip)
        if bad_:
            raise Halt(f"r_unwatch fails the checks: {bad_} (the left has released)")
        PT.stream_path(arms["right"], qs_, "r_unwatch")
        print(f"[handover] r_unwatch done: right q {np.round(D(arms['right'].read_q()), 2).tolist()}")
        return k

    try:
        if held is not None:   # [r_hand_meas] + the fixed re-plan's first choices (held_start, before the cams opened:
            segs, info = held_segs   # W.b_local set and the held_rim prior checked there)
        else:
            run_seg(s_look, 0, [s_look])
            q_r = np.asarray(arms["right"].read_q(), float)
            _, lg = B.grab_static(cams["cam_right_wrist"], B.N_LOOK)
            m, v = B.look_rim(lg, bp, q_r)
            log["look"] = dict(ok=v["ok"], rim=None if m["xyz"] is None else m["xyz"].tolist(), reason=v["reason"])
            if not v["ok"]:
                raise Halt(f"LOOK: {v['reason']}")
            print(f"[handover] LOOK: rim {np.round(m['xyz'] * 1000, 1).tolist()} mm ({v['delta'] * 1000:.1f} mm from the "
                  f"estimate)")
            bp.sc = sc2 = replace(sc, beaker_xy=tuple(m["xyz"][:2]), beaker_rim_z=float(m["xyz"][2]))
            bp.pl_R.sc = bp.pl_L.sc = sc2
            W.sc = sc2
            q = {x: np.asarray(arms[x].read_q(), float) for x in ARMS}
            # the last run's choices first (load_hint); plan_handover dense-checked every segment of the plan it returns
            # (and run_seg checks each one again from the measured q right before it moves): no second check_all
            try:
                segs, info = plan_handover(bp, W, q, grip0=grip0, prefer=load_hint())
            except (TypeError, KeyError, IndexError, AttributeError) as e:   # a malformed hint file: the plain search
                print(f"[handover] plan hint ignored ({e!r})")
                segs, info = plan_handover(bp, W, q, grip0=grip0)
            save_hint(info)
        log["plan"] = info
        cur["give"] = info.get("give")
        if a.release_mode == "la":   # mediapipe built while the arms move (it took ~10 s in front of the watch)
            import threading

            def _mk():
                from ultra_lavira_piper.tools import handover_watch as HW
                try:
                    per_box["per"] = HW.Perception()
                except Exception as e:   # noqa: BLE001 (watch_release builds its own)
                    print(f"[handover] perception prebuild failed ({e}): built at the watch", flush=True)
            threading.Thread(target=_mk, daemon=True).start()
        k = 0
        while k < len(segs):
            s_ = segs[k]
            if s_.kind != "vision":
                if s_.name == "l_give" and watch_direct(s_, k, segs) is not None:
                    k += 1
                    continue
                if s_.name == "r_park" and cur.get("watch_q") is not None:
                    k += 1   # the right already watches the person (it parks after the release)
                    continue
                if s_.name in GONE and cur.pop("unwatch", False):
                    k = unwatch(segs, k)
                    continue
                run_seg(s_, k, segs)
                k = cur.pop("chained", k) + 1
                continue
            # r_hand_meas: the held rim in the right wrist (rigid in that camera) -> the in-hand offset -> the rest
            # re-planned with the beaker where it really is (the left's 10 mm finger clearance needs it)
            q = {x: np.asarray(arms[x].read_q(), float) for x in ARMS}
            _, rg = B.grab_static(cams["cam_right_wrist"], B.N_MEAS)
            prior = B.held_rim(W, q["right"])
            hm = B.measure_rim_cam(rg, bp.spec, bp.chain, "right", q["right"], prior, sc.beaker_d / 2,
                                   prior_max=B.HAND_SPAN, span=B.HAND_SPAN, dz_max=B.INHAND_DZ, zband=B.INHAND_DZ,
                                   starts=B.RIGHT_STARTS, keep_min=B.LOOK_KEEP_MIN)
            # the majority mode as at the LOOK (user decision after hr12 2026-10-25: 7/10 frames within 0.1 mm + 3 on
            # the other lip edge 3.2 mm off -> the 0.8 rule HALTed; the left's grasp keeps 10 mm finger clearance)
            log["inhand"] = dict(ok=hm["ok"], reasons=hm["reasons"], prior=prior.tolist(),
                                 rim=None if hm["xyz"] is None else hm["xyz"].tolist())
            if not hm["ok"]:
                raise Halt(f"in-hand rim (right wrist) refused: {hm['reasons'][:2]}; the right holds the beaker "
                           f"{o.beaker_lift * 100:.0f} cm above its spot")
            Tc = B.cam_T(bp.spec, bp.chain, "right", q["right"])
            Kr = B.V.K_of(B.V_SIM_F["cam_right_wrist"])
            ok_f = [(g_, f_["xyz"]) for g_, f_ in zip(rg, hm["fits"]) if not f_["why"]]
            pool = B.V.FIT_POOL
            if pool is not None:   # the tilt fits run while the re-plan below runs (the re-plan does not use them)
                tj = pool.map_async(B.V._tilt_one, [(g_, Tc, Kr, x_, sc.beaker_d / 2) for g_, x_ in ok_f])
            pre = cur.pop("pre", None)   # none expected (the vision step follows a move): W changes below
            if pre is not None:
                pre[3].join()
            Rt = W.fk("right", q["right"])[0][:3, :3]
            # horizontal only: the right-wrist rim height reads ~10 mm low on the STANDING beaker too (hr6 2026-10-24:
            # LOOK rim 65 mm above the table, ruler 75 mm; in-hand -10.0 mm; e36/e40/hr5 the same), so the in-hand
            # "drop" is the camera, not a slip; with it the left grasped ~10 mm too low (user, hr6)
            d_w = (hm["xyz"] - prior) * [1.0, 1.0, 0.0]
            log["inhand"]["dz_ignored"] = float(hm["xyz"][2] - prior[2])
            W.b_off_local = Rt.T @ d_w
            print(f"[handover] IN-HAND: held rim {np.round((hm['xyz'] - prior) * 1000, 1).tolist()} mm from the model "
                  f"(sd {np.round(hm['sd'] * 1000, 2).tolist()} mm); re-plan from here with its horizontal part",
                  flush=True)
            # the first plan's choices first; plan_handover dense-checks what it returns (no second check_all)
            segs2, info2 = plan_handover(bp, W, q, grip0=grip0, fixed=info, tmax=300.0, prefer=info)
            log["plan_inhand"] = info2
            tilts = None
            if pool is not None:
                try:
                    tilts = tj.get(timeout=30.0)
                except Exception as e:   # noqa: BLE001 (a lost worker: serial, as without the pool)
                    print(f"[handover] tilt fits in the pool failed ({e!r}): serial")
            if tilts is None:
                tilts = [B.V.rim_tilt(g_, Tc, Kr, x_, sc.beaker_d / 2)[0] for g_, x_ in ok_f]
            tilt = float(np.median(tilts)) if tilts else float("nan")
            log["inhand"]["tilt_deg"] = tilts
            print(f"[handover] IN-HAND tilt: median {tilt:.1f} deg over {len(tilts)} frames "
                  f"({np.round(tilts, 1).tolist()})", flush=True)
            if not tilt <= HAND_TILT_MAX_DEG:
                raise Halt(f"the held beaker is tilted {tilt:.1f} deg in the right hand (> {HAND_TILT_MAX_DEG:g}); "
                           f"the right holds it {o.beaker_lift * 100:.0f} cm above its spot")
            segs, k = segs2, 0
            cur["give"] = info2["give"]
            grip0 = g0[0] = {"left": grip0["left"], "right": "beaker"}
        if cur.pop("unwatch", False):   # no left segment followed the release (not in the current tail)
            unwatch(segs, len(segs))
        print("[handover] HANDOVER_DONE (both arms parked)", flush=True)
        rc = 0
    except (Halt, capture.StopRequested, RuntimeError) as e:
        print(f"[handover] HALT: {e}. The arms HOLD their last targets; nothing moves on its own.", flush=True)
        rc = 1
    except Exception as e:   # noqa: BLE001 - a ValueError / serial / camera error (pol_r4: b_local None at
        # r_hand_meas skipped the HALT line): the same hold report, with the traceback
        import traceback
        print(f"[handover] ERROR {type(e).__name__}: {e}", flush=True)
        traceback.print_exc(file=sys.stdout)
        print(f"[handover] HALT: {type(e).__name__}. The arms HOLD their last targets; nothing moves on its own.",
              flush=True)
        rc = 1
    finally:
        release_io()   # Pika serial close only (the jaws keep their last command), camera pipelines stopped
        try:
            with open(os.path.join(out, "handover.json"), "w") as fh:
                json.dump(log, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
        except Exception as e:   # noqa: BLE001
            print(f"[handover] handover.json not written ({type(e).__name__}: {e})", flush=True)
        sys.stdout.flush()
    if rc:
        for arm in ARMS:
            try:
                mot = "on" if enabled[arm] else "never enabled"
                print(f"[handover] the {arm} arm HOLDS its last target (motors {mot}), now "
                      f"{np.round(D(arms[arm].read_q()), 2).tolist()} deg; gripper keeps its last command"
                      + (" (the right may hold the beaker)" if arm == "right" else ""))
            except Exception as e:   # noqa: BLE001
                print(f"[handover] {arm} arm state unreadable ({type(e).__name__}: {e})")
        print(f"[handover] inspect; continue by hand with calib.hw_arm goto (estop --clear first if the stop file was "
              f"used). Release by hand only with the beaker supported. Log: {out}", flush=True)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--confirm-file", default="/tmp/handover_release")
    ap.add_argument("--left-grasp-mm", default=None, help="the left's grasp heights above the beaker bottom, e.g. 16,14")
    ap.add_argument("--left-pitch-deg", default=None, help="the left's grasp pitches at the handover, e.g. 0,10,20")
    ap.add_argument("--release-mode", choices=("la", "confirm"), default="la",
                    help="la: the right follows the face, the LA decides and the left opens automatically (user "
                         "2026-10-24); confirm: wait for the confirm file / a typed yes")
    ap.add_argument("--person-xyz", default="-0.85,0.0,1.45", help="prior face position (world) for the watch pose")
    ap.add_argument("--no-track", dest="track", action="store_false", help="la mode without the face following")
    ap.add_argument("--no-par-handover", dest="par", action="store_false",
                    help="one arm at a time (no l_give || r_watch, no unwatch || l_back..l_park)")
    h, rest = ap.parse_known_args(argv)
    global LEFT_GRASP_H, LEFT_PITCH_DEG, PAR_HANDOVER
    if h.left_grasp_mm:
        LEFT_GRASP_H = tuple(float(v) / 1000 for v in h.left_grasp_mm.split(","))
    if h.left_pitch_deg:
        LEFT_PITCH_DEG = tuple(float(v) for v in h.left_pitch_deg.split(","))
    PAR_HANDOVER = h.par
    a = B.parse(rest)
    a.confirm_file = h.confirm_file
    a.release_mode, a.track = h.release_mode, h.track
    a.person_xyz = tuple(float(v) for v in h.person_xyz.split(","))
    sc, o = B.scene_opts(a)
    if a.held_state:   # the beaker as measured at the first pour's LOOK, its grasp; the handover measures the
        sc, o = B.held_scene(B.load_held(a.held_state), sc, o)   # in-hand offset itself (no carried one)
        o = replace(o, b_off0=(0.0, 0.0, 0.0))
    # every tube in the rack is an obstacle (nothing is held): the --tube-xy one joins --obstacle-tube
    sc = replace(sc, obst_tubes=tuple(sc.obst_tubes) + ((sc.tube_xy[0], sc.tube_xy[1], sc.tube_top_z, sc.tube_d),),
                 tube_open_w=LEFT_OPEN)
    cell, spec, sl, sln = B.load_bi(a.cell, a.spec)
    from ultra_lavira_piper.tools import gpu_ik
    gik = gpu_ik.make(sl, a.ik, a.ik_seeds)
    q0 = {x: R_(PT.PARK_DEG) for x in ARMS}   # --real: run_real plans from the measured start
    bp = B.BiPlanner(sl, sln, sc, o, q0, gik)
    bp.u_local = np.array([0.0, 0.0, 1.0])
    W = HWorld(sl, sc, o, bp.u_local, None)
    if a.real:
        return run_real(a, bp, W, sc, o, cell)   # 0 / 1 (__main__ exits with it)
    g0 = {"left": "open", "right": "open"}
    if a.held_state:   # offline: the right holds the beaker at the recorded H, the left parked (no in-hand offset)
        q0["right"] = np.asarray(B.load_held(a.held_state)["q_hold"], float)
        _, fx = held_start(bp, W, q0, B.load_held(a.held_state))
        segs, info = plan_handover(bp, W, q0, grip0=g0, fixed=fx, prefer=fx)
        g0 = {"left": "open", "right": "beaker"}
    else:
        segs, info = plan_handover(bp, W, q0)
    bad = check_all(bp, W, segs, q0, g0)
    q = {x: np.asarray(q0[x], float) for x in ARMS}
    print("  segment      arm   kind  holder #wp | min cm: pika_pika arm_arm  links link_pika beaker | lean deg")
    for k, s_ in enumerate(segs):   # the margins of every segment (the same samples as check_all)
        acc = {}
        check_seg(bp, W, s_, q, grip_after(segs, k, g0), acc)
        if s_.wps:
            q[s_.arm] = np.asarray(s_.wps[-1], float)
        cm = " ".join(f"{acc[x] * 100:6.2f}" if x in acc else "     -"
                      for x in ("pika_pika", "arm_arm", "links", "link_pika", "beaker"))
        print(f"  {s_.name:12s} {s_.arm:5s} {s_.kind:5s} {str(s_.holder):5s} {len(s_.wps):3d} | {cm} | "
              f"{D(acc.get('b_lean', 0.0)):4.1f}")
    print("[handover] " + ("PLAN_PASS" if not bad else f"PLAN_FAIL {bad[:4]}"))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "handover_plan.json"), "w") as fh:
            json.dump(dict(info=info, bad=bad, segs=[dict(name=s_.name, arm=s_.arm, kind=s_.kind, holder=s_.holder,
                                                          wps=[np.asarray(w).tolist() for w in s_.wps])
                                                     for s_ in segs]), fh, indent=1, default=float)


if __name__ == "__main__":
    _rc = main()
    if _rc is not None:   # --real: os._exit skips the interpreter teardown (camera / serial native libs; a signal there
        sys.stdout.flush()   # turns a done run into rc < 0); flushed first so HANDOVER_DONE / HALT reach the log
        sys.stderr.flush()
        os._exit(_rc)
