"""The end of the handover (user decisions 2026-10-24): the left holds the beaker out at the give point; the right wrist
camera FOLLOWS the person's face (mediapipe face detection; the right arm at a watch pose, wrist rotation + at most
5 cm translation in y / z, never towards the person along x); mediapipe hands on every camera give 3D hand-beaker
facts; the LA (DeepSeek Flash, the frozen stack's text-only LLM: the facts go in as JSON) decides when the left Pika
may open, and it then opens AUTOMATICALLY. The stop file aborts (nothing released); the confirm file is a manual
override (release now).

Every right-arm move is checked (handover.check_seg: arm-arm, links, table, the held beaker) from the measured q before
it is streamed; a target that fails is skipped (the arm stays). No watch pose passing the checks -> no tracking, the
head and left-wrist cameras still feed the LA.

  watch_release(ctx) -> dict (the release decision)       ctx: see Ctx
  python -m ultra_lavira_piper.tools.handover_watch --perceive   live cameras, no arm motion: detector + LA printout
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

PERSON_XYZ = (-0.85, 0.0, 1.45)   # prior face position (world): standing at the table's left side, ~0.7 m above it
WATCH_CAM_XYZ = [(x, y, z) for z in (1.12, 1.07, 1.17) for y in (-0.28, -0.22, -0.34) for x in (0.02, 0.07, -0.03)]
TRACK_BOX = 0.05            # the camera's translation around the watch position (y, z only)
TRACK_GAIN = 0.10           # translation = gain x the face offset (y, z) from the watch position, clipped to the box
TRACK_DT = 0.35             # s between two tracking moves
TRACK_STEP_DEG = 3.0        # max joint change per tracking move
TRACK_DEAD_DEG = 3.0        # no move while the face is within this angle of the optical axis
TRACK_HZ = 50               # streaming rate of a tracking move (no 1 s settle: stream_path is for segments)
TRACK_SPEED_DPS = 15.0      # joint speed of a tracking move
ROLLS_DEG = (0, 20, -20, 40, -40)   # camera roll about its optical axis tried for an IK solution
FACE_RANGE = (0.3, 2.5)     # m: a face depth outside -> the ray at the prior distance
TIP_IDS = (4, 8, 12, 16, 20)   # mediapipe hand landmarks: thumb, index, middle, ring, little tips
TIP_NEAR = 0.025            # m from the beaker surface (body radius) = touching
THUMB_ABOVE = 0.035         # m: the thumb tip may be this far above the rim (a thumb over the rim: hr9, the person held
#                             the beaker 38 s with the thumb tip 93-97 mm above the bottom of the 75 mm beaker, never
#                             counted as a grasp)
RIM_IN = 0.010              # m: a tip above the rim counts only on / outside the rim (not over the opening: review
#                             2026-10-24); on the body the glass lets depth read up to TIP_NEAR inside (hr9: -24 mm)
OPP_MIN_DEG = 60.0          # thumb vs the fingers' mean azimuth around the beaker (hr9 wrap grasps: 51-73 deg)
WRAP_SPREAD_DEG = 40.0      # >= 3 finger tips on the glass spread this far around it + the thumb near = a wrap grasp:
#                             hr10, the person held the beaker 30 s with the thumb on the far side, hidden from the
#                             head camera (its guessed landmark lands on the near side: opposition 0-24 deg), fingers
#                             spread 59-81 deg
SUSTAINED_FRAMES = 5        # consecutive grasp frames (~0.5 s at the loop's ~10 Hz) = a sustained grasp for the LA
PAD_EXCL = 0.025            # m: a tip this close to a left Pika pad is (or is at) the robot's own finger: not counted
WINDOW_S = 1.5              # facts window for the LA
LA_MIN_CONF = 0.7           # the LA's own confidence needed to act on release = true
LA_MAX_AGE = 2.5            # s: a decision on facts older than this is ignored
CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")

LA_SYSTEM = (
    "You are the Language Agent (LA) of a bimanual robot. Its LEFT gripper holds a glass beaker (it may contain "
    "liquid) out to a person standing at the table's left side. You decide whether the left gripper may OPEN NOW. "
    "Opening while the person is not holding the beaker drops it (glass breaks, liquid spills); but once the person "
    "holds it, every extra second of waiting is felt. You get facts from hand / face detectors on three cameras, aggregated over the last frames: "
    "per camera the fraction of frames in which a hand holds the beaker (thumb tip AND at least two finger tips "
    "within 25 mm of the beaker surface, the thumb at least 60 deg around the beaker from the fingers; the thumb may "
    "be up to 35 mm above the rim: a thumb over the rim is a normal grasp; OR a wrap: the thumb near and at least three "
    "finger tips on the glass spread at least 40 deg around it - a camera behind the hand cannot see the thumb on the "
    "far side, so a wrap with a small thumb opposition angle is a normal grasp), the latest finger-tip distances to the "
    "beaker surface (mm, negative = inside the modelled radius, i.e. on the glass), whether the hand is on the "
    "beaker's body height, and the left gripper width change since the beaker reached the give point (a person "
    "taking the weight can make it change slightly). A camera may not see the hand (occlusion, out of view): absent "
    "is not evidence against holding, but at least one camera must show a sustained grasp. Release only when the "
    "facts show a sustained, stable grasp of the beaker by the person's hand (not approaching, not a single finger "
    f"touch, not a hand merely near it). A grasp in at least {SUSTAINED_FRAMES} consecutive frames (consecutive_grasp_frames, ~0.5 s) "
    "on one camera IS sustained: release then, do not wait for more evidence (the person is waiting with the hand on "
    "the glass). If uncertain, do not release. Answer JSON only: "
    '{"release": true|false, "confidence": 0..1, "reason": "<one short sentence>"}')


@dataclass
class Ctx:
    """what watch_release needs from handover.run_real"""
    H: object                   # the handover module (seg, check_seg)
    bp: object
    W: object
    sc: object
    spec: object
    chain: object
    cell: dict
    arms: dict
    cams: dict
    grip_left: object           # the left Pika (read_width)
    give: tuple                 # beaker bottom centre at the give point (world)
    enable: object              # enable(arm): enable + LogArm wrap once (run_real's)
    confirm_file: str = "/tmp/handover_release"
    person_xyz: tuple = PERSON_XYZ
    track: bool = True
    log: dict = field(default_factory=dict)
    left_state: str = "beaker"  # the left gripper in the checks ("open": the empty pose test)
    dry_s: float | None = None  # dry run: never returns on the LA's release (logged only), ends after dry_s s
    per: object = None          # a Perception built ahead (run_real builds it while the arms move), None: built here
    ready: object = None        # the watch camera position when the right is ALREADY at its watch pose (run_real moved
    #                             it there together with l_give), None: watch_pose + r_watch here


# ---------------------------------------------------------------------------------------------- perception
class Perception:
    """mediapipe face detection (right wrist) + hands (video mode, one tracker per camera)"""

    def __init__(self, cams=CAMS):
        import mediapipe as mp
        self.face = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        self.hands = {c: mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
                      for c in cams}

    def faces(self, rgb, roll_deg=0.0):
        """[(score, cx px, cy px, w px, h px)] largest first, in the original image. roll_deg: the image's roll
        (world up seen at this angle from image up): the image is levelled first (the watch pose rolls the wrist
        camera ~40 deg, watch_sim 2026-10-24) and the centres mapped back"""
        import cv2
        H_, W_ = rgb.shape[:2]
        M = cv2.getRotationMatrix2D((W_ / 2, H_ / 2), roll_deg, 1.0)   # cv2: + = counter-clockwise
        img = cv2.warpAffine(rgb, M, (W_, H_)) if abs(roll_deg) > 5 else rgb
        Mi = cv2.invertAffineTransform(M)
        r = self.face.process(img)
        out = []
        for d in r.detections or []:
            b = d.location_data.relative_bounding_box
            c = np.array([(b.xmin + b.width / 2) * W_, (b.ymin + b.height / 2) * H_, 1.0])
            u, v = (Mi @ c) if abs(roll_deg) > 5 else c[:2]
            out.append((float(d.score[0]), float(u), float(v), b.width * W_, b.height * H_))
        return sorted(out, key=lambda f: -f[3] * f[4])

    def hand_landmarks(self, cam, rgb):
        """[(21, 2) px, handedness score]"""
        r = self.hands[cam].process(rgb)
        H_, W_ = rgb.shape[:2]
        out = []
        for k, lm in enumerate(r.multi_hand_landmarks or []):
            p = np.array([[l.x * W_, l.y * H_] for l in lm.landmark], float)
            s = float(r.multi_handedness[k].classification[0].score) if r.multi_handedness else 0.0
            out.append((p, s))
        return out


def K_of(f, W_=640, H_=480):
    return np.array([[f, 0.0, W_ / 2.0], [0.0, f, H_ / 2.0], [0.0, 0.0, 1.0]])


def depth_at(depth, u, v, r=3):
    """median of the valid depth (m) in a (2r+1)^2 window, or None"""
    H_, W_ = depth.shape[:2]
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < W_ and 0 <= v < H_):
        return None
    d = depth[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].ravel()
    d = d[(d > 0.05) & (d < 4.0)]
    return float(np.median(d)) if d.size else None


def pix_to_world(T_c2w, K, u, v, d):
    x = np.array([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d, 1.0])
    return (T_c2w @ x)[:3]


def hand_facts(lms, depth, T_c2w, K, bottom, radius, height, pads=()):
    """the best hand's 3D facts vs the upright beaker (bottom centre, body radius, height), or None. pads: world
    points of the left Pika pads (tips there are the robot's own fingers, never counted as the person's)"""
    best = None
    for p, score in lms:
        tips = {}
        for i in TIP_IDS:
            d = depth_at(depth, *p[i])
            if d is None:
                continue
            Xw = pix_to_world(T_c2w, K, *p[i], d)
            X = Xw - bottom
            r = float(np.hypot(X[0], X[1]))
            at_pad = any(np.linalg.norm(Xw - np.asarray(c)) < PAD_EXCL for c in pads)
            tips[i] = dict(surf=r - radius, t=float(X[2]), az=float(np.arctan2(X[1], X[0])), pad=at_pad)
        near = [i for i, f in tips.items()
                if (-RIM_IN if f["t"] > height else -TIP_NEAR) < f["surf"] < TIP_NEAR
                and -0.01 < f["t"] < height + (THUMB_ABOVE if i == 4 else 0.01) and not f["pad"]]
        thumb = 4 in near
        fingers = [i for i in near if i != 4]
        opp = None
        if thumb and fingers:
            az_f = np.angle(np.mean([np.exp(1j * tips[i]["az"]) for i in fingers]))
            opp = float(np.degrees(abs((tips[4]["az"] - az_f + np.pi) % (2 * np.pi) - np.pi)))
        spread = None
        if len(fingers) >= 2:
            az = [tips[i]["az"] for i in fingers]
            spread = float(np.degrees(max(abs((x - y + np.pi) % (2 * np.pi) - np.pi) for x in az for y in az)))
        opposed = bool(thumb and len(fingers) >= 2 and opp is not None and opp > OPP_MIN_DEG)
        wrap = bool(thumb and len(fingers) >= 3 and spread >= WRAP_SPREAD_DEG)
        grasp = opposed or wrap
        f = dict(hand_score=round(score, 2), tips_seen=len(tips), tips_near=len(near), thumb_near=thumb,
                 tips_at_robot_finger=sum(1 for i in tips if tips[i]["pad"]),
                 thumb_opposition_deg=None if opp is None else round(opp),
                 finger_spread_deg=None if spread is None else round(spread),
                 grasp=grasp, grasp_kind="opposed" if opposed else "wrap" if wrap else None,
                 tip_surface_mm={str(i): round(tips[i]["surf"] * 1000) for i in tips},
                 tip_height_mm={str(i): round(tips[i]["t"] * 1000) for i in tips},
                 tip_azimuth_deg={str(i): round(float(np.degrees(tips[i]["az"]))) for i in tips})
        key = (grasp, len(near), -min([tips[i]["surf"] for i in tips] or [9.0]))
        if best is None or key > best[0]:
            best = (key, f)
    return None if best is None else best[1]


def left_pads(ctx, q_left, w=0.050):
    """world centres of the left Pika's two pads (TCP +- half the width along the finger axis)"""
    T, p = ctx.bp.pl_L.g.tcp_R(q_left)
    return [p + T[:3, 1] * w / 2, p - T[:3, 1] * w / 2]


def image_roll_deg(T_c2w):
    """angle (deg) from image up to the world up as seen on screen, positive = clockwise (world up drawn to the right
    of image up): rotating the image counter-clockwise by it levels the scene"""
    up = T_c2w[:3, :3].T @ np.array([0.0, 0.0, 1.0])   # world up in the camera frame
    return float(np.degrees(np.arctan2(up[0], -up[1])))


def cam_pose(ctx, cam, q):
    """OpenCV camera -> world (4x4) at the joint state q (dict)"""
    if cam == "cam_head":
        return np.asarray(ctx.cell["head_T_cam2world_cv"], float)
    from ultra_lavira_piper.tools import pour_bimanual as B
    arm = "left" if cam == "cam_left_wrist" else "right"
    return B.cam_T(ctx.spec, ctx.chain, arm, q[arm])


# ---------------------------------------------------------------------------------------------- the right's watch
def look_R(fwd, roll_deg=0.0):
    """OpenCV camera rotation (columns x right, y down, z forward) looking along fwd, image up ~ world up"""
    z = fwd / np.linalg.norm(fwd)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([0.0, -1.0, 0.0])
    y = np.cross(z, x)
    R = np.c_[x, y, z]
    c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    return R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Watcher:
    """the right arm's camera pose -> joint targets (IK on the TCP via the fixed TCP <- camera transform)"""

    def __init__(self, ctx):
        from ultra_lavira_piper.tools import pour_bimanual as B
        self.ctx, self.B = ctx, B
        self.T_l6_cam = np.asarray(ctx.spec.wrist_cam("right"), float) if ctx.spec.wrist_cam("right") is not None \
            else None
        if self.T_l6_cam is None:
            from ultra_lavira_piper.robot_spec import pika_d405_T_vlink6_cv
            self.T_l6_cam = np.asarray(pika_d405_T_vlink6_cv(), float)
        self.tcp_off = ctx.spec.tcp_offset
        self.p0 = None   # the watch camera position

    def ik_cam(self, p_cam, fwd, seed):
        """q (right) with the camera at p_cam looking along fwd (first roll with IK), or None"""
        for roll in ROLLS_DEG:
            Rc = look_R(np.asarray(fwd, float), roll)
            R6 = Rc @ self.T_l6_cam[:3, :3].T
            p6 = np.asarray(p_cam, float) - R6 @ self.T_l6_cam[:3, 3]
            G = p6 + R6[:, 0] * self.tcp_off
            q = self.ctx.bp.pl_R.ik(G, R6, [seed])
            if q is not None:
                return np.asarray(q, float)
        return None

    def check(self, q, q_to, name, holder="left", grip=None):
        """the checked samples of a right joint move q (dict) -> q_to, or (None, violations)"""
        H = self.ctx.H
        s_ = H.seg(name, "right", "joint", [q_to], True, holder)
        qs, bad = H.check_seg(self.ctx.bp, self.ctx.W, s_, q, grip or {"left": self.ctx.left_state, "right": "open"})
        return (None, bad) if bad else (qs, [])

    def watch_pose(self, q):
        """the first watch camera position whose IK + checked move from q passes: (q_watch, samples) or None"""
        person = np.asarray(self.ctx.person_xyz, float)
        why = {}
        for p in WATCH_CAM_XYZ:
            qw = self.ik_cam(p, person - np.asarray(p), q["right"])
            if qw is None:
                why["no IK"] = why.get("no IK", 0) + 1
                continue
            qs, bad = self.check(q, qw, "r_watch", holder="left" if self.ctx.left_state == "beaker" else None)
            if qs is None:
                k = bad[0].split()[0]
                why[k] = why.get(k, 0) + 1
                continue
            self.p0 = np.asarray(p, float)
            return qw, qs
        print(f"[watch] no watch pose passes: {why}", flush=True)
        return None

    def target(self, face_w, q_right):
        """the next joint target towards the face (world point): limited translation + per-move joint step"""
        p0 = self.p0
        dp = np.clip(TRACK_GAIN * (face_w - p0) * [0.0, 1.0, 1.0], -TRACK_BOX, TRACK_BOX)
        p = p0 + dp
        qt = self.ik_cam(p, face_w - p, q_right)
        if qt is None:
            return None
        dq = np.clip(qt - q_right, -np.radians(TRACK_STEP_DEG), np.radians(TRACK_STEP_DEG))
        return q_right + dq


def stream_track(arm, qs, hz=TRACK_HZ):
    """stream a short checked tracking move (stop file polled every sample; no settle)"""
    from ultra_lavira_piper.calib.capture import StopRequested
    from ultra_lavira_piper.real_env import stop_requested
    for q in qs:
        if stop_requested():
            raise StopRequested("stop file seen during tracking - the right holds its last q")
        arm.send_q(q)
        time.sleep(1.0 / hz)


def resample(q0, qs, speed_dps=TRACK_SPEED_DPS, hz=TRACK_HZ):
    """the checked samples re-timed to the tracking speed (linear in joints between q0 and the last sample)"""
    q1 = np.asarray(qs[-1], float)
    n = max(2, int(np.ceil(np.degrees(np.max(np.abs(q1 - q0))) / speed_dps * hz)))
    return [q0 + (q1 - q0) * (k / n) for k in range(1, n + 1)]


# ---------------------------------------------------------------------------------------------- the LA
def summarize(frames, w_hold0, t_give):
    """the facts window -> the LA's JSON input"""
    now = time.time()
    fr = [f for f in frames if now - f["t"] <= WINDOW_S]
    out = dict(window_s=WINDOW_S, frames=len(fr), seconds_at_give_point=round(now - t_give, 1), cameras={})
    for c in CAMS:
        seen = [f["hands"].get(c) for f in fr]
        hand = [h for h in seen if h is not None]
        last = hand[-1] if hand else None
        grasp_run = 0
        for h in reversed(seen):
            if h is None or not h["grasp"]:
                break
            grasp_run += 1
        out["cameras"][c] = dict(
            hand_visible_fraction=round(len(hand) / max(1, len(fr)), 2),
            grasp_fraction=round(sum(1 for h in hand if h["grasp"]) / max(1, len(fr)), 2),
            consecutive_grasp_frames=grasp_run,
            latest=last)
    w = [f["w_left"] for f in fr if f.get("w_left") is not None]
    out["left_gripper_width_change_mm"] = None if not w or w_hold0 is None else round((w[-1] - w_hold0) * 1000, 1)
    out["face_visible_fraction"] = round(sum(1 for f in fr if f.get("face")) / max(1, len(fr)), 2)
    return out


def sustained(facts):
    """a camera shows a grasp in >= SUSTAINED_FRAMES consecutive frames"""
    return any(v["consecutive_grasp_frames"] >= SUSTAINED_FRAMES for v in facts["cameras"].values())


HELD_WINDOW_S = 0.5   # still_held (user decision P4 after hr14 2026-10-25: the 2-consecutive-frames recheck dropped 3
HELD_FRAC = 0.3       # LA releases while the person held the glass; mediapipe's thumb flickers, 40-60 % grasp frames):
HELD_TIPS = 3         # >= HELD_FRAC of some camera's frames in the last HELD_WINDOW_S are grasp frames AND its latest
#                       frame has the thumb near + >= HELD_TIPS tips near (the thumb counted: thumb + 2 fingers)


def still_held(frames, now=None):
    """the hand is still on the glass (checked again right before acting on a release) -> (bool, why)"""
    now = time.time() if now is None else now
    fr = [f for f in frames if now - f["t"] <= HELD_WINDOW_S]
    why = []
    for c in CAMS:
        hs = [f["hands"].get(c) for f in fr]
        if not any(hs):
            continue
        frac = sum(1 for h in hs if h is not None and h["grasp"]) / len(fr)
        last = hs[-1]
        ok = (frac >= HELD_FRAC and last is not None and last["thumb_near"] and last["tips_near"] >= HELD_TIPS)
        why.append(f"{c}: grasp {frac:.0%} of {len(fr)}, latest "
                   f"{'-' if last is None else (last['tips_near'], last['thumb_near'])}")
        if ok:
            return True, "; ".join(why)
    return False, "; ".join(why) or "no hand in the latest frames"


def la_decide(facts):
    from ultra_lavira_piper.tools import llm_client as llm
    r = llm.ds_json([{"role": "system", "content": LA_SYSTEM},
                     {"role": "user", "content": json.dumps(facts)}], kind="handover_release", timeout=20)
    return dict(release=bool(r.get("release") is True), confidence=float(r.get("confidence") or 0.0),
                reason=str(r.get("reason") or "")[:300], model=r.get("_model"))


# ---------------------------------------------------------------------------------------------- the loop
def watch_release(ctx):
    """track the face, gather the hand facts, ask the LA until it releases. Returns the deciding record; raises
    capture.StopRequested on the stop file. The right is left at its last tracking q (the caller parks it)."""
    from ultra_lavira_piper import real_env as RE
    from ultra_lavira_piper.calib.capture import StopRequested
    from ultra_lavira_piper.tools import pour_bimanual as B
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY not set (export DEEPSEEK_API_KEY=<your-key>): the LA cannot decide")
    if os.path.exists(ctx.confirm_file):
        os.remove(ctx.confirm_file)
    per = ctx.per if ctx.per is not None else Perception()
    arms = ctx.arms
    q = {a: np.asarray(arms[a].read_q(), float) for a in ("left", "right")}
    wt = Watcher(ctx) if ctx.track else None
    moved = False
    if wt is not None and ctx.ready is not None:   # already there (handover.run_real: the direct watch)
        wt.p0, moved = np.asarray(ctx.ready, float), True
        print(f"[watch] right camera at the watch pose {np.round(wt.p0, 3).tolist()}, following the face",
              flush=True)
    elif wt is not None:
        wp = wt.watch_pose(q)
        if wp is None:
            wt = None
        else:
            ctx.enable("right")
            from ultra_lavira_piper.tools import pour_tube as PT
            PT.stream_path(arms["right"], wp[1], "r_watch")
            moved = True
            print(f"[watch] right camera at the watch pose {np.round(wt.p0, 3).tolist()}, following the face",
                  flush=True)
    bottom = np.asarray(ctx.give, float)
    rad, hgt = ctx.sc.beaker_body_d / 2, ctx.sc.beaker_h
    Ks = {c: K_of(B.V_SIM_F[c]) for c in CAMS}
    frames, t_give, w0 = [], time.time(), None
    try:
        w0 = float(ctx.grip_left.read_width())
    except Exception:   # noqa: BLE001
        pass
    pool = cf.ThreadPoolExecutor(4)
    cam_pool = cf.ThreadPoolExecutor(len(CAMS))
    trk, trk_fut = cf.ThreadPoolExecutor(1), None   # the tracking move (IK + check + stream) off the perception loop
    futs, t_move, decisions = [], 0.0, []
    face_s = None
    ctx.log["watch"] = dict(moved=moved, watch_cam=None if wt is None else wt.p0.tolist(), decisions=decisions)
    # A6 (2026-10-28): the watch has NO timeout (an LA error = no release, forever) and no auto-release is added:
    # the operator fallback is printed here, where the run waits
    print(f"[watch] LA decides the release. NO TIMEOUT: if it never releases, the OPERATOR: touch {ctx.confirm_file} "
          f"(release now, ONLY while the person holds the beaker) or touch {RE.STOP_FILE} (halt, the beaker stays "
          f"held)", flush=True)
    try:
        while True:
            if RE.stop_requested():
                raise StopRequested("stop file while waiting for the person (beaker still held)")
            if ctx.dry_s is not None and time.time() - t_give > ctx.dry_s:
                return dict(release=False, reason="dry run: time up", t=time.time())
            if os.path.exists(ctx.confirm_file):
                os.remove(ctx.confirm_file)
                rec = dict(release=True, reason="manual override (confirm file)", t=time.time())
                decisions.append(rec)
                return rec
            if trk_fut is not None and trk_fut.done():
                trk_fut.result()   # a stop / error in the tracking move ends the watch here (beaker still held)
                trk_fut = None
            tracking = trk_fut is not None   # the right (its wrist camera) moving: that camera's frame is skipped
            q = {a: np.asarray(arms[a].read_q(), float) for a in ("left", "right")}
            f = dict(t=time.time(), hands={}, face=None)
            pads = left_pads(ctx, q["left"])

            def see(c):   # one camera: read + hands (+ the face on the right wrist); its own mediapipe tracker
                if c == "cam_right_wrist" and tracking:   # its pose is not the q read above
                    return None
                try:
                    fr = ctx.cams[c].read()
                except Exception:   # noqa: BLE001
                    return None
                rgb, dep = np.ascontiguousarray(fr["color"]), np.asarray(fr["depth"], np.float32)
                T = cam_pose(ctx, c, q)
                lms = per.hand_landmarks(c, rgb)
                hf = hand_facts(lms, dep, T, Ks[c], bottom, rad, hgt, pads) if lms else None
                fc = per.faces(rgb, image_roll_deg(T)) if c == "cam_right_wrist" else None
                return dep, T, hf, fc
            # the cameras in parallel (hr13: serial, ~4 frames/s with a hand in view -> SUSTAINED_FRAMES took ~1.3 s;
            # the rules are unchanged)
            for c, res in zip(CAMS, cam_pool.map(see, CAMS)):
                if res is None:
                    continue
                dep, T, hf, fc = res
                if hf is not None:
                    f["hands"][c] = hf
                if c == "cam_right_wrist":
                    if fc:
                        s, u, v, _, _ = fc[0]
                        d = depth_at(dep, u, v, 5)
                        if d is None or not FACE_RANGE[0] <= d <= FACE_RANGE[1]:
                            ray = pix_to_world(T, Ks[c], u, v, 1.0) - T[:3, 3]
                            d = float(np.linalg.norm(np.asarray(ctx.person_xyz) - T[:3, 3]))
                            Xw = T[:3, 3] + ray / np.linalg.norm(ray) * d
                        else:
                            Xw = pix_to_world(T, Ks[c], u, v, d)
                        face_s = Xw if face_s is None else 0.5 * face_s + 0.5 * Xw
                        off = np.degrees(np.arctan2(np.hypot(u - Ks[c][0, 2], v - Ks[c][1, 2]), Ks[c][0, 0]))
                        f["face"] = dict(score=round(s, 2), off_axis_deg=round(float(off), 1))
            try:
                f["w_left"] = float(ctx.grip_left.read_width())
            except Exception:   # noqa: BLE001
                f["w_left"] = None
            frames.append(f)
            frames = [x for x in frames if f["t"] - x["t"] <= 3 * WINDOW_S]
            # the face: a checked short move of the right
            if (wt is not None and not tracking and f["face"] is not None
                    and f["face"]["off_axis_deg"] > TRACK_DEAD_DEG and time.time() - t_move > TRACK_DT):
                t_move = time.time()

                def track(face_w=np.array(face_s)):   # in its own thread (hr13: it stalled the perception loop)
                    qn = {a: np.asarray(arms[a].read_q(), float) for a in ("left", "right")}
                    qt = wt.target(face_w, qn["right"])
                    if qt is not None:
                        qs, bad = wt.check(qn, qt, "r_track", holder="left" if ctx.left_state == "beaker" else None)
                        if qs is not None and qs:
                            stream_track(arms["right"], resample(qn["right"], qs))
                trk_fut = trk.submit(track)
            # the LA: one call in flight on the latest facts window; a second one at once when a sustained grasp
            # appears that the call in flight has not seen (the person waits with the hand on the glass)
            for fut in [x for x in futs if x.done()]:
                futs.remove(fut)
                try:
                    rec = fut.result()
                except Exception as e:   # noqa: BLE001 - the LA failed: no release on this call
                    rec = dict(release=False, confidence=0.0, reason=f"LA error: {type(e).__name__}: {e}"[:200])
                rec.update(t=time.time(), age=round(time.time() - fut.t, 2), facts=fut.facts)
                decisions.append(rec)
                cams_g = {c: v["consecutive_grasp_frames"] for c, v in fut.facts["cameras"].items()}
                print(f"[watch] LA: release={rec['release']} conf={rec.get('confidence', 0):.2f} "
                      f"({rec['reason']}) grasp frames {cams_g}", flush=True)
                if rec["release"] and rec.get("confidence", 0) >= LA_MIN_CONF and rec["age"] <= LA_MAX_AGE:
                    held, why_h = still_held(frames)
                    rec["held_check"] = why_h
                    if not held:   # the hand left after the facts were taken: not acted on
                        print(f"[watch] LA release dropped: not held in the latest frames ({why_h})", flush=True)
                        rec["dropped"] = True
                        continue
                    if ctx.dry_s is None:
                        return rec
                    print("[watch] DRY RUN: the LA would release now (nothing opens)", flush=True)
            live = [x for x in futs if time.time() - x.t <= LA_MAX_AGE]
            if len(frames) >= 3 and len(futs) < 4:
                facts = summarize(frames, w0, t_give)
                if not live or (sustained(facts) and not any(sustained(x.facts) for x in live)):
                    fut = pool.submit(la_decide, facts)
                    fut.facts, fut.t = facts, time.time()
                    futs.append(fut)
            time.sleep(0.02)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        cam_pool.shutdown(wait=True)
        trk.shutdown(wait=True)   # the tracking move ends before the caller's own checks / the release
        ctx.log["watch"]["moved"] = moved


# ---------------------------------------------------------------------------------------------- live test
def perceive_main(argv=None):
    """live cameras, no arm motion, no gripper command: detector facts + the LA's answers printed (the beaker
    bottom at --give-xyz); for checking the detector / LA before a real run"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--perceive", action="store_true")
    ap.add_argument("--cell", default="config/cell.json")
    ap.add_argument("--give-xyz", default="-0.40,0.0,0.966")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--no-la", action="store_true")
    a = ap.parse_args(argv)
    from ultra_lavira_piper import real_env as RE
    from ultra_lavira_piper.calib import capture
    from ultra_lavira_piper.tools import pour_bimanual as B
    cell, spec, sl, _ = B.load_bi(a.cell)
    arms = capture.open_arms(cell, ["left", "right"], control=False)
    cams = RE.make_real_cams(cell)
    per = Perception()
    bottom = np.array([float(v) for v in a.give_xyz.split(",")])

    class _C:
        pass
    c_ = _C()
    c_.cell, c_.spec, c_.chain = cell, spec, sl.chain
    Ks = {c: K_of(B.V_SIM_F[c]) for c in CAMS}
    frames, t0, fut, pool = [], time.time(), None, cf.ThreadPoolExecutor(1)
    while time.time() - t0 < a.seconds:
        q = {x: np.asarray(arms[x].read_q(), float) for x in ("left", "right")}
        f = dict(t=time.time(), hands={}, face=None, w_left=None)
        for c in CAMS:
            fr = cams[c].read()
            rgb, dep = np.ascontiguousarray(fr["color"]), np.asarray(fr["depth"], np.float32)
            T = cam_pose(c_, c, q)
            lms = per.hand_landmarks(c, rgb)
            if lms:
                f["hands"][c] = hand_facts(lms, dep, T, Ks[c], bottom, 0.026, 0.075)
            if c == "cam_right_wrist":
                fc = per.faces(rgb, image_roll_deg(T))
                if fc:
                    f["face"] = dict(score=round(fc[0][0], 2), px=[round(fc[0][1]), round(fc[0][2])])
        frames.append(f)
        frames = [x for x in frames if f["t"] - x["t"] <= 3 * WINDOW_S]
        print("[perceive]", {c: (h["tips_near"], h["grasp"]) for c, h in f["hands"].items()}, "face", f["face"],
              flush=True)
        if not a.no_la:
            if fut is not None and fut.done():
                print("[perceive] LA:", fut.result(), flush=True)
                fut = None
            if fut is None and len(frames) >= 3:
                fut = pool.submit(la_decide, summarize(frames, None, t0))
        time.sleep(0.1)
    pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    perceive_main()
