"""Real dual-PiPER hardware adapter (arms, Pika grippers, Orbbec & RealSense cameras, safety loop).

Contract: get_obs() returns EXACTLY the sim observation dict that harness_server.sanitize() accepts, so the frozen
Harness + UltraAgent run unchanged:
  vision.{cam_head, cam_left_wrist, cam_right_wrist}: color (H,W,3 uint8), depth (H,W float32, metres, aligned to
         color), intrinsic_matrix (3x3), extrinsic_matrix (4x4 camera->world, USD convention = T_cv @ diag(1,-1,-1,1))
  state.{arm}_arm_joint_state (6, rad, policy joint convention), {arm}_ee_pose ([x,y,z,qw,qx,qy,qz] of the VIRTUAL
         link6 from OUR FK, never the SDK end pose), {arm}_ee_joint_state ([last commanded gripper g])
  instruction (str), additional_info {"frequency": 25}
take_action(a): a = {arm}_arm_joint_state (absolute q) + {arm}_ee_joint_state (g in [0,1], X5 semantics), or the
harness hold action ({arm}_ee_pose + gripper) -> hold the current targets.
Time scaling: one policy action (1/25 s in sim) is executed over time_scale/25 s by a 200 Hz interpolation thread, so
MAX_DQ / STEP_P / stall checks keep their sim meaning while the robot moves time_scale x slower (start with 4).
Every tick goes through safety.SafetyLayer. There is NO physical e-stop button: stop paths are software only:
  * soft stop: touch $PIPER_STOP_FILE (default /tmp/piper_stop) from any shell, Ctrl-C in run_episode, or
    env.estop() -> goal frozen at the last safe q, the arms keep HOLDING it (motors powered), actions ignored;
  * hard stop: env.estop(hard=True) -> command stream ends + SDK emergency stop (damped descent: the arm may sag);
  * env.resume() (stop file removed) re-reads q and continues from the measured pose.

Hardware: standard AgileX PiPER x2 + AgileX Pika Gripper (built-in RealSense D405 wrist depth camera +
fisheye), head camera Orbbec Gemini 336L, robot PC with an RTX 4090 48 GB.
Backends are thin and replaceable (all hardware ones UNTESTED): SdkPiperArm (piper_sdk 0.6, CAN), PikaGripperSerial
(robot PC default: Ubuntu 22.04 + ROS2 humble, no ROS1 -> Pika USB serial, AgileX pika_sdk protocol), PikaGripperROS
(ROS1 pika_ros, kept for reference), RealSenseCam (pyrealsense2; D405), OrbbecCam (pyorbbecsdk 2.x; Gemini 336L). Every camera goes through SimIntrinsics: frames are re-sampled to the sim intrinsics (640x480, head
fx 288.1, wrist fx 397.0) so the frozen VA / executor pixel-count thresholds keep their sim meaning; unseen margins
are depth 0 (the frozen VA ignores depth <= 0.01). FakeArm / NpzCam give an offline test bench
(tools/real_env_smoke.py).
"""
from __future__ import annotations

import json
import os
import struct
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from ultra_lavira_piper.kin_piper import Chain
from ultra_lavira_piper.safety import SafetyCfg, SafetyLayer

ARMS = ("left", "right")
CV2USD = np.diag([1.0, -1.0, -1.0, 1.0])
SIM_HZ = 25
STOP_FILE = os.environ.get("PIPER_STOP_FILE", "/tmp/piper_stop")   # touch it from any shell -> soft stop


def stop_requested() -> bool:
    """True while the software stop file exists (re-reads the env var so tests can redirect it)"""
    return os.path.exists(os.environ.get("PIPER_STOP_FILE", STOP_FILE))


def T_to_pose(T):
    x, y, z, w = Ro.from_matrix(T[:3, :3]).as_quat()
    return np.r_[T[:3, 3], w, x, y, z]


# ============================================================================ arm backends
class FakeArm:
    """perfect tracking (q = last command), for offline tests"""

    def __init__(self, q0):
        self.q = np.asarray(q0, float).copy()
        self.width = 0.07

    def read_q(self):
        return self.q.copy()

    def send_q(self, q):
        self.q = np.asarray(q, float).copy()

    def send_gripper(self, width_m, effort=1.0):
        self.width = width_m

    def estop(self):
        pass

    def resume(self):
        pass

    def info(self):
        return {"firmware": "fake", "fps": 0, "status": "fake", "enable": [True] * 6}


GRIP_FEEDBACK = {}   # arm -> measured finger opening (m), written by gripper backends, read by backend holding overlay
GRIP_HINT = {}       # arm -> expected finger opening at contact (m) for the next grasp, set by backend's pick overlay
GRIP_CONTACT = {}    # arm -> finger opening (m) where the last slow close felt the object (cleared when it opens)

# slow close (2026-11-06, user: "closing is too violent, use the test-tube gripper scheme" = pour_tube.grip_close_slow):
# a policy close (command ~0) is executed as: fast ramp (free fingers) down to hint + CLOSE_GAP, slow ramp until
# contact (measured > command + CONTACT_LAG twice), then hold at contact - SQUEEZE (no full-current squeeze to 0).
# take_action blocks while it runs; the arm holds its pose (the policy's close actions are hold actions).
SLOW_CLOSE = True
GRIP_DT, GRIP_FAST_STEP, GRIP_SLOW_STEP = 0.1, 0.006, 0.0005   # s, m per step: 60 mm/s free, 5 mm/s near contact
CLOSE_GAP, CONTACT_LAG, SQUEEZE = 0.012, 0.0025, 0.002
# squeeze after contact by object (2026-11-06 run 224142: the glass-tube 2 mm left a plastic cup in a 1.5 mm hold, it
# slid out while being turned): a compliant body (> 2 cm) 7 mm past contact (the Pika current limit bounds the force),
# a thin wall (rim grasp) fully closed onto it
SQUEEZE_BODY, BODY_MIN_W = 0.007, 0.02
GRIP_CLOSE_BELOW = 0.02   # a command below this (m) after a wider one is a grasp close


GRIP_FIRM = {}        # arm -> True: the next close is a FIRM grasp (stand_up_bottles: full ~500 g bottles slid out)
FIRM_CURRENT_A, SQUEEZE_FIRM = 1.8, 0.012   # A current limit / m squeeze past contact of a firm grasp


def grip_close_slow(gr, hint=None, floor=0.0, squeeze_body=None):
    """pour_tube.grip_close_slow for the policy: returns (final command, contact width or None, reason)"""
    w = gr.read_width()
    c = 0.09 if w is None else float(w)
    w_slow = max(floor, (hint if hint is not None else c) + CLOSE_GAP)
    while c > w_slow + 1e-6:
        c = max(w_slow, c - GRIP_FAST_STEP)
        gr.send(c)
        time.sleep(GRIP_DT)
    hits, contact = 0, None
    slow_end = max(floor, (hint if hint is not None else c) - 0.015)   # no contact 15 mm below the hint: empty
    while c > slow_end + 1e-6:
        c = max(slow_end, c - GRIP_SLOW_STEP)
        gr.send(c)
        time.sleep(GRIP_DT)
        m = gr.read_width()
        hits = hits + 1 if (m is not None and m - c > CONTACT_LAG) else 0
        if hits >= 2:
            contact = float(m)
            break
    sq = (squeeze_body if squeeze_body is not None else SQUEEZE_BODY) if (hint is not None and hint > BODY_MIN_W) \
        else (contact or 0.0)
    final = max(floor, contact - sq) if contact is not None else floor   # empty: close fully (frozen)
    while contact is not None and c > final + 1e-9:
        c = max(final, c - GRIP_SLOW_STEP)
        gr.send(c)
        time.sleep(GRIP_DT)
    gr.send(final)
    time.sleep(0.3)
    return final, contact, ("contact" if contact is not None else "floor")


SLOW_OPEN = True
GRIP_OPEN_SLOW_STEP, GRIP_OPEN_SLOW_MM = 0.0015, 0.015   # m per GRIP_DT (15 mm/s) for the first 15 mm of the release


def grip_open_slow(gr, target, start=None):
    """open from a gentle hold to `target` (m): the first GRIP_OPEN_SLOW_MM at 15 mm/s (the object settles, no jerk),
    then 60 mm/s"""
    w = gr.read_width()
    c = float(start if start is not None else (w if w is not None else 0.0))
    slow_end = min(float(target), c + GRIP_OPEN_SLOW_MM)
    while c < slow_end - 1e-6:
        c = min(slow_end, c + GRIP_OPEN_SLOW_STEP)
        gr.send(c)
        time.sleep(GRIP_DT)
    while c < float(target) - 1e-6:
        c = min(float(target), c + GRIP_FAST_STEP)
        gr.send(c)
        time.sleep(GRIP_DT)


class FakeGripper:
    """offline: no finger feedback unless held_width is set (then a close command stops at the object)"""

    def __init__(self, arm, held_width=None):
        self.arm, self.width, self.held_width = arm, 0.09, held_width

    def send(self, width_m):
        self.width = float(width_m) if self.held_width is None else max(float(width_m), self.held_width)

    def read_width(self):
        return None if self.held_width is None else self.width


class PikaGripperROS:
    """AgileX Pika Gripper over ROS1 (pika_ros: start_multi_gripper.bash). UNTESTED.
    Doc: https://agilexsupport.yuque.com/staff-hso6mo/peoot3/ikpluvz30nxwcnkx (sec 1.4):
      ctrl  /gripper_{l,r}/ctrl  data_msgs/Gripper: distance (m, 0..0.09) | angle (rad, 0..1.68), enable, set_zero
      state /gripper_{l,r}/data  data_msgs/Gripper (distance, effort, enable, temps ...)
    Needs the robot PC's ROS1 noetic python (rospy + data_msgs from pika_ros on PYTHONPATH)."""

    def __init__(self, arm, effort=None):
        import rospy                      # lazy: robot PC only
        from data_msgs.msg import Gripper
        self.arm, self.Gripper, self.effort = arm, Gripper, effort
        side = "l" if arm == "left" else "r"
        if not rospy.core.is_initialized():
            rospy.init_node("ultra_lavira_real_env", anonymous=True, disable_signals=True)
        self.pub = rospy.Publisher(f"/gripper_{side}/ctrl", Gripper, queue_size=1)
        self.sub = rospy.Subscriber(f"/gripper_{side}/data", Gripper, self._cb, queue_size=1)
        self.width = None
        m = Gripper()
        m.enable = True
        self.pub.publish(m)

    def _cb(self, msg):
        self.width = float(msg.distance)
        GRIP_FEEDBACK[self.arm] = self.width

    def send(self, width_m):
        m = self.Gripper()
        m.enable = True
        m.distance = float(np.clip(width_m, 0.0, 0.09))
        if self.effort is not None:
            m.effort = float(self.effort)
        self.pub.publish(m)

    def read_width(self):
        return self.width


# Pika finger geometry (AgileX pika_sdk gripper.py): motor angle a (rad) -> opening width (m)
PIKA_A_MAX = 1.67


def _pika_L(a):
    ang = (180 - 43.99) / 180 * np.pi - a
    h, d = 0.0325 * np.sin(ang), 0.0325 * np.cos(ang)
    return np.sqrt(max(0.0, 0.058 ** 2 - (h - 0.01456) ** 2)) + d


def pika_width(a):
    """motor angle (rad) -> geometric opening width (m), w(0) = 0"""
    return 2.0 * (_pika_L(float(a)) - _pika_L(0.0))


def pika_angle(w, iters=40):
    """geometric opening width (m) -> motor angle (rad) by bisection on [0, PIKA_A_MAX] (w is monotonic there)"""
    lo, hi = 0.0, PIKA_A_MAX
    w = float(np.clip(w, 0.0, pika_width(hi)))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pika_width(mid) < w else (lo, mid)
    return 0.5 * (lo + hi)


PIKA_MAX_FRAME = 1024   # one Pika JSON frame is ~230 bytes


def split_json_frames(buf, max_frame=PIKA_MAX_FRAME):
    """split complete top-level {...} frames off a byte buffer -> (list of frame bytes, rest).
    Self-resynchronising: the Pika drops bytes mid-frame when it receives a command (seen 2026-10-20:
    '..."S{"motor"...'), which leaves an outer '{' that never closes. An object still open after max_frame bytes is
    abandoned and the scan restarts at the next '{' (an inner '{' yields a fragment without "motor", ignored)."""
    out = []
    while True:
        i = buf.find(b"{")
        if i < 0:
            return out, b""
        depth, j = 0, -1
        for k in range(i, min(len(buf), i + max_frame)):
            c = buf[k]
            depth += (c == 0x7B) - (c == 0x7D)
            if depth == 0:
                j = k
                break
        if j >= 0:
            out.append(buf[i:j + 1])
            buf = buf[j + 1:]
        elif len(buf) - i >= max_frame:   # corrupt: never closed within a frame length -> resync
            buf = buf[i + 1:]
        else:                             # incomplete: wait for more bytes
            return out, buf[i:]


class _SerialPort:
    """minimal 8N1 raw port: pyserial if importable, else termios (Linux)"""

    def __init__(self, port, baud):
        try:
            import serial   # lazy
            self.s = serial.Serial(port, baud, bytesize=8, parity="N", stopbits=1, timeout=0.05)
            self.fd = None
            return
        except ImportError:
            self.s = None
        import termios      # lazy
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        at = termios.tcgetattr(self.fd)
        b = getattr(termios, f"B{baud}", None)
        if b is None:                                      # e.g. macOS has no B460800: needs pyserial there
            os.close(self.fd)
            raise RuntimeError(f"[serial] termios has no B{baud} on this OS; install pyserial")
        at[0] = 0                                          # iflag: raw
        at[1] = 0                                          # oflag
        at[2] = termios.CS8 | termios.CREAD | termios.CLOCAL   # cflag: 8N1, no flow control
        at[3] = 0                                          # lflag: no echo / canonical
        at[4], at[5] = b, b
        termios.tcsetattr(self.fd, termios.TCSANOW, at)
        termios.tcflush(self.fd, termios.TCIOFLUSH)

    def read(self):
        if self.s is not None:
            return self.s.read(max(1, self.s.in_waiting or 1))
        import select
        r, _, _ = select.select([self.fd], [], [], 0.05)
        return os.read(self.fd, 4096) if r else b""

    def write(self, b):
        if self.s is not None:
            self.s.write(b)
            self.s.flush()
        else:
            os.write(self.fd, b)

    def close(self):
        if self.s is not None:
            self.s.close()
        elif self.fd is not None:
            os.close(self.fd)
            self.fd = None


class PikaGripperSerial:
    """AgileX Pika Gripper over USB serial (pika_sdk protocol; the robot PC has ROS2 humble, no ROS1). UNTESTED.
    Frame: 1 byte command + float32 LE + CR LF @ 460800 8N1. Feedback: JSON objects; motor angle (rad) from
    ["motor"]["Position"] or ["AS5047"]["rad"]. Width model pika_width(); cmd_to_width = [slope, intercept] with
    measured_width = slope * geometric_width + intercept (calib/gripper_check.py), applied both ways.
    pos_cmd: position command code (pika_sdk 22 = motor angle in rad). Only codes with a known value unit
    (POS_CMD_UNIT) are accepted: an external HMI may send 23, whose unit is unverified here and
    sending a rad angle to a width / mm command could close the jaws. Init never commands a close: it holds the
    measured angle. read_width() / read_angle() return None once feedback is older than fb_timeout s (port lost)."""
    DISABLE, ENABLE, SET_ZERO, CURRENT, EFFORT, VELOCITY, POSITION = 10, 11, 12, 15, 20, 21, 22
    POS_CMD_UNIT = {22: "rad"}   # add 23 only after its unit is confirmed against your gripper firmware (and convert in _pos)

    def __init__(self, port, max_width=0.09, pos_cmd=22, current_a=1.0, cmd_to_width=None, baud=460800,
                 feedback_timeout=2.0, arm=None, fb_timeout=0.5, init_width=None):
        if int(pos_cmd) not in self.POS_CMD_UNIT:
            raise ValueError(f"[pika] pos_cmd {pos_cmd}: value unit unverified (known: {self.POS_CMD_UNIT}); confirm "
                             f"its unit before use. Use 22 (pika_sdk POSITION_CTRL, rad)")
        self.port, self.arm, self.max_width = port, arm, float(max_width)
        self.pos_cmd, self.current_a = int(pos_cmd), float(np.clip(current_a, 0.0, 2.0))
        self.fb_timeout, self._stale_warned = float(fb_timeout), False
        self.k, self.b = (1.0, 0.0) if cmd_to_width is None else (float(cmd_to_width[0]), float(cmd_to_width[1]))
        self.angle, self.last, self.t_fb = None, None, 0.0
        self._wlock = threading.Lock()
        self._stop = threading.Event()
        self.ser = _SerialPort(port, baud)
        self._thr = threading.Thread(target=self._reader, daemon=True)
        self._thr.start()
        t0 = time.time()
        while self.angle is None:
            if time.time() - t0 > feedback_timeout:
                self.close()
                raise RuntimeError(f"[pika] {port}: no JSON feedback within {feedback_timeout}s (port / baud / power?)")
            time.sleep(0.01)
        self.enable()
        self._cmd(self.CURRENT, self.current_a)
        # hold where it is: never a close at init. init_width (an earlier process's last command on a HELD object,
        # e.g. the beaker squeeze target, long sequence 2026-10-25): that command instead, so the squeeze is never
        # relaxed to the measured angle in between; only ever tighter than the measured width, never more than 6 mm
        a0 = self.angle
        self.init_cmd_w = None   # the width actually commanded at init when init_width was given (callers check it)
        if init_width is not None:
            w0 = max(0.0, self.k * pika_width(max(0.0, a0)) + self.b)
            wi = float(init_width)
            if wi > w0 + 1e-4:   # looser than measured would open: hold where it is
                print(f"[pika] {port}: init_width {wi * 1000:.1f} mm above the measured {w0 * 1000:.1f} mm: "
                      f"holding the measured width")
                wi = w0
            elif wi < w0 - 0.006:   # never a sudden squeeze of more than 6 mm: clamped, never dropped
                print(f"[pika] {port}: init_width {wi * 1000:.1f} mm more than 6 mm below the measured "
                      f"{w0 * 1000:.1f} mm: clamped to {(w0 - 0.006) * 1000:.1f} mm")
                wi = w0 - 0.006
            geo = (wi - self.b) / self.k if abs(self.k) > 1e-9 else wi
            a0 = pika_angle(np.clip(geo, 0.0, self.max_width))
            self.init_cmd_w = wi
        self._pos(a0)

    # ------------------------------------------------ protocol
    def _cmd(self, code, value=0.0):
        with self._wlock:
            self.ser.write(struct.pack("<Bf", int(code), float(value)) + b"\r\n")
        time.sleep(0.005)

    def _pos(self, angle):
        """position command in the unit of self.pos_cmd (POS_CMD_UNIT; only rad today)"""
        self._cmd(self.pos_cmd, float(np.clip(angle, 0.0, PIKA_A_MAX)))

    def _reader(self):
        buf = b""
        while not self._stop.is_set():
            try:
                buf += self.ser.read()
            except Exception:   # noqa: BLE001 - port gone: stop reading, read_width -> stale
                time.sleep(0.05)
                continue
            frames, buf = split_json_frames(buf)   # resyncs after the Pika's truncated frames
            for fr in frames:
                try:
                    self._parse(fr)
                except Exception:   # noqa: BLE001 - one bad frame must not kill the reader
                    pass

    def _parse(self, raw):
        try:
            d = json.loads(raw.decode("utf-8", "ignore"))
        except ValueError:
            return
        if not isinstance(d, dict):
            return
        a = None
        for k1, k2 in (("motor", "Position"), ("AS5047", "rad")):
            try:
                a = float(d[k1][k2])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(a):
                break
            a = None
        self.last = d
        if a is not None:
            self.angle, self.t_fb = a, time.time()
            if self.arm is not None:
                GRIP_FEEDBACK[self.arm] = self.read_width()

    # ------------------------------------------------ duck interface (PikaGripperROS)
    def send(self, width_m):
        w = float(np.clip(width_m, 0.0, self.max_width))
        geo = (w - self.b) / self.k if abs(self.k) > 1e-9 else w
        self._pos(pika_angle(np.clip(geo, 0.0, self.max_width)))

    def stale(self):
        """True if no angle feedback within fb_timeout s (warns once)"""
        st = self.angle is None or time.time() - self.t_fb > self.fb_timeout
        if st and not self._stale_warned:
            print(f"[pika] {self.port}: feedback stale (> {self.fb_timeout}s) - port lost / gripper unpowered?")
        self._stale_warned = st
        return st

    def read_angle(self):
        return None if self.stale() else self.angle

    def read_width(self):
        if self.stale():
            return None
        return max(0.0, self.k * pika_width(max(0.0, self.angle)) + self.b)

    def enable(self):
        self._cmd(self.ENABLE, 0.0)

    def disable(self):
        self._cmd(self.DISABLE, 0.0)

    def close(self):
        self._stop.set()
        if self._thr.is_alive() and threading.current_thread() is not self._thr:
            self._thr.join(0.5)
        self.ser.close()


class SdkPiperArm:
    """piper_sdk 0.6 backend. UNTESTED on hardware. Units: SDK joints 0.001 deg, gripper 0.001 mm.
    q_policy = sign * (q_sdk_rad - offset): sign / offset come from stage-8b checks (config/cell.json)."""

    def __init__(self, can_port, sign=(1, 1, 1, 1, 1, 1), offset=(0, 0, 0, 0, 0, 0), speed_pct=10, control=True,
                 feedback_timeout=2.0):
        """control=False: read-only (joint feedback only, motors untouched) - calibration capture while the arm is
        moved by hand in Piper's drag-teach mode. Raises RuntimeError if no real joint feedback arrives within
        feedback_timeout (never trusts the SDK's all-zero placeholder before the first CAN frame)."""
        from piper_sdk import C_PiperInterface_V2   # lazy: only on the robot PC
        self.can_port, self.speed_pct, self.control = can_port, int(speed_pct), False
        self.p = C_PiperInterface_V2(can_port)
        try:
            self.p.ConnectPort(can_init=False, piper_init=True, start_thread=True)
        except TypeError:                         # older SDK signature
            self.p.ConnectPort()
        self.sign, self.offset = np.asarray(sign, float), np.asarray(offset, float)
        self.estopped = False
        self._mc2_t, self._fb_ts, self._fb_t = 0.0, None, time.time()
        self._wait_feedback(feedback_timeout)
        if control:
            self.enable()

    def enable(self, timeout=5.0):
        """switch a read-only arm to control: target = MEASURED q first, enable all joints (EnablePiper until it and
        GetArmEnableStatus report enabled, else RuntimeError), CAN command mode, target = measured q again. Call it only
        after the operator confirmed the plan."""
        q = self.read_q()
        self._joint(q)                           # stale controller target -> measured pose before anything is enabled
        t0 = time.time()
        while not (self.p.EnablePiper() and self._all_enabled()):   # retry until the driver reports enabled
            if time.time() - t0 > timeout:
                raise RuntimeError(f"[piper] {self.can_port}: enable timeout (enable status {self._enable_status()})")
            time.sleep(0.05)
        self.control = True
        self._mode()
        self._joint(q)

    def _enable_status(self):
        try:
            return list(self.p.GetArmEnableStatus())
        except Exception:   # noqa: BLE001 - older SDK: EnablePiper's return value only
            return None

    def _all_enabled(self):
        st = self._enable_status()
        return st is None or (len(st) > 0 and all(bool(x) for x in st))

    def _joint(self, q):
        """raw JointCtrl (policy q), no control / e-stop gating"""
        q_sdk = np.asarray(q, float) * self.sign + self.offset
        self.p.JointCtrl(*[int(round(v)) for v in np.degrees(q_sdk) * 1000.0])

    def feedback_age(self):
        """seconds since the joint feedback timestamp last changed (local clock; unit-agnostic). 0 if the SDK has
        no timestamp field."""
        ts, now = self._joint_ts(), time.time()
        if ts is None:
            return 0.0
        if ts != self._fb_ts:
            self._fb_ts, self._fb_t = ts, now
        return now - self._fb_t

    def _wait_feedback(self, timeout):
        t0, ts0 = time.time(), self._joint_ts()
        while True:
            fps = self.p.GetCanFps() if hasattr(self.p, "GetCanFps") else 1
            ts = self._joint_ts()
            if fps and fps > 0 and ts is not None and ts > 0 and ts != ts0:
                time.sleep(0.05)                 # joints arrive in 3 CAN frames (1-2, 3-4, 5-6): let all land
                return
            if fps and fps > 0 and ts is None and time.time() - t0 > 0.3:   # SDK without a timestamp field
                return
            if time.time() - t0 > timeout:
                raise RuntimeError(f"[piper] {self.can_port}: no joint feedback within {timeout}s "
                                   f"(CAN fps {fps}; is the CAN up / arm powered?)")
            time.sleep(0.02)

    def _joint_ts(self):
        m = self.p.GetArmJointMsgs()
        ts = getattr(m, "time_stamp", None)
        return None if ts is None else float(ts)

    def _mode(self):
        self.p.MotionCtrl_2(0x01, 0x01, self.speed_pct, 0x00)   # CAN command mode, MOVE J, speed %, not MIT
        self._mc2_t = time.time()

    def read_q(self):
        return self.sign * (self.read_q_raw() - self.offset)

    def send_q(self, q):
        if not self.control or self.estopped:   # e-stopped: the command stream stops until resume()
            return
        if time.time() - self._mc2_t > 1.0:     # re-assert the control mode ~1 Hz (lost after a fault / teach)
            self._mode()
        self._joint(q)

    def send_gripper(self, width_m, effort=1.0):
        self.p.GripperCtrl(int(round(abs(width_m) * 1e6)), int(effort * 1000), 0x01, 0)

    def estop(self):
        """Piper e-stop = damped descent (joints are released slowly): the arm may SAG under gravity. Prefer the
        env soft stop (hold position); this is the last resort. Resume with resume()."""
        self.estopped = True
        self.p.MotionCtrl_1(0x01, 0, 0)

    def resume(self, timeout=5.0):
        """clear the e-stop (MotionCtrl_1 0x02) and, if this arm is controlled, re-enable at the MEASURED (sagged) q:
        JointCtrl(measured) -> EnablePiper until all joints report enabled (else RuntimeError) -> MotionCtrl_2 ->
        JointCtrl(measured), so the controller never drives back to the pre-stop target. Verify in hardware test d4."""
        self.p.MotionCtrl_1(0x02, 0, 0)   # clear the e-stop
        time.sleep(0.1)
        if self.control:
            self.enable(timeout)
        self.estopped = False

    def info(self):
        def _try(f):
            try:
                return f()
            except Exception as e:   # noqa: BLE001 - diagnostics only
                return f"err {e}"
        return {"firmware": _try(self.p.GetPiperFirmwareVersion), "fps": _try(self.p.GetCanFps),
                "status": str(_try(self.p.GetArmStatus)), "enable": _try(self.p.GetArmEnableStatus)}

    def read_q_raw(self):
        """SDK joint feedback in rad, before sign / offset (calib/check_joints.py)"""
        js = self.p.GetArmJointMsgs().joint_state
        return np.radians(np.array([js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6]) / 1000.0)

    def read_end_pose(self):
        """SDK end pose (base frame): xyz m, rx ry rz rad (SDK units 0.001 mm / 0.001 deg). Frame / tool offset per
        the SDK's own FK - used only for sign / zero checks."""
        e = self.p.GetArmEndPoseMsgs().end_pose
        return (np.array([e.X_axis, e.Y_axis, e.Z_axis]) * 1e-6,
                np.radians(np.array([e.RX_axis, e.RY_axis, e.RZ_axis]) / 1000.0))


# ============================================================================ camera backends
class NpzCam:
    """static frames from a harness t0 dump (ULTRA_DUMP_T0=1): offline tests only"""

    def __init__(self, npz, cam):
        d = np.load(npz)
        self.f = {k: d[f"{cam}__{k}"] for k in ("color", "depth", "intrinsic_matrix", "extrinsic_matrix")}

    def read(self):
        return dict(self.f)


class RealSenseCam:
    """pyrealsense2, depth aligned to color, metres. UNTESTED on hardware.
    D405 (Pika wrist): stereo depth + colour from the same (left) imager -> alignment is ~identity; best range
    7-50 cm (a held object is ~11-13 cm in front of it); no IR projector. 640x480 @ 30 fps is a supported mode."""

    def __init__(self, serial, w=1280, h=720, fps=30, depth_corr=None):
        """depth_corr = [a, b] (cell cameras.<cam>.depth_corr, fitted by the bring-up on board views 0.3-1.0 m):
        the camera reads depth_meas = z * (1 + a + b * z); read() returns depth_meas / (1 + a + b * depth_meas)"""
        import pyrealsense2 as rs   # lazy
        self.depth_corr = None if depth_corr is None else (float(depth_corr[0]), float(depth_corr[1]))
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        prof = self.pipe.start(cfg)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
        self.dist = np.array(list(intr.coeffs)[:5], float)   # factory (Brown-Conrady family)
        self.dist_model = str(intr.model)
        m = self.dist_model.lower().split(".")[-1]
        # D405 colour reports inverse_brown_conrady; with librealsense 2.59 its coeffs ARE the OpenCV forward
        # [k1 k2 p1 p2 k3] (verified 2026-10-20 on 31 board views: PnP 0.137 px with the raw coeffs vs 0.578 px with
        # an "inverted" fit; OpenCV self-calibration recovers ~the same coeffs). Use them unchanged.
        if np.any(np.abs(self.dist) > 0) and m not in ("brown_conrady", "inverse_brown_conrady"):
            print(f"[realsense] WARNING {serial}: distortion model {self.dist_model} with non-zero coeffs "
                  f"{np.round(self.dist, 5).tolist()} is not Brown-Conrady - resampling may be off; run "
                  f"calib/check_intrinsics.py and use K_override / dist_override")

    def read(self):
        fr = self.align.process(self.pipe.wait_for_frames())
        color = np.asanyarray(fr.get_color_frame().get_data()).copy()
        depth = np.asanyarray(fr.get_depth_frame().get_data()).astype(np.float32) * self.scale
        if self.depth_corr is not None:   # per-camera stereo scale bias (right D405: +2.8 % at 0.35 m, 2026-10-20)
            depth = depth / (1.0 + self.depth_corr[0] + self.depth_corr[1] * depth)
        depth[depth <= 0] = np.inf   # holes: never "close"
        return {"color": color, "depth": depth, "intrinsic_matrix": self.K}


class OrbbecCam:
    """Orbbec Gemini 336L head camera via pyorbbecsdk (v2 API), depth aligned to colour (D2C), metres. UNTESTED.
    Replaces the sim's Gemini 345Lg; the frozen VA has no 345Lg-specific parameters (it only uses depth in metres +
    K + camera->world), so only the stream setup / units differ. Depth: uint16 * depth_scale (mm) -> m; 0 = hole.
    Device chosen by serial through Context; FULL_FRAME_REQUIRE aggregation when the SDK has it; read() retries on
    empty / partial framesets; K / dist from the ACTIVE colour profile (falls back to get_camera_param)."""

    def __init__(self, serial=None, w=1280, h=800, fps=30, retries=10):
        import pyorbbecsdk as ob   # lazy
        self.ob, self.retries = ob, retries
        self.ctx = ob.Context()   # keep alive: pyorbbecsdk 2.x device lists die with their Context ("deviceMgr" NULL)
        devs = self.ctx.query_devices()
        dev = None
        if serial:
            try:
                dev = devs.get_device_by_serial_number(serial)
            except Exception:   # noqa: BLE001 - older bindings: scan
                dev = None
            if dev is None:
                for i in range(devs.get_count()):
                    d = devs.get_device_by_index(i)
                    if d.get_device_info().get_serial_number() == serial:
                        dev = d
                        break
            if dev is None:
                raise RuntimeError(f"[orbbec] no device with serial {serial!r} ({devs.get_count()} connected)")
        else:
            if devs.get_count() == 0:
                raise RuntimeError("[orbbec] no device connected")
            dev = devs.get_device_by_index(0)
        self.pipe = ob.Pipeline(dev)
        cfg = ob.Config()
        cprof = self.pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(
            w, h, ob.OBFormat.RGB, fps)
        dprof = self.pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_video_stream_profile(
            w, h, ob.OBFormat.Y16, fps)
        cfg.enable_stream(cprof)
        cfg.enable_stream(dprof)
        mode = getattr(getattr(ob, "OBFrameAggregateOutputMode", None), "FULL_FRAME_REQUIRE", None)
        if mode is not None and hasattr(cfg, "set_frame_aggregate_output_mode"):
            cfg.set_frame_aggregate_output_mode(mode)
        self.pipe.start(cfg)
        # warm-up: right after another process released the 336L, the first seconds can deliver no complete frameset
        # (seen twice 2026-10-20); wait, then restart the pipeline once before giving up
        if not self._warmup(5.0):
            self.pipe.stop()
            time.sleep(1.0)
            self.pipe.start(cfg)
            if not self._warmup(5.0):
                raise RuntimeError(f"[orbbec] {serial or 'first device'}: no complete colour+depth frameset after "
                                   f"start + restart (device busy in another process?)")
        self.align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        try:                                      # intrinsics of the profile actually streaming
            ci, cd = cprof.get_intrinsic(), cprof.get_distortion()
        except Exception:   # noqa: BLE001
            cp = self.pipe.get_camera_param()
            ci, cd = cp.rgb_intrinsic, cp.rgb_distortion
        self.K = np.array([[ci.fx, 0, ci.cx], [0, ci.fy, ci.cy], [0, 0, 1.0]])
        self.dist = np.array([cd.k1, cd.k2, cd.p1, cd.p2, cd.k3, cd.k4, cd.k5, cd.k6], float)   # OpenCV order

    def _warmup(self, timeout):
        t_end = time.time() + timeout
        while time.time() < t_end:
            fs = self.pipe.wait_for_frames(500)
            if fs is not None and fs.get_color_frame() is not None and fs.get_depth_frame() is not None:
                return True
        return False

    def read(self):
        for _ in range(self.retries):
            fs = self.pipe.wait_for_frames(1000)
            if fs is None or fs.get_color_frame() is None or fs.get_depth_frame() is None:
                continue
            fa = self.align.process(fs)
            fs = fa.as_frame_set() if fa is not None else None
            if fs is None:
                continue
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if c is None or d is None:
                continue
            color = np.frombuffer(c.get_data(), np.uint8)
            depth = np.frombuffer(d.get_data(), np.uint16)
            if color.size != c.get_height() * c.get_width() * 3 or depth.size != d.get_height() * d.get_width():
                continue                          # partial / non-RGB frame
            color = color.reshape(c.get_height(), c.get_width(), 3).copy()
            depth = depth.reshape(d.get_height(), d.get_width()).astype(np.float32) * (d.get_depth_scale() * 1e-3)
            return {"color": color, "depth": depth, "intrinsic_matrix": self.K}
        raise RuntimeError(f"[orbbec] no complete colour+depth frameset in {self.retries} tries")


SIM_K = {"cam_head": 288.13254097, "cam_left_wrist": 397.0, "cam_right_wrist": 397.0}   # fx = fy, 640x480, c = centre


class SimIntrinsics:
    """wrap a camera: re-sample every frame to the sim pinhole (W x H, fx = fy = SIM_K, principal point at the
    centre). Colour: bilinear, depth: nearest. Areas the real camera does not see -> colour 0, depth 0 (invalid)."""

    def __init__(self, cam, name, W=640, H=480):
        self.cam, self.W, self.H = cam, W, H
        self._map = None
        f = SIM_K[name]
        self.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])

    def read(self):
        import cv2
        fr = self.cam.read()
        K0 = np.asarray(fr["intrinsic_matrix"], float)
        if self._map is None or not np.allclose(self._map[0], K0):
            # pixel map: sim pixel -> ray -> real (distorted) pixel, same optical centre and axes; cached per K
            u, v = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
            x, y = (u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]
            dist = getattr(self.cam, "dist", None)
            if dist is not None and np.any(np.abs(dist) > 0):
                rays = np.stack([x.ravel(), y.ravel(), np.ones(x.size)], 1).astype(np.float64)
                pix, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K0, np.asarray(dist, float))
                mx, my = (pix[:, 0, i].reshape(self.H, self.W).astype(np.float32) for i in (0, 1))
            else:
                mx = (K0[0, 0] * x + K0[0, 2]).astype(np.float32)
                my = (K0[1, 1] * y + K0[1, 2]).astype(np.float32)
            self._map = (K0, mx, my)
        _, mx, my = self._map
        color = cv2.remap(np.asarray(fr["color"]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)
        depth = cv2.remap(np.asarray(fr["depth"], np.float32), mx, my, cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out = {"color": color, "depth": depth, "intrinsic_matrix": self.K.copy()}
        if "extrinsic_matrix" in fr:
            out["extrinsic_matrix"] = fr["extrinsic_matrix"]
        return out


# ============================================================================ environment
class PiperRealEnv:
    def __init__(self, spec, arms: dict, cams: dict, cell: dict | None = None, time_scale=4.0, tick_hz=200,
                 safety: SafetyCfg | None = None, instruction="", grippers: dict | None = None, locked_arms=()):
        """arms: {arm: backend}; cams: {cam_name: backend}; grippers: {arm: backend with send(width_m)} (default: the
        arm backend's send_gripper); cell: calibration (see config/cell.example.json): head_T_cam2world_cv (4x4),
        wrist_T_vlink6_cam_cv {arm: 4x4 | null} (hand-eye vs the VIRTUAL link6; per arm, see wrist_T()).
        locked_arms (stage 8d, one-arm runs): these arms are NEVER commanded: no send_q, no gripper command (neither
        grippers[a] nor the arm's send_gripper fallback), no estop / resume call; their action keys are dropped
        (event "locked_drop:<arm>:..."; the first drop and then at most every 25th), the safety filter sees them at
        their held pose (arm-distance check only), start() skips their joint-margin check and the watchdog soft-stops
        if one moves more than lock_drift_max rad from its held pose ("locked_moved_<arm>"). get_obs() is unchanged
        (measured q). make_real_env(locked_arms=...) opens them read-only (SdkPiperArm(control=False)) and opens no
        Pika for them. Default () = previous behaviour exactly."""
        bad = set(locked_arms or ()) - set(ARMS)
        if bad:
            raise ValueError(f"[real_env] locked_arms {sorted(bad)} not in {ARMS}")
        self.locked = tuple(a for a in ARMS if a in set(locked_arms or ()))
        self.spec, self.arms, self.cams, self.cell = spec, arms, cams, cell or {}
        self.grippers = grippers or {}
        self.chain = Chain(spec)
        self.safety = SafetyLayer(spec, safety)
        self.dt_action = time_scale / SIM_HZ
        self.tick = 1.0 / tick_hz
        self.instruction = instruction
        self.grip = {a: 1.0 for a in ARMS}
        self.q_safe = {a: np.asarray(arms[a].read_q(), float) for a in ARMS}
        self.q_goal = dict(self.q_safe)
        self.q_from = dict(self.q_safe)
        self.q_lock = {a: self.q_safe[a].copy() for a in self.locked}   # held pose of each locked arm (measured)
        self.n_lock_drop = {a: 0 for a in self.locked}
        self.lock_drift_max = 0.05  # rad: a locked arm that moves more than this (sag / bump) -> soft stop
        self.t_goal = time.time()
        self.last_action_t = time.time()
        self.events = []
        self.stopped = False        # soft stop: holding q_safe, actions ignored
        self.hard_stopped = False   # SDK e-stop sent, command stream ended
        self.fb_max_age = 0.25      # watchdog: soft stop if an arm's joint feedback is older (s) ...
        self.track_err_max = 0.35   # ... or |measured - commanded q| exceeds this (rad; 10 % speed lags) while running
        self.wd_every = 20          # watchdog period in ticks (0.1 s at 200 Hz)
        self._n_tick = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thr = None
        # early return (2026-11-06, the visible shake on the real Pipers): take_action used to block until the action's
        # interpolation had ENDED, then the policy loop spent ~40 ms (cameras, executor, cuRobo IK) before the next
        # action -> the target stood still at the end of every action (measured period 0.200 s vs 0.16 s motion):
        # stop / go at 5 Hz. With adapt_period, take_action returns early by the measured loop overhead (EMA of the
        # time from its return to the next call; pauses longer than one action, e.g. VA calls, are not counted), so
        # the next action arrives as the current interpolation ends; a new action starts from the current
        # interpolated point (continuous path). Off by default (tests); make_real_env turns it on.
        self.adapt_period = False
        self.smooth_tau = 0.0       # s, target low-pass (make_real_env sets it from cell stream.smooth_tau)
        self.otg_vmax, self.otg_amax = 0.0, 0.0   # rad/s, rad/s^2 (make_real_env: cell stream.otg_vmax / otg_amax)
        self._otg = None
        # stream_mode "ramp" (2026-11-07, run 17 still shook at 3.1 Hz = the action rate: the policy period is 0.32 s
        # (0.16 s interpolation + ~0.16 s policy loop), so the OTG braked to every goal and re-accelerated - its
        # target jumped once per action): each new goal becomes a linear reference ramp from the current reference
        # point over the MEASURED action period (continuous reference, no stop between actions), followed by a
        # jerk-limited tracker (vmax / amax / jmax, braking toward the final goal so it never overshoots). "otg" =
        # the previous chase-the-latest-goal OTG. make_real_env: cell stream.mode (default "ramp").
        self.stream_mode = "otg"
        self.otg_jmax = 20.0        # rad/s^3 (ramp tracker)
        self.ramp_k = 1.2           # reference ramp length / measured action period (> 1: a late action never stalls).
        #   run-17 replay, >= 2 Hz joint-velocity rms: otg 1.31, k 1.0 0.76, 1.2 0.68, 1.3 0.60, 1.5 0.30 deg/s; arrival
        #   median +0.05 s at 1.2. Free-motion lag of recovery._place_down's 1.5 cm/s descent at the observation:
        #   ~ v (k - 1) P = 1.3 mm at 1.2 (1.8 mm at 1.3) - keep <= 2 mm (its contact detection reads this lag)
        self.trk_tau = 0.10         # s, tracker position time constant (velocity feed-forward: low-passed, trk_ff_tau)
        self.trk_ff_tau = 0.12      # s, low-pass of the reference velocity fed forward (attenuates per-action steps)
        self.land_tau = 0.08        # s, final approach to the latest goal: speed <= distance / land_tau
        self._ramp = None
        self._trk = None
        self._p_est = None          # EMA of the action period (s; pauses > 3 dt_action ignored)
        self._last_goal_t = None
        self._q_sm = None
        self._overhead = None
        self._returned = None
        self.periods = []

    # ---------------------------------------------------------------- control thread
    def margin_violations(self):
        """{arm: [(joint, q, lo+margin, hi-margin), ...]} for the measured q (empty dict = all inside)"""
        out = {}
        for a in ARMS:
            q = np.asarray(self.arms[a].read_q(), float)
            if hasattr(self.safety, "margin_violations"):
                v = self.safety.margin_violations(a, q)
            else:   # safety.py without C1 yet
                m = self.safety.cfg.joint_margin
                lo, hi = self.spec.q_lo + m, self.spec.q_hi - m
                v = [(j, q[j], lo[j], hi[j]) for j in range(len(q)) if not lo[j] <= q[j] <= hi[j]]
            if v:
                out[a] = v
        return out

    def start(self):
        """refuses (RuntimeError, no motion) if any measured joint is outside the safety margin (locked arms: not
        checked, they are never moved; never enabled here either - start() enables nothing)"""
        bad = self.margin_violations()
        for a in self.locked:
            if bad.pop(a, None):
                print(f"[real_env] note: locked arm {a} is outside the joint margins (not checked: it is never moved)")
        if bad:
            msg = "; ".join(f"{a}: " + ", ".join(f"J{j + 1}={np.degrees(q):.1f}deg not in [{np.degrees(lo):.1f}, "
                                                    f"{np.degrees(hi):.1f}]" for j, q, lo, hi in v)
                            for a, v in bad.items())
            cmds = " ; ".join(f"python -m ultra_lavira_piper.calib.hw_arm unfold --arm {a}" for a in bad)
            raise RuntimeError(f"[real_env] joints outside the safety margin ({msg}). Move them inside first: {cmds}")
        with self._lock:   # (re)start from the measured pose
            for a in ARMS:
                q = np.asarray(self.arms[a].read_q(), float)
                self.q_safe[a], self.q_goal[a], self.q_from[a] = q, q.copy(), q.copy()
                if a in self.locked:
                    self.q_lock[a] = q.copy()
            self.t_goal = time.time()
            self._otg = self._trk = self._ramp = self._q_sm = None   # generators restart at the measured q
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
        """None or a reason string: stale arm joint feedback (SdkPiperArm.feedback_age) or a tracking error (blocked
        arm / protective stop / CAN loss)"""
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

    def step_tick(self, t):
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
            if self.otg_vmax > 0 and not self.stopped and self.stream_mode == "ramp":
                want = self._ramp_step(t)
            elif self.otg_vmax > 0 and not self.stopped:
                want = self._otg_step()
            elif self.otg_vmax > 0:
                self._otg = self._trk = self._ramp = None
            if self.smooth_tau > 0 and not self.stopped:
                # first-order low-pass of the interpolated target (2026-11-06, "still shaking": every motion started
                # at full speed and stopped dead, 48-59 velocity steps > 3 deg / action per run): continuous velocity,
                # ~smooth_tau lag, same end point
                al = self.tick / (0.5 * self.smooth_tau + self.tick)   # two cascaded stages of tau / 2: continuous
                if self._q_sm is None:                                  # acceleration too
                    self._q_sm = [{a: np.asarray(self.q_safe[a], float).copy() for a in ARMS} for _ in range(2)]
                s1 = {a: self._q_sm[0][a] + al * (want[a] - self._q_sm[0][a]) for a in ARMS}
                s2 = {a: self._q_sm[1][a] + al * (s1[a] - self._q_sm[1][a]) for a in ARMS}
                self._q_sm = [s1, s2]
                want = {a: s2[a].copy() for a in ARMS}
            else:
                self._q_sm = None
            safe, why = self._filter(want) if self.locked else self.safety.filter(want, self.q_safe)
            if why:
                self.events.append((round(t, 3), why))
                del self.events[:-500]
            if self._trk is not None:   # the safety layer held / clipped an arm: the tracker restarts from there
                for a in ARMS:          # (no wind-up, no catch-up jump at max_dq_tick when it releases)
                    if a in self._trk and float(np.max(np.abs(np.asarray(safe[a]) - np.asarray(want[a])))) > 1e-9:
                        s_ = np.asarray(safe[a], float).copy()
                        self._trk[a][0] = s_
                        self._trk[a][1] = np.zeros_like(s_)
                        self._trk[a][2] = np.zeros_like(s_)
                        if self._q_sm is not None:
                            for st in self._q_sm:
                                st[a] = s_.copy()
            self.q_safe = safe
        if self.hard_stopped:   # raced with a hard estop: never send after it
            return
        for a in ARMS:
            if a in self.locked:   # never commanded
                continue
            self.arms[a].send_q(safe[a])

    def _otg_step(self):
        """online trajectory generator (2026-11-06, user: "as smooth as the pour experiments"): each arm runs toward
        the LATEST policy goal along the straight joint-space line, trapezoidal speed - accelerate at otg_amax up to
        otg_vmax, brake at otg_amax to arrive - so position and velocity stay continuous, the motion never stops
        between consecutive goals and never starts / stops dead (pour_tube.stream_core's rate ramp, made online)"""
        if self._otg is None:
            self._otg = {a: [np.asarray(self.q_safe[a], float).copy(), np.zeros(len(self.q_safe[a]))] for a in ARMS}
        out = {}
        dt, vmax, amax = self.tick, self.otg_vmax, self.otg_amax
        for a in ARMS:
            q, v = self._otg[a]
            e = np.asarray(self.q_goal[a], float) - q
            d = float(np.max(np.abs(e)))
            if d < 1e-7:
                v_des = np.zeros_like(v)
            else:
                v_des = e / d * min(vmax, np.sqrt(2.0 * amax * d))
            v = v + np.clip(v_des - v, -amax * dt, amax * dt)
            q2 = q + v * dt
            over = (np.asarray(self.q_goal[a], float) - q2) * e < 0     # never past the goal
            q2[over] = np.asarray(self.q_goal[a], float)[over]
            v[over] = 0.0
            self._otg[a] = [q2, v]
            out[a] = q2.copy()
        return out

    def _ref(self, a, t):
        """reference ramp of arm a at time t: (position, velocity)"""
        rp = (self._ramp or {}).get(a)
        if rp is None:
            return np.asarray(self.q_goal[a], float), np.zeros(len(self.q_goal[a]))
        r0, r1, t0, T = rp
        s = (t - t0) / T
        if s >= 1.0:
            return r1, np.zeros_like(r1)
        if s <= 0.0:
            return r0, np.zeros_like(r0)
        return r0 + (r1 - r0) * s, (r1 - r0) / T

    def _ramp_goal(self, a, goal, now):
        """stream_mode "ramp": a NEW goal (a hold action / an unchanged goal keeps the running ramp) starts a linear
        reference ramp from the current reference point to the goal over ramp_k x the measured action period"""
        if self._ramp is None:
            self._ramp = {}
        rp = self._ramp.get(a)
        if rp is not None and np.max(np.abs(rp[1] - goal)) < 1e-9:
            return
        if rp is None:
            r = np.asarray(self._trk[a][0] if self._trk is not None else self.q_safe[a], float).copy()
        else:
            r, _ = self._ref(a, now)
        p = self._p_est if self._p_est is not None else self.dt_action
        T = float(np.clip(self.ramp_k * p, max(self.dt_action, self.tick), 3.0 * max(self.dt_action, self.tick)))
        self._ramp[a] = (np.asarray(r, float).copy(), np.asarray(goal, float).copy(), float(now), T)

    def _ramp_step(self, t):
        """stream_mode "ramp" tracker, one 200 Hz tick: follow the reference ramp (low-passed velocity feed-forward +
        position error / trk_tau), |v| <= otg_vmax (max over joints, direction kept), |a| <= otg_amax, |jerk| <=
        otg_jmax; per joint never away from the latest goal and never faster than the speed that can still stop on it
        (braking curve + linear landing), so the end of a motion decelerates smoothly and never overshoots (a
        numerical crossing is clamped onto the goal)."""
        n = {a: len(self.q_safe[a]) for a in ARMS}
        if self._trk is None:
            self._trk = {a: [np.asarray(self.q_safe[a], float).copy()] + [np.zeros(n[a]) for _ in range(3)]
                         for a in ARMS}
        dt, vmax, amax = self.tick, self.otg_vmax, self.otg_amax
        jmax = self.otg_jmax if self.otg_jmax > 0 else 1e9
        al_ff = dt / (self.trk_ff_tau + dt) if self.trk_ff_tau > 0 else 1.0
        tau_v = 0.4 * self.trk_tau
        out = {}
        for a in ARMS:
            x, v, acc, vff = self._trk[a]
            goal = np.asarray(self.q_goal[a], float)
            r, vr = self._ref(a, t)
            vff = vff + al_ff * (vr - vff)
            v_des = vff + (r - x) / self.trk_tau
            g = goal - x
            # never away from the latest goal, never faster than what stops on it: braking curve (0.6 amax, room for
            # the jerk limit) blended into a linear landing (|g| / land_tau) -> no crossing, no clamp, no bounce
            cap = np.minimum(np.sqrt(2.0 * 0.6 * amax * np.abs(g)), np.abs(g) / self.land_tau)
            v_des = np.sign(g) * np.clip(v_des * np.sign(g), 0.0, cap)
            m = float(np.max(np.abs(v_des)))
            if m > vmax:
                v_des = v_des * (vmax / m)
            a_des = np.clip((v_des - v) / tau_v, -amax, amax)
            acc = acc + np.clip(a_des - acc, -jmax * dt, jmax * dt)
            v = v + acc * dt
            x2 = x + v * dt
            over = (goal - x2) * g < 0          # crossed the latest goal: land on it
            x2[over], v[over], acc[over] = goal[over], 0.0, 0.0
            self._trk[a] = [x2, v, acc, vff]
            out[a] = x2.copy()
        return out

    def _filter(self, want):
        """safety filter with locked arms: per-arm checks only for the moving arms; the arm-distance check (as in
        SafetyLayer.filter) against each locked arm's held pose"""
        free = [a for a in ARMS if a not in self.locked]
        out, why = self.safety.filter({a: want[a] for a in free}, {a: self.q_safe[a] for a in free}) if free else ({}, [])
        why = list(why)
        counted = bool(why)   # SafetyLayer.filter already counted this tick (n_reject) and logged its reasons
        out.update({a: self.q_lock[a].copy() for a in self.locked})
        if free:
            d = self.safety.arm_clear(out)
            from ultra_lavira_piper import safety as _sf
            if d < _sf.arm_dist_limit(self.safety.cfg):
                why.append(f"arm_dist {d:.3f}")
                last = {**{a: self.q_safe[a] for a in free}, **{a: self.q_lock[a] for a in self.locked}}
                if d < self.safety.arm_clear(last):   # only block motion that brings the arms closer
                    out.update({a: np.asarray(self.q_safe[a], float).copy() for a in free})
                log = self.safety.cfg.log
                if counted and log:   # same tick: one reject, one log entry (as SafetyLayer.filter)
                    log[-1] = list(why)
                else:
                    self.safety.n_reject += 1
                    log.append(list(why))
                    del log[:-200]
        return out, why

    def _drop_locked(self, act, now):
        """take_action: drop every key of a locked arm; event on the first drop and then at most every 25th"""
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

    # ---------------------------------------------------------------- stop / resume (no physical e-stop button)
    def estop(self, hard=False, why="estop"):
        """soft (default): freeze the goal at the last safe q and keep holding it (motors powered), ignore actions.
        hard=True: also end the command stream and send the SDK e-stop to every arm (damped descent: may sag)."""
        with self._lock:
            for a in ARMS:
                self.q_goal[a] = self.q_safe[a].copy()
                self.q_from[a] = self.q_safe[a].copy()
            self.t_goal = time.time()
            self.stopped = True
            if hard:
                self.hard_stopped = True
            self.events.append((round(time.time(), 3), [f"{'hard' if hard else 'soft'}_stop:{why}"]))
        print(f"[real_env] {'HARD' if hard else 'soft'} stop ({why}); resume: rm {os.environ.get('PIPER_STOP_FILE', STOP_FILE)}"
              f" then env.resume()")
        if hard:
            self._stop.set()
            if self._thr and self._thr is not threading.current_thread():
                self._thr.join(1.0)
            for a in ARMS:
                if a in self.locked:   # never commanded (not enabled by us)
                    continue
                try:
                    self.arms[a].estop()
                except Exception as e:   # noqa: BLE001 - keep stopping the other arm
                    print(f"[real_env] {a} estop failed: {e}")

    def resume(self):
        """continue after a stop: the stop file must be gone; restarts from the MEASURED q (no jump to old goals)"""
        if stop_requested():
            raise RuntimeError(f"[real_env] stop file {os.environ.get('PIPER_STOP_FILE', STOP_FILE)} still present")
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
            self._otg = self._trk = self._ramp = self._q_sm = None   # generators restart at the measured q
            self.hard_stopped = self.stopped = False
        if was_hard and running and not self._thr.is_alive():   # the hard stop ended the loop
            self._stop.clear()
            self._thr = threading.Thread(target=self._loop, daemon=True)
            self._thr.start()

    # ---------------------------------------------------------------- env API
    def get_obs(self) -> dict:
        state, vision = {}, {}
        q = {a: self.arms[a].read_q() for a in ARMS}
        for a in ARMS:
            state[f"{a}_arm_joint_state"] = q[a]
            state[f"{a}_ee_pose"] = T_to_pose(self.chain.fk(a, q[a]))           # virtual link6, our FK
            state[f"{a}_ee_joint_state"] = np.array([self.grip[a]])
        for name, cam in self.cams.items():
            fr = cam.read()
            if "extrinsic_matrix" not in fr:
                fr["extrinsic_matrix"] = self.cam2world_usd(name, q)
            fr["shape"] = list(np.asarray(fr["color"]).shape)
            vision[name] = fr
        return {"vision": vision, "state": state, "instruction": self.instruction,
                "additional_info": {"frequency": SIM_HZ}}

    def wrist_T(self, arm):
        """per-arm hand-eye (D405 optical, OpenCV) in the virtual link6: spec.wrist_cam_T_vlink6_cv_arm[arm]
        (robot_spec.from_cell) -> cell wrist_T_vlink6_cam_cv[arm] -> drawing default. Never the other arm's value."""
        T = (getattr(self.spec, "wrist_cam_T_vlink6_cv_arm", None) or {}).get(arm)
        if T is None:
            T = (self.cell.get("wrist_T_vlink6_cam_cv") or {}).get(arm)
        if T is None:
            if self.spec.gripper == "pika":   # not spec.wrist_cam_T_vlink6_cv: an old from_cell copied "left" there
                from ultra_lavira_piper.robot_spec import pika_d405_T_vlink6_cv
                T = pika_d405_T_vlink6_cv()
            else:
                T = self.spec.wrist_cam_T_vlink6_cv
        return np.asarray(T, float)

    def cam2world_usd(self, name, q):
        if name == "cam_head":
            T_cv = np.asarray(self.cell["head_T_cam2world_cv"], float)
        else:
            arm = name.split("_")[1]
            T_cv = self.chain.fk(arm, q[arm]) @ self.wrist_T(arm)   # virtual link6 (our FK) @ hand-eye
        return T_cv @ CV2USD

    def take_action(self, act: dict, block=True):
        now0 = time.time()
        if self._returned is not None and self.dt_action > 0:
            o = now0 - self._returned
            if o < self.dt_action:   # VA calls / gripper waits are pauses, not loop overhead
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
        """goal update of one action at time now (caller holds self._lock; offline replays call it with a virtual
        clock). Hold action (no joint key): the arm's goal is unchanged in "ramp" mode (the running ramp continues),
        the current safe q otherwise (previous behaviour)."""
        if self._last_goal_t is not None:
            o = now - self._last_goal_t
            if 0.0 < o < 3.0 * max(self.dt_action, self.tick):   # VA calls / gripper waits are pauses, not periods
                self._p_est = o if self._p_est is None else 0.8 * self._p_est + 0.2 * o
        self._last_goal_t = now
        self.last_action_t = now
        if self.locked:
            self._drop_locked(act, now)
        ramp = self.stream_mode == "ramp" and self.otg_vmax > 0
        for a in ARMS:
            if a in self.locked:   # goal stays the held pose, grip unchanged
                continue
            k = f"{a}_arm_joint_state"
            self.q_from[a] = self.q_safe[a].copy()
            if k in act:
                self.q_goal[a] = np.asarray(act[k], float)
            elif not ramp:
                self.q_goal[a] = self.q_safe[a].copy()   # hold action
            if ramp:
                self._ramp_goal(a, self.q_goal[a], now)
            g = act.get(f"{a}_ee_joint_state")
            if g is not None:
                self.grip[a] = float(np.asarray(g).reshape(-1)[0])
        self.t_goal = now + self.dt_action

    def _take_action(self, act: dict, block=True):
        if not self.stopped and stop_requested():
            self.estop(hard=False, why="stop_file")
        if self.stopped:   # holding; no motion, no gripper commands until resume()
            return
        now = time.time()
        with self._lock:
            if self.stopped:   # a stop landed after the check above: never overwrite the frozen goal
                return
            self._set_goals(act, now)
        for a in ARMS:
            if self.stopped:   # stop raced in after the goal update: no gripper command after it
                return
            if a in self.locked:   # never commanded (no device opened for it, no send_gripper fallback)
                continue
            w = 2 * self.spec.grip_half_open(self.grip[a])
            if a in self.grippers:
                held = getattr(self, "_grip_hold", {})
                self._grip_hold = held
                prev = getattr(self, "_grip_last", {}).get(a)
                if SLOW_CLOSE and block and w < GRIP_CLOSE_BELOW and prev is not None and prev > GRIP_CLOSE_BELOW \
                        and GRIP_HINT.get(a) is not None:
                    firm = bool(GRIP_FIRM.get(a)) and hasattr(self.grippers[a], "_cmd")
                    if firm:   # stand_up_bottles 2026-11-08: a heavier object -> higher current limit + deeper squeeze
                        try:
                            self.grippers[a]._cmd(self.grippers[a].CURRENT, FIRM_CURRENT_A)
                        except Exception:   # noqa: BLE001
                            firm = False
                    final, contact, why = grip_close_slow(self.grippers[a], GRIP_HINT.pop(a),
                                                          squeeze_body=SQUEEZE_FIRM if firm else None)
                    if firm:
                        why = why + "+firm"
                    held[a] = final
                    if contact is not None:
                        GRIP_CONTACT[a] = contact
                    else:
                        GRIP_CONTACT.pop(a, None)
                    # own log: env.events records SAFETY events (every entry fails a shadow)
                    self.grip_events = getattr(self, "grip_events", []) + [
                        (round(time.time(), 3), f"grip_close_slow:{a}:{why}:{final * 1000:.1f}mm")]
                elif w < GRIP_CLOSE_BELOW and a in held:
                    self.grippers[a].send(held[a])   # keep the gentle hold, never re-command the full squeeze
                else:
                    was = held.pop(a, None)
                    if w >= GRIP_CLOSE_BELOW:
                        GRIP_CONTACT.pop(a, None)
                    if w >= GRIP_CLOSE_BELOW and GRIP_FIRM.pop(a, None) and hasattr(self.grippers[a], "_cmd"):
                        try:   # back to the normal current limit after a firm grasp
                            self.grippers[a]._cmd(self.grippers[a].CURRENT, getattr(self.grippers[a], "current_a", 1.0))
                        except Exception:   # noqa: BLE001
                            pass
                    if SLOW_OPEN and was is not None and w >= GRIP_CLOSE_BELOW:
                        # user 2026-11-08: opening was abrupt -> release as gently as the close (slow first mm)
                        grip_open_slow(self.grippers[a], w, start=was)
                        self.grip_events = getattr(self, "grip_events", []) + [
                            (round(time.time(), 3), f"grip_open_slow:{a}:{was * 1000:.1f}->{w * 1000:.1f}mm")]
                    self.grippers[a].send(w)
                self._grip_last = dict(getattr(self, "_grip_last", {}), **{a: w})
                fb = self.grippers[a].read_width()
                if fb is not None:
                    GRIP_FEEDBACK[a] = fb
                elif hasattr(self.grippers[a], "stale") and self.grippers[a].stale():   # port lost / no feedback
                    GRIP_FEEDBACK.pop(a, None)   # holding() must not trust an old width
                    self.estop(hard=False, why=f"grip_feedback_{a}")
                    return
            else:
                self.arms[a].send_gripper(w)
        if block:
            if self._thr is None:   # synchronous mode (tests): run the ticks inline
                n = max(1, int(round(self.dt_action / self.tick)))
                for i in range(n):
                    self.step_tick(self.t_goal - self.dt_action + (i + 1) * self.dt_action / n)
            else:
                lead = min(self._overhead or 0.0, 0.5 * self.dt_action) if self.adapt_period else 0.0
                time.sleep(max(0.0, self.t_goal - lead - time.time()))


def run_episode(harness, env: PiperRealEnv, max_actions=3000, log=print):
    """Standard episode deploy loop against the real env; returns the agent summary.
    Ctrl-C -> soft stop (arms hold their pose), then re-raised."""
    harness.reset()
    try:
        for n in range(max_actions):
            harness.update_obs(env.get_obs())
            for act in harness.get_action():
                env.take_action(act)
            if getattr(harness.agent, "done_at", None) is not None:
                log(f"[real] agent done at action {n + 1}")
                break
            if env.stopped:
                log(f"[real] stopped at action {n + 1} (stop file / estop)")
                break
    except KeyboardInterrupt:
        env.estop(hard=False, why="KeyboardInterrupt")
        raise
    harness.close()
    return harness.agent.summary() if hasattr(harness.agent, "summary") else None


def load_cell(path):
    return json.load(open(path))


DEFAULT_PIKA_PORT = {"left": "/dev/ttyUSB1", "right": "/dev/ttyUSB0"}   # override in config/cell.json per host


def make_grippers(cell: dict, arms=ARMS):
    """cell["grippers"][arm] = {"driver": "serial" | "ros", "port", "pos_cmd", "current_a"} (serial default);
    cmd_to_width from cell["pika"][arm]["cmd_to_width"] (calib/gripper_check.py)"""
    out = {}
    for a in arms:
        g = (cell.get("grippers") or {}).get(a) or {}
        if g.get("driver", "serial") == "ros":
            out[a] = PikaGripperROS(a)
            continue
        c2w = ((cell.get("pika") or {}).get(a) or {}).get("cmd_to_width")
        out[a] = PikaGripperSerial(g.get("port") or DEFAULT_PIKA_PORT[a], pos_cmd=g.get("pos_cmd", 22),
                                   current_a=g.get("current_a", 1.0), cmd_to_width=c2w, arm=a,
                                   init_width=g.get("init_width"))
    return out


def make_real_cams(cell: dict) -> dict:
    """Gemini 336L head + Pika D405 wrists from the cell (K_override applied), each resampled to the sim intrinsics"""
    cc = cell["cameras"]
    # head 336L: 1280x800 by default, resampled to the sim K by SimIntrinsics below
    raw = {"cam_head": OrbbecCam(cc["cam_head"].get("serial") or None, *cc["cam_head"].get("stream", [1280, 800, 30])),
           **{f"cam_{a}_wrist": RealSenseCam(cc[f"cam_{a}_wrist"]["serial"], *cc[f"cam_{a}_wrist"].get("stream", [1280, 720, 30]),
                                             depth_corr=cc[f"cam_{a}_wrist"].get("depth_corr"))
              for a in ARMS}}
    for n, c in raw.items():            # calib/check_intrinsics.py --write (only if the factory values failed)
        if cc.get(n, {}).get("K_override") is not None:
            c.K = np.asarray(cc[n]["K_override"], float)
            c.dist = np.asarray(cc[n].get("dist_override") or np.zeros(5), float)
    return {n: SimIntrinsics(c, n) for n, c in raw.items()}


def make_real_env(cell: dict, spec, instruction="", time_scale=None, allow_unaccepted=False, locked_arms=(),
                  defer_enable=False):
    """Wire the real cell from config/cell.json: SdkPiperArm x2 (CAN), Pika x2 (USB
    serial by default), Gemini 336L head + Pika D405 wrists, every camera resampled to the sim intrinsics. UNTESTED on
    hardware. Pass spec = robot_spec.from_cell(SPECS[...], cell) so the
    calibrated bases / table / TCP / per-arm hand-eye are used everywhere. Call env.start() (margin check) after.
    Raises ValueError (before touching hardware) if the cell holds unaccepted calibration results that this env would
    use (same rule as from_cell; wrist_T() also reads the cell directly), unless allow_unaccepted.
    locked_arms: opened READ-ONLY (SdkPiperArm(control=False): never enabled), no Pika opened for them, never
    commanded by the env (PiperRealEnv locked_arms).
    defer_enable=True: EVERY arm is opened read-only and no Pika is opened; cameras / checks can run first, then
    enable_free_arms(env) enables the moving arms (at their measured q) and opens their Pikas, just before env.start()."""
    from ultra_lavira_piper.robot_spec import from_cell
    from_cell(spec, cell, allow_unaccepted=allow_unaccepted)   # validation only (raises on accepted == False)
    for a in ARMS:                      # gripper fit: warn only (identity is a safe fallback)
        last = [r for r in cell.get("_calib_log") or [] if isinstance(r, dict) and r.get("step") == f"gripper_{a}"]
        if last and last[-1].get("accepted") is False:
            print(f"[real_env] WARNING pika.{a} cmd_to_width / hold_min_width_m come from an UNACCEPTED gripper_check")
    ra = (cell.get("robot") or {}).get("arm")
    speed = int(ra.get("speed_pct", 10)) if isinstance(ra, dict) else 10
    bad = set(locked_arms or ()) - set(ARMS)
    if bad:
        raise ValueError(f"[real_env] locked_arms {sorted(bad)} not in {ARMS}")
    free = tuple(a for a in ARMS if a not in set(locked_arms or ()))
    arms = {a: SdkPiperArm(cell["can"][a], cell["joint_sign"][a], cell["joint_offset_rad"][a], speed_pct=speed,
                           control=(a in free) and not defer_enable)
            for a in ARMS}
    grippers = make_grippers(cell, arms=free) if spec.gripper == "pika" and not defer_enable else None
    cams = make_real_cams(cell)
    dq = (cell.get("safety") or {}).get("max_dq_tick_deg")
    scfg = SafetyCfg(max_dq_tick=float(np.radians(dq))) if dq is not None else None
    env = PiperRealEnv(spec, arms, cams, cell, time_scale=cell.get("time_scale", 4.0) if time_scale is None
                       else time_scale, safety=scfg, instruction=instruction, grippers=grippers,
                       locked_arms=locked_arms)
    env.deferred_enable = tuple(free) if defer_enable else ()
    env.adapt_period = bool((cell.get("stream") or {}).get("adapt_period", True))
    st = cell.get("stream") or {}
    env.otg_vmax = float(st.get("otg_vmax", 0.45))      # pour_tube "free" class 0.40 rad/s
    env.otg_amax = float(st.get("otg_amax", 1.5))       # 0 -> vmax in 0.3 s (the pour ramps 0.3-0.6 s)
    env.smooth_tau = float(st.get("smooth_tau", 0.03 if env.otg_vmax > 0 else 0.06))
    env.stream_mode = str(st.get("mode", "ramp"))       # "ramp" (2026-11-07) | "otg" (the previous generator)
    env.otg_jmax = float(st.get("otg_jmax", env.otg_jmax))
    env.ramp_k = float(st.get("ramp_k", env.ramp_k))
    env.trk_tau = float(st.get("trk_tau", env.trk_tau))
    env.trk_ff_tau = float(st.get("trk_ff_tau", env.trk_ff_tau))
    env.land_tau = float(st.get("land_tau", env.land_tau))
    return env


def enable_free_arms(env, cell: dict):
    """second half of make_real_env(defer_enable=True): enable every moving arm at its MEASURED q (SdkPiperArm.enable)
    and open its Pika (spec.gripper == "pika"). Call after the read-only checks and the operator's confirmation, just
    before env.start(). Locked arms are never touched."""
    free = tuple(a for a in getattr(env, "deferred_enable", ()) if a not in env.locked)
    for a in free:
        if hasattr(env.arms[a], "enable") and not getattr(env.arms[a], "control", True):
            env.arms[a].enable()
    if env.spec.gripper == "pika" and free:
        env.grippers = {**(env.grippers or {}), **make_grippers(cell, arms=free)}
    env.deferred_enable = ()
    return free
