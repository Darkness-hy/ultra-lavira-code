"""TCP RPC client for `curobo_server` (GPU cuRobo single/batch IK + SAM 2.1 + optional YOLOE).

Every returned IK solution is verified against `Chain7` forward kinematics before returning:
a pose mismatch > 2 mm or 1 deg raises immediately so a URDF mismatch can never move the robot.
"""
from __future__ import annotations

import base64
import json
import socket
import threading

import numpy as np

from ultra_lavira.franka.kin_franka import HAND_YAW, LINK8_T_VLINK, Chain7, _Rz

HAND_T_VLINK = _Rz(-HAND_YAW) @ LINK8_T_VLINK
VLINK_T_HAND = np.linalg.inv(HAND_T_VLINK)


class CuroboUnavailable(RuntimeError):
    pass


class CuroboIKClient:
    """Thread-safe persistent JSON-lines TCP client for `ultra_lavira.services.curobo_server`."""

    POSTURE_W = 0.3
    J6_MAX_SAFE_RAD = float(np.radians(196.0))
    J1_MAX_SAFE_RAD = float(np.radians(90.0))
    J2_MIN_SAFE_RAD = float(np.radians(-70.0))
    J2_MAX_SAFE_RAD = float(np.radians(80.0))
    J3_MAX_SAFE_RAD = float(np.radians(90.0))
    J4_MAX_SAFE_RAD = float(np.radians(-60.0))
    LIMIT_MARGIN_W = 0.25

    def __init__(
        self,
        spec,
        host: str = "127.0.0.1",
        port: int = 5577,
        timeout: float = 15.0,
        check_tol=(0.002, np.radians(1.0)),
        require_curobo: bool = True,
    ):
        self.spec, self.addr, self.timeout = spec, (host, port), timeout
        self.chain = Chain7(spec)
        self.q_pref = self.chain.q_rest.copy()
        self.tol = check_tol
        self.calls, self.fails, self.ms = 0, 0, []
        self._sock, self._f = None, None
        self._lock = threading.RLock()
        self._last_sam_key = None
        r = self._rpc({"op": "ping"})
        self.info = r
        self.has_curobo = bool(r.get("curobo", True))
        self.has_sam = bool(r.get("sam", False))
        self.has_yolo = bool(r.get("yolo", False))
        self.has_yolo_text = bool(r.get("yolo_text", False))
        if require_curobo and not self.has_curobo:
            raise CuroboUnavailable("curobo_server is running without cuRobo enabled")
        self.batch = self if self.has_curobo else None

    def _connect(self):
        try:
            s = socket.create_connection(self.addr, timeout=self.timeout)
        except OSError as e:
            raise CuroboUnavailable(
                f"curobo_server not reachable at {self.addr}: {e} -> start it with: "
                "bash scripts/curobo_server.sh start"
            ) from e
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock, self._f = s, s.makefile("rwb")

    def _rpc(self, msg: dict) -> dict:
        with self._lock:
            for attempt in range(2):
                if self._sock is None:
                    self._connect()
                try:
                    self._f.write((json.dumps(msg) + "\n").encode())
                    self._f.flush()
                    line = self._f.readline()
                    if not line:
                        raise OSError("connection closed")
                    r = json.loads(line)
                    if not r.get("ok"):
                        raise RuntimeError(f"curobo_server error: {r.get('error')}")
                    return r
                except OSError:
                    self._sock = self._f = None
                    if attempt:
                        raise
            raise CuroboUnavailable("unreachable")

    def _in_margin(self, q) -> bool:
        if not self.chain.in_limits(q, self.spec.ik_margin - 1e-6):
            return False
        if len(q) >= 6:
            if float(q[5]) > self.J6_MAX_SAFE_RAD:
                return False
            if (
                abs(float(q[0])) > self.J1_MAX_SAFE_RAD
                or float(q[1]) < self.J2_MIN_SAFE_RAD
                or float(q[1]) > self.J2_MAX_SAFE_RAD
                or abs(float(q[2])) > self.J3_MAX_SAFE_RAD
                or float(q[3]) > self.J4_MAX_SAFE_RAD
            ):
                return False
        return True

    def pick(self, qs, seed):
        """Select the in-margin IK solution closest to `seed` with natural elbow-up posture preference."""
        qs = [q for q in qs if self._in_margin(q)]
        if not qs:
            return None
        seed = np.asarray(seed, float)
        if seed.shape != (self.chain.n,):
            seed = self.q_pref
        lo = np.asarray(self.spec.q_lo, float)
        hi = np.asarray(self.spec.q_hi, float).copy()
        if len(hi) >= 6:
            hi[5] = min(hi[5], self.J6_MAX_SAFE_RAD)

        def _lim_pen(q):
            m = float(np.min(np.minimum(q - lo, hi - q)))
            return max(0.0, 0.25 - m)

        cost = [
            float(np.max(np.abs(q - seed)))
            + self.POSTURE_W * float(np.sqrt(np.mean((q - self.q_pref) ** 2)))
            + self.LIMIT_MARGIN_W * _lim_pen(q)
            for q in qs
        ]
        return qs[int(np.argmin(cost))]

    def _check_fk(self, arm: str, q, T_env):
        T = self.chain.fk(arm, q)
        dp = float(np.linalg.norm(T[:3, 3] - T_env[:3, 3]))
        dr = float(np.arccos(np.clip((np.trace(T[:3, :3].T @ T_env[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
        if dp > self.tol[0] or dr > self.tol[1]:
            raise RuntimeError(
                f"cuRobo solution fails Chain7 FK check ({dp * 1000:.1f} mm, {np.degrees(dr):.2f} deg): "
                "frame mismatch between cuRobo URDF and kin_franka"
            )

    def solve_base(self, T_vlink_base, seed):
        seed = np.asarray(seed, float)
        if seed.shape != (self.chain.n,):
            seed = self.q_pref
        T_hand = np.asarray(T_vlink_base, float) @ VLINK_T_HAND
        r = self._rpc({"op": "solve", "T": T_hand.reshape(-1).tolist(), "seed": [float(v) for v in seed]})
        self.ms.append(r.get("ms", 0.0))
        qs = [np.asarray(q, float) for q in (r.get("qs") or ([r["q"]] if r.get("q") is not None else []))]
        return self.pick(qs, seed) if qs else None

    def solve(self, arm: str, T_env, seed):
        self.calls += 1
        B = self.chain.base_T(arm)
        q = self.solve_base(np.linalg.inv(B) @ np.asarray(T_env, float), seed)
        if q is None:
            self.fails += 1
            return None
        self._check_fk(arm, q, T_env)
        return q

    def solve_many(self, arm: str, Ts, seeds):
        Ts = np.asarray(Ts, float).reshape(-1, 4, 4)
        n = len(Ts)
        if n == 0:
            return []
        S = np.asarray(seeds, float)
        if S.ndim == 1:
            if S.shape != (self.chain.n,):
                S = self.q_pref
            S = np.repeat(S[None], n, 0)
        else:
            S = S.reshape(n, -1)
        B_inv = np.linalg.inv(self.chain.base_T(arm))
        Ts_hand = (B_inv[None] @ Ts) @ VLINK_T_HAND[None]
        r = self._rpc({
            "op": "solve_many",
            "Ts": [T.reshape(-1).tolist() for T in Ts_hand],
            "seeds": [[float(v) for v in s] for s in S],
        })
        self.calls += n
        self.ms.append(r.get("ms", 0.0))
        out = []
        for i, raw_qs in enumerate(r.get("qss") or [[] for _ in range(n)]):
            qs = [np.asarray(q, float) for q in raw_qs]
            q = self.pick(qs, S[i]) if qs else None
            if q is None:
                self.fails += 1
                out.append(None)
            else:
                self._check_fk(arm, q, Ts[i])
                out.append(q)
        return out

    def fk_hand(self, q) -> np.ndarray:
        return np.asarray(self._rpc({"op": "fk", "q": [float(v) for v in q]})["T"], float).reshape(4, 4)

    @staticmethod
    def _img_key(rgb: np.ndarray) -> str:
        H, W = rgb.shape[:2]
        return f"{H}x{W}:{int(rgb[::7, ::9].astype(np.int64).sum())}:{int(rgb[1::11, 2::13].astype(np.int64).sum())}"

    @staticmethod
    def _unpack_mask(mask_b64, H: int, W: int):
        if not mask_b64:
            return None
        bits = np.frombuffer(base64.b64decode(mask_b64), dtype=np.uint8)
        return np.unpackbits(bits)[: H * W].reshape(H, W).astype(bool)

    def _send_img_rpc(self, rgb: np.ndarray, req: dict):
        rgb = np.ascontiguousarray(np.asarray(rgb, np.uint8)[..., :3])
        H, W = rgb.shape[:2]
        key = self._img_key(rgb)
        req = dict(req, img_key=key, shape=[H, W])
        if key != self._last_sam_key:
            req["rgb_b64"] = base64.b64encode(rgb.tobytes()).decode("ascii")
        r = self._rpc(req)
        if r.get("need_rgb"):
            req["rgb_b64"] = base64.b64encode(rgb.tobytes()).decode("ascii")
            r = self._rpc(req)
        self._last_sam_key = key
        return r, H, W

    def sam_mask(self, rgb: np.ndarray, box):
        if not self.has_sam:
            return None, 0.0
        r, H, W = self._send_img_rpc(rgb, {"op": "sam_mask", "box": [float(v) for v in box]})
        return self._unpack_mask(r.get("mask_b64"), H, W), float(r.get("score", 0.0))

    def detect(self, rgb: np.ndarray, prompts=None, conf=0.20, iou=0.55, max_det=30, include_masks=False, include_pf=False):
        if not self.has_yolo:
            return [], 0.0
        r, H, W = self._send_img_rpc(rgb, {
            "op": "detect",
            "prompts": list(prompts) if prompts else None,
            "conf": float(conf),
            "iou": float(iou),
            "max_det": int(max_det),
            "include_masks": bool(include_masks),
            "include_pf": bool(include_pf),
        })
        dets = []
        for it in (r.get("dets") or []):
            d = dict(it)
            if "mask_b64" in d:
                d["mask"] = self._unpack_mask(d.pop("mask_b64"), H, W)
            dets.append(d)
        return dets, float(r.get("ms", 0.0))

    def detect_and_sam(
        self,
        rgb: np.ndarray,
        prompts=None,
        extra_boxes=None,
        conf=0.20,
        iou=0.55,
        max_det=30,
        use_sam=True,
        include_pf=False,
    ):
        if not self.has_yolo:
            return [], {"ms": 0.0, "yolo_ms": 0.0, "sam_ms": 0.0}
        r, H, W = self._send_img_rpc(rgb, {
            "op": "detect_and_sam",
            "prompts": list(prompts) if prompts else None,
            "extra_boxes": [[float(v) for v in b] for b in (extra_boxes or [])],
            "conf": float(conf),
            "iou": float(iou),
            "max_det": int(max_det),
            "use_sam": bool(use_sam),
            "include_pf": bool(include_pf),
        })
        dets = []
        for it in (r.get("dets") or []):
            d = dict(it)
            d["mask"] = self._unpack_mask(d.pop("mask_b64", None), H, W)
            dets.append(d)
        meta = {
            "ms": float(r.get("ms", 0.0)),
            "yolo_ms": float(r.get("yolo_ms", 0.0)),
            "sam_ms": float(r.get("sam_ms", 0.0)),
        }
        return dets, meta
