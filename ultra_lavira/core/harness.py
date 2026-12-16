"""Minimal episode harness: observation whitelist sanitization, fail-safe hold action, and JSONL episode logging."""
from __future__ import annotations

import atexit
import json
import os
import signal
import time
import traceback

import numpy as np

ARMS = ("left", "right")
ALLOWED_TOP = {"vision", "state", "action", "instruction", "additional_info", "data_format_version", "env_idx"}
ALLOWED_CAM = {"color", "depth", "intrinsic_matrix", "extrinsic_matrix", "shape"}
ALLOWED_STATE = {f"{a}_{k}" for a in ARMS for k in ("arm_joint_state", "ee_pose", "ee_joint_state")}
ALLOWED_ACTION = {f"{a}_{k}" for a in ARMS for k in ("arm_joint_state", "ee_joint_state")}


def sanitize(obs: dict) -> dict:
    """Keep only whitelisted vision/state/metadata fields in the observation dict."""
    out = {}
    for k, v in obs.items():
        if k not in ALLOWED_TOP:
            continue
        if k == "vision":
            out[k] = {}
            for cam, d in v.items():
                out[k][cam] = {}
                for ck, cv in d.items():
                    if ck in ALLOWED_CAM:
                        out[k][cam][ck] = np.asarray(cv) if ck != "shape" else cv
        elif k in ("state", "action"):
            allowed = ALLOWED_STATE if k == "state" else ALLOWED_ACTION
            out[k] = {}
            for sk, sv in v.items():
                if sk in allowed:
                    out[k][sk] = np.asarray(sv, dtype=np.float64)
        else:
            out[k] = v
    return out


def hold_action(obs: dict, grip: dict | None = None) -> dict:
    """Build a safe zero-motion hold action matching the current measured poses."""
    st = obs["state"]
    act = {}
    for a in ARMS:
        act[f"{a}_ee_pose"] = np.asarray(st[f"{a}_ee_pose"], dtype=np.float32)
        g = (grip or {}).get(a, float(np.asarray(st.get(f"{a}_ee_joint_state", [1.0]))[0]))
        act[f"{a}_ee_joint_state"] = np.array([g], dtype=np.float32)
    return act


class Harness:
    """Episode lifecycle wrapper around an agent: `reset()`, `update_obs()`, `get_action()`, `close()`."""

    def __init__(self, agent_factory, deploy_cfg: dict | None = None):
        self.agent_factory = agent_factory
        self.run_dir = os.environ.get("ULTRA_LAVIRA_RUN_DIR") or os.path.join(
            os.path.realpath(os.path.join(os.path.dirname(__file__), "../..")), "logs", "runs", "_adhoc"
        )
        os.makedirs(self.run_dir, exist_ok=True)
        cfg = deploy_cfg or {}
        self.meta = {k: cfg.get(k) for k in ("bench_name", "task_name", "seed", "env_cfg_type", "action_type")}
        self.episode = -1
        self.agent = None
        self.obs = None
        self._row = None
        self.t = 0
        self.failed = None
        self.t_start = time.time()
        atexit.register(self._flush)
        try:
            prev = signal.getsignal(signal.SIGTERM)

            def _term(signum, frame):
                self._flush()
                if callable(prev):
                    prev(signum, frame)
                raise SystemExit(0)

            signal.signal(signal.SIGTERM, _term)
        except ValueError:
            pass

    def reset(self):
        self._flush()
        self.episode += 1
        self.t = 0
        self.failed = None
        self.t_start = time.time()
        self.agent = self.agent_factory()
        self._row = {"episode_order": self.episode, **self.meta}

    def update_obs(self, obs: dict):
        self.obs = sanitize(obs)

    def get_action(self) -> list[dict]:
        if self.agent is None:
            self.reset()
        obs = self.obs
        if self.t == 0:
            self._row["instruction"] = obs.get("instruction")
        self.t += 1
        if self.failed is None:
            try:
                acts = self.agent.act(obs)
                if acts:
                    return acts
                return [hold_action(obs)]
            except Exception as e:   # noqa: BLE001
                self.failed = f"{type(e).__name__}: {e}"
                self._row["traceback"] = traceback.format_exc()[-3000:]
        return [hold_action(obs)]

    def _flush(self):
        if self._row is None or self.t == 0:
            self._row = None
            return
        row = dict(self._row)
        row["actions"] = self.t
        row["wall_s"] = round(time.time() - self.t_start, 1)
        row["agent_error"] = self.failed
        try:
            row["agent"] = self.agent.summary() if hasattr(self.agent, "summary") else None
        except Exception as e:   # noqa: BLE001
            row["agent"] = {"summary_error": str(e)}
        try:
            os.makedirs(self.run_dir, exist_ok=True)
            with open(os.path.join(self.run_dir, "agent_episodes.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
        except OSError:
            pass
        self._row = None

    def close(self):
        self._flush()
        if self.agent is not None and hasattr(self.agent, "close"):
            try:
                self.agent.close()
            except Exception:   # noqa: BLE001
                pass
