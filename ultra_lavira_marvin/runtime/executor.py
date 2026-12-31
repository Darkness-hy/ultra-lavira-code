"""Closed-loop preemptible bimanual runtime (`MarvinRuntime`)."""
from __future__ import annotations

from collections import deque
from enum import Enum
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ultra_lavira_marvin.perception import SceneSnapshot, SoMTracker, TrackTarget, WorkspaceConfig
from ultra_lavira_marvin.planning import CollisionWorldManager
from ultra_lavira_marvin.runtime.preempt import (
    NullTelemetryHooks,
    PreemptReason,
    PreemptToken,
    compose_mid_execution_goal,
    is_stop_command,
    parse_home_command,
    stop_file_exists,
    stop_file_path,
)
from ultra_lavira_marvin.runtime.recovery_policy import RecoveryAction, RecoveryPolicy
from ultra_lavira_marvin.runtime.skills_manip import ManipSkillExecutor, SkillContext, SkillResult
from ultra_lavira_marvin.vlm import OutputGate, SceneStateContract, TaskLedger


class RuntimeState(str, Enum):
    IDLE = "IDLE"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    HAND_HOLD = "HAND_HOLD"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"


class MarvinRuntime:
    """Interactive closed-loop bimanual manipulation runtime."""

    def __init__(
        self,
        env: Any,
        vlm: Any,
        tracker: SoMTracker,
        ik_solver: Any = None,
        hooks: NullTelemetryHooks | None = None,
        *,
        gate: OutputGate | None = None,
        ledger: TaskLedger | None = None,
        workspace: WorkspaceConfig | None = None,
        recovery_policy: RecoveryPolicy | None = None,
        vision_hz: float = 12.0,
        max_steps: int = 12,
        step_sleep_s: float = 0.0,
        jpeg_quality: int = 80,
    ) -> None:
        self.env, self.vlm, self.tracker, self.ik_solver = env, vlm, tracker, ik_solver
        self.hooks = hooks if hooks is not None else NullTelemetryHooks()
        self.gate = gate if gate is not None else OutputGate()
        self.ledger = ledger if ledger is not None else TaskLedger()
        self.recovery = recovery_policy if recovery_policy is not None else RecoveryPolicy()
        self.vision_hz = max(1.0, float(vision_hz))
        self.max_steps = max(1, int(max_steps))
        self.jpeg_quality = int(np.clip(jpeg_quality, 35, 95))
        self.shadow = bool(getattr(env, "fake", False))
        self.table_z = float(getattr(env, "table_z", getattr(getattr(env, "spec", None), "table_z", 0.766)))

        self.workspace = workspace or getattr(tracker, "workspace", None) or WorkspaceConfig(table_z=self.table_z)
        self.preempt = PreemptToken()
        self.collision_world = CollisionWorldManager(ik_solver, table_z=self.table_z)

        self._state_lock, self._vis_lock, self._sub_lock = threading.RLock(), threading.RLock(), threading.RLock()
        self._stop_threads, self._work_event, self._session_idle = threading.Event(), threading.Event(), threading.Event()
        self._session_idle.set()

        self._state: RuntimeState = RuntimeState.IDLE
        self._state_before_hand_hold: RuntimeState = RuntimeState.EXECUTING
        self._hand_hold_since: float = 0.0
        self._active_goal = self._active_skill = self._transcript = self._last_reply = ""
        self._substatus = "Ready"
        self._last_result: dict[str, Any] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=60)
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []

        self._pending_command: dict[str, Any] | None = None
        self._latest_obs: dict[str, Any] | None = None
        self._latest_snapshot: SceneSnapshot | None = None
        self._latest_jpeg: bytes = b""
        self._active_target: TrackTarget | None = None
        self._vision_thread: threading.Thread | None = None
        self._exec_thread: threading.Thread | None = None
        self._started = False

        self.skill_ctx = SkillContext(
            env=self.env, preempt=self.preempt, hooks=self.hooks, tracker=self.tracker,
            ik_solver=self.ik_solver, collision_world=self.collision_world, workspace=self.workspace,
            latest_obs_fn=self._get_latest_obs, latest_snapshot_fn=self._get_latest_snapshot,
            set_active_target_fn=self._set_active_target, emit_event_fn=self._emit_event,
            reground_fn=getattr(self.vlm, "reground_single_object", None), step_sleep_s=float(step_sleep_s),
        )
        self.executor = ManipSkillExecutor(self.skill_ctx)

    # ------------------------------------------------------------------ Lifecycle
    def start(self) -> None:
        with self._state_lock:
            if self._started:
                return
            self._stop_threads.clear()
            self._started = True
        try:
            self._capture_and_update_vision()
        except Exception:
            pass
        self._vision_thread = threading.Thread(target=self._vision_loop, daemon=True, name="marvin-vision")
        self._exec_thread = threading.Thread(target=self._exec_loop, daemon=True, name="marvin-exec")
        self._vision_thread.start()
        self._exec_thread.start()
        self._emit_event("started", "MarvinRuntime started.")

    def close(self) -> None:
        with self._state_lock:
            if not self._started and self._vision_thread is None and self._exec_thread is None:
                return
            self._started = False
        self.preempt.request_stop("runtime_close", lock_hold=False)
        self._stop_threads.set()
        self._work_event.set()
        for thr in (self._vision_thread, self._exec_thread):
            if thr is not None and thr is not threading.current_thread():
                thr.join(timeout=2.0)
        self._vision_thread = self._exec_thread = None
        try:
            self.hooks.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ Pub/Sub & State
    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._sub_lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._sub_lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def _set_state(self, new_state: RuntimeState, *, reason: str = "", substatus: str | None = None) -> None:
        with self._state_lock:
            old, self._state = self._state, new_state
            if substatus is not None:
                self._substatus = str(substatus)
        if old != new_state:
            self.hooks.on_state_change(old.value, new_state.value, reason)

    def _emit_event(self, event_type: str, message: str, extra: dict[str, Any] | None = None) -> None:
        ev: dict[str, Any] = {"type": str(event_type), "ts": time.time(), "state": self._state.value, "message": str(message), **(extra or {})}
        with self._state_lock:
            self._events.append(ev)
            if ev.get("reply"):
                self._last_reply = str(ev["reply"])
        self.hooks.on_event(event_type, ev)
        with self._sub_lock:
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(dict(ev))
            except Exception:
                pass

    def _get_latest_obs(self) -> dict[str, Any] | None:
        with self._vis_lock:
            return self._latest_obs

    def _get_latest_snapshot(self) -> SceneSnapshot | None:
        with self._vis_lock:
            return self._latest_snapshot

    def _set_active_target(self, target: TrackTarget | None) -> None:
        with self._vis_lock:
            self._active_target = target
            if target is None:
                try:
                    self.tracker.reset_track()
                except Exception:
                    pass

    # ------------------------------------------------------------------ Vision & Tracking Loop
    def _encode_jpeg(self, rgb: np.ndarray, quality: int | None = None) -> bytes:
        q = self.jpeg_quality if quality is None else int(np.clip(quality, 35, 95))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return bytes(buf) if ok else b""

    def _capture_and_update_vision(self) -> tuple[dict[str, Any] | None, SceneSnapshot | None]:
        obs = self.env.get_obs() if hasattr(self.env, "get_obs") else None
        if not isinstance(obs, dict) or not (obs.get("vision") or {}):
            return obs, None
        snap = self.tracker.extract(obs, render=True)
        with self._vis_lock:
            active_target = self._active_target
        hand_hold_now = self.preempt.is_hand_hold()

        if active_target is not None:
            ev = self.tracker.update_track(obs, active_target)
            if ev.kind == "hand_hold":
                if not hand_hold_now:
                    self._enter_hand_hold(ev.reason or "hand_in_corridor")
                hand_hold_now = True
            else:
                if hand_hold_now:
                    self._exit_hand_hold()
                hand_hold_now = False
                if ev.kind in ("retarget", "moved") and ev.new_xyz is not None:
                    self.preempt.request_retarget(ev)
        elif self._state in (RuntimeState.EXECUTING, RuntimeState.HAND_HOLD):
            detected, reason = self.tracker.detect_hand_intrusion(obs, target=None)
            now_m = time.monotonic()
            if detected and not hand_hold_now:
                self._hand_hold_since = now_m
                self._enter_hand_hold(reason or "hand_intrusion")
                hand_hold_now = True
            elif detected and hand_hold_now:
                if (now_m - self._hand_hold_since) >= float(getattr(self.tracker, "hand_hold_static_timeout_s", 4.0)):
                    self.tracker.reset_track()
                    self._exit_hand_hold()
                    hand_hold_now = False
            elif (not detected) and hand_hold_now:
                self._exit_hand_hold()
                hand_hold_now = False

        annotated = self.tracker.render_som(
            snap.rgb, snap.proposals,
            active_ids=([active_target.som_id] if (active_target and active_target.som_id is not None) else ()),
            hand_hold=hand_hold_now,
        )
        jpg = self._encode_jpeg(annotated)
        with self._vis_lock:
            self._latest_obs, self._latest_snapshot = obs, snap
            if jpg:
                self._latest_jpeg = jpg
        return obs, snap

    def _enter_hand_hold(self, reason: str) -> None:
        with self._state_lock:
            if self._state not in (RuntimeState.HAND_HOLD, RuntimeState.STOPPED):
                self._state_before_hand_hold = self._state
        self.preempt.set_hand_hold(True, reason)
        self._set_state(RuntimeState.HAND_HOLD, reason=reason, substatus="Paused: human hand detected")
        self._emit_event("hand_hold", f"Hand detected ({reason}); pausing motion.")

    def _exit_hand_hold(self) -> None:
        self.preempt.set_hand_hold(False)
        with self._state_lock:
            if self._state == RuntimeState.HAND_HOLD:
                self._state = self._state_before_hand_hold if self._state_before_hand_hold != RuntimeState.HAND_HOLD else RuntimeState.EXECUTING
                self._substatus = "Resumed after hand cleared"
        self._emit_event("hand_clear", "Workspace clear; resuming.")

    def _vision_loop(self) -> None:
        period = 1.0 / self.vision_hz
        while not self._stop_threads.is_set():
            t0 = time.perf_counter()
            try:
                if stop_file_exists() and self._state != RuntimeState.STOPPED:
                    self.trigger_stop(reason=f"stop_file:{stop_file_path()}")
                self._capture_and_update_vision()
            except Exception as exc:
                self._emit_event("vision_warn", f"Vision error: {type(exc).__name__}: {exc}")
            self._stop_threads.wait(max(0.005, period - (time.perf_counter() - t0)))

    # ------------------------------------------------------------------ Public Control API
    def submit_utterance(self, text: str, *, source: str = "user") -> dict[str, Any]:
        clean = str(text or "").strip()
        if not clean:
            return {"ok": False, "accepted": False, "reason": "empty_utterance", "state": self._state.value}
        with self._state_lock:
            self._transcript = clean
        if is_stop_command(clean):
            return self.trigger_stop(reason=f"utterance:{clean}")
        ok_h, h_arms = parse_home_command(clean)
        if ok_h:
            return self.trigger_home(arms=h_arms)

        with self._state_lock:
            cur_state, cur_goal = self._state, self._active_goal

        if cur_state == RuntimeState.STOPPED:
            reply = "Robot is stopped. Resume before issuing a new command."
            self._emit_event("rejected", reply, {"reply": reply})
            return {"ok": False, "accepted": False, "state": cur_state.value, "reply": reply}

        if cur_state in (RuntimeState.PLANNING, RuntimeState.EXECUTING, RuntimeState.HAND_HOLD):
            gen = self.preempt.request_steer(clean, source=source, prior_active_task=cur_goal)
            self._work_event.set()
            reply = f"Steering active task: {clean}"
            self._emit_event("steer", reply, {"text": clean, "generation": gen, "reply": reply})
            return {"ok": True, "accepted": True, "steered": True, "generation": gen, "state": cur_state.value, "reply": reply}

        if cur_state == RuntimeState.PAUSED:
            self.trigger_resume()

        with self._state_lock:
            self.preempt.generation += 1
            gen = self.preempt.generation
            self._pending_command = {"text": clean, "source": str(source), "generation": gen, "ts": time.perf_counter()}
            self._active_goal = clean
            self._session_idle.clear()
        self._work_event.set()
        self._emit_event("command", f"Received command: {clean}", {"text": clean, "generation": gen})
        return {"ok": True, "accepted": True, "steered": False, "generation": gen, "state": self._state.value, "goal": clean, "reply": f"Starting: {clean}"}

    def trigger_stop(self, reason: str = "user") -> dict[str, Any]:
        gen = self.preempt.request_stop(reason=reason, lock_hold=True)
        with self._state_lock:
            self._pending_command = None
        if hasattr(self.env, "stop"):
            try:
                self.env.stop(hard=False, why=reason)
            except TypeError:
                self.env.stop()
        self._set_state(RuntimeState.STOPPED, reason=reason, substatus=f"Stopped ({reason})")
        self._emit_event("stop", f"Motion stopped ({reason}).", {"reason": reason, "generation": gen, "reply": "Stopped."})
        return {"ok": True, "state": self._state.value, "reason": reason, "generation": gen, "reply": "Stopped."}

    def trigger_resume(self) -> dict[str, Any]:
        if stop_file_exists():
            msg = f"Stop file still exists: {stop_file_path()}"
            self._emit_event("resume_blocked", msg, {"reply": msg})
            return {"ok": False, "state": self._state.value, "reason": "stop_file_present", "reply": msg}
        self.preempt.clear_stop()
        self.preempt.set_hand_hold(False)
        if hasattr(self.env, "clear_stop"):
            try:
                self.env.clear_stop()
            except Exception as exc:
                return {"ok": False, "state": self._state.value, "reason": str(exc)}
        self._set_state(RuntimeState.IDLE, reason="resume", substatus="Ready")
        self._emit_event("resume", "Resumed and ready.", {"reply": "Resumed and ready."})
        return {"ok": True, "state": self._state.value, "reply": "Resumed and ready."}

    def trigger_home(self, arms: Sequence[str] | None = None) -> dict[str, Any]:
        if stop_file_exists():
            return {"ok": False, "state": self._state.value, "reason": "stop_file_present", "reply": f"Stop file exists: {stop_file_path()}"}
        if hasattr(self.env, "clear_stop") and getattr(self.env, "is_stopped", lambda: False)():
            try:
                self.env.clear_stop()
            except Exception:
                pass
        gen = self.preempt.request_home("user", arms=arms)
        with self._state_lock:
            self._pending_command = None
            self._session_idle.clear()
        self._work_event.set()
        self._emit_event("home", "Returning arms to home posture.", {"arms": list(arms) if arms else ["left", "right"], "generation": gen, "reply": "Returning arms to home posture."})
        return {"ok": True, "state": self._state.value, "generation": gen, "reply": "Returning arms to home posture."}

    def wait_idle(self, timeout_s: float = 15.0) -> bool:
        return bool(self._session_idle.wait(timeout=float(timeout_s)))

    def run_command_sync(self, text: str, *, timeout_s: float = 30.0) -> dict[str, Any]:
        if not self._started:
            self.start()
        ack = self.submit_utterance(text)
        if not ack.get("ok"):
            return ack
        finished = self.wait_idle(timeout_s=timeout_s)
        with self._state_lock:
            res, state, reply = dict(self._last_result), self._state.value, self._last_reply
        return {"ok": finished and state != RuntimeState.STOPPED.value and res.get("ok", True), "finished": finished, "state": state, "reply": reply, "result": res}

    def get_status(self) -> dict[str, Any]:
        with self._state_lock:
            st, goal, skill, sub = self._state.value, self._active_goal, self._active_skill, self._substatus
            reply, transcript, events, hands = self._last_reply, self._transcript, list(self._events)[-30:], dict(self.skill_ctx.robot_hands)
        with self._vis_lock:
            n_props = len(self._latest_snapshot.proposals) if self._latest_snapshot is not None else 0
        return {
            "state": st, "mode": "shadow" if self.shadow else "real", "shadow": self.shadow,
            "active_goal": goal, "active_task": goal, "skill": skill, "substatus": sub, "subtask": sub,
            "last_reply": reply, "transcript": transcript, "robot_hands": hands, "hands": hands,
            "hand_hold": self.preempt.is_hand_hold() or st == RuntimeState.HAND_HOLD.value,
            "stopped": st == RuntimeState.STOPPED.value, "proposals_count": n_props,
            "generation": self.preempt.generation, "events": events,
        }

    def get_frame_jpeg(self, quality: int | None = None) -> bytes:
        with self._vis_lock:
            jpg = self._latest_jpeg
        if jpg and quality is None:
            return jpg
        _, snap = self._capture_and_update_vision()
        if snap is not None:
            return self._encode_jpeg(snap.som_rgb, quality=quality)
        with self._vis_lock:
            return self._latest_jpeg

    # ------------------------------------------------------------------ Execution Loop
    def _exec_loop(self) -> None:
        while not self._stop_threads.is_set():
            self._work_event.wait(timeout=0.1)
            self._work_event.clear()
            if self._stop_threads.is_set():
                break
            want_home, home_arms = self.preempt.consume_home()
            if want_home:
                self._run_home_session(home_arms)
                continue
            steer = self.preempt.consume_steer()
            if steer is not None:
                self._run_command_session(steer["text"], prior_goal=steer.get("prior_active_task", ""))
                continue
            with self._state_lock:
                cmd, self._pending_command = self._pending_command, None
            if cmd is not None:
                self._run_command_session(cmd["text"])
            else:
                self._session_idle.set()

    def _run_home_session(self, arms: Sequence[str] | None) -> None:
        self._session_idle.clear()
        self._set_state(RuntimeState.EXECUTING, reason="home", substatus="Returning home")
        with self._state_lock:
            self._active_skill = "home"
        try:
            res = self.executor.execute_home(arms=arms)
            with self._state_lock:
                self._last_result = {"ok": res.ok, "status": res.status, "skill": "home", "reason": res.reason}
                self._active_skill = self._active_goal = ""
            if res.status == "stopped":
                self._set_state(RuntimeState.STOPPED, reason=res.reason, substatus="Stopped")
            else:
                self._set_state(RuntimeState.IDLE, reason="home_complete", substatus="Home complete")
                self._emit_event("home_done", "Arms returned to home posture.", {"reply": "Arms at home posture."})
        finally:
            self.preempt.clear_execution_flags()
            self._session_idle.set()

    def _run_command_session(self, initial_goal: str, *, prior_goal: str = "") -> None:
        self._session_idle.clear()
        effective_goal = str(initial_goal or "").strip()
        if prior_goal:
            effective_goal, _ = compose_mid_execution_goal(prior_goal, effective_goal)
        with self._state_lock:
            self._active_goal, self._active_skill, self._last_result = effective_goal, "", {}
        if hasattr(self.vlm, "reset_task"):
            try:
                self.vlm.reset_task(effective_goal)
            except Exception:
                pass
        self.ledger.reset(instruction=effective_goal)

        history_lines: list[str] = []
        planner_hint, consecutive_errors, final_ok, final_reason = "", 0, True, "completed"
        try:
            for step_idx in range(1, self.max_steps + 1):
                pre = self.preempt.check(include_hand_hold=False)
                if pre == PreemptReason.STOP:
                    final_ok, final_reason = False, "stopped"
                    self._set_state(RuntimeState.STOPPED, reason="stopped", substatus="Stopped")
                    return
                if pre == PreemptReason.HOME:
                    self._run_home_session(self.preempt.consume_home()[1])
                    return
                if pre == PreemptReason.STEER:
                    steer = self.preempt.consume_steer()
                    if steer is not None:
                        effective_goal, preserved = compose_mid_execution_goal(effective_goal, steer["text"])
                        with self._state_lock:
                            self._active_goal = effective_goal
                        consecutive_errors, planner_hint = 0, f"Mid-execution steering applied (preserved_prior={preserved})."
                        self._emit_event("goal_composed", f"Updated goal: {effective_goal}", {"goal": effective_goal, "preserved_prior": preserved})

                if self.preempt.is_hand_hold() and self.preempt.wait_while_hand_hold(poll_s=0.02) == PreemptReason.STOP:
                    final_ok, final_reason = False, "stopped"
                    self._set_state(RuntimeState.STOPPED, reason="stopped", substatus="Stopped")
                    return

                obs, snap = self._capture_and_update_vision()
                if snap is None:
                    final_ok, final_reason = False, "no_camera_observation"
                    break

                self._set_state(RuntimeState.PLANNING, reason=f"step_{step_idx}", substatus=f"Planning step {step_idx}")
                hands_now = dict(self.skill_ctx.robot_hands)
                decision = self.vlm.plan(
                    effective_goal, snap, hands=hands_now, active_task=effective_goal,
                    history_summary="; ".join(history_lines), extra_context=planner_hint,
                    table_z=self.table_z, T_wc=snap.T_world_cam_cv,
                )
                self.hooks.on_decision(decision, {"step": step_idx, "goal": effective_goal})

                intent = str(getattr(decision, "intent", "execute") or "execute").strip().lower()
                skill = str(getattr(decision, "skill", "done") or "done").strip().lower()
                reply = str(getattr(decision, "reply", "") or "").strip()

                if intent == "stop":
                    self.trigger_stop(reason="vlm_stop")
                    return
                if intent == "home":
                    arm_p = (getattr(decision, "params", None) or {}).get("arm")
                    self._run_home_session((arm_p,) if arm_p in ("left", "right") else None)
                    return
                if intent == "chat":
                    self._emit_event("chat", reply or "Ready.", {"reply": reply or "Ready."})
                    final_ok, final_reason = True, "chat"
                    break
                if intent == "done" or skill == "done":
                    self._emit_event("done", reply or "Task completed.", {"reply": reply or "Task completed.", "steps": len(history_lines)})
                    final_ok, final_reason = True, "done"
                    break

                scene_contract = SceneStateContract.build(proposals=snap.proposals, hands=hands_now, local_table_z=self.table_z)
                gate_res = self.gate.check(decision, ledger=self.ledger, scene=scene_contract, hands_holding=any(str(v).startswith("holding") for v in hands_now.values()))
                if not gate_res.ok:
                    consecutive_errors += 1
                    planner_hint = f"Previous action rejected by OutputGate: {gate_res.messages_text()}"
                    self._emit_event("gate_reject", planner_hint, {"violations": gate_res.codes()})
                    if consecutive_errors >= self.recovery.max_outer_retries:
                        final_ok, final_reason = False, f"gate_rejected:{','.join(gate_res.codes())}"
                        break
                    continue

                with self._state_lock:
                    self._active_skill = skill
                self._set_state(RuntimeState.EXECUTING, reason=skill, substatus=getattr(decision, "subtask", "") or f"Executing {skill}")
                if reply:
                    self._emit_event("plan", reply, {"skill": skill, "step": step_idx, "reply": reply})

                skill_res: SkillResult = self.executor.dispatch(decision, snap, obs)
                if skill_res.status == "stopped":
                    final_ok, final_reason = False, "stopped"
                    self._set_state(RuntimeState.STOPPED, reason=skill_res.reason, substatus="Stopped")
                    return
                if skill_res.status == "home":
                    self._run_home_session(self.preempt.consume_home()[1])
                    return
                if skill_res.status == "steered":
                    steer = self.preempt.consume_steer()
                    if steer is not None:
                        effective_goal, preserved = compose_mid_execution_goal(effective_goal, steer["text"])
                        with self._state_lock:
                            self._active_goal = effective_goal
                        consecutive_errors, planner_hint = 0, f"Mid-execution steering applied (preserved_prior={preserved})."
                        self._emit_event("goal_composed", f"Steered goal: {effective_goal}", {"goal": effective_goal, "preserved_prior": preserved})
                    continue
                if skill_res.ok:
                    consecutive_errors, planner_hint = 0, ""
                    history_lines.append(f"step {step_idx}: skill={skill_res.skill} status=completed arm={skill_res.arm or 'auto'}")
                    self._emit_event("step_done", f"Completed {skill_res.skill}", {"skill": skill_res.skill, "arm": skill_res.arm, "relayed": skill_res.relayed, "retargets": skill_res.retargets, "hand_holds": skill_res.hand_holds, "details": skill_res.details})
                    if bool(getattr(decision, "done", False)):
                        final_ok, final_reason = True, "completed"
                        break
                    continue

                consecutive_errors += 1
                rec = self.recovery.decide_outer(skill_res.reason, skill=skill_res.skill, consecutive_errors=consecutive_errors)
                self._emit_event("recovery", f"Skill {skill_res.skill} failed ({skill_res.reason}) -> {rec.action.value}", {"code": rec.code.value, "action": rec.action.value, "attempt": consecutive_errors})
                if rec.action == RecoveryAction.ABORT_TO_IDLE or not rec.retry_allowed:
                    final_ok, final_reason = False, skill_res.reason or rec.code.value
                    break
                planner_hint = rec.planner_hint
            else:
                final_ok, final_reason = False, "max_steps_reached"
        except Exception as exc:
            final_ok, final_reason = False, f"runtime_exception:{type(exc).__name__}:{exc}"
        finally:
            self.preempt.clear_execution_flags()
            with self._state_lock:
                self._last_result = {"ok": final_ok, "reason": final_reason, "goal": effective_goal, "steps": list(history_lines)}
                self._active_skill = ""
                if self._state != RuntimeState.STOPPED:
                    self._active_goal, self._state = "", RuntimeState.IDLE
                    self._substatus = "Ready" if final_ok else f"Idle ({final_reason})"
            if not final_ok and self._state == RuntimeState.IDLE:
                msg = f"Returned to idle after failure: {final_reason}"
                self._emit_event("error", msg, {"reason": final_reason, "reply": msg})
            self._session_idle.set()


__all__ = ["MarvinRuntime", "RuntimeState"]
