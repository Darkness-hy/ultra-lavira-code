"""Typed failure codes and bounded generic recovery policy for bimanual manipulation."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class FailureCode(str, Enum):
    IK_UNREACHABLE = "IK_UNREACHABLE"
    IK_PLACE_UNREACHABLE = "IK_PLACE_UNREACHABLE"
    PATH_BLOCKED = "PATH_BLOCKED"
    CONTACT_UNEXPECTED = "CONTACT_UNEXPECTED"
    GRASP_EMPTY = "GRASP_EMPTY"
    GRASP_UNVERIFIED = "GRASP_UNVERIFIED"
    ORIENTATION_MISMATCH = "ORIENTATION_MISMATCH"
    WORKSPACE_OPPOSITE_ARM = "WORKSPACE_OPPOSITE_ARM"
    VERIFY_FAILED = "VERIFY_FAILED"
    MISSING_TARGET = "MISSING_TARGET"
    PREEMPTED = "PREEMPTED"
    TIMEOUT = "TIMEOUT"
    HARDWARE_FAULT = "HARDWARE_FAULT"
    UNKNOWN = "UNKNOWN"


class RecoveryAction(str, Enum):
    RETRY_LOCAL = "RETRY_LOCAL"
    REPLAN_OUTER = "REPLAN_OUTER"
    REORIENT_FIRST = "REORIENT_FIRST"
    RELAY_OTHER_ARM = "RELAY_OTHER_ARM"
    ABORT_TO_IDLE = "ABORT_TO_IDLE"


@dataclass(frozen=True)
class RecoveryDecision:
    action: RecoveryAction
    code: FailureCode
    reason: str
    planner_hint: str = ""
    retry_allowed: bool = True


_FAILURE_PATTERNS: tuple[tuple[FailureCode, tuple[str, ...]], ...] = (
    (FailureCode.HARDWARE_FAULT, ("hardware_fault", "servo_fault", "estop_fault", "sdk_fault")),
    (FailureCode.PREEMPTED, ("stopped", "preempted", "steered", "home_requested")),
    (FailureCode.WORKSPACE_OPPOSITE_ARM, ("opposite_arm", "relay_required", "workspace_mismatch", "cross_arm")),
    (FailureCode.ORIENTATION_MISMATCH, ("orientation_mismatch", "upside_down", "needs_flip", "needs_upright", "not_mouth_down")),
    (FailureCode.IK_PLACE_UNREACHABLE, ("ik_infeasible_place", "place_ik")),
    (FailureCode.IK_UNREACHABLE, ("ik_infeasible", "ik_unreachable", "no_ik")),
    (FailureCode.PATH_BLOCKED, ("path_blocked", "collision", "obstacle_blocked", "place_spot_occupied")),
    (FailureCode.CONTACT_UNEXPECTED, ("force_guard", "contact_unexpected", "stall", "touchdown_failed")),
    (FailureCode.GRASP_UNVERIFIED, ("grasp_unverified",)),
    (FailureCode.GRASP_EMPTY, ("empty_grasp", "missed_grasp", "grasp_empty", "dropped")),
    (FailureCode.VERIFY_FAILED, ("verify_failed", "post_check_failed")),
    (FailureCode.MISSING_TARGET, ("missing_target", "not_found", "no_target", "no_proposals")),
    (FailureCode.TIMEOUT, ("timeout", "retarget_exhausted", "no_motion")),
)

_OUTER_HINTS: dict[FailureCode, str] = {
    FailureCode.IK_UNREACHABLE: "Previous grasp was unreachable; re-perceive 3D geometry and retry with an alternate approach or arm.",
    FailureCode.IK_PLACE_UNREACHABLE: "Previous placement was unreachable; choose a reachable pose or partner arm.",
    FailureCode.PATH_BLOCKED: "Motion path obstructed; clear blocking object or choose an unobstructed pose.",
    FailureCode.CONTACT_UNEXPECTED: "Unexpected contact force occurred; re-observe scene geometry before retrying.",
    FailureCode.GRASP_EMPTY: "Gripper closed without securing the object; re-observe live pose and re-grasp.",
    FailureCode.GRASP_UNVERIFIED: "Grasp confirmation inconclusive; inspect live gripper state and scene.",
    FailureCode.VERIFY_FAILED: "Post-action check did not confirm desired state; re-perceive and adjust.",
    FailureCode.MISSING_TARGET: "Target object not grounded in current view; re-observe or inspect with look_at.",
    FailureCode.TIMEOUT: "Motion or tracking timed out; re-perceive settled tabletop poses and continue.",
}


def classify_failure(reason: str | None) -> FailureCode:
    s = str(reason or "").strip().lower()
    if not s:
        return FailureCode.UNKNOWN
    for code, keys in _FAILURE_PATTERNS:
        if any(k in s for k in keys):
            return code
    return FailureCode.UNKNOWN


class RecoveryPolicy:
    """Bounded closed-loop recovery policy returning cleanly to `IDLE` on exhaustion."""

    def __init__(self, *, max_local_retries: int = 2, max_outer_retries: int = 3) -> None:
        self.max_local_retries = max(0, int(max_local_retries))
        self.max_outer_retries = max(0, int(max_outer_retries))

    def is_recoverable(self, code: FailureCode) -> bool:
        return code not in (FailureCode.HARDWARE_FAULT, FailureCode.PREEMPTED, FailureCode.UNKNOWN)

    def decide_local(
        self, raw_reason: str, *, skill: str = "", attempt: int = 0, opposite_arm_available: bool = False, needs_reorient: bool = False
    ) -> RecoveryDecision:
        code = classify_failure(raw_reason)
        if code in (FailureCode.HARDWARE_FAULT, FailureCode.PREEMPTED) or attempt >= self.max_local_retries or not self.is_recoverable(code):
            return RecoveryDecision(RecoveryAction.ABORT_TO_IDLE, code, raw_reason, retry_allowed=False)
        if code == FailureCode.ORIENTATION_MISMATCH or needs_reorient:
            return RecoveryDecision(RecoveryAction.REORIENT_FIRST, code, raw_reason, "Object orientation mismatch; reorient first.", True)
        if code == FailureCode.WORKSPACE_OPPOSITE_ARM or (code in (FailureCode.IK_UNREACHABLE, FailureCode.IK_PLACE_UNREACHABLE) and opposite_arm_available):
            return RecoveryDecision(RecoveryAction.RELAY_OTHER_ARM, code, raw_reason, "Outside active arm reach; relay via partner arm.", True)
        if code in (FailureCode.IK_PLACE_UNREACHABLE, FailureCode.PATH_BLOCKED, FailureCode.MISSING_TARGET):
            return RecoveryDecision(RecoveryAction.REPLAN_OUTER, code, raw_reason, "Re-observe live scene and replan.", False)
        if code in (FailureCode.GRASP_EMPTY, FailureCode.GRASP_UNVERIFIED, FailureCode.CONTACT_UNEXPECTED, FailureCode.TIMEOUT, FailureCode.VERIFY_FAILED):
            return RecoveryDecision(RecoveryAction.RETRY_LOCAL, code, raw_reason, f"Retry {skill or 'skill'} locally.", True)
        return RecoveryDecision(RecoveryAction.ABORT_TO_IDLE, code, raw_reason, retry_allowed=False)

    def decide_outer(self, raw_reason: str, *, skill: str = "", consecutive_errors: int = 0) -> RecoveryDecision:
        code = classify_failure(raw_reason)
        if code in (FailureCode.HARDWARE_FAULT, FailureCode.PREEMPTED) or not self.is_recoverable(code) or consecutive_errors >= self.max_outer_retries:
            return RecoveryDecision(RecoveryAction.ABORT_TO_IDLE, code, raw_reason, retry_allowed=False)
        if code == FailureCode.ORIENTATION_MISMATCH:
            return RecoveryDecision(RecoveryAction.REORIENT_FIRST, code, raw_reason, "Reorient object before continuing.", True)
        if code == FailureCode.WORKSPACE_OPPOSITE_ARM:
            return RecoveryDecision(RecoveryAction.RELAY_OTHER_ARM, code, raw_reason, "Destination in opposite arm workspace; use relay.", True)
        return RecoveryDecision(
            RecoveryAction.REPLAN_OUTER, code, raw_reason, _OUTER_HINTS.get(code, f"Re-observe live scene after {skill or 'skill'} failure."), True
        )


__all__ = ["FailureCode", "RecoveryAction", "RecoveryDecision", "RecoveryPolicy", "classify_failure"]
