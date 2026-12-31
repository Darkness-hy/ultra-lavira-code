"""Structured multi-step `TaskLedger` & `LedgerStep` with optional explicit DAG `requires`.

Zero hardcoded benchmark task families or fixed per-task prerequisites.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Sequence

VALID_STATUSES: tuple[str, ...] = ("pending", "running", "verified_ok", "failed", "indeterminate", "completed")
PreconditionFn = Callable[[str, Any, "TaskLedger"], tuple[bool, str]]


def _norm_skill(skill: str) -> str:
    return str(skill or "").strip().lower().replace("-", "_").replace(" ", "_")


@dataclass
class LedgerStep:
    step_id: str
    skill: str
    targets: list[dict[str, Any]] = field(default_factory=list)
    status: str = "pending"
    verify_reason: str = ""
    retries: int = 0
    receipts: list[dict[str, Any]] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)
    started_at: float | None = None
    finished_at: float | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid LedgerStep status: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"step_id": self.step_id, "skill": self.skill, "targets": [dict(t) for t in self.targets], "status": self.status, "verify_reason": self.verify_reason, "retries": int(self.retries), "receipts": [dict(r) for r in self.receipts], "requires": list(self.requires), "started_at": self.started_at, "finished_at": self.finished_at}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LedgerStep":
        return cls(str(data.get("step_id") or "step_0"), str(data.get("skill") or ""), [dict(t) for t in (data.get("targets") or []) if isinstance(t, dict)], str(data.get("status") or "pending"), str(data.get("verify_reason") or ""), int(data.get("retries") or 0), [dict(r) for r in (data.get("receipts") or []) if isinstance(r, dict)], [str(x) for x in (data.get("requires") or [])], data.get("started_at"), data.get("finished_at"))


class TaskLedger:
    """Platform-agnostic multi-step DAG execution and verification ledger."""

    def __init__(self, task_id: str = "", instruction: str = "", prerequisites: dict[str, Sequence[str]] | None = None, precondition_fn: PreconditionFn | None = None) -> None:
        self.task_id = str(task_id or f"task_{int(time.time() * 1000)}")
        self.instruction = str(instruction or "")
        self.steps: list[LedgerStep] = []
        self._step_counter = 0
        self._custom_prereqs: dict[str, tuple[str, ...]] = {}
        self.precondition_fn: PreconditionFn | None = precondition_fn
        for sk, reqs in (prerequisites or {}).items():
            self.register_prerequisite(sk, reqs)

    def reset(self, instruction: str = "", task_id: str = "", *, clear_prerequisites: bool = False, prerequisites: dict[str, Sequence[str]] | None = None) -> None:
        self.task_id, self.instruction = str(task_id or f"task_{int(time.time() * 1000)}"), str(instruction or "")
        self.steps.clear(); self._step_counter = 0
        if clear_prerequisites or prerequisites is not None: self._custom_prereqs.clear()
        for sk, reqs in (prerequisites or {}).items(): self.register_prerequisite(sk, reqs)

    def register_prerequisite(self, skill: str, required_skills: Sequence[str]) -> None:
        ns = _norm_skill(skill)
        if not ns: return
        reqs = tuple(str(r).strip() for r in required_skills if str(r).strip())
        if reqs: self._custom_prereqs[ns] = reqs
        else: self._custom_prereqs.pop(ns, None)

    def clear_prerequisites(self) -> None: self._custom_prereqs.clear()

    def set_precondition_fn(self, fn: PreconditionFn | None) -> None:
        if fn is not None and not callable(fn): raise TypeError("precondition_fn must be callable or None")
        self.precondition_fn = fn

    def plan_steps(self, steps: Sequence[dict[str, Any] | LedgerStep]) -> list[LedgerStep]:
        added = []
        for item in steps:
            if isinstance(item, LedgerStep):
                st = item
                self._step_counter = max(self._step_counter + 1, len(self.steps) + 1)
            else:
                self._step_counter += 1
                sk = str(item.get("skill") or "")
                st = LedgerStep(str(item.get("step_id") or f"step_{self._step_counter}_{_norm_skill(sk) or 'op'}"), sk, [dict(t) for t in (item.get("targets") or []) if isinstance(t, dict)], str(item.get("status") or "pending"), str(item.get("verify_reason") or ""), int(item.get("retries") or 0), [dict(r) for r in (item.get("receipts") or []) if isinstance(r, dict)], [str(x) for x in (item.get("requires") or [])])
            self.steps.append(st); added.append(st)
        return added

    def get_step(self, step_id: str) -> LedgerStep | None:
        return next((st for st in self.steps if st.step_id == step_id), None)

    def latest_step(self, skill: str | None = None) -> LedgerStep | None:
        if skill is None: return self.steps[-1] if self.steps else None
        t = _norm_skill(skill)
        return next((st for st in reversed(self.steps) if _norm_skill(st.skill) == t), None)

    def start_step(self, skill: str, targets: Sequence[dict[str, Any]] | None = None, *, step_id: str | None = None, requires: Sequence[str] | None = None, receipt: dict[str, Any] | None = None) -> LedgerStep:
        now = time.time()
        clean_t = [dict(t) for t in (targets or []) if isinstance(t, dict)]
        ns = _norm_skill(skill)
        existing = self.get_step(step_id) if step_id is not None else next((st for st in self.steps if _norm_skill(st.skill) == ns and st.status == "pending"), None)
        if existing is not None:
            if existing.status in ("failed", "running"): existing.retries += 1
            existing.status, existing.started_at = "running", now
            if clean_t: existing.targets = clean_t
            if requires is not None: existing.requires = [str(r) for r in requires]
            if receipt: existing.receipts.append(dict(receipt))
            return existing
        prior_fails = sum(1 for st in self.steps if _norm_skill(st.skill) == ns and st.status == "failed")
        self._step_counter += 1
        st = LedgerStep(step_id or f"step_{self._step_counter}_{ns or 'op'}", str(skill or ""), clean_t, "running", retries=prior_fails, receipts=[dict(receipt)] if receipt else [], requires=[str(r) for r in (requires or [])], started_at=now)
        self.steps.append(st)
        return st

    def _finish(self, step_id: str, status: str, reason: str, receipt: dict[str, Any] | None = None) -> LedgerStep:
        st = self.get_step(step_id)
        if st is None: raise KeyError(f"Unknown ledger step_id: {step_id!r}")
        st.status, st.verify_reason, st.finished_at = status, str(reason or ""), time.time()
        if receipt: st.receipts.append(dict(receipt))
        return st

    def mark_verified(self, step_id: str, reason: str = "", receipt: dict[str, Any] | None = None) -> LedgerStep:
        return self._finish(step_id, "verified_ok", reason, receipt)

    def mark_unverified(self, step_id: str, reason: str, *, completed: bool = False) -> LedgerStep:
        return self._finish(step_id, "completed" if completed else "indeterminate", reason)

    def mark_failed(self, step_id: str, reason: str = "", receipt: dict[str, Any] | None = None) -> LedgerStep:
        return self._finish(step_id, "failed", reason, receipt)

    def record_receipt(self, step_id: str, receipt: dict[str, Any]) -> None:
        st = self.get_step(step_id)
        if st is None: raise KeyError(f"Unknown ledger step_id: {step_id!r}")
        st.receipts.append(dict(receipt))

    def prerequisites_for(self, skill: str) -> tuple[str, ...]:
        return tuple(self._custom_prereqs.get(_norm_skill(skill), ()))

    def verified_relations(self) -> list[dict[str, Any]]:
        edges: list[dict[str, Any]] = []
        for step in self.steps:
            if step.status == "pending": continue
            bound = next((r["bindings"] for r in reversed(step.receipts) if "bindings" in r), [])
            moved = {b["track_id"] for b in bound if b.get("role") == "object"}
            for e in edges:
                if e["active"] and moved.intersection(e["tracks"]):
                    e.update(active=False, invalidated_by=step.step_id)
            if step.status != "verified_ok": continue
            res = next((r for r in reversed(step.receipts) if r.get("action_id") and r.get("skill") == step.skill and r.get("dest_xy") is not None), None)
            if res is None: continue
            tracks = {b["track_id"] for b in bound}
            if res.get("result_track") is not None: tracks.add(res["result_track"])
            edges.append({"step_id": step.step_id, "skill": step.skill, "roles": bound, "tracks": sorted(tracks), "active": True, "result": dict(res)})
        return edges

    def has_verified_skill(self, skill: str) -> bool:
        ns = _norm_skill(skill)
        for st in reversed(self.steps):
            if _norm_skill(st.skill) != ns: continue
            if st.status == "verified_ok":
                return not any(e["step_id"] == st.step_id and not e["active"] for e in self.verified_relations())
            if st.status in ("failed", "indeterminate", "completed", "running"):
                return False
        return False

    def is_step_or_skill_verified(self, ref: str) -> bool:
        by_id = self.get_step(ref)
        if by_id is not None:
            return by_id.status == "verified_ok" and not any(e["step_id"] == ref and not e["active"] for e in self.verified_relations())
        return self.has_verified_skill(ref)

    def _desc(self, ref: str) -> str:
        st = self.get_step(ref) or self.latest_step(ref)
        if st is None: return f"{ref}:not_attempted"
        return f"{st.step_id if self.get_step(ref) else ref}:{st.status}" + (f" ({st.verify_reason})" if st.verify_reason else "")

    def check_prerequisites(self, skill: str, *, scene: Any = None, step_id: str | None = None) -> tuple[bool, str]:
        ns = _norm_skill(skill)
        if not ns or ns == "done": return True, ""
        tgt = self.get_step(step_id) if step_id is not None else next((st for st in self.steps if _norm_skill(st.skill) == ns and st.status != "verified_ok"), None)
        if tgt is not None and tgt.requires:
            unmet = [r for r in tgt.requires if not self.is_step_or_skill_verified(r)]
            if unmet: return False, f"Prerequisite not satisfied for '{skill}' (step '{tgt.step_id}'): {unmet} ({', '.join(self._desc(r) for r in unmet)})."
        if ns in self._custom_prereqs:
            unmet = [r for r in self._custom_prereqs[ns] if not self.is_step_or_skill_verified(r)]
            if unmet: return False, f"Prerequisite not satisfied for '{skill}': {unmet} ({', '.join(self._desc(r) for r in unmet)})."
        if self.precondition_fn is not None:
            ok, reason = self.precondition_fn(skill, scene, self)
            if not ok: return False, str(reason or f"Precondition callback rejected '{skill}'.")
        return True, ""

    def summary_dict(self, *, scene: Any = None) -> dict[str, Any]:
        cands = list(dict.fromkeys(list(self._custom_prereqs.keys()) + [_norm_skill(st.skill) for st in self.steps if st.status != "verified_ok" and st.requires and _norm_skill(st.skill)]))
        blocked = [sk for sk in cands if not self.check_prerequisites(sk, scene=scene)[0]]
        return {
            "task_id": self.task_id, "instruction": self.instruction,
            "verified": [st.step_id for st in self.steps if st.status == "verified_ok"],
            "relations": self.verified_relations(),
            "indeterminate": [s.step_id for s in self.steps if s.status == "indeterminate"],
            "completed": [s.step_id for s in self.steps if s.status == "completed"],
            "failed": [{"step_id": st.step_id, "skill": st.skill, "reason": st.verify_reason, "retries": st.retries} for st in self.steps if st.status == "failed"],
            "running": [st.step_id for st in self.steps if st.status == "running"],
            "pending": [st.step_id for st in self.steps if st.status == "pending"],
            "blocked_skills": blocked,
            "steps": [{"step_id": st.step_id, "skill": st.skill, "status": st.status, "retries": st.retries, "verify_reason": st.verify_reason, "requires": list(st.requires)} for st in self.steps],
        }

    def summary_text(self, *, scene: Any = None) -> str:
        parts = ["steps=none" if not self.steps else "steps=[" + "; ".join(f"{st.step_id}:{st.skill}={st.status}" + (f"(retries={st.retries})" if st.retries else "") + (f"[{st.verify_reason[:60]}]" if st.verify_reason else "") for st in self.steps) + "]"]
        blk = self.summary_dict(scene=scene)["blocked_skills"]
        if blk: parts.append("blocked=" + ",".join(blk))
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "instruction": self.instruction, "steps": [st.to_dict() for st in self.steps], "custom_prerequisites": {k: list(v) for k, v in self._custom_prereqs.items()}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskLedger":
        led = cls(str(data.get("task_id") or ""), str(data.get("instruction") or ""), data.get("custom_prerequisites"))
        led.steps = [LedgerStep.from_dict(d) for d in (data.get("steps") or []) if isinstance(d, dict)]
        led._step_counter = len(led.steps)
        return led


__all__ = ["LedgerStep", "PreconditionFn", "TaskLedger", "VALID_STATUSES"]
