"""Purely structural `OutputGate`, `SkillSpec`, and `GateResult` (zero persona/language checks)."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Callable, Mapping, Sequence

from ultra_lavira_marvin.vlm.client import ClientResponse, OpenAIVLMClient
from ultra_lavira_marvin.vlm.ledger import TaskLedger

VALID_INTENTS: frozenset[str] = frozenset({"execute", "done", "chat", "stop", "home", "steer_dest", "steer_target"})
_NON_EXEC_INTENTS: frozenset[str] = frozenset({"stop", "home", "done", "chat"})

_DEFAULT_ROLE_ALIASES: dict[str, tuple[str, ...]] = {
    "object": ("object", "item", "source", "moved_object", "tool"),
    "support": ("support", "container", "holder", "slot", "destination", "target", "base"),
    "container": ("container", "support", "holder", "slot", "destination", "target"),
    "holder": ("holder", "container", "support", "slot", "destination", "target"),
    "slot": ("slot", "holder", "container", "support", "destination", "target"),
}


def box_iou(box_a: Sequence[float] | None, box_b: Sequence[float] | None) -> float:
    if not box_a or not box_b or len(box_a) < 4 or len(box_b) < 4:
        return 0.0
    try:
        ax1, ay1, ax2, ay2 = (float(box_a[i]) for i in range(4))
        bx1, by1, bx2, by2 = (float(box_b[i]) for i in range(4))
    except (TypeError, ValueError):
        return 0.0
    ax1, ax2, ay1, ay2 = min(ax1, ax2), max(ax1, ax2), min(ay1, ay2), max(ay1, ay2)
    bx1, bx2, by1, by2 = min(bx1, bx2), max(bx1, bx2), min(by1, by2), max(by1, by2)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    if inter <= 0.0:
        return 0.0
    union = max(0.0, (ax2 - ax1) * (ay2 - ay1)) + max(0.0, (bx2 - bx1) * (by2 - by1)) - inter
    return float(inter / union) if union > 0.0 else 0.0


@dataclass(frozen=True)
class SkillSpec:
    name: str
    roles: tuple[str, ...] = ()
    holding_roles: tuple[str, ...] = ()
    distinct_role_pairs: tuple[tuple[str, str], ...] = ()
    role_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    allow_hold_only_param: bool = False
    description: str = ""

    @property
    def required_roles(self) -> tuple[str, ...]:
        return self.roles

    @classmethod
    def from_any(cls, name: str, spec: Any) -> "SkillSpec":
        if isinstance(spec, cls):
            return spec
        g = spec.get if isinstance(spec, Mapping) else (lambda k, d=None: getattr(spec, k, d))
        raw_roles = g("roles", None)
        if raw_roles is None: raw_roles = g("required_roles", ())
        return cls(
            name=str(g("name", name) or name).strip().lower(),
            roles=tuple(str(r).strip().lower() for r in (raw_roles or ()) if str(r).strip()),
            holding_roles=tuple(str(r).strip().lower() for r in (g("holding_roles", ()) or ()) if str(r).strip()),
            distinct_role_pairs=tuple((str(p[0]).strip().lower(), str(p[1]).strip().lower()) for p in (g("distinct_role_pairs", ()) or ()) if isinstance(p, (list, tuple)) and len(p) >= 2),
            role_aliases={str(k).strip().lower(): tuple(str(a).strip().lower() for a in v) for k, v in (g("role_aliases", None) or {}).items()},
            allow_hold_only_param=bool(g("allow_hold_only_param", False)),
            description=str(g("description", "") or ""),
        )


DEFAULT_SKILL_SPECS: dict[str, SkillSpec] = {
    "pick_and_place": SkillSpec("pick_and_place", ("object", "support"), ("support",), (("object", "support"),), allow_hold_only_param=True, description="Pick a source object and place it onto or inside a distinct destination support/container."),
    "stack": SkillSpec("stack", ("object", "support"), ("support",), (("object", "support"),), description="Stack an upper object vertically on top of a distinct support object."),
    "cover": SkillSpec("cover", ("object", "support"), ("support",), (("object", "support"),), description="Cover or enclose a target support item with a hollow enclosing vessel (mouth-down)."),
    "insert_upright": SkillSpec("insert_upright", ("object", "holder"), ("holder",), (("object", "holder"),), role_aliases={"holder": ("holder", "container", "support", "slot")}, description="Grasp an elongated object and insert it vertically upright into an open holder/container."),
    "place_at": SkillSpec("place_at", ("object",), (), (("object", "support"),), description="Move and optionally reorient an object to target workspace coordinates or relative placement."),
    "flip_upside_down": SkillSpec("flip_upside_down", ("object",), (), description="Invert a hollow vessel so its open rim faces downward on the tabletop."),
    "set_upright": SkillSpec("set_upright", ("object",), (), description="Stand a lying or inverted object upright with its opening facing upward."),
    "look_at": SkillSpec("look_at", (), (), description="Move an arm/wrist camera to inspect an occluded or off-center tabletop region."),
    "done": SkillSpec("done", (), (), description="Indicate that the requested goal is visually verified complete."),
}


@dataclass
class ActionProposal:
    intent: str = "execute"
    skill: str = ""
    targets: list[dict[str, Any]] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    done: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_executable(self) -> bool:
        return not self.done and self.intent not in _NON_EXEC_INTENTS and self.skill not in ("", "done")

    @classmethod
    def from_decision(cls, decision: Any) -> "ActionProposal":
        if isinstance(decision, cls):
            return decision
        if isinstance(decision, Mapping):
            raw = dict(decision)
        elif hasattr(decision, "intent") and hasattr(decision, "skill"):
            raw = {k: getattr(decision, k, None) for k in ("intent", "skill", "target_id", "dest_id", "dest_xy", "dest_yaw_deg", "targets", "params", "done")}
        else:
            return cls(intent="invalid", raw={})

        intent = str(raw.get("intent") or "execute").strip().lower().replace("-", "_")
        done_flag = raw.get("done") is True or str(raw.get("done")).strip().lower() == "true"
        sk_f = raw.get("skill")
        if isinstance(sk_f, Mapping):
            skill = str(sk_f.get("name") or sk_f.get("skill") or "").strip().lower()
            raw_tgts = sk_f.get("targets") if sk_f.get("targets") is not None else sk_f.get("objects")
            raw_params = sk_f.get("params") if isinstance(sk_f.get("params"), Mapping) else raw.get("params")
        else:
            skill = str(sk_f or raw.get("name") or "").strip().lower()
            raw_tgts = raw.get("targets") if raw.get("targets") is not None else raw.get("objects")
            raw_params = raw.get("params")
        skill = skill.replace("-", "_").replace(" ", "_")
        if done_flag and skill in ("", "done"):
            skill = "done"
            if intent == "execute": intent = "done"
        targets = [dict(t) for t in raw_tgts if isinstance(t, Mapping)] if isinstance(raw_tgts, (list, tuple)) else []
        if not targets:
            if raw.get("target_id") is not None:
                targets.append({"role": "object", "som_id": raw["target_id"]})
            if raw.get("dest_id") is not None:
                targets.append({"role": "holder" if skill == "insert_upright" else "support", "som_id": raw["dest_id"]})
        params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
        for k in ("dest_xy", "dest_yaw_deg"):
            if raw.get(k) is not None and k not in params: params[k] = raw[k]
        return cls(intent, skill, targets, params, done_flag, raw)


def _target_id(t: Mapping[str, Any]) -> str | None:
    for k in ("som_id", "ref_id", "id"):
        v = t.get(k)
        if v is not None and str(v).strip().lower() not in ("", "null", "none"):
            return str(v).strip()
    return None


def _target_box(t: Mapping[str, Any]) -> list[float] | None:
    raw = t.get("box_2d") if t.get("box_2d") is not None else t.get("box")
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        try: return [float(raw[i]) for i in range(4)]
        except (TypeError, ValueError): pass
    return None


def _target_center_3d(t: Mapping[str, Any]) -> tuple[float, float, float] | None:
    for k in ("center_xyz", "center", "xyz"):
        raw = t.get(k)
        if isinstance(raw, (list, tuple)) and len(raw) >= 3:
            try:
                vals = (float(raw[0]), float(raw[1]), float(raw[2]))
                if all(math.isfinite(v) for v in vals): return vals
            except (TypeError, ValueError): pass
    return None


def _targets_for_role(targets: Sequence[dict[str, Any]], role: str, spec: SkillSpec) -> list[dict[str, Any]]:
    norm = role.strip().lower()
    aliases = set(spec.role_aliases.get(norm) or _DEFAULT_ROLE_ALIASES.get(norm) or (norm,))
    return [t for t in targets if str(t.get("role") or "").strip().lower().replace("-", "_").replace(" ", "_") in aliases]


@dataclass
class GateViolation:
    code: str
    message: str
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "severity": self.severity}


@dataclass
class GateResult:
    ok: bool
    violations: list[GateViolation] = field(default_factory=list)
    corrected: bool = False
    correction_attempts: int = 0
    correction_tokens: dict[str, Any] = field(default_factory=dict)

    def codes(self) -> list[str]: return [v.code for v in self.violations]
    def messages_text(self) -> str: return "\n".join(f"- [{v.code}] {v.message}" for v in self.violations)
    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "violations": [v.to_dict() for v in self.violations], "corrected": self.corrected, "correction_attempts": int(self.correction_attempts), "correction_tokens": dict(self.correction_tokens)}


class OutputGate:
    """Purely structural action validator + optional 1-shot LLM self-corrector."""

    def __init__(self, *, skill_specs: Mapping[str, Any] | None = None, iou_overlap_threshold: float = 0.65, max_self_correct_retries: int = 1, require_registered_skill: bool = True) -> None:
        self.skill_specs: dict[str, SkillSpec] = dict(DEFAULT_SKILL_SPECS)
        if skill_specs is not None:
            for k, v in skill_specs.items():
                spec = SkillSpec.from_any(k, v)
                self.skill_specs[spec.name] = spec
        self.iou_overlap_threshold = float(iou_overlap_threshold)
        self.max_self_correct_retries = max(0, min(1, int(max_self_correct_retries)))
        self.require_registered_skill = bool(require_registered_skill)

    def register_skill_spec(self, spec: SkillSpec | Mapping[str, Any], *, name: str = "") -> None:
        c = SkillSpec.from_any(name or getattr(spec, "name", ""), spec)
        if c.name: self.skill_specs[c.name] = c

    def _check_pair_distinct(self, skill: str, la: str, lb: str, ta: dict[str, Any], tb: dict[str, Any]) -> GateViolation | None:
        ia, ib = _target_id(ta), _target_id(tb)
        if ia is not None and ib is not None and ia == ib:
            return GateViolation("target_overlap", f"Identical target id ({ia}) assigned to '{la}' and '{lb}' for '{skill}'.")
        if ia is None or ib is None or ia != ib:
            ca, cb = _target_center_3d(ta), _target_center_3d(tb)
            if ca is not None and cb is not None and (abs(ca[2] - cb[2]) >= 0.020 or math.dist(ca, cb) >= 0.040):
                return None
        ba, bb = _target_box(ta), _target_box(tb)
        iou = box_iou(ba, bb)
        if ba is not None and bb is not None and iou >= self.iou_overlap_threshold:
            return GateViolation("target_overlap", f"Overlapping '{la}' and '{lb}' boxes for '{skill}' (IoU={iou:.2f}).")
        return None

    def _check_skill_spec(self, proposal: ActionProposal, *, hands_holding: bool) -> list[GateViolation]:
        spec = self.skill_specs.get(proposal.skill)
        if spec is None:
            return [GateViolation("unregistered_skill", f"Skill '{proposal.skill}' is not registered.")] if self.require_registered_skill else []
        viols: list[GateViolation] = []
        hold_only = bool(spec.allow_hold_only_param and proposal.params.get("hold_only"))
        req_roles, pairs = (spec.holding_roles, ()) if hands_holding else ((("object",) if "object" in spec.roles else spec.roles[:1]), ()) if hold_only else (spec.roles, spec.distinct_role_pairs)
        groups = {r: _targets_for_role(proposal.targets, r, spec) for r in req_roles}
        missing = [r for r in req_roles if not groups.get(r)]
        if missing:
            viols.append(GateViolation("missing_target_role", f"Skill '{proposal.skill}' missing required role(s): {', '.join(missing)}."))
        for ra, rb in pairs:
            ga, gb = groups.get(ra) or _targets_for_role(proposal.targets, ra, spec), groups.get(rb) or _targets_for_role(proposal.targets, rb, spec)
            for ta in ga:
                for tb in gb:
                    if ta is not tb:
                        v = self._check_pair_distinct(proposal.skill, ra, rb, ta, tb)
                        if v is not None:
                            viols.append(v); return viols
        return viols

    def check(self, decision: Any, *, ledger: TaskLedger | None = None, scene: Any = None, hands_holding: bool = False) -> GateResult:
        proposal = ActionProposal.from_decision(decision)
        viols: list[GateViolation] = []
        if isinstance(decision, Mapping) and decision.get("_rejected"):
            viols.append(GateViolation("invalid_proposal", "Invalid intent, skill, or target schema."))
        elif proposal.intent not in VALID_INTENTS:
            viols.append(GateViolation("invalid_intent", f"Unknown intent {proposal.intent!r}."))
        elif proposal.intent in ("execute", "steer_dest", "steer_target") and not proposal.is_executable:
            viols.append(GateViolation("invalid_proposal", f"Executable intent '{proposal.intent}' requires a non-done skill."))
        if proposal.is_executable and not viols:
            viols.extend(self._check_skill_spec(proposal, hands_holding=hands_holding))
            if ledger is not None:
                ok, reason = ledger.check_prerequisites(proposal.skill, scene=scene)
                if not ok:
                    viols.append(GateViolation("precondition_violated", reason))
        return GateResult(ok=not viols, violations=viols)

    def build_correction_prompt(self, gate_result: GateResult) -> str:
        return f"Your previous JSON output failed structural validation:\n{gate_result.messages_text()}\nFix all violations and return ONE valid JSON object."

    def self_correct(self, client: OpenAIVLMClient, messages: Sequence[dict[str, Any]], decision_raw: dict[str, Any], gate_result: GateResult, *, max_tokens: int | None = None, parse_fn: Callable[[dict[str, Any]], Any] | None = None, check_kwargs: dict[str, Any] | None = None) -> tuple[dict[str, Any], GateResult, ClientResponse | None]:
        if gate_result.ok or self.max_self_correct_retries <= 0:
            return decision_raw, gate_result, None
        followup = list(messages) + [{"role": "assistant", "content": json.dumps(decision_raw, ensure_ascii=False, default=str)}, {"role": "user", "content": self.build_correction_prompt(gate_result)}]
        resp = client.chat_json(followup, max_tokens=max_tokens, temperature=0.0, response_format_json=True)
        rechecked = self.check(parse_fn(resp.parsed) if parse_fn is not None else resp.parsed, **(check_kwargs or {}))
        rechecked.corrected, rechecked.correction_attempts, rechecked.correction_tokens = rechecked.ok, 1, dict(resp.tokens)
        return resp.parsed, rechecked, resp


__all__ = ["ActionProposal", "DEFAULT_SKILL_SPECS", "GateResult", "GateViolation", "OutputGate", "SkillSpec", "VALID_INTENTS", "box_iou"]
