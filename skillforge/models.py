"""Serializable data contracts for the SkillForge prototype.

The project deliberately keeps the contracts dependency-free and JSON-shaped so
extractors, verifiers, and OSWorld adapters can exchange artifacts without
importing one another.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional


_EXACT_TEMPLATE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_TEMPLATE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("%s must be an object, got %s" % (field_name, type(value).__name__))
    return value


def _string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("%s must be a non-empty string" % field_name)
    return value


def _boolean(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError("%s must be a boolean" % field_name)
    return value


def _optional_string(value: Any, field_name: str) -> Optional[str]:
    if value is None:
        return None
    return _string(value, field_name)


def _json_copy(value: Any) -> Any:
    """Return an independent copy while retaining JSON-compatible scalar types."""

    return copy.deepcopy(value)


def _rendered_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def render_template(value: Any, params: Mapping[str, Any]) -> Any:
    """Recursively substitute ``{{parameter}}`` references in a JSON value.

    A string made solely of one reference returns the parameter as its original
    type.  Thus ``"{{count}}"`` can become the integer ``3``.  References
    embedded in a larger string are converted to compact text.  Mapping keys
    are rendered as well, with collisions rejected instead of silently losing
    data.
    """

    if not isinstance(params, Mapping):
        raise ValueError("params must be an object")

    if isinstance(value, str):
        # ``fullmatch`` matters here: ``$`` also matches immediately before a
        # trailing newline, which could accidentally turn embedded text into a
        # raw, type-preserving parameter value.
        exact = _EXACT_TEMPLATE.fullmatch(value)
        if exact:
            name = exact.group(1)
            if name not in params:
                raise KeyError("missing template parameter %r" % name)
            return _json_copy(params[name])

        def replace(match: "re.Match[str]") -> str:
            name = match.group(1)
            if name not in params:
                raise KeyError("missing template parameter %r" % name)
            return _rendered_text(params[name])

        return _TEMPLATE.sub(replace, value)

    if isinstance(value, list):
        return [render_template(item, params) for item in value]
    if isinstance(value, tuple):
        return tuple(render_template(item, params) for item in value)
    if isinstance(value, Mapping):
        rendered: Dict[Any, Any] = {}
        for key, item in value.items():
            rendered_key = render_template(key, params)
            try:
                hash(rendered_key)
            except TypeError as exc:
                raise ValueError("rendered mapping key is not hashable: %r" % (rendered_key,)) from exc
            if rendered_key in rendered:
                raise ValueError("template rendering produced duplicate mapping key %r" % (rendered_key,))
            rendered[rendered_key] = render_template(item, params)
        return rendered
    return _json_copy(value)


@dataclass
class Action:
    kind: str
    args: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "args": _json_copy(self.args)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Action":
        raw = _mapping(data, "action")
        return cls(
            kind=_string(raw.get("kind"), "action.kind"),
            args=dict(_mapping(raw.get("args", {}), "action.args")),
        )


@dataclass
class Trajectory:
    id: str
    app: str
    task: str
    variant: str
    description: str
    inputs: Dict[str, Any]
    preconditions: Dict[str, Any]
    steps: List[Action]
    expected: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "app": self.app,
            "task": self.task,
            "variant": self.variant,
            "description": self.description,
            "inputs": _json_copy(self.inputs),
            "preconditions": _json_copy(self.preconditions),
            "steps": [step.to_dict() for step in self.steps],
            "expected": _json_copy(self.expected),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Trajectory":
        raw = _mapping(data, "trajectory")
        steps = raw.get("steps")
        if not isinstance(steps, list):
            raise ValueError("trajectory.steps must be an array")
        return cls(
            id=_string(raw.get("id"), "trajectory.id"),
            app=_string(raw.get("app"), "trajectory.app"),
            task=_string(raw.get("task"), "trajectory.task"),
            variant=_string(raw.get("variant", "default"), "trajectory.variant"),
            description=str(raw.get("description", "")),
            inputs=dict(_mapping(raw.get("inputs", {}), "trajectory.inputs")),
            preconditions=dict(_mapping(raw.get("preconditions", {}), "trajectory.preconditions")),
            steps=[Action.from_dict(item) for item in steps],
            expected=dict(_mapping(raw.get("expected", {}), "trajectory.expected")),
        )


@dataclass
class Skill:
    id: str
    name: str
    app: str
    task: str
    variant: str
    description: str
    parameters: Dict[str, Any]
    preconditions: Dict[str, Any]
    steps: List[Action]
    expected: Dict[str, Any]
    source_trace_ids: List[str]
    verified: bool = False
    pass_rate: float = 0.0
    fingerprint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "app": self.app,
            "task": self.task,
            "variant": self.variant,
            "description": self.description,
            "parameters": _json_copy(self.parameters),
            "preconditions": _json_copy(self.preconditions),
            "steps": [step.to_dict() for step in self.steps],
            "expected": _json_copy(self.expected),
            "source_trace_ids": list(self.source_trace_ids),
            "verified": _boolean(self.verified, "skill.verified"),
            "pass_rate": float(self.pass_rate),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Skill":
        raw = _mapping(data, "skill")
        steps = raw.get("steps")
        sources = raw.get("source_trace_ids", [])
        if not isinstance(steps, list):
            raise ValueError("skill.steps must be an array")
        if not isinstance(sources, list) or not all(isinstance(item, str) for item in sources):
            raise ValueError("skill.source_trace_ids must be an array of strings")
        pass_rate = raw.get("pass_rate", 0.0)
        if isinstance(pass_rate, bool) or not isinstance(pass_rate, (int, float)):
            raise ValueError("skill.pass_rate must be a number")
        if not 0.0 <= float(pass_rate) <= 1.0:
            raise ValueError("skill.pass_rate must be between 0 and 1")
        return cls(
            id=_string(raw.get("id"), "skill.id"),
            name=_string(raw.get("name"), "skill.name"),
            app=_string(raw.get("app"), "skill.app"),
            task=_string(raw.get("task"), "skill.task"),
            variant=_string(raw.get("variant", "default"), "skill.variant"),
            description=str(raw.get("description", "")),
            parameters=dict(_mapping(raw.get("parameters", {}), "skill.parameters")),
            preconditions=dict(_mapping(raw.get("preconditions", {}), "skill.preconditions")),
            steps=[Action.from_dict(item) for item in steps],
            expected=dict(_mapping(raw.get("expected", {}), "skill.expected")),
            source_trace_ids=list(sources),
            verified=_boolean(raw.get("verified", False), "skill.verified"),
            pass_rate=float(pass_rate),
            fingerprint=str(raw.get("fingerprint", "")),
        )


@dataclass
class VerificationCase:
    id: str
    app: str
    task: str
    params: Dict[str, Any]
    initial_state: Dict[str, Any]
    expected: Dict[str, Any]
    skill_id: Optional[str] = None
    skill_name: Optional[str] = None
    variant: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "id": self.id,
            "app": self.app,
            "task": self.task,
            "params": _json_copy(self.params),
            "initial_state": _json_copy(self.initial_state),
            "expected": _json_copy(self.expected),
        }
        for name in ("skill_id", "skill_name", "variant"):
            value = getattr(self, name)
            if value is not None:
                result[name] = _string(value, "verification_case.%s" % name)
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VerificationCase":
        raw = _mapping(data, "verification case")
        return cls(
            id=_string(raw.get("id"), "verification_case.id"),
            app=_string(raw.get("app"), "verification_case.app"),
            task=_string(raw.get("task"), "verification_case.task"),
            params=dict(_mapping(raw.get("params", {}), "verification_case.params")),
            initial_state=dict(_mapping(raw.get("initial_state", {}), "verification_case.initial_state")),
            expected=dict(_mapping(raw.get("expected", {}), "verification_case.expected")),
            skill_id=_optional_string(raw.get("skill_id"), "verification_case.skill_id"),
            skill_name=_optional_string(raw.get("skill_name"), "verification_case.skill_name"),
            variant=_optional_string(raw.get("variant"), "verification_case.variant"),
        )


@dataclass
class EvaluationTask:
    id: str
    app: str
    task: str
    description: str
    params: Dict[str, Any]
    initial_state: Dict[str, Any]
    expected: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "app": self.app,
            "task": self.task,
            "description": self.description,
            "params": _json_copy(self.params),
            "initial_state": _json_copy(self.initial_state),
            "expected": _json_copy(self.expected),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationTask":
        raw = _mapping(data, "evaluation task")
        return cls(
            id=_string(raw.get("id"), "evaluation_task.id"),
            app=_string(raw.get("app"), "evaluation_task.app"),
            task=_string(raw.get("task"), "evaluation_task.task"),
            description=str(raw.get("description", "")),
            params=dict(_mapping(raw.get("params", {}), "evaluation_task.params")),
            initial_state=dict(_mapping(raw.get("initial_state", {}), "evaluation_task.initial_state")),
            expected=dict(_mapping(raw.get("expected", {}), "evaluation_task.expected")),
        )


@dataclass
class StepEvidence:
    step_index: int
    action: Action
    success: bool
    state: Dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "action": self.action.to_dict(),
            "success": _boolean(self.success, "step_evidence.success"),
            "state": _json_copy(self.state),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StepEvidence":
        raw = _mapping(data, "step evidence")
        index = raw.get("step_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("step_evidence.step_index must be a non-negative integer")
        return cls(
            step_index=index,
            action=Action.from_dict(_mapping(raw.get("action"), "step_evidence.action")),
            success=_boolean(raw.get("success", False), "step_evidence.success"),
            state=dict(_mapping(raw.get("state", {}), "step_evidence.state")),
            error=str(raw.get("error", "")),
        )


@dataclass
class VerificationResult:
    skill_id: str
    verified: bool
    passed: int
    total: int
    case_results: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "verified": _boolean(self.verified, "verification_result.verified"),
            "passed": int(self.passed),
            "total": int(self.total),
            "case_results": _json_copy(self.case_results),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VerificationResult":
        raw = _mapping(data, "verification result")
        passed = raw.get("passed")
        total = raw.get("total")
        cases = raw.get("case_results", [])
        if isinstance(passed, bool) or not isinstance(passed, int) or passed < 0:
            raise ValueError("verification_result.passed must be a non-negative integer")
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise ValueError("verification_result.total must be a non-negative integer")
        if passed > total:
            raise ValueError("verification_result.passed cannot exceed total")
        if not isinstance(cases, list) or not all(isinstance(item, Mapping) for item in cases):
            raise ValueError("verification_result.case_results must be an array of objects")
        return cls(
            skill_id=_string(raw.get("skill_id"), "verification_result.skill_id"),
            verified=_boolean(raw.get("verified", False), "verification_result.verified"),
            passed=passed,
            total=total,
            case_results=[dict(item) for item in cases],
        )
