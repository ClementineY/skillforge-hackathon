"""Replay-based verification for induced skills."""

from __future__ import annotations

import copy
import dataclasses
import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .models import (
    Action,
    Skill,
    StepEvidence,
    VerificationCase,
    VerificationResult,
    render_template,
)
from .sandbox import MiniCalcSandbox


def verify_skill(
    skill: Skill,
    cases: Sequence[VerificationCase],
    sandbox: MiniCalcSandbox = None,
) -> VerificationResult:
    """Replay ``skill`` independently for every case.

    The skill and cases are treated as immutable inputs.  Each case begins with
    a fresh reset, checks the skill preconditions, records evidence after every
    attempted step, then checks the case-specific expected end state.
    """

    candidate = copy.deepcopy(skill)
    independent_cases = copy.deepcopy(list(cases))
    runner = sandbox or MiniCalcSandbox()
    case_results: List[Dict[str, Any]] = []

    for index, case in enumerate(independent_cases):
        case_results.append(_verify_case(candidate, case, index, runner))

    passed_count = sum(1 for result in case_results if result["passed"])
    pass_rate = passed_count / len(case_results) if case_results else 0.0
    passed = bool(case_results) and passed_count == len(case_results)
    return _make_verification_result(
        candidate, passed, pass_rate, case_results, passed_count
    )


def verify_library(
    skills: Sequence[Skill],
    cases: Sequence[VerificationCase],
) -> Tuple[List[Skill], List[VerificationResult], List[Skill]]:
    """Verify candidates and return ``(updated, results, verified_unique)``.

    A case may optionally target a skill using ``skill_id``, ``skill_name``,
    ``app``, ``task``, or ``variant``. Untargeted cases apply to every
    candidate. A skill is verified only when it has at least one applicable
    case and all such cases pass.
    """

    original_skills = list(skills)
    original_cases = list(cases)
    updated: List[Skill] = []
    results: List[VerificationResult] = []

    for skill in original_skills:
        applicable = [case for case in original_cases if _case_applies(skill, case)]
        result = verify_skill(skill, applicable)
        results.append(result)
        updated.append(
            _updated_skill(
                skill,
                verified=_result_passed(result),
                pass_rate=_result_pass_rate(result),
            )
        )

    # Deduplicate by behavior, not by tutorial version or induction ID. Choose
    # the best-supported representative deterministically and merge provenance.
    groups: Dict[str, List[Skill]] = {}
    for skill in updated:
        if bool(getattr(skill, "verified", False)):
            groups.setdefault(behavior_key(skill), []).append(skill)

    unique: List[Skill] = []
    for key in sorted(groups):
        duplicate_group = groups[key]
        representative = min(
            duplicate_group,
            key=lambda item: (
                -len(getattr(item, "source_trace_ids", ()) or ()),
                str(getattr(item, "id", "")),
            ),
        )
        merged_sources = sorted(
            {
                source
                for item in duplicate_group
                for source in (getattr(item, "source_trace_ids", ()) or ())
            }
        )
        clone = copy.deepcopy(representative)
        if dataclasses.is_dataclass(clone) and "source_trace_ids" in {
            field.name for field in dataclasses.fields(clone)
        }:
            clone = dataclasses.replace(clone, source_trace_ids=merged_sources)
        else:  # defensive adapter compatibility
            setattr(clone, "source_trace_ids", merged_sources)
        unique.append(clone)

    return updated, results, unique


def _verify_case(
    skill: Skill,
    case: VerificationCase,
    case_index: int,
    runner: MiniCalcSandbox,
) -> Dict[str, Any]:
    case_id = _case_id(case, case_index)
    initial_state = copy.deepcopy(getattr(case, "initial_state", {}) or {})
    params = copy.deepcopy(
        getattr(case, "params", getattr(case, "parameters", {})) or {}
    )
    expected = copy.deepcopy(
        getattr(case, "expected", getattr(case, "expected_state", {})) or {}
    )
    evidence: List[StepEvidence] = []

    contract_error = _case_contract_error(skill, params, expected)
    if contract_error:
        return _case_record(
            case_id,
            False,
            "invalid verification contract: {}".format(contract_error),
            initial_state,
            evidence,
            params,
        )

    try:
        runner.reset(initial_state)
    except Exception as exc:  # the result should diagnose bad fixtures, not crash
        return _case_record(
            case_id,
            False,
            "could not reset sandbox: {}".format(exc),
            {},
            evidence,
            params,
        )

    baseline_state = runner.snapshot()

    try:
        rendered_preconditions = render_template(
            copy.deepcopy(getattr(skill, "preconditions", {}) or {}), params
        )
    except Exception as exc:
        return _case_record(
            case_id,
            False,
            "could not bind preconditions: {}".format(exc),
            runner.snapshot(),
            evidence,
            params,
        )

    try:
        rendered_expected = render_template(expected, params)
        rendered_skill_expected = render_template(
            copy.deepcopy(
                getattr(skill, "expected", getattr(skill, "expected_state", {})) or {}
            ),
            params,
        )
    except Exception as exc:
        return _case_record(
            case_id,
            False,
            "could not bind expected state: {}".format(exc),
            runner.snapshot(),
            evidence,
            params,
        )

    preconditions_met, precondition_reason = runner.matches(rendered_preconditions)
    if not preconditions_met:
        return _case_record(
            case_id,
            False,
            "precondition failed: {}".format(precondition_reason),
            runner.snapshot(),
            evidence,
            params,
        )

    for step_index, step in enumerate(copy.deepcopy(getattr(skill, "steps", []))):
        try:
            action = _render_action(step, params)
        except Exception as exc:
            error = "could not bind step {}: {}".format(step_index + 1, exc)
            evidence.append(
                StepEvidence(
                    step_index=step_index,
                    action=copy.deepcopy(step),
                    success=False,
                    state=runner.snapshot(),
                    error=error,
                )
            )
            return _case_record(
                case_id,
                False,
                error,
                runner.snapshot(),
                evidence,
                params,
            )

        try:
            runner.execute(action)
        except Exception as exc:
            error = "step {} ({}) failed: {}".format(
                step_index + 1, getattr(action, "kind", "unknown"), exc
            )
            evidence.append(
                StepEvidence(
                    step_index=step_index,
                    action=copy.deepcopy(action),
                    success=False,
                    state=runner.snapshot(),
                    error=error,
                )
            )
            return _case_record(
                case_id,
                False,
                error,
                runner.snapshot(),
                evidence,
                params,
            )

        evidence.append(
            StepEvidence(
                step_index=step_index,
                action=copy.deepcopy(action),
                success=True,
                state=runner.snapshot(),
                error="",
            )
        )

    matched, reason = runner.matches(rendered_expected)
    if not matched:
        return _case_record(
            case_id,
            False,
            "end-state mismatch: {}".format(reason),
            runner.snapshot(),
            evidence,
            params,
        )

    skill_matched, skill_reason = runner.matches(rendered_skill_expected)
    if not skill_matched:
        return _case_record(
            case_id,
            False,
            "declared end-state mismatch: {}".format(skill_reason),
            runner.snapshot(),
            evidence,
            params,
        )

    final_state = runner.snapshot()
    unexpected_cells = _unexpected_changed_cells(
        baseline_state, final_state, rendered_expected
    )
    if unexpected_cells:
        return _case_record(
            case_id,
            False,
            "unasserted cell side effect(s): {}".format(", ".join(unexpected_cells)),
            final_state,
            evidence,
            params,
        )

    return _case_record(
        case_id,
        True,
        "verified",
        final_state,
        evidence,
        params,
    )


def _case_contract_error(
    skill: Skill, params: Mapping[str, Any], expected: Mapping[str, Any]
) -> Optional[str]:
    steps = getattr(skill, "steps", ()) or ()
    if not steps:
        return "skill must contain at least one action"
    if not isinstance(expected, Mapping) or not expected:
        return "independent expected state must be a non-empty object"

    declared_expected = getattr(
        skill, "expected", getattr(skill, "expected_state", {})
    )
    if not isinstance(declared_expected, Mapping) or not declared_expected:
        return "skill expected state must be a non-empty object"

    schemas = getattr(skill, "parameters", {}) or {}
    if not isinstance(schemas, Mapping):
        return "skill parameters must be an object"
    for name in sorted(schemas):
        schema = schemas[name]
        if not isinstance(schema, Mapping):
            return "parameter {!r} schema must be an object".format(name)
        required = schema.get("required", True)
        if not isinstance(required, bool):
            return "parameter {!r} required flag must be a boolean".format(name)
        if name not in params:
            if required:
                return "missing required parameter {!r}".format(name)
            continue
        declared_type = schema.get("type", "json")
        if not isinstance(declared_type, str):
            return "parameter {!r} type must be a string".format(name)
        if not _parameter_matches_type(params[name], declared_type):
            return "parameter {!r} must have type {}, got {}".format(
                name, declared_type, type(params[name]).__name__
            )
    return None


def _parameter_matches_type(value: Any, declared_type: str) -> bool:
    kind = declared_type.strip().lower()
    if kind in {"json", "any", ""}:
        return True
    if kind in {"string", "cell", "range", "filename", "layer"}:
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "array":
        return isinstance(value, list)
    if kind == "object":
        return isinstance(value, Mapping)
    if kind == "null":
        return value is None
    # Domain adapters may introduce richer semantic types. Their own backend
    # remains responsible for validating those values.
    return True


def _unexpected_changed_cells(
    initial: Mapping[str, Any], final: Mapping[str, Any], expected: Mapping[str, Any]
) -> List[str]:
    before = initial.get("cells", {}) if isinstance(initial, Mapping) else {}
    after = final.get("cells", {}) if isinstance(final, Mapping) else {}
    asserted = expected.get("cells", {}) if isinstance(expected, Mapping) else {}
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        return []
    asserted_names = set(asserted) if isinstance(asserted, Mapping) else set()
    changed = {
        name
        for name in set(before) | set(after)
        if before.get(name) != after.get(name)
    }
    return sorted(str(name) for name in changed if name not in asserted_names)


def _render_action(action: Action, params: Mapping[str, Any]) -> Action:
    if not isinstance(action, Action):
        raise TypeError("skill steps must be Action instances")
    return Action(
        kind=render_template(copy.deepcopy(action.kind), params),
        args=render_template(copy.deepcopy(action.args), params),
    )


def _case_record(
    case_id: str,
    passed: bool,
    failure_reason: str,
    final_state: Mapping[str, Any],
    evidence: Sequence[StepEvidence],
    params: Mapping[str, Any],
) -> Dict[str, Any]:
    # Keep result records ready for JSON/JSONL artifacts.
    step_records = [
        dataclasses.asdict(item) if dataclasses.is_dataclass(item) else copy.deepcopy(item)
        for item in evidence
    ]
    return {
        "case_id": case_id,
        "passed": passed,
        "failure_reason": "" if passed else failure_reason,
        "reason": failure_reason,
        "params": copy.deepcopy(dict(params)),
        "steps": step_records,
        "step_evidence": copy.deepcopy(step_records),
        "final_state": copy.deepcopy(dict(final_state)),
    }


def _make_verification_result(
    skill: Skill,
    passed: bool,
    pass_rate: float,
    case_results: List[Dict[str, Any]],
    passed_count: int,
) -> VerificationResult:
    """Construct the shared model while tolerating descriptive field aliases."""

    available = {field.name for field in dataclasses.fields(VerificationResult)}
    values = {
        "skill_id": getattr(skill, "id", getattr(skill, "skill_id", "")),
        "skill_name": getattr(skill, "name", ""),
        "passed": passed_count,
        "verified": passed,
        "pass_rate": pass_rate,
        "case_results": copy.deepcopy(case_results),
        "total": len(case_results),
        "total_cases": len(case_results),
        "passed_cases": passed_count,
    }
    kwargs = {name: value for name, value in values.items() if name in available}
    return VerificationResult(**kwargs)


def _case_id(case: VerificationCase, index: int) -> str:
    for name in ("id", "case_id", "name"):
        value = getattr(case, name, None)
        if value:
            return str(value)
    return "case-{}".format(index + 1)


def _case_applies(skill: Skill, case: VerificationCase) -> bool:
    selectors = (
        ("skill_id", getattr(skill, "id", getattr(skill, "skill_id", None))),
        ("skill_name", getattr(skill, "name", None)),
        ("app", getattr(skill, "app", None)),
        ("task", getattr(skill, "task", None)),
        ("variant", getattr(skill, "variant", None)),
    )
    for field, candidate_value in selectors:
        case_value = getattr(case, field, None)
        if case_value not in (None, "") and str(case_value) != str(candidate_value):
            return False
    return True


def _updated_skill(skill: Skill, verified: bool, pass_rate: float) -> Skill:
    clone = copy.deepcopy(skill)
    if dataclasses.is_dataclass(clone):
        fields = {field.name for field in dataclasses.fields(clone)}
        changes = {}
        if "verified" in fields:
            changes["verified"] = verified
        if "pass_rate" in fields:
            changes["pass_rate"] = pass_rate
        if changes:
            return dataclasses.replace(clone, **changes)
    # A defensive fallback for model-like classes; still never mutates input.
    setattr(clone, "verified", verified)
    setattr(clone, "pass_rate", pass_rate)
    return clone


def _result_passed(result: VerificationResult) -> bool:
    return bool(getattr(result, "verified", getattr(result, "passed", False)))


def _result_pass_rate(result: VerificationResult) -> float:
    if hasattr(result, "pass_rate"):
        return float(getattr(result, "pass_rate"))
    total = int(getattr(result, "total", 0))
    return float(getattr(result, "passed", 0)) / total if total else 0.0


def behavior_key(skill: Skill) -> str:
    """Return a canonical key for executable behavior, excluding provenance."""

    parameter_schemas: Dict[str, Dict[str, Any]] = {}
    for name, raw_schema in sorted((getattr(skill, "parameters", {}) or {}).items()):
        schema = raw_schema if isinstance(raw_schema, Mapping) else {}
        parameter_schemas[str(name)] = {
            "type": schema.get("type", "json"),
            "required": schema.get("required", True),
        }
    payload = {
        "app": str(getattr(skill, "app", "")).strip().lower(),
        "task": str(getattr(skill, "task", "")).strip().lower(),
        "parameters": parameter_schemas,
        "preconditions": copy.deepcopy(getattr(skill, "preconditions", {})),
        "steps": [
            dataclasses.asdict(step) if dataclasses.is_dataclass(step) else step
            for step in getattr(skill, "steps", [])
        ],
        "expected": copy.deepcopy(
            getattr(skill, "expected", getattr(skill, "expected_state", {}))
        ),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


__all__ = ["behavior_key", "verify_library", "verify_skill"]
