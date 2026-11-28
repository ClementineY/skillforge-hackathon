"""Deterministic smoke evaluation for trajectory and skill libraries.

This module deliberately measures execution success against each
``EvaluationTask.expected`` value.  A trajectory or skill's own declared end
state is metadata, not the oracle used to score it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Dict, Optional, Tuple

from .models import Action, EvaluationTask, Skill, Trajectory, render_template
from .sandbox import MiniCalcSandbox


CONDITIONS = (
    "no_library",
    "raw_trajectory",
    "unverified_skill",
    "verified_skill",
)


def _identifier(value: object) -> str:
    return str(getattr(value, "id", ""))


def _same_task(plan: object, task: EvaluationTask) -> bool:
    """Return whether *plan* is eligible for *task* retrieval."""

    return (
        getattr(plan, "app", None) == getattr(task, "app", None)
        and getattr(plan, "task", None) == getattr(task, "task", None)
    )


def _select_trace(
    traces: Sequence[Trajectory], task: EvaluationTask
) -> Optional[Trajectory]:
    """Select the lexicographically greatest eligible trace ID.

    The rule is arbitrary but stable.  It intentionally does not peek at the
    task parameters or expected state.
    """

    eligible = [trace for trace in traces if _same_task(trace, task)]
    return max(eligible, key=_identifier) if eligible else None


def _is_verified(skill: Skill) -> bool:
    """Read verification state without coupling evaluation to one serializer."""

    if hasattr(skill, "verified"):
        return bool(getattr(skill, "verified"))
    return getattr(skill, "status", None) == "verified"


def _select_skill(
    candidates: Sequence[Skill], task: EvaluationTask, *, verified_only: bool
) -> Optional[Skill]:
    eligible = [
        skill
        for skill in candidates
        if _same_task(skill, task) and (not verified_only or _is_verified(skill))
    ]
    if not eligible:
        return None

    # More independent source traces win; ID is an ascending deterministic
    # tie-breaker.  This can intentionally select a broken legacy candidate in
    # the unverified condition, while the verified condition filters it out.
    return min(
        eligible,
        key=lambda skill: (
            -len(getattr(skill, "source_trace_ids", ()) or ()),
            _identifier(skill),
        ),
    )


def _task_initial_state(task: EvaluationTask) -> Mapping[str, Any]:
    return getattr(task, "initial_state", {}) or {}


def _plan_preconditions(plan: object) -> Mapping[str, Any]:
    return getattr(plan, "preconditions", {}) or {}


def _plan_actions(plan: object) -> Sequence[Action]:
    actions = getattr(plan, "steps", None)
    if actions is None:
        actions = getattr(plan, "actions", ())
    return tuple(actions or ())


def _rendered_skill_actions(skill: Skill, params: Mapping[str, Any]) -> Sequence[Action]:
    """Bind each action's JSON-shaped fields to held-out task parameters."""

    rendered = []
    for action in _plan_actions(skill):
        if not isinstance(action, Action):
            raise TypeError("skill steps must be Action instances")
        rendered.append(
            Action(
                kind=render_template(action.kind, params),
                args=render_template(action.args, params),
            )
        )
    return tuple(rendered)


def _check(
    sandbox: MiniCalcSandbox, expected: Mapping[str, Any]
) -> Tuple[bool, str]:
    try:
        result = sandbox.matches(expected)
    except Exception as exc:  # sandbox adapters are allowed to reject schemas
        return False, "state check failed: {}".format(exc)

    if isinstance(result, tuple):
        passed, reason = result
        return bool(passed), str(reason or ("matched" if passed else "state mismatch"))
    passed = bool(result)
    return passed, "matched" if passed else "state mismatch"


def _execute(
    task: EvaluationTask,
    plan: Optional[object],
    actions: Iterable[Action],
    preconditions: Optional[Mapping[str, Any]] = None,
) -> Tuple[bool, str]:
    sandbox = MiniCalcSandbox()
    try:
        sandbox.reset(_task_initial_state(task))
    except Exception as exc:
        return False, "reset failed: {}".format(exc)

    if plan is not None:
        required = _plan_preconditions(plan) if preconditions is None else preconditions
        if required:
            ready, reason = _check(sandbox, required)
            if not ready:
                return False, "precondition failed: {}".format(reason)

    for index, action in enumerate(actions):
        try:
            sandbox.execute(action)
        except Exception as exc:
            return False, "action {} failed: {}".format(index, exc)

    passed, reason = _check(sandbox, getattr(task, "expected"))
    if not passed:
        return False, "final state mismatch: {}".format(reason)
    return True, "matched task expected state"


def _case(
    condition: str,
    task: EvaluationTask,
    traces: Sequence[Trajectory],
    candidates: Sequence[Skill],
) -> Dict[str, Any]:
    plan: Optional[object]
    actions: Sequence[Action]
    preconditions: Optional[Mapping[str, Any]] = None

    if condition == "no_library":
        plan = None
        actions = ()
    elif condition == "raw_trajectory":
        plan = _select_trace(traces, task)
        if plan is None:
            return {
                "task_id": _identifier(task),
                "success": False,
                "plan_id": None,
                "reason": "no matching trajectory",
            }
        actions = _plan_actions(plan)
    else:
        plan = _select_skill(
            candidates,
            task,
            verified_only=condition == "verified_skill",
        )
        if plan is None:
            return {
                "task_id": _identifier(task),
                "success": False,
                "plan_id": None,
                "reason": (
                    "no matching verified skill"
                    if condition == "verified_skill"
                    else "no matching skill"
                ),
            }
        try:
            params = getattr(task, "params", {}) or {}
            actions = _rendered_skill_actions(plan, params)
            preconditions = render_template(_plan_preconditions(plan), params)
        except Exception as exc:
            return {
                "task_id": _identifier(task),
                "success": False,
                "plan_id": _identifier(plan),
                "reason": "template rendering failed: {}".format(exc),
            }

    success, reason = _execute(task, plan, actions, preconditions)
    return {
        "task_id": _identifier(task),
        "success": success,
        "plan_id": _identifier(plan) if plan is not None else None,
        "reason": reason,
    }


def evaluate(
    traces: Iterable[Trajectory],
    candidates: Iterable[Skill],
    tasks: Iterable[EvaluationTask],
) -> Dict[str, Any]:
    """Evaluate all four library conditions on the same held-out tasks.

    Inputs are materialized once so generators behave exactly like sequences.
    This is a deterministic plumbing/smoke benchmark, not scientific evidence
    of GUI-agent uplift.
    """

    trace_list = tuple(traces)
    candidate_list = tuple(candidates)
    task_list = tuple(tasks)
    conditions: Dict[str, Dict[str, Any]] = {}

    for condition in CONDITIONS:
        cases = [
            _case(condition, task, trace_list, candidate_list)
            for task in task_list
        ]
        attempts = len(cases)
        successes = sum(1 for case in cases if case["success"])
        conditions[condition] = {
            "attempts": attempts,
            "successes": successes,
            "success_rate": successes / attempts if attempts else 0.0,
            "cases": cases,
        }

    return {
        "metadata": {
            "label": "deterministic_smoke_benchmark",
            "task_count": len(task_list),
            "trace_retrieval": "same app/task; greatest lexical ID",
            "skill_retrieval": (
                "same app/task; source trace count descending; ID ascending"
            ),
        },
        "conditions": conditions,
    }


__all__ = ["CONDITIONS", "evaluate"]
