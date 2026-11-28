"""Agent-mediated execution verification for H Company skills.

MiniCalc verification is deterministic because the sandbox directly executes
actions.  H Company does not expose a raw remote action-replay API, so this
module uses a constrained H agent as an execution harness and then checks two
independent things deterministically:

1. the executed environment-action sequence equals the rendered skill; and
2. the structured answer satisfies the case's independent expected answer.

The evidence therefore measures whether the abstracted procedure is executable
and sufficient in the real H environment.  It is intentionally labelled
agent-mediated rather than deterministic sandbox replay.
"""

from __future__ import annotations

import dataclasses
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .hcompany import HCompanyClient, actions_from_events, live_view_url
from .models import Action, Skill, render_template


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("{} must be an object".format(field_name))
    return value


class HVerificationCase:
    """Independent execution-verification case for an H skill."""

    def __init__(
        self,
        id: str,
        params: Mapping[str, Any],
        expected_answer: Mapping[str, Any],
        start_url: Optional[str] = None,
        expected_observation: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(id, str) or not id:
            raise ValueError("h verification case id must be a non-empty string")
        self.id = id
        self.params = dict(_mapping(params, "h verification case params"))
        self.expected_answer = dict(_mapping(expected_answer, "h verification case expected_answer"))
        self.start_url = start_url
        self.expected_observation = dict(_mapping(expected_observation or {}, "h verification case expected_observation"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HVerificationCase":
        raw = _mapping(data, "h verification case")
        return cls(
            id=str(raw.get("id", "")),
            params=raw.get("params", {}),
            expected_answer=raw.get("expected_answer", {}),
            start_url=raw.get("start_url"),
            expected_observation=raw.get("expected_observation"),
        )


def json_schema_for_value(value: Any) -> Dict[str, Any]:
    """Build a small JSON Schema fragment for an expected answer value."""

    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, str):
        return {"type": "string"}
    if isinstance(value, list):
        return {"type": "array", "items": json_schema_for_value(value[0]) if value else {}}
    if isinstance(value, Mapping):
        return {
            "type": "object",
            "properties": {str(key): json_schema_for_value(item) for key, item in value.items()},
            "required": [str(key) for key in value],
        }
    return {}


def answer_schema(expected_answer: Mapping[str, Any]) -> Dict[str, Any]:
    schema = json_schema_for_value(expected_answer)
    schema["type"] = "object"
    schema["additionalProperties"] = False
    return schema


def rendered_skill_steps(skill: Skill, params: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [render_template(step.to_dict(), params) for step in skill.steps]


def execution_message(skill: Skill, case: HVerificationCase) -> str:
    procedure = {
        "task": skill.task,
        "parameters": case.params,
        "steps": rendered_skill_steps(skill, case.params),
    }
    return (
        "Execute the following procedure contract exactly in the browser. Use the same "
        "environment actions in the same order, substituting the supplied parameter values. "
        "Do not add unrelated navigation or cleanup actions. After the procedure completes, "
        "answer with the requested structured fields using the final page as ground truth.\n\n"
        + json.dumps(procedure, indent=2, sort_keys=True)
    )


def build_execution_payload(
    skill: Skill,
    case: HVerificationCase,
    max_steps: int = 8,
    max_time_s: float = 150.0,
) -> Dict[str, Any]:
    start_url = case.start_url or skill.preconditions.get("start_url")
    environment: Dict[str, Any] = {
        "id": "browser",
        "kind": "web",
        "mode": {"type": "visual", "width": 1200, "height": 1200, "markdown": False},
    }
    if start_url:
        environment["start_url"] = start_url
    return {
        "agent": {
            "name": "skillforge-execution-verifier",
            "description": "Executes one explicit SkillForge procedure contract in a browser.",
            "environments": [environment],
            "instructions": (
                "You are a procedure execution harness, not a discretionary researcher. "
                "Follow the user's procedure contract literally and minimally. Prefer the exact "
                "action kinds and arguments in the contract. Never use prior knowledge as a "
                "substitute for interacting with the page."
            ),
            "answer_format": answer_schema(case.expected_answer),
        },
        "messages": execution_message(skill, case),
        "max_steps": int(max_steps),
        "max_time_s": float(max_time_s),
        "queue": True,
    }


def subset_mismatch(actual: Any, expected: Any, path: str = "answer") -> Optional[str]:
    """Return the first recursive-subset mismatch in a structured answer."""

    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            return "{} expected an object, got {!r}".format(path, actual)
        for key, expected_value in expected.items():
            if key not in actual:
                return "{}.{} is missing".format(path, key)
            mismatch = subset_mismatch(actual[key], expected_value, "{}.{}".format(path, key))
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) < len(expected):
            return "{} expected a list with at least {} item(s)".format(path, len(expected))
        for index, expected_value in enumerate(expected):
            mismatch = subset_mismatch(actual[index], expected_value, "{}[{}]".format(path, index))
            if mismatch is not None:
                return mismatch
        return None
    if actual != expected:
        return "{} expected {!r}, got {!r}".format(path, expected, actual)
    return None


def final_observation(events: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return the final environment observation metadata, if present."""

    final: Dict[str, Any] = {}
    for envelope in events:
        if envelope.get("type") != "AgentEvent":
            continue
        data = envelope.get("data")
        if not isinstance(data, Mapping) or data.get("kind") != "observation_event":
            continue
        metadata = data.get("metadata", {})
        if isinstance(metadata, Mapping):
            final = dict(metadata)
    return final


def action_sequence_mismatch(
    actual_actions: Sequence[Action], expected_steps: Sequence[Mapping[str, Any]]
) -> Optional[str]:
    if len(actual_actions) != len(expected_steps):
        return "expected {} action(s), observed {}".format(len(expected_steps), len(actual_actions))
    for index, (action, expected) in enumerate(zip(actual_actions, expected_steps)):
        expected_action = {
            "kind": expected.get("kind"),
            "args": expected.get("args", {}),
        }
        actual = action.to_dict()
        if actual != expected_action:
            return "action {} expected {}, got {}".format(index + 1, expected_action, actual)
    return None


def verify_case(
    client: HCompanyClient,
    skill: Skill,
    case: HVerificationCase,
    wait_timeout_s: float = 240.0,
    poll_s: float = 3.0,
    max_steps: int = 8,
) -> Dict[str, Any]:
    payload = build_execution_payload(skill, case, max_steps=max_steps)
    created = client.create_session(payload, workflow_type="skillforge-verification")
    session_id = str(created.get("id", ""))
    print(
        "H verification case {} started: {}".format(case.id, live_view_url(created)),
        flush=True,
    )
    session = client.wait_for_session(session_id, timeout_s=wait_timeout_s, poll_s=poll_s)
    events = client.list_events(session_id)
    status = session.get("status", {})
    state = status.get("status") if isinstance(status, Mapping) else session.get("status")

    actual_actions = actions_from_events(events)
    expected_steps = rendered_skill_steps(skill, case.params)
    action_mismatch = action_sequence_mismatch(actual_actions, expected_steps)
    answer = session.get("latest_answer")
    answer_mismatch = subset_mismatch(answer, case.expected_answer) if case.expected_answer else None
    observation = final_observation(events)
    observation_mismatch = (
        subset_mismatch(observation, case.expected_observation, "observation")
        if case.expected_observation
        else None
    )
    # H occasionally leaves a one-shot inline agent idle after it has already
    # produced its structured answer.  Treat that as terminal evidence, while
    # still rejecting idle sessions with no answer.
    answered = answer is not None
    terminal_success = state == "completed" or (state == "idle" and answered)

    passed = (
        terminal_success
        and action_mismatch is None
        and answer_mismatch is None
        and observation_mismatch is None
    )
    reasons = []
    if not terminal_success:
        reasons.append("session status {}".format(state))
    if action_mismatch is not None:
        reasons.append(action_mismatch)
    if answer_mismatch is not None:
        reasons.append(answer_mismatch)
    if observation_mismatch is not None:
        reasons.append(observation_mismatch)
    return {
        "case_id": case.id,
        "session_id": session_id,
        "agent_view_url": live_view_url(session),
        "passed": passed,
        "status": state,
        "outcome": status.get("outcome") if isinstance(status, Mapping) else None,
        "action_count": len(actual_actions),
        "answer": answer,
        "expected_answer": dict(case.expected_answer),
        "observation": observation,
        "expected_observation": dict(case.expected_observation),
        "actions": [action.to_dict() for action in actual_actions],
        "expected_actions": list(expected_steps),
        "failure_reasons": reasons,
        "events": list(events),
    }


def verify_skill_hcompany(
    client: HCompanyClient,
    skill: Skill,
    cases: Sequence[HVerificationCase],
    workers: int = 2,
    wait_timeout_s: float = 240.0,
    poll_s: float = 3.0,
) -> Tuple[Skill, List[Dict[str, Any]]]:
    """Run independent H execution cases and return an updated skill copy."""

    if not cases:
        raise ValueError("at least one H verification case is required")
    if workers < 1:
        raise ValueError("workers must be at least 1")

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                verify_case,
                client,
                skill,
                case,
                wait_timeout_s,
                poll_s,
            ): case
            for case in cases
        }
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: item["case_id"])
    passed = sum(1 for result in results if result["passed"])
    updated = dataclasses.replace(
        skill,
        verified=passed == len(results),
        pass_rate=float(passed) / float(len(results)),
    )
    return updated, results


__all__ = [
    "HVerificationCase",
    "action_sequence_mismatch",
    "answer_schema",
    "build_execution_payload",
    "execution_message",
    "final_observation",
    "json_schema_for_value",
    "rendered_skill_steps",
    "subset_mismatch",
    "verify_case",
    "verify_skill_hcompany",
]
