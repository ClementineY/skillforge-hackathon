"""Persistent correction memory for procedural skills.

This is the minimal honest version of the "the agent erred, a human corrected
it, and the correction is remembered" loop.  A correction is stored as durable
evidence, applied deterministically to a skill revision, and deliberately marks
that revision unverified until the normal verification path replays it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .io import write_json
from .models import Action, Skill


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def action_key(action: Mapping[str, Any]) -> str:
    return _canonical(Action.from_dict(action).to_dict())


def load_correction_memory(path: Path) -> List[Dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("correction memory must be a JSON array of objects")
    return list(value)


def write_correction_memory(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    write_json(path, [dict(record) for record in records])


def correction_fingerprint(
    skill: Skill,
    step_index: int,
    original_step: Mapping[str, Any],
    corrected_steps: Sequence[Mapping[str, Any]],
    error_class: str,
) -> str:
    payload = {
        "skill_behavior": {
            "app": skill.app,
            "task": skill.task,
            "variant": skill.variant,
            "original_step": original_step,
        },
        "step_index": int(step_index),
        "corrected_steps": list(corrected_steps),
        "error_class": error_class,
    }
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def matching_correction(
    memory: Sequence[Mapping[str, Any]],
    skill: Skill,
    step_index: int,
    original_step: Mapping[str, Any],
    error_class: str,
) -> Optional[Dict[str, Any]]:
    """Find a reusable correction for the same failure mode and failed step."""

    wanted_original = action_key(original_step)
    for record in reversed(list(memory)):
        if record.get("error_class") != error_class:
            continue
        if record.get("step_index") != int(step_index):
            continue
        if record.get("app") != skill.app or record.get("task") != skill.task:
            continue
        if record.get("variant") != skill.variant:
            continue
        if record.get("original_step_key") == wanted_original:
            return dict(record)
    return None


def make_correction_record(
    skill: Skill,
    spec: Mapping[str, Any],
    memory: Sequence[Mapping[str, Any]],
    now: Optional[float] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Validate a correction spec and append/reuse its persistent record."""

    step_index = spec.get("step_index")
    if isinstance(step_index, bool) or not isinstance(step_index, int):
        raise ValueError("correction.step_index must be an integer")
    if not 0 <= step_index < len(skill.steps):
        raise ValueError("correction.step_index is outside the skill procedure")
    error_class = spec.get("error_class")
    if not isinstance(error_class, str) or not error_class:
        raise ValueError("correction.error_class must be a non-empty string")
    corrected_raw = spec.get("corrected_steps")
    if not isinstance(corrected_raw, list) or not corrected_raw:
        raise ValueError("correction.corrected_steps must be a non-empty array")
    corrected_steps = [Action.from_dict(item).to_dict() for item in corrected_raw]
    original_step = skill.steps[step_index].to_dict()

    existing = matching_correction(memory, skill, step_index, original_step, error_class)
    if existing is not None and existing.get("corrected_steps") == corrected_steps:
        return existing, False

    fingerprint = correction_fingerprint(skill, step_index, original_step, corrected_steps, error_class)
    record = {
        "id": "correction-" + fingerprint[:12],
        "created_at": int(time.time() if now is None else now),
        "app": skill.app,
        "task": skill.task,
        "variant": skill.variant,
        "source_skill_id": skill.id,
        "step_index": step_index,
        "error_class": error_class,
        "original_step": original_step,
        "original_step_key": action_key(original_step),
        "observed_step": dict(spec.get("observed_step", {})) if isinstance(spec.get("observed_step", {}), Mapping) else {},
        "corrected_steps": corrected_steps,
        "correction_source": str(spec.get("correction_source", "human-demonstration")),
        "verified": False,
        "verification_required": True,
    }
    return record, True


def apply_correction(skill: Skill, record: Mapping[str, Any]) -> Skill:
    """Return an unverified revised skill with the failed step range replaced."""

    step_index = record.get("step_index")
    if not isinstance(step_index, int) or not 0 <= step_index < len(skill.steps):
        raise ValueError("correction record step_index is outside the skill procedure")
    corrected_steps = [Action.from_dict(item) for item in record.get("corrected_steps", [])]
    if not corrected_steps:
        raise ValueError("correction record has no corrected_steps")
    revised_steps = list(skill.steps[:step_index]) + corrected_steps + list(skill.steps[step_index + 1 :])
    semantic = {
        "app": skill.app,
        "task": skill.task,
        "variant": skill.variant,
        "parameters": skill.parameters,
        "preconditions": skill.preconditions,
        "steps": [step.to_dict() for step in revised_steps],
        "expected": skill.expected,
    }
    fingerprint = hashlib.sha256(_canonical(semantic).encode("utf-8")).hexdigest()
    return dataclasses.replace(
        skill,
        id="%s-corrected-%s" % (skill.id, fingerprint[:8]),
        steps=revised_steps,
        verified=False,
        pass_rate=0.0,
        fingerprint=fingerprint,
    )


def learn_skill_correction(
    skill: Skill,
    spec: Mapping[str, Any],
    memory_path: Path,
) -> Tuple[Skill, Dict[str, Any], bool]:
    """Persist a correction, apply it, and force downstream re-verification."""

    memory = load_correction_memory(memory_path)
    record, appended = make_correction_record(skill, spec, memory)
    if appended:
        memory.append(record)
        write_correction_memory(memory_path, memory)
    return apply_correction(skill, record), record, appended


__all__ = [
    "apply_correction",
    "learn_skill_correction",
    "load_correction_memory",
    "make_correction_record",
    "matching_correction",
    "write_correction_memory",
]
