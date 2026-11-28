"""Deterministic induction of parameterized skills from repeated trajectories."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, MutableSet, Optional, Sequence, Tuple

from .models import Action, Skill, Trajectory, render_template


GroupKey = Tuple[str, str, str]


# Template inference is a bounded search because ambiguous one-character inputs
# can otherwise yield exponentially many equivalent tokenizations.  GUI labels,
# formulas, and state keys are small; these limits are deliberately generous
# for that domain while keeping malformed/adversarial records predictable.
_MAX_TEMPLATE_STATES = 8192
_MAX_KEY_TEMPLATES = 1024
_MAX_MAPPING_STATES = 4096


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _same(values: Sequence[Any]) -> bool:
    first = _canonical(values[0])
    return all(_canonical(value) == first for value in values[1:])


def _typename(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _input_names(traces: Sequence[Trajectory]) -> List[str]:
    common = set(traces[0].inputs)
    for trace in traces[1:]:
        common.intersection_update(trace.inputs)
    return sorted(common)


def _varying_input_names(traces: Sequence[Trajectory]) -> List[str]:
    return [
        name
        for name in _input_names(traces)
        if not _same([trace.inputs[name] for trace in traces])
    ]


def _exact_parameter(
    values: Sequence[Any], traces: Sequence[Trajectory], candidate_names: Sequence[str]
) -> str:
    for name in candidate_names:
        if all(_canonical(value) == _canonical(trace.inputs[name]) for value, trace in zip(values, traces)):
            return name
    return ""


def _parameter_text(value: Any) -> str:
    """Return the text used by embedded rendering, or ``""`` if unsupported."""

    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    rendered = str(value)
    return rendered if rendered else ""


def _template_from_tokens(tokens: Sequence[Tuple[str, str]]) -> str:
    parts: List[str] = []
    literal: List[str] = []
    for kind, value in tokens:
        if kind == "literal":
            literal.append(value)
            continue
        if literal:
            parts.append("".join(literal))
            literal = []
        parts.append("{{%s}}" % value)
    if literal:
        parts.append("".join(literal))
    return "".join(parts)


def _embedded_parameter_template(
    values: Sequence[Any], traces: Sequence[Trajectory], candidate_names: Sequence[str]
) -> str:
    """Infer one shared positional template across all observed strings.

    Each search state is a tuple containing the current character position for
    every trace.  A parameter transition is legal only when that parameter's
    value occurs at every corresponding position; a literal transition is
    legal only when all traces share the same next character.  This retains
    parameter identity when values overlap or happen to be equal in one trace.
    """

    if not all(isinstance(value, str) for value in values):
        return ""

    parameter_values: List[Tuple[str, Tuple[str, ...]]] = []
    for name in candidate_names:
        rendered = tuple(_parameter_text(trace.inputs[name]) for trace in traces)
        if not all(rendered):
            continue
        parameter_values.append((name, rendered))
    parameter_values.sort(key=lambda item: (-len(item[1][0]), item[0]))
    if not parameter_values:
        return ""

    targets = tuple(values)
    terminal = tuple(len(value) for value in targets)
    memo: Dict[
        Tuple[int, ...], Optional[Tuple[Tuple[str, str], ...]]
    ] = {terminal: ()}

    def transitions(
        positions: Tuple[int, ...]
    ) -> List[Tuple[Tuple[str, str], Tuple[int, ...]]]:
        options: List[Tuple[Tuple[str, str], Tuple[int, ...]]] = []
        # Match the previous implementation's useful longest-value preference;
        # the name is a stable tie-breaker for equal rendered values.
        for name, rendered in parameter_values:
            if all(
                targets[index].startswith(rendered[index], positions[index])
                for index in range(len(targets))
            ):
                advanced = tuple(
                    positions[index] + len(rendered[index])
                    for index in range(len(targets))
                )
                options.append((("parameter", name), advanced))

        if all(positions[index] < len(targets[index]) for index in range(len(targets))):
            character = targets[0][positions[0]]
            if all(
                targets[index][positions[index]] == character
                for index in range(1, len(targets))
            ):
                advanced = tuple(position + 1 for position in positions)
                options.append((("literal", character), advanced))
        return options

    # Explicit depth-first frames avoid Python's recursion limit for long
    # narration strings while retaining ordered backtracking and memoization.
    start = tuple(0 for _ in targets)
    stack: List[
        Tuple[
            Tuple[int, ...],
            List[Tuple[Tuple[str, str], Tuple[int, ...]]],
            int,
        ]
    ] = [(start, transitions(start), 0)]
    discovered = 1
    exhausted = False
    while stack:
        positions, options, option_index = stack[-1]
        if positions in memo:
            stack.pop()
            continue
        if option_index >= len(options):
            memo[positions] = None
            stack.pop()
            continue

        token, advanced = options[option_index]
        if advanced in memo:
            stack[-1] = (positions, options, option_index + 1)
            suffix = memo[advanced]
            if suffix is not None:
                memo[positions] = (token,) + suffix
            continue
        if discovered >= _MAX_TEMPLATE_STATES:
            exhausted = True
            break
        discovered += 1
        stack.append((advanced, transitions(advanced), 0))

    tokens = None if exhausted else memo.get(start)
    if not tokens or not any(kind == "parameter" for kind, _ in tokens):
        return ""
    template = _template_from_tokens(tokens)
    try:
        if all(
            render_template(template, trace.inputs) == value
            for trace, value in zip(traces, values)
        ):
            return template
    except (KeyError, TypeError, ValueError):
        pass
    return ""


def _reference_template_candidates(
    value: str, trace: Trajectory, candidate_names: Sequence[str]
) -> List[str]:
    """Return bounded positional tokenizations of one mapping key.

    Mapping-key correspondence is not known yet, so equal inputs in the first
    trace must retain multiple possible parameter identities.  Dynamic
    programming keeps only a bounded, deterministic prefix of those paths.
    """

    parameters: List[Tuple[str, str]] = []
    for name in candidate_names:
        rendered = _parameter_text(trace.inputs[name])
        if rendered:
            parameters.append((name, rendered))
    parameters.sort(key=lambda item: (-len(item[1]), item[0]))

    # Each entry is (transition-rank path, token path).  Parameter transitions
    # precede the literal transition, preserving longest-first behavior.
    paths: Dict[int, List[Tuple[Tuple[int, ...], Tuple[Tuple[str, str], ...]]]] = {
        len(value): [((), ())]
    }
    for position in range(len(value) - 1, -1, -1):
        options: List[Tuple[Tuple[int, ...], Tuple[Tuple[str, str], ...]]] = []
        for rank, (name, rendered) in enumerate(parameters):
            if not value.startswith(rendered, position):
                continue
            for suffix_rank, suffix_tokens in paths.get(position + len(rendered), []):
                options.append(
                    ((rank,) + suffix_rank, (("parameter", name),) + suffix_tokens)
                )
        literal_rank = len(parameters)
        for suffix_rank, suffix_tokens in paths.get(position + 1, []):
            options.append(
                (
                    (literal_rank,) + suffix_rank,
                    (("literal", value[position]),) + suffix_tokens,
                )
            )

        options.sort(key=lambda item: (item[0], _template_from_tokens(item[1])))
        unique: List[Tuple[Tuple[int, ...], Tuple[Tuple[str, str], ...]]] = []
        seen = set()
        for option in options:
            template = _template_from_tokens(option[1])
            if template in seen:
                continue
            seen.add(template)
            unique.append(option)
            if len(unique) >= _MAX_KEY_TEMPLATES:
                break
        paths[position] = unique

    return [_template_from_tokens(tokens) for _, tokens in paths.get(0, [])]


def _mapping_key_options(
    key: Any,
    values: Sequence[Mapping[Any, Any]],
    traces: Sequence[Trajectory],
    candidate_names: Sequence[str],
) -> List[Tuple[Any, Tuple[Any, ...]]]:
    """Find normalized templates whose renderings select one key per mapping."""

    raw_candidates: List[Any] = []
    if isinstance(key, str):
        raw_candidates.extend(
            _reference_template_candidates(key, traces[0], candidate_names)
        )
        # The bounded tokenization list may be saturated by ambiguous
        # parameter paths; a shared literal key must always remain available.
        raw_candidates.append(key)
    else:
        for name in candidate_names:
            if _canonical(key) == _canonical(traces[0].inputs[name]):
                raw_candidates.append("{{%s}}" % name)
        raw_candidates.append(key)

    options: List[Tuple[Any, Tuple[Any, ...]]] = []
    seen = set()
    for normalized_key in raw_candidates:
        signature = _canonical(normalized_key)
        if signature in seen:
            continue
        seen.add(signature)
        try:
            hash(normalized_key)
            rendered_keys = tuple(
                render_template(normalized_key, trace.inputs) for trace in traces
            )
            for rendered_key in rendered_keys:
                hash(rendered_key)
        except (KeyError, TypeError, ValueError):
            continue
        if rendered_keys[0] != key:
            continue
        if all(rendered_key in mapping for rendered_key, mapping in zip(rendered_keys, values)):
            options.append((normalized_key, rendered_keys))
    return options


def _normalize_mappings(
    values: Sequence[Mapping[Any, Any]],
    traces: Sequence[Trajectory],
    candidate_names: Sequence[str],
    path: str,
) -> List[Dict[Any, Any]]:
    """Align mapping entries through a bounded one-to-one template assignment."""

    sizes = [len(value) for value in values]
    if len(set(sizes)) != 1:
        raise _difference_error(path + ".<keys>", values, traces)

    groups: List[Tuple[Any, List[Tuple[Any, Tuple[Any, ...]]]]] = []
    for key in sorted(values[0], key=_canonical):
        options = _mapping_key_options(key, values, traces, candidate_names)
        if not options:
            raise _difference_error(path + ".<keys>", values, traces)
        groups.append((key, options))

    # Constrained keys first reduces branching; the canonical key keeps the
    # result independent of source mapping insertion order.
    groups.sort(key=lambda item: (len(item[1]), _canonical(item[0])))
    used = [set() for _ in traces]
    normalized_keys = set()
    chosen: List[Tuple[Any, Tuple[Any, ...]]] = []
    failed = set()
    states = [0]

    def state_key(index: int) -> Tuple[Any, ...]:
        return (
            index,
            tuple(
                tuple(sorted((_canonical(key) for key in trace_keys)))
                for trace_keys in used
            ),
            tuple(sorted(_canonical(key) for key in normalized_keys)),
        )

    def assign(index: int) -> bool:
        if index == len(groups):
            return True
        signature = state_key(index)
        if signature in failed:
            return False
        if states[0] >= _MAX_MAPPING_STATES:
            return False
        states[0] += 1

        for normalized_key, rendered_keys in groups[index][1]:
            if normalized_key in normalized_keys:
                continue
            if any(key in used[trace_index] for trace_index, key in enumerate(rendered_keys)):
                continue
            normalized_keys.add(normalized_key)
            for trace_index, rendered_key in enumerate(rendered_keys):
                used[trace_index].add(rendered_key)
            chosen.append((normalized_key, rendered_keys))
            if assign(index + 1):
                return True
            chosen.pop()
            for trace_index, rendered_key in enumerate(rendered_keys):
                used[trace_index].remove(rendered_key)
            normalized_keys.remove(normalized_key)

        failed.add(signature)
        return False

    if not assign(0):
        raise _difference_error(path + ".<keys>", values, traces)

    normalized: List[Dict[Any, Any]] = [dict() for _ in traces]
    for normalized_key, rendered_keys in chosen:
        for index, rendered_key in enumerate(rendered_keys):
            normalized[index][normalized_key] = values[index][rendered_key]
    return normalized


def _difference_error(path: str, values: Sequence[Any], traces: Sequence[Trajectory]) -> ValueError:
    samples = ", ".join(
        "%s=%s" % (trace.id, _canonical(value)) for trace, value in zip(traces, values)
    )
    return ValueError(
        "cannot induce group %s/%s/%s: values diverge at %s and no common named input "
        "explains the difference (%s)"
        % (traces[0].app, traces[0].task, traces[0].variant, path, samples)
    )


def _generalize(
    values: Sequence[Any],
    traces: Sequence[Trajectory],
    candidate_names: Sequence[str],
    used: MutableSet[str],
    path: str,
) -> Any:
    if _same(values):
        return values[0]

    exact = _exact_parameter(values, traces, candidate_names)
    if exact:
        used.add(exact)
        return "{{%s}}" % exact

    embedded = _embedded_parameter_template(values, traces, candidate_names)
    if embedded:
        for name in candidate_names:
            if "{{%s}}" % name in embedded:
                used.add(name)
        return embedded

    if all(isinstance(value, Mapping) for value in values):
        key_sets = [set(value) for value in values]
        if all(keys == key_sets[0] for keys in key_sets[1:]):
            return {
                key: _generalize(
                    [value[key] for value in values],
                    traces,
                    candidate_names,
                    used,
                    "%s.%s" % (path, key),
                )
                for key in sorted(key_sets[0], key=str)
            }

        # End-state assertions often use a cell, filename, or layer name as a
        # mapping key.  Align keys across traces before choosing placeholder
        # identities: one trace can legitimately give two parameters the same
        # value, so normalizing each mapping in isolation is ambiguous.
        normalized = _normalize_mappings(values, traces, candidate_names, path)

        normalized_sets = [set(value) for value in normalized]
        if not all(keys == normalized_sets[0] for keys in normalized_sets[1:]):
            raise _difference_error(path + ".<keys>", values, traces)
        result: Dict[Any, Any] = {}
        for key in sorted(normalized_sets[0], key=str):
            if isinstance(key, str):
                for name in candidate_names:
                    if "{{%s}}" % name in key:
                        used.add(name)
            result[key] = _generalize(
                [value[key] for value in normalized],
                traces,
                candidate_names,
                used,
                "%s[%s]" % (path, key),
            )
        return result

    if all(isinstance(value, list) for value in values):
        lengths = [len(value) for value in values]
        if len(set(lengths)) != 1:
            raise _difference_error(path + ".length", lengths, traces)
        return [
            _generalize(
                [value[index] for value in values],
                traces,
                candidate_names,
                used,
                "%s[%d]" % (path, index),
            )
            for index in range(lengths[0])
        ]

    raise _difference_error(path, values, traces)


def _parameter_schema(name: str, traces: Sequence[Trajectory]) -> Dict[str, Any]:
    values = [trace.inputs[name] for trace in traces]
    types = sorted({_typename(value) for value in values})
    examples: List[Any] = []
    seen = set()
    for value in values:
        encoded = _canonical(value)
        if encoded not in seen:
            examples.append(value)
            seen.add(encoded)
    return {
        "type": types[0] if len(types) == 1 else "json",
        "required": True,
        "examples": examples,
    }


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "skill"


def _induce_group(traces: Sequence[Trajectory]) -> Skill:
    if len(traces) < 2:
        raise ValueError("at least two trajectories are required to induce a skill")

    traces = sorted(traces, key=lambda trace: trace.id)
    first = traces[0]
    counts = [len(trace.steps) for trace in traces]
    if len(set(counts)) != 1:
        detail = ", ".join("%s=%d" % (trace.id, count) for trace, count in zip(traces, counts))
        raise ValueError(
            "cannot induce group %s/%s/%s: step counts diverge (%s)"
            % (first.app, first.task, first.variant, detail)
        )
    for index in range(counts[0]):
        kinds = [trace.steps[index].kind for trace in traces]
        if len(set(kinds)) != 1:
            detail = ", ".join("%s=%s" % (trace.id, kind) for trace, kind in zip(traces, kinds))
            raise ValueError(
                "cannot induce group %s/%s/%s: action kinds diverge at steps[%d] (%s)"
                % (first.app, first.task, first.variant, index, detail)
            )

    candidates = _varying_input_names(traces)
    used: MutableSet[str] = set()
    preconditions = _generalize(
        [trace.preconditions for trace in traces], traces, candidates, used, "preconditions"
    )
    steps = [
        Action(
            kind=first.steps[index].kind,
            args=_generalize(
                [trace.steps[index].args for trace in traces],
                traces,
                candidates,
                used,
                "steps[%d].args" % index,
            ),
        )
        for index in range(counts[0])
    ]
    expected = _generalize([trace.expected for trace in traces], traces, candidates, used, "expected")
    parameters = {name: _parameter_schema(name, traces) for name in sorted(used)}

    semantic = {
        "app": first.app,
        "task": first.task,
        "variant": first.variant,
        "parameters": {name: {"type": spec["type"], "required": True} for name, spec in parameters.items()},
        "preconditions": preconditions,
        "steps": [step.to_dict() for step in steps],
        "expected": expected,
    }
    fingerprint = hashlib.sha256(_canonical(semantic).encode("utf-8")).hexdigest()
    skill_id = "%s-%s" % (_slug(first.task), fingerprint[:12])
    name = first.task.replace("_", " ").replace("-", " ").strip().title() or "Induced Skill"
    return Skill(
        id=skill_id,
        name=name,
        app=first.app,
        task=first.task,
        variant=first.variant,
        description=first.description,
        parameters=parameters,
        preconditions=preconditions,
        steps=steps,
        expected=expected,
        source_trace_ids=[trace.id for trace in traces],
        fingerprint=fingerprint,
    )


def induce_skills(trajectories: Iterable[Trajectory]) -> List[Skill]:
    """Group compatible trajectories and induce one deterministic skill each.

    Singleton groups are intentionally skipped: one demonstration cannot show
    which values are parameters.  Groups with multiple but incompatible traces
    fail loudly and identify the exact divergent path.
    """

    groups: Dict[GroupKey, List[Trajectory]] = defaultdict(list)
    seen_ids = set()
    for trajectory in trajectories:
        if not isinstance(trajectory, Trajectory):
            raise ValueError("induce_skills expects Trajectory objects")
        if trajectory.id in seen_ids:
            raise ValueError("duplicate trajectory id %r" % trajectory.id)
        seen_ids.add(trajectory.id)
        groups[(trajectory.app, trajectory.task, trajectory.variant)].append(trajectory)

    skills: List[Skill] = []
    for key in sorted(groups):
        traces = groups[key]
        if len(traces) >= 2:
            skills.append(_induce_group(traces))
    return skills
