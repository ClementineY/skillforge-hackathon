"""A tiny, deterministic spreadsheet sandbox used to verify induced skills.

This deliberately models only a handful of Calc-like actions.  It is small
enough to run in tests and CI, while preserving the useful property of GUI
verification: a step must execute and the resulting state must be observable.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, Mapping, Optional, Tuple

from .models import Action


_CELL_RE = re.compile(r"^[A-Z]+[1-9][0-9]*$")
_SUM_RE = re.compile(
    r"^=SUM\(([A-Z]+)([1-9][0-9]*):([A-Z]+)([1-9][0-9]*)\)$",
    re.IGNORECASE,
)
_ADD_RE = re.compile(
    r"^=([A-Z]+[1-9][0-9]*)\+([A-Z]+[1-9][0-9]*)$", re.IGNORECASE
)


class SandboxActionError(ValueError):
    """Raised when an action cannot be executed in the current sandbox state."""


class MiniCalcSandbox:
    """In-memory Calc-like application with inspectable state."""

    def __init__(self, initial_state: Optional[Mapping[str, Any]] = None) -> None:
        self.reset(initial_state or {})

    def reset(self, initial_state: Mapping[str, Any]) -> None:
        """Reset to an independent, normalized copy of ``initial_state``."""

        if not isinstance(initial_state, Mapping):
            raise ValueError("initial_state must be a mapping")

        raw_cells = initial_state.get("cells", {})
        if not isinstance(raw_cells, Mapping):
            raise ValueError("initial_state.cells must be a mapping")

        cells: Dict[str, Dict[str, Any]] = {}
        for raw_name, raw_record in raw_cells.items():
            name = self._cell_name(raw_name)
            if isinstance(raw_record, Mapping):
                cells[name] = copy.deepcopy(dict(raw_record))
            else:
                # Accept the convenient {"A1": 2} fixture shorthand.
                cells[name] = {"value": copy.deepcopy(raw_record)}

        selected = initial_state.get("selected", initial_state.get("selected_cell"))
        if selected is not None:
            selected = self._cell_name(selected)

        saved = initial_state.get("saved", False)
        if not isinstance(saved, bool):
            raise ValueError("initial_state.saved must be a boolean")

        self._state: Dict[str, Any] = {
            "cells": cells,
            "selected": selected,
            "saved": saved,
        }

        # Preserve extra observable application state for subset preconditions.
        for key, value in initial_state.items():
            if key not in {"cells", "selected", "selected_cell", "saved"}:
                self._state[key] = copy.deepcopy(value)

    def execute(self, action: Action) -> None:
        """Execute one action or raise :class:`SandboxActionError`."""

        kind = getattr(action, "kind", None)
        raw_args = getattr(action, "args", None)
        if not isinstance(kind, str) or not kind:
            raise SandboxActionError("action kind must be a non-empty string")
        if not isinstance(raw_args, Mapping):
            raise SandboxActionError("action args must be a mapping")
        args = dict(raw_args)

        handlers = {
            "select_cell": self._select_cell,
            "type_text": self._type_text,
            "enter_formula": self._enter_formula,
            "format_cell": self._format_cell,
            "save": self._save,
        }
        handler = handlers.get(kind)
        if handler is None:
            supported = ", ".join(sorted(handlers))
            raise SandboxActionError(
                "unknown action {!r}; supported actions: {}".format(kind, supported)
            )
        handler(args)

    def snapshot(self) -> Dict[str, Any]:
        """Return a copy, so callers cannot mutate sandbox state."""

        return copy.deepcopy(self._state)

    def matches(self, expected: Mapping[str, Any]) -> Tuple[bool, str]:
        """Check whether ``expected`` is a recursive subset of current state."""

        if not isinstance(expected, Mapping):
            return False, "expected state must be a mapping"
        mismatch = _subset_mismatch(self._state, expected, "state")
        if mismatch is None:
            return True, "matched expected state"
        return False, mismatch

    def _select_cell(self, args: Dict[str, Any]) -> None:
        self._require_exact_args("select_cell", args, {"cell"})
        self._state["selected"] = self._cell_name(args["cell"])

    def _type_text(self, args: Dict[str, Any]) -> None:
        self._require_exact_args("type_text", args, {"text"})
        cell = self._selected_cell("type_text")
        text = args["text"]
        if not isinstance(text, (str, int, float)) or isinstance(text, bool):
            raise SandboxActionError("type_text.text must be text or a number")

        value = _parse_typed_value(str(text))
        record = copy.deepcopy(self._state["cells"].get(cell, {}))
        record["value"] = value
        record.pop("formula", None)
        self._state["cells"][cell] = record

    def _enter_formula(self, args: Dict[str, Any]) -> None:
        self._require_exact_args("enter_formula", args, {"expression"})
        cell = self._selected_cell("enter_formula")
        expression = args["expression"]
        if not isinstance(expression, str):
            raise SandboxActionError("enter_formula.expression must be a string")

        expression = expression.strip().upper()
        value = self._evaluate_formula(expression)
        record = copy.deepcopy(self._state["cells"].get(cell, {}))
        record.update({"value": value, "formula": expression})
        self._state["cells"][cell] = record

    def _format_cell(self, args: Dict[str, Any]) -> None:
        self._require_exact_args("format_cell", args, {"cell", "style"})
        cell = self._cell_name(args["cell"])
        style = args["style"]
        if not isinstance(style, (str, Mapping)):
            raise SandboxActionError("format_cell.style must be a string or mapping")
        record = copy.deepcopy(self._state["cells"].get(cell, {}))
        record["format"] = copy.deepcopy(dict(style) if isinstance(style, Mapping) else style)
        self._state["cells"][cell] = record

    def _save(self, args: Dict[str, Any]) -> None:
        self._require_exact_args("save", args, set())
        self._state["saved"] = True

    def _evaluate_formula(self, expression: str) -> Any:
        sum_match = _SUM_RE.fullmatch(expression)
        if sum_match:
            first_col, first_row, last_col, last_row = sum_match.groups()
            if first_col.upper() != last_col.upper():
                raise SandboxActionError("SUM ranges must stay within one column")
            start, end = int(first_row), int(last_row)
            if start > end:
                raise SandboxActionError("SUM range start must not follow its end")
            values = [
                self._numeric_cell("{}{}".format(first_col.upper(), row))
                for row in range(start, end + 1)
            ]
            return _normalize_number(sum(values))

        add_match = _ADD_RE.fullmatch(expression)
        if add_match:
            left, right = add_match.groups()
            return _normalize_number(
                self._numeric_cell(left.upper()) + self._numeric_cell(right.upper())
            )

        raise SandboxActionError(
            "unsupported formula {!r}; use =SUM(A1:A2) or =A1+A2".format(expression)
        )

    def _numeric_cell(self, cell: str) -> float:
        value = self._state["cells"].get(cell, {}).get("value", 0)
        if value is None or value == "":
            return 0.0
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SandboxActionError("cell {} is not numeric".format(cell))
        return float(value)

    def _selected_cell(self, action: str) -> str:
        selected = self._state.get("selected")
        if selected is None:
            raise SandboxActionError("{} requires a selected cell".format(action))
        return selected

    @staticmethod
    def _cell_name(value: Any) -> str:
        if not isinstance(value, str) or not _CELL_RE.fullmatch(value.strip().upper()):
            raise SandboxActionError("invalid cell reference {!r}".format(value))
        return value.strip().upper()

    @staticmethod
    def _require_exact_args(action: str, args: Dict[str, Any], expected: set) -> None:
        actual = set(args)
        missing = expected - actual
        unknown = actual - expected
        if missing:
            raise SandboxActionError(
                "{} missing argument(s): {}".format(action, ", ".join(sorted(missing)))
            )
        if unknown:
            raise SandboxActionError(
                "{} has unknown argument(s): {}".format(
                    action, ", ".join(sorted(unknown))
                )
            )


def _parse_typed_value(text: str) -> Any:
    stripped = text.strip()
    if re.fullmatch(r"[+-]?[0-9]+", stripped):
        return int(stripped)
    if re.fullmatch(r"[+-]?(?:[0-9]+\.[0-9]*|[0-9]*\.[0-9]+)", stripped):
        return float(stripped)
    return text


def _normalize_number(value: float) -> Any:
    return int(value) if value.is_integer() else value


def _subset_mismatch(actual: Any, expected: Any, path: str) -> Optional[str]:
    """Return the first human-readable recursive-subset mismatch, if any."""

    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            return "{} expected a mapping, got {!r}".format(path, actual)
        for key, expected_value in expected.items():
            if key not in actual:
                return "{}.{} is missing".format(path, key)
            mismatch = _subset_mismatch(
                actual[key], expected_value, "{}.{}".format(path, key)
            )
            if mismatch is not None:
                return mismatch
        return None

    # Cell fixture shorthand: expected {"cells": {"A1": 2}} should match the
    # richer observable record {"A1": {"value": 2, ...}}.
    if isinstance(actual, Mapping) and "value" in actual:
        actual = actual["value"]

    # ``bool`` subclasses ``int`` in Python.  State verification must not let
    # ``True`` satisfy an expected ``1`` (or ``False`` satisfy ``0``).
    if isinstance(actual, bool) or isinstance(expected, bool):
        if type(actual) is type(expected) and actual == expected:
            return None
        return "{} expected {!r}, got {!r}".format(path, expected, actual)

    if isinstance(actual, (int, float)):
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if float(actual) == float(expected):
                return None
    elif actual == expected:
        return None

    return "{} expected {!r}, got {!r}".format(path, expected, actual)
