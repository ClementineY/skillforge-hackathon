"""Small JSON/JSONL helpers with user-facing validation errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Type, TypeVar


T = TypeVar("T")


def read_json_records(path: Path, model: Type[T]) -> List[T]:
    """Read a JSON array or JSONL file and construct ``model`` records."""

    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError("could not read {}: {}".format(source, exc)) from exc

    if not text.strip():
        raise ValueError("{} is empty".format(source))

    try:
        if source.suffix.lower() == ".jsonl":
            records = []
            for line_number, line in enumerate(text.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "{}:{} is not valid JSON: {}".format(source, line_number, exc.msg)
                    ) from exc
        else:
            records = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "{} is not valid JSON at line {}, column {}: {}".format(
                source, exc.lineno, exc.colno, exc.msg
            )
        ) from exc

    if not isinstance(records, list):
        raise ValueError("{} must contain a JSON array (or use .jsonl)".format(source))

    parsed: List[T] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError("{} record {} must be an object".format(source, index + 1))
        try:
            parsed.append(model.from_dict(record))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "{} record {} is invalid: {}".format(source, index + 1, exc)
            ) from exc
    return parsed


def write_json(path: Path, value: Any) -> None:
    """Write stable, readable JSON and create the parent directory."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_records(path: Path, records: List[Any]) -> None:
    write_json(path, [record.to_dict() for record in records])


__all__ = ["read_json_records", "write_json", "write_records"]
