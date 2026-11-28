"""Deterministic synthetic screen-recording fixture generation.

The generated videos are intentionally simple and self-labeled.  They are not a
realism claim; they are controlled end-to-end inputs for validating extraction
metrics, schema conversion, coordinate grounding, and Holo integration.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .videoextract import VideoExtractionError

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None
    np = None


WIDTH = 640
HEIGHT = 360
FPS = 5.0


@dataclass(frozen=True)
class SyntheticFixtureConfig:
    query: str = "Linux"
    input_x: int = 70
    input_y: int = 86
    input_width: int = 380
    cursor_start_x: int = 500
    cursor_start_y: int = 285
    typing_interval_s: float = 0.30
    submit_method: str = "enter"  # enter or button

    @property
    def input_click(self) -> Tuple[int, int]:
        return self.input_x + 80, self.input_y + 8

    @property
    def button_bounds(self) -> Tuple[int, int, int, int]:
        x1 = self.input_x + self.input_width + 12
        return x1, self.input_y, x1 + 90, self.input_y + 40

    @property
    def button_click(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.button_bounds
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def typing_start(self) -> float:
        return 1.52

    @property
    def typing_end(self) -> float:
        return self.typing_start + max(1, len(self.query)) * self.typing_interval_s + 0.20

    @property
    def submit_time(self) -> float:
        return self.typing_end + 0.25

    @property
    def results_time(self) -> float:
        return self.submit_time + (0.22 if self.submit_method == "enter" else 0.30)

    @property
    def duration(self) -> float:
        return self.results_time + 1.15

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "input_x": self.input_x,
            "input_y": self.input_y,
            "input_width": self.input_width,
            "cursor_start_x": self.cursor_start_x,
            "cursor_start_y": self.cursor_start_y,
            "typing_interval_s": self.typing_interval_s,
            "submit_method": self.submit_method,
        }

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "SyntheticFixtureConfig":
        return cls(**{key: value[key] for key in cls().to_dict() if key in value})


def _require_cv() -> None:
    if cv2 is None or np is None:
        raise VideoExtractionError(
            "synthetic fixtures require optional packages: opencv-python-headless numpy pillow"
        )


def _draw_cursor(frame, x: int, y: int, click_ring: bool = False) -> None:
    points = np.array([(x, y), (x + 4, y + 26), (x + 11, y + 18), (x + 18, y + 28), (x + 23, y + 24), (x + 16, y + 14), (x + 28, y + 14)], dtype=np.int32)
    cv2.fillPoly(frame, [points], (35, 35, 35))
    cv2.polylines(frame, [points], True, (245, 245, 245), 2)
    # Tutorial recordings often use a cursor highlight.  The red tip is a
    # deliberate, documented constraint that lets local CV ground click
    # coordinates instead of trusting noisy vision-model coordinates.
    cv2.circle(frame, (x, y), 4, (20, 20, 240), -1)
    if click_ring:
        cv2.circle(frame, (x + 2, y + 2), 20, (35, 35, 235), 3)


def _draw_home(frame, focused: bool, typed: str, config: SyntheticFixtureConfig) -> None:
    cv2.rectangle(frame, (0, 0), (WIDTH, 58), (238, 238, 238), -1)
    cv2.putText(frame, "MiniSearch", (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    border = (35, 100, 235) if focused else (135, 135, 135)
    thickness = 3 if focused else 1
    x1, y1 = config.input_x, config.input_y
    x2, y2 = config.input_x + config.input_width, config.input_y + 40
    cv2.rectangle(frame, (x1, y1), (x2, y2), border, thickness)
    cv2.putText(frame, typed, (x1 + 12, y1 + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
    bx1, by1, bx2, by2 = config.button_bounds
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (230, 230, 230), -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (135, 135, 135), 1)
    cv2.putText(frame, "Search", (bx1 + 12, by1 + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (45, 45, 45), 1, cv2.LINE_AA)
    if focused and int(FPS * 2) % 2:
        cursor_x = x1 + 14 + int(len(typed) * 13)
        cv2.line(frame, (cursor_x, y1 + 8), (cursor_x, y1 + 33), (20, 20, 20), 1)


def _draw_results(frame, query: str) -> None:
    cv2.rectangle(frame, (0, 0), (WIDTH, 58), (238, 238, 238), -1)
    cv2.putText(frame, "MiniSearch results", (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(frame, "Results for: " + query, (70, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(frame, query + " - overview", (70, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (25, 80, 190), 2, cv2.LINE_AA)
    cv2.putText(frame, "A synthetic result page used for extractor validation.", (70, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (65, 65, 65), 1, cv2.LINE_AA)


def _interpolate(start: Tuple[int, int], end: Tuple[int, int], progress: float) -> Tuple[int, int]:
    progress = max(0.0, min(1.0, progress))
    return int(start[0] + (end[0] - start[0]) * progress), int(start[1] + (end[1] - start[1]) * progress)


def _frame_at(timestamp: float, config: SyntheticFixtureConfig):
    _require_cv()
    frame = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    input_click = config.input_click
    button_click = config.button_click
    start = (config.cursor_start_x, config.cursor_start_y)
    typed = ""
    focused = False
    results = False
    click_ring = False

    if timestamp < 1.20:
        x, y = _interpolate(start, input_click, timestamp / 1.20)
    elif timestamp < config.typing_start:
        x, y = input_click
        focused = timestamp >= 1.28
        click_ring = 1.18 <= timestamp <= 1.46
    elif timestamp < config.typing_end:
        x, y = input_click
        focused = True
        elapsed = max(0.0, timestamp - config.typing_start)
        count = min(len(config.query), int(elapsed / config.typing_interval_s) + 1)
        typed = config.query[:count]
    elif timestamp < config.submit_time:
        x, y = input_click
        focused = True
        typed = config.query
    elif timestamp < config.results_time:
        focused = True
        typed = config.query
        if config.submit_method == "button":
            progress = (timestamp - config.submit_time) / max(0.01, config.results_time - config.submit_time)
            x, y = _interpolate(input_click, button_click, progress)
            click_ring = timestamp >= config.submit_time + 0.10
        else:
            x, y = input_click
    else:
        x, y = button_click if config.submit_method == "button" else input_click
        results = True

    if results:
        _draw_results(frame, config.query)
    else:
        _draw_home(frame, focused, typed, config)
    _draw_cursor(frame, x, y, click_ring=click_ring)
    return frame


def generate_synthetic_fixture(
    output_dir: Path,
    query: str = "Linux",
    config: SyntheticFixtureConfig = None,
) -> Dict[str, Any]:
    """Write a controlled typing/search video and matching action ground truth."""

    _require_cv()
    if config is None:
        config = SyntheticFixtureConfig(query=query)
    if config.submit_method not in {"enter", "button"}:
        raise ValueError("submit_method must be enter or button")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", config.query).strip("_").lower() or "query"
    video_path = output / "synthetic_search_{}.mp4".format(slug)
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        raise VideoExtractionError("could not create synthetic video {}".format(video_path))
    frame_count = int(FPS * config.duration) + 1
    for index in range(frame_count):
        writer.write(_frame_at(index / FPS, config))
    writer.release()

    click_x, click_y = config.input_click
    ground_truth = [
        {
            "kind": "click",
            "args": {"x": click_x, "y": click_y, "target": "search input"},
            "time": 1.22,
            "window": [1.18, 1.46],
        },
        {
            "kind": "type_text",
            "args": {"text": config.query, "target": "search input"},
            "time": config.typing_start + config.typing_interval_s,
            "window": [config.typing_start, config.typing_end],
        },
    ]
    if config.submit_method == "enter":
        ground_truth.append(
            {
                "kind": "press_key",
                "args": {"key": "Enter"},
                "time": config.submit_time,
                "window": [config.submit_time - 0.05, config.results_time],
            }
        )
    else:
        button_x, button_y = config.button_click
        ground_truth.append(
            {
                "kind": "click",
                "args": {"x": button_x, "y": button_y, "target": "Search button"},
                "time": config.submit_time + 0.12,
                "window": [config.submit_time, config.results_time],
            }
        )

    ground_truth_path = output / "ground_truth.json"
    ground_truth_path.write_text(json.dumps(ground_truth, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "video": str(video_path),
        "ground_truth": str(ground_truth_path),
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "duration_s": config.duration,
        "query": config.query,
        "config": config.to_dict(),
        "scope": "controlled synthetic clean-screen fixture, not a realism benchmark",
    }
    (output / "fixture_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def fixture_study_configs() -> List[SyntheticFixtureConfig]:
    """Ten deterministic controlled variations for a small accuracy study."""

    return [
        SyntheticFixtureConfig(query="Linux"),
        SyntheticFixtureConfig(query="Debian", input_x=92, input_y=96, cursor_start_x=540, cursor_start_y=305, typing_interval_s=0.26),
        SyntheticFixtureConfig(query="OSWorld", input_x=58, input_y=104, cursor_start_x=430, cursor_start_y=310, typing_interval_s=0.34),
        SyntheticFixtureConfig(query="GPU", input_x=110, input_y=82, cursor_start_x=520, cursor_start_y=250, typing_interval_s=0.36),
        SyntheticFixtureConfig(query="video action extraction", input_x=74, input_y=112, input_width=410, cursor_start_x=480, cursor_start_y=315, typing_interval_s=0.22),
        SyntheticFixtureConfig(query="Linux", input_x=84, input_y=92, cursor_start_x=545, cursor_start_y=292, typing_interval_s=0.28, submit_method="button"),
        SyntheticFixtureConfig(query="Debian", input_x=64, input_y=108, cursor_start_x=455, cursor_start_y=320, typing_interval_s=0.24, submit_method="button"),
        SyntheticFixtureConfig(query="GIMP", input_x=102, input_y=88, cursor_start_x=510, cursor_start_y=270, typing_interval_s=0.32, submit_method="button"),
        SyntheticFixtureConfig(query="Calc", input_x=72, input_y=100, cursor_start_x=535, cursor_start_y=315, typing_interval_s=0.30),
        SyntheticFixtureConfig(query="Holo", input_x=95, input_y=116, input_width=400, cursor_start_x=440, cursor_start_y=295, typing_interval_s=0.27, submit_method="button"),
    ]


def generate_fixture_study(output_root: Path) -> Dict[str, Any]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    for index, config in enumerate(fixture_study_configs(), start=1):
        case_dir = root / "case_{:02d}_{}".format(index, config.submit_method)
        metadata = generate_synthetic_fixture(case_dir, config=config)
        cases.append(
            {
                "id": case_dir.name,
                "query": config.query,
                "submit_method": config.submit_method,
                "video": str(Path(metadata["video"]).resolve()),
                "ground_truth": str(Path(metadata["ground_truth"]).resolve()),
                "fixture_metadata": str((case_dir / "fixture_metadata.json").resolve()),
                "config": config.to_dict(),
            }
        )
    manifest = {"case_count": len(cases), "cases": cases, "scope": "controlled synthetic clean-screen study"}
    manifest_path = root / "study_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


__all__ = [
    "SyntheticFixtureConfig",
    "fixture_study_configs",
    "generate_fixture_study",
    "generate_synthetic_fixture",
]
