"""Constrained video-to-action extraction proof of concept.

This module intentionally targets clean screen recordings: fixed resolution,
visible cursor, no jump cuts, no camera movement, and one continuous task.  It
uses local OpenCV frame selection plus Holo vision for semantic frame-pair
interpretation.  Raw model evidence is retained separately from the canonical
SkillForge trajectory so noisy timestamps/confidence do not corrupt induction.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .models import Action, Trajectory

try:  # optional dependency: the deterministic SkillForge core does not require it
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover - exercised only on minimal installations
    cv2 = None
    np = None
    Image = None


class VideoExtractionError(RuntimeError):
    pass


@dataclass
class VideoFrame:
    index: int
    timestamp: float
    image: Any

    def jpeg_data_uri(self, quality: int = 82) -> str:
        if cv2 is None or Image is None:
            raise VideoExtractionError("opencv-python-headless and pillow are required")
        rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        output = BytesIO()
        Image.fromarray(rgb).save(output, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def _require_cv() -> None:
    if cv2 is None or np is None:
        raise VideoExtractionError(
            "video extraction requires optional packages: opencv-python-headless numpy pillow"
        )


def read_video_frames(
    path: Path,
    sample_fps: float = 2.0,
    max_frames: int = 240,
) -> Tuple[List[VideoFrame], float, Tuple[int, int]]:
    """Decode a video at a bounded sampling rate."""

    _require_cv()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoExtractionError("could not open video {}".format(path))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps / max(0.1, sample_fps))))
    frames: List[VideoFrame] = []
    index = 0
    while len(frames) < max_frames:
        ok, image = capture.read()
        if not ok:
            break
        if index % step == 0:
            frames.append(VideoFrame(index=index, timestamp=index / fps, image=image.copy()))
        index += 1
    capture.release()
    if len(frames) < 2:
        raise VideoExtractionError("video produced fewer than two sampled frames")
    return frames, fps, (width, height)


def frame_change_score(before: Any, after: Any) -> float:
    """Mean normalized absolute pixel difference between two frames."""

    _require_cv()
    if before.shape != after.shape:
        raise ValueError("frame shapes differ")
    diff = cv2.absdiff(before, after)
    return float(np.mean(diff) / 255.0)


def _cursor_transition_indices(frames: Sequence[VideoFrame]) -> List[int]:
    """Indices where a highlighted cursor starts or stops substantial motion."""

    positions = []
    for index, frame in enumerate(frames):
        point = detect_highlighted_cursor(frame.image)
        if point is not None:
            positions.append((index, frame.timestamp, point))
    if len(positions) < 3:
        return []
    moving = []
    for position_index in range(1, len(positions)):
        prev_index, prev_time, prev_point = positions[position_index - 1]
        index, timestamp, point = positions[position_index]
        elapsed = max(1e-6, timestamp - prev_time)
        distance = math.hypot(point[0] - prev_point[0], point[1] - prev_point[1])
        moving.append((index, distance / elapsed > 25.0))
    transitions = []
    for offset in range(1, len(moving)):
        index, now_moving = moving[offset]
        was_moving = moving[offset - 1][1]
        if now_moving != was_moving:
            transitions.append(index)
    return transitions


def select_keyframes(
    frames: Sequence[VideoFrame],
    threshold: float = 0.015,
    max_keyframes: int = 5,
) -> List[VideoFrame]:
    """Select first/last and visually salient frames in chronological order."""

    if len(frames) <= max_keyframes:
        return list(frames)
    scores: List[Tuple[float, int]] = []
    for index in range(1, len(frames)):
        scores.append((frame_change_score(frames[index - 1].image, frames[index].image), index))
    selected = {0, len(frames) - 1}
    ranked = sorted(scores, reverse=True)
    # Always retain the strongest few transitions, even when they fall below a
    # conservative page-change threshold: focus rings and caret changes are
    # visually small but causally important.  The remaining slots are filled
    # for temporal coverage below.
    minimum_transition_count = max(1, max_keyframes // 2)
    for rank, (score, index) in enumerate(ranked):
        if score < threshold and rank >= minimum_transition_count:
            break
        selected.add(index)
        if len(selected) >= max_keyframes:
            return [frames[index] for index in sorted(selected)]

    # Cursor motion often causes the decisive click but produces very little
    # pixel change.  Preserve starts/stops of substantial highlighted-cursor
    # motion when they are not already represented by a visual transition.
    for index in _cursor_transition_indices(frames):
        if len(selected) >= max_keyframes:
            return [frames[index] for index in sorted(selected)]
        timestamp = frames[index].timestamp
        if any(abs(timestamp - frames[other].timestamp) < 0.35 for other in selected):
            continue
        selected.add(index)

    # Large UI transitions dominate raw pixel differencing (for example a page
    # navigation after typing), while the small typing/click transitions that
    # caused them are easy to lose.  Fill unused slots for temporal coverage so
    # the vision model sees causally intermediate states instead of only the
    # first and final screens.
    while len(selected) < max_keyframes:
        best_index = None
        best_gap = -1.0
        for index in range(1, len(frames) - 1):
            if index in selected:
                continue
            distances = [abs(frames[index].timestamp - frames[other].timestamp) for other in selected]
            gap = min(distances)
            if gap > best_gap:
                best_gap = gap
                best_index = index
        if best_index is None:
            break
        selected.add(best_index)
    return [frames[index] for index in sorted(selected)]


def encode_png_bytes(image: Any) -> bytes:
    _require_cv()
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise VideoExtractionError("could not encode frame as PNG")
    return encoded.tobytes()


def write_keyframe_images(frames: Sequence[VideoFrame], output_dir: Path) -> List[str]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for position, frame in enumerate(frames):
        path = target / "keyframe_{}_{:.2f}s.png".format(position + 1, frame.timestamp)
        path.write_bytes(encode_png_bytes(frame.image))
        paths.append(str(path))
    return paths


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from a model response, including fenced output."""

    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.DOTALL)
        if not match:
            raise ValueError("model response did not contain a JSON object")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("model response JSON must be an object")
    return value


class HoloVisionClient:
    """Tiny OpenAI-compatible client for H's Models API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.hcompany.ai/v1",
        model: str = "holo4-35b-a3b",
        timeout: float = 120.0,
        transport: Optional[Callable[[str, Mapping[str, str], bytes, float], Tuple[int, bytes]]] = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("HAI_API_KEY", "")
        if not key:
            raise ValueError("HAI_API_KEY is required for Holo video extraction")
        self.api_key = key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self.transport = transport or self._urllib_transport

    @staticmethod
    def _urllib_transport(
        url: str, headers: Mapping[str, str], body: bytes, timeout: float
    ) -> Tuple[int, bytes]:
        request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def chat_json(self, content: Sequence[Mapping[str, Any]], max_tokens: int = 4096) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": list(content)}],
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
        }
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        status, response_body = self.transport(
            self.base_url + "/chat/completions",
            {
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            body,
            self.timeout,
        )
        if status != 200:
            raise VideoExtractionError(
                "Holo Models API failed with {}: {}".format(status, response_body[:800])
            )
        data = json.loads(response_body.decode("utf-8"))
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise VideoExtractionError("Holo response did not contain message content") from exc
        if not isinstance(text, str):
            raise VideoExtractionError("Holo response content was not text")
        return extract_json_object(text)


ACTION_SCHEMA_TEXT = """
Return exactly one JSON object with this shape:
{
  "actions": [
    {
      "kind": "click|double_click|type_text|press_key|scroll|drag|wait|navigate",
      "args": {"x": 0, "y": 0, "text": "typed text", "key": "Enter", "dx": 0, "dy": 0, "target": "visible target"},
      "start_time": 0.0,
      "end_time": 0.0,
      "confidence": 0.0,
      "evidence": "short visual reason"
    }
  ],
  "task_summary": "one sentence",
  "warnings": ["ambiguity or extraction limitation"]
}
Rules: include only human/user actions visible in the frames; omit cursor movement unless it is a drag; inspect the cursor carefully. A click requires the cursor to move over the clicked target before the UI response. If the cursor remains inside a text field and a results/new page appears, infer press_key with key Enter rather than a button click. Infer typing from text appearing in a focused field; include the visible target name in args.target when possible. Use integer x/y coordinates in a normalized 0..1000 coordinate plane over the frame (never raw pixels); use seconds from the supplied timestamps; use null rather than guessing unknown scalar fields; do not invent actions not supported by visual evidence.
""".strip()


def normalize_extraction_coordinates(
    extraction: Dict[str, Any], dimensions: Tuple[int, int]
) -> Dict[str, Any]:
    """Normalize Holo's common 0..1 or 0..1000 coordinate output to pixels.

    Holo is trained for computer-use coordinate spaces rather than promised
    image pixel coordinates.  In practice it often emits a 0-1000 normalized
    plane even when asked for pixels.  We detect that plane only when at least
    one coordinate is impossible for the source image, then rescale the whole
    batch consistently.
    """

    width, height = dimensions
    actions = extraction.get("actions", [])
    if not isinstance(actions, list):
        return extraction
    points = []
    for action in actions:
        if not isinstance(action, dict):
            continue
        args = action.get("args", {})
        if not isinstance(args, dict):
            continue
        x, y = args.get("x"), args.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            points.append((float(x), float(y)))
    if not points:
        return extraction
    if all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in points):
        scale_x, scale_y, normalized = float(width), float(height), True
    else:
        normalized_thousand = all(0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0 for x, y in points)
        scale_x, scale_y, normalized = width / 1000.0, height / 1000.0, normalized_thousand
    if not normalized:
        return extraction
    for action in actions:
        if not isinstance(action, dict):
            continue
        args = action.get("args", {})
        if not isinstance(args, dict):
            continue
        if isinstance(args.get("x"), (int, float)):
            args["x"] = int(round(float(args["x"]) * scale_x))
        if isinstance(args.get("y"), (int, float)):
            args["y"] = int(round(float(args["y"]) * scale_y))
    extraction["coordinate_normalization"] = "normalized_to_pixels"
    return extraction


def infer_actions_with_holo(
    client: HoloVisionClient,
    frames: Sequence[VideoFrame],
    dimensions: Tuple[int, int],
) -> Dict[str, Any]:
    if len(frames) > 5:
        raise ValueError("Holo accepts at most 5 images per extraction request")
    width, height = dimensions
    cursor_positions = []
    for frame in frames:
        point = detect_highlighted_cursor(frame.image)
        cursor_positions.append(
            "{:.2f}s={}".format(
                frame.timestamp,
                "({}, {})".format(point[0], point[1]) if point is not None else "not detected",
            )
        )
    description = [
        "You are extracting user actions from a clean screen recording.",
        "Frame size is {}x{} pixels. Frames are shown in chronological order with timestamps: {}".format(
            width,
            height,
            ", ".join("{:.2f}s".format(frame.timestamp) for frame in frames),
        ),
        "Local CV highlighted-cursor positions in source pixels: " + ", ".join(cursor_positions) + ". Treat these positions as reliable coordinate evidence when deciding whether the cursor moved to a button or remained in a field.",
        ACTION_SCHEMA_TEXT,
    ]
    content: List[Mapping[str, Any]] = [{"type": "text", "text": "\n".join(description)}]
    for frame in frames:
        content.append({"type": "image_url", "image_url": {"url": frame.jpeg_data_uri()}})
    result = client.chat_json(content)
    return normalize_extraction_coordinates(result, dimensions)


def _clean_scalar(value: Any) -> Any:
    return value if isinstance(value, (str, int, float, bool)) or value is None else str(value)


def canonical_video_action(raw: Mapping[str, Any]) -> Optional[Action]:
    kind = str(raw.get("kind", "")).strip()
    if not kind:
        return None
    raw_args = raw.get("args", {})
    if not isinstance(raw_args, Mapping):
        raw_args = {}
    args = {
        str(key): _clean_scalar(value)
        for key, value in raw_args.items()
        if value is not None
        and key not in {"start_time", "end_time", "confidence", "evidence", "coordinate_source"}
    }
    if kind in {"type_text", "press_key", "wait"}:
        # Keyboard actions do not depend on where the cursor happened to rest;
        # retaining incidental coordinates would make strict induction reject
        # otherwise identical demonstrations.
        args.pop("x", None)
        args.pop("y", None)
    # Canonical actions exclude timestamps/confidence; those remain in extraction evidence.
    return Action(kind=kind, args=args)


def detect_highlighted_cursor(image: Any) -> Optional[Tuple[int, int]]:
    """Detect a red cursor-highlight dot in a clean tutorial recording.

    This is deliberately narrow: it supports the common tutorial style where
    the cursor tip is highlighted in saturated red.  It is a coordinate
    grounding aid, not a claim to solve arbitrary cursor shapes or themes.
    """

    _require_cv()
    bgr = image.astype(np.int16)
    red = bgr[:, :, 2]
    green = bgr[:, :, 1]
    blue = bgr[:, :, 0]
    mask = ((red > 210) & (green < 80) & (blue < 80) & (red - green > 140) & (red - blue > 140)).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not 3 <= area <= 120:
            continue
        if best is None or area > best[2]:
            best = (int(round(centroids[label][0])), int(round(centroids[label][1])), area)
    if best is None:
        return None
    return best[0], best[1]


def refine_click_coordinates_with_cursor(
    extraction: Dict[str, Any], frames: Sequence[VideoFrame], window_s: float = 0.8
) -> Dict[str, Any]:
    """Replace noisy click coordinates with local highlighted-cursor positions."""

    actions = extraction.get("actions", [])
    if not isinstance(actions, list):
        return extraction
    detections = []
    for frame in frames:
        point = detect_highlighted_cursor(frame.image)
        if point is not None:
            detections.append((frame.timestamp, point[0], point[1]))
    if not detections:
        return extraction
    refined = 0
    for action in actions:
        if not isinstance(action, dict) or action.get("kind") not in {"click", "double_click", "drag"}:
            continue
        args = action.get("args", {})
        if not isinstance(args, dict):
            continue
        anchor = action.get("end_time", action.get("start_time"))
        if not isinstance(anchor, (int, float)):
            continue
        nearby = [item for item in detections if abs(item[0] - float(anchor)) <= window_s]
        if not nearby:
            continue
        timestamp, x, y = min(nearby, key=lambda item: abs(item[0] - float(anchor)))
        args["x"] = x
        args["y"] = y
        args["coordinate_source"] = "highlighted_cursor"
        action.setdefault("evidence_details", {})["cursor_grounding_time"] = timestamp
        refined += 1
    if refined:
        extraction["cursor_grounded_clicks"] = refined
    return extraction


def reclassify_enter_as_click_when_cursor_moves(
    extraction: Dict[str, Any], frames: Sequence[VideoFrame], min_distance_px: float = 60.0
) -> Dict[str, Any]:
    """Use highlighted-cursor trajectory evidence to distinguish Enter from a click.

    Sparse frames often show "text entered" followed directly by "new page".
    A vision model may then guess Enter even when the cursor visibly moved to a
    submit button.  This deterministic post-pass only fires when stable cursor
    segments show substantial late movement; it records the revision in the
    evidence instead of hiding it.
    """

    actions = extraction.get("actions", [])
    if not isinstance(actions, list) or not any(
        isinstance(action, dict) and action.get("kind") == "press_key" and action.get("args", {}).get("key") == "Enter"
        for action in actions
    ):
        return extraction
    detections = []
    for frame in frames:
        point = detect_highlighted_cursor(frame.image)
        if point is not None:
            detections.append((frame.timestamp, point[0], point[1]))
    if len(detections) < 4:
        return extraction

    segments = []
    current = [detections[0]]
    for detection in detections[1:]:
        if math.hypot(detection[1] - current[-1][1], detection[2] - current[-1][2]) <= 3.0:
            current.append(detection)
        else:
            segments.append(current)
            current = [detection]
    segments.append(current)
    stable = []
    for segment in segments:
        if len(segment) < 2:
            continue
        xs = [item[1] for item in segment]
        ys = [item[2] for item in segment]
        stable.append(
            {
                "start": segment[0][0],
                "end": segment[-1][0],
                "x": int(round(sum(xs) / len(xs))),
                "y": int(round(sum(ys) / len(ys))),
            }
        )
    if len(stable) < 2:
        return extraction

    anchor = max(stable, key=lambda segment: segment["end"] - segment["start"])
    later = [segment for segment in stable if segment["start"] > anchor["end"]]
    if not later:
        return extraction
    first = anchor
    last = later[-1]
    movement = math.hypot(last["x"] - first["x"], last["y"] - first["y"])
    if movement < min_distance_px:
        return extraction

    for action in actions:
        if not isinstance(action, dict):
            continue
        args = action.get("args", {})
        if action.get("kind") == "press_key" and isinstance(args, dict) and args.get("key") == "Enter":
            args.pop("key", None)
            args["x"] = last["x"]
            args["y"] = last["y"]
            args["coordinate_source"] = "highlighted_cursor"
            action["kind"] = "click"
            action["cv_reclassified"] = "cursor moved {:.0f}px to a later stationary target".format(movement)
            action["confidence"] = min(float(action.get("confidence", 0.7)), 0.75)
            extraction["cv_reclassified_enter_as_click"] = True
            break
    return extraction


def trajectory_from_extraction(
    extraction: Mapping[str, Any],
    video_path: Path,
    task: str,
    app: str = "screen-video",
    variant: str = "holo-video-v1",
    inputs: Optional[Mapping[str, Any]] = None,
    description: str = "",
    preconditions: Optional[Mapping[str, Any]] = None,
    expected: Optional[Mapping[str, Any]] = None,
) -> Trajectory:
    raw_actions = extraction.get("actions", [])
    if not isinstance(raw_actions, list):
        raise ValueError("extraction.actions must be an array")
    actions = []
    for raw in raw_actions:
        if isinstance(raw, Mapping):
            action = canonical_video_action(raw)
            if action is not None:
                actions.append(action)
    return Trajectory(
        id="video-" + video_path.stem,
        app=app,
        task=task,
        variant=variant,
        description=description or str(extraction.get("task_summary", "")),
        inputs=dict(inputs or {}),
        preconditions=dict(preconditions or {}),
        steps=actions,
        expected=dict(expected or {}),
    )


def extract_video_trajectory(
    video_path: Path,
    output_dir: Path,
    task: str,
    client: Optional[HoloVisionClient] = None,
    sample_fps: float = 2.0,
    max_keyframes: int = 5,
    inputs: Optional[Mapping[str, Any]] = None,
    app: str = "screen-video",
    variant: str = "holo-video-v1",
    description: str = "",
) -> Tuple[Trajectory, Dict[str, Any]]:
    frames, fps, dimensions = read_video_frames(video_path, sample_fps=sample_fps)
    keyframes = select_keyframes(frames, max_keyframes=max_keyframes)
    output = Path(output_dir)
    keyframe_paths = write_keyframe_images(keyframes, output / "keyframes")
    vision = client or HoloVisionClient()
    extraction = infer_actions_with_holo(vision, keyframes, dimensions)
    extraction = reclassify_enter_as_click_when_cursor_moves(extraction, frames)
    extraction = refine_click_coordinates_with_cursor(extraction, frames)
    trajectory = trajectory_from_extraction(
        extraction,
        video_path,
        task=task,
        app=app,
        variant=variant,
        inputs=inputs,
        description=description,
    )
    evidence = {
        "video": str(video_path),
        "fps": fps,
        "dimensions": {"width": dimensions[0], "height": dimensions[1]},
        "sampled_frame_count": len(frames),
        "keyframes": [
            {"index": frame.index, "timestamp": frame.timestamp, "path": keyframe_paths[position]}
            for position, frame in enumerate(keyframes)
        ],
        "extraction": extraction,
        "canonical_actions": [action.to_dict() for action in trajectory.steps],
        "limitations": [
            "clean screen recordings only",
            "semantic actions are inferred by Holo vision rather than direct input-event logging",
            "jump cuts, zooms, hidden cursors, and dense motion are out of scope for this proof of concept",
        ],
    }
    return trajectory, evidence


def _action_key(action: Mapping[str, Any]) -> str:
    return str(action.get("kind", ""))


def evaluate_extraction(
    predicted: Sequence[Mapping[str, Any]],
    ground_truth: Sequence[Mapping[str, Any]],
    click_tolerance_px: float = 30.0,
    time_tolerance_s: float = 0.75,
) -> Dict[str, Any]:
    """Small greedy ordered-match evaluator for clean synthetic fixtures."""

    matches = []
    used = set()
    for truth_index, truth in enumerate(ground_truth):
        best = None
        for pred_index, pred in enumerate(predicted):
            if pred_index in used or _action_key(pred) != _action_key(truth):
                continue
            if best is None or pred_index < best[0]:
                best = (pred_index, pred)
        if best is not None:
            used.add(best[0])
            matches.append((truth_index, best[0], truth, best[1]))

    type_hits = len(matches)
    click_errors = []
    time_errors = []
    overlap_ious = []
    for _, _, truth, pred in matches:
        truth_args = truth.get("args", {})
        pred_args = pred.get("args", {})
        if truth.get("kind") in {"click", "double_click"}:
            try:
                click_errors.append(math.hypot(float(pred_args.get("x")) - float(truth_args.get("x")), float(pred_args.get("y")) - float(truth_args.get("y"))))
            except (TypeError, ValueError):
                pass
        predicted_time = pred.get("end_time", pred.get("start_time"))
        if "time" in truth and predicted_time is not None:
            time_errors.append(abs(float(predicted_time) - float(truth["time"])))
        truth_window = truth.get("window")
        pred_start = pred.get("start_time")
        pred_end = pred.get("end_time", pred_start)
        if (
            isinstance(truth_window, list)
            and len(truth_window) == 2
            and isinstance(pred_start, (int, float))
            and isinstance(pred_end, (int, float))
        ):
            truth_start, truth_end = float(truth_window[0]), float(truth_window[1])
            start, end = float(pred_start), float(pred_end)
            intersection = max(0.0, min(truth_end, end) - max(truth_start, start))
            union = max(truth_end, end) - min(truth_start, start)
            if union > 0:
                overlap_ious.append(intersection / union)

    return {
        "action_type_accuracy": type_hits / float(len(ground_truth)) if ground_truth else 0.0,
        "matched_actions": type_hits,
        "total_actions": len(ground_truth),
        "extra_actions": max(0, len(predicted) - type_hits),
        "mean_click_error_px": sum(click_errors) / len(click_errors) if click_errors else None,
        "click_accuracy_at_{}px".format(int(click_tolerance_px)): (
            sum(1 for error in click_errors if error <= click_tolerance_px) / float(len(click_errors))
            if click_errors else None
        ),
        "mean_time_error_s": sum(time_errors) / len(time_errors) if time_errors else None,
        "temporal_accuracy_at_{}s".format(time_tolerance_s): (
            sum(1 for error in time_errors if error <= time_tolerance_s) / float(len(time_errors))
            if time_errors else None
        ),
        "mean_temporal_overlap_iou": (
            sum(overlap_ious) / len(overlap_ious) if overlap_ious else None
        ),
        "temporal_overlap_accuracy_at_0.3": (
            sum(1 for value in overlap_ious if value >= 0.3) / float(len(overlap_ious))
            if overlap_ious else None
        ),
    }


__all__ = [
    "HoloVisionClient",
    "VideoExtractionError",
    "VideoFrame",
    "canonical_video_action",
    "detect_highlighted_cursor",
    "evaluate_extraction",
    "extract_json_object",
    "extract_video_trajectory",
    "frame_change_score",
    "infer_actions_with_holo",
    "normalize_extraction_coordinates",
    "read_video_frames",
    "refine_click_coordinates_with_cursor",
    "select_keyframes",
    "trajectory_from_extraction",
]
