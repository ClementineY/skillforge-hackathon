import json
from pathlib import Path

import pytest

from skillforge.videoextract import (
    canonical_video_action,
    detect_highlighted_cursor,
    evaluate_extraction,
    extract_json_object,
    extract_video_trajectory,
    normalize_extraction_coordinates,
    read_video_frames,
    select_keyframes,
)
from skillforge.videofixture import generate_synthetic_fixture

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


class FakeVision:
    def chat_json(self, content, max_tokens=4096):
        return {
            "actions": [
                {
                    "kind": "click",
                    "args": {"x": 234, "y": 261},
                    "start_time": 0.0,
                    "end_time": 1.4,
                    "confidence": 0.9,
                },
                {
                    "kind": "type_text",
                    "args": {"text": "Linux"},
                    "start_time": 1.4,
                    "end_time": 2.6,
                    "confidence": 0.9,
                },
                {
                    "kind": "press_key",
                    "args": {"key": "Enter"},
                    "start_time": 2.6,
                    "end_time": 3.8,
                    "confidence": 0.8,
                },
            ],
            "task_summary": "search Linux",
        }


def test_extract_json_object_accepts_fenced_json():
    assert extract_json_object('```json\n{"actions": []}\n```') == {"actions": []}


def test_normalized_thousand_coordinates_are_scaled_to_pixels():
    extraction = {
        "actions": [
            {"kind": "click", "args": {"x": 400, "y": 300}},
            {"kind": "click", "args": {"x": 785, "y": 300}},
        ]
    }
    result = normalize_extraction_coordinates(extraction, (640, 360))
    assert result["actions"][0]["args"]["x"] == 256
    assert result["actions"][0]["args"]["y"] == 108
    assert result["actions"][1]["args"]["x"] == 502


def test_canonical_video_action_drops_model_metadata():
    action = canonical_video_action(
        {
            "kind": "click",
            "args": {"x": 10, "y": 20},
            "start_time": 1.0,
            "confidence": 0.7,
        }
    )
    assert action is not None
    assert action.to_dict() == {"kind": "click", "args": {"x": 10, "y": 20}}


def test_synthetic_fixture_and_cursor_detector(tmp_path):
    metadata = generate_synthetic_fixture(tmp_path)
    frames, fps, dimensions = read_video_frames(Path(metadata["video"]), sample_fps=4.0)
    assert dimensions == (640, 360)
    assert fps == 5.0
    assert detect_highlighted_cursor(frames[0].image) == (500, 285)
    keyframes = select_keyframes(frames, max_keyframes=5)
    assert len(keyframes) == 5
    assert keyframes[0].timestamp == 0.0
    assert keyframes[-1].timestamp > keyframes[0].timestamp


def test_fake_end_to_end_extraction_preserves_evidence_and_canonical_schema(tmp_path):
    metadata = generate_synthetic_fixture(tmp_path / "fixture")
    trajectory, evidence = extract_video_trajectory(
        Path(metadata["video"]),
        tmp_path / "out",
        task="synthetic_search",
        client=FakeVision(),
        sample_fps=4.0,
        inputs={"query": "Linux"},
    )
    assert [step.kind for step in trajectory.steps] == ["click", "type_text", "press_key"]
    assert trajectory.inputs == {"query": "Linux"}
    assert evidence["extraction"]["cursor_grounded_clicks"] == 1
    click = evidence["extraction"]["actions"][0]
    assert click["args"]["x"] == 150
    assert click["args"]["y"] == 94
    assert "start_time" not in trajectory.steps[0].args


def test_evaluate_extraction_metrics():
    predicted = [
        {"kind": "click", "args": {"x": 151, "y": 95}, "end_time": 1.4},
        {"kind": "type_text", "args": {"text": "Linux"}, "end_time": 2.6},
    ]
    truth = [
        {"kind": "click", "args": {"x": 150, "y": 94}, "time": 1.22},
        {"kind": "type_text", "args": {"text": "Linux"}, "time": 2.5},
    ]
    metrics = evaluate_extraction(predicted, truth)
    assert metrics["action_type_accuracy"] == 1.0
    assert metrics["mean_click_error_px"] == pytest.approx(1.414, rel=0.01)
    assert metrics["temporal_accuracy_at_0.75s"] == 1.0
