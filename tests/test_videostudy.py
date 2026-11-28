import pytest

from skillforge.videostudy import aggregate_case_metrics, write_study_report


def test_aggregate_case_metrics_micro_counts():
    cases = [
        {
            "status": "success",
            "metrics": {
                "total_actions": 3,
                "matched_actions": 3,
                "extra_actions": 0,
                "mean_click_error_px": 0.0,
                "mean_temporal_overlap_iou": 0.4,
            },
        },
        {
            "status": "success",
            "metrics": {
                "total_actions": 3,
                "matched_actions": 2,
                "extra_actions": 1,
                "mean_click_error_px": 10.0,
                "mean_temporal_overlap_iou": 0.2,
            },
        },
        {"status": "error", "error": "boom"},
    ]
    result = aggregate_case_metrics(cases)
    assert result["case_count"] == 3
    assert result["successful_extractions"] == 2
    assert result["micro_action_type_accuracy"] == 5 / 6
    assert result["exact_action_sequence_cases"] == 1
    assert result["mean_case_click_error_px"] == 5.0
    assert result["mean_case_temporal_overlap_iou"] == pytest.approx(0.3)


def test_write_study_report_contains_table(tmp_path):
    aggregate = {
        "case_count": 1,
        "successful_extractions": 1,
        "exact_action_sequence_cases": 1,
        "micro_action_type_accuracy": 1.0,
        "matched_actions": 3,
        "total_actions": 3,
        "mean_case_click_error_px": 0.0,
        "mean_case_temporal_overlap_iou": 0.4,
    }
    case = {
        "id": "case",
        "query": "Linux",
        "submit_method": "enter",
        "status": "success",
        "metrics": {"action_type_accuracy": 1.0, "mean_click_error_px": 0.0, "mean_temporal_overlap_iou": 0.4},
    }
    path = tmp_path / "report.md"
    write_study_report(path, aggregate, [case])
    text = path.read_text()
    assert "micro action-type accuracy" in text
    assert "| case | Linux | enter |" in text
