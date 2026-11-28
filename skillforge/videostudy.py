"""Parallel synthetic-video extraction study runner."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping

from .io import write_json, write_records
from .videoextract import HoloVisionClient, evaluate_extraction, extract_video_trajectory


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _mean(values: List[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def aggregate_case_metrics(cases: List[Mapping[str, Any]]) -> Dict[str, Any]:
    successful = [case for case in cases if case.get("status") == "success"]
    total_actions = sum(int(case.get("metrics", {}).get("total_actions", 0)) for case in successful)
    matched_actions = sum(int(case.get("metrics", {}).get("matched_actions", 0)) for case in successful)
    click_means = [
        float(case["metrics"]["mean_click_error_px"])
        for case in successful
        if case.get("metrics", {}).get("mean_click_error_px") is not None
    ]
    overlap_means = [
        float(case["metrics"]["mean_temporal_overlap_iou"])
        for case in successful
        if case.get("metrics", {}).get("mean_temporal_overlap_iou") is not None
    ]
    exact_case_count = sum(
        1
        for case in successful
        if case.get("metrics", {}).get("matched_actions") == case.get("metrics", {}).get("total_actions")
        and case.get("metrics", {}).get("extra_actions") == 0
    )
    return {
        "case_count": len(cases),
        "successful_extractions": len(successful),
        "failed_extractions": len(cases) - len(successful),
        "exact_action_sequence_cases": exact_case_count,
        "micro_action_type_accuracy": matched_actions / float(total_actions) if total_actions else 0.0,
        "matched_actions": matched_actions,
        "total_actions": total_actions,
        "mean_case_click_error_px": _mean(click_means) if click_means else None,
        "mean_case_temporal_overlap_iou": _mean(overlap_means) if overlap_means else None,
    }


def write_study_report(path: Path, aggregate: Mapping[str, Any], cases: List[Mapping[str, Any]]) -> None:
    lines = [
        "# Synthetic video extraction study",
        "",
        "Controlled clean-screen fixtures only; not a noisy-tutorial accuracy claim.",
        "",
        "## Aggregate",
        "",
        "| metric | value |",
        "| --- | ---: |",
        "| cases | {} |".format(aggregate["case_count"]),
        "| successful extractions | {} |".format(aggregate["successful_extractions"]),
        "| exact action-sequence cases | {} |".format(aggregate["exact_action_sequence_cases"]),
        "| micro action-type accuracy | {:.1%} ({}/{}) |".format(
            aggregate["micro_action_type_accuracy"], aggregate["matched_actions"], aggregate["total_actions"]
        ),
        "| mean case click error | {} px |".format(
            "{:.1f}".format(aggregate["mean_case_click_error_px"])
            if aggregate["mean_case_click_error_px"] is not None
            else "n/a"
        ),
        "| mean temporal-overlap IoU | {} |".format(
            "{:.2f}".format(aggregate["mean_case_temporal_overlap_iou"])
            if aggregate["mean_case_temporal_overlap_iou"] is not None
            else "n/a"
        ),
        "",
        "## Cases",
        "",
        "| case | query | submit | action accuracy | click error px | temporal IoU | status |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for case in cases:
        metrics = case.get("metrics", {})
        accuracy = metrics.get("action_type_accuracy")
        click = metrics.get("mean_click_error_px")
        overlap = metrics.get("mean_temporal_overlap_iou")
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} |".format(
                case.get("id", ""),
                case.get("query", ""),
                case.get("submit_method", ""),
                "{:.0%}".format(accuracy) if accuracy is not None else "n/a",
                "{:.1f}".format(click) if click is not None else "n/a",
                "{:.2f}".format(overlap) if overlap is not None else "n/a",
                case.get("status", ""),
            )
        )
    lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _extract_one(case: Mapping[str, Any], output_root: Path, sample_fps: float, max_keyframes: int) -> Dict[str, Any]:
    case_id = str(case["id"])
    output = Path(output_root) / "extractions" / case_id
    try:
        client = HoloVisionClient()
        trajectory, evidence = extract_video_trajectory(
            Path(case["video"]),
            output,
            task="synthetic_search",
            client=client,
            sample_fps=sample_fps,
            max_keyframes=max_keyframes,
            inputs={"query": case["query"], "submit_method": case.get("submit_method", "enter")},
        )
        truth = _load_json(Path(case["ground_truth"]))
        metrics = evaluate_extraction(evidence["extraction"].get("actions", []), truth)
        write_records(output / "trajectories.json", [trajectory])
        write_json(output / "extraction.json", evidence)
        write_json(output / "metrics.json", metrics)
        return {
            "id": case_id,
            "query": case["query"],
            "submit_method": case.get("submit_method", "enter"),
            "status": "success",
            "artifact_dir": str(output),
            "metrics": metrics,
            "trajectory": trajectory.to_dict(),
        }
    except Exception as exc:  # study must report partial yield rather than lose all cases
        return {
            "id": case_id,
            "query": case.get("query", ""),
            "submit_method": case.get("submit_method", ""),
            "status": "error",
            "error": str(exc),
        }


def run_video_study(
    manifest_path: Path,
    output_root: Path,
    workers: int = 5,
    sample_fps: float = 4.0,
    max_keyframes: int = 5,
) -> Dict[str, Any]:
    manifest = _load_json(manifest_path)
    cases = manifest.get("cases", [])
    if not isinstance(cases, list) or not cases:
        raise ValueError("study manifest has no cases")
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = {
            pool.submit(_extract_one, case, output, sample_fps, max_keyframes): case
            for case in cases
        }
        for future in as_completed(futures):
            results.append(future.result())
    order = {case["id"]: index for index, case in enumerate(cases)}
    results.sort(key=lambda case: order.get(case["id"], 999))
    aggregate = aggregate_case_metrics(results)
    successful_trajectories = [case["trajectory"] for case in results if case.get("status") == "success"]
    write_json(output / "study_cases.json", results)
    write_json(output / "study_metrics.json", aggregate)
    write_json(output / "trajectories.json", successful_trajectories)
    write_study_report(output / "study_report.md", aggregate, results)
    return {"aggregate": aggregate, "cases": results}


__all__ = ["aggregate_case_metrics", "run_video_study", "write_study_report"]
