"""Command-line entry point for induction, verification, and evaluation."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .correction import learn_skill_correction
from .evaluate import CONDITIONS, evaluate
from .hcompany import (
    DEFAULT_EU_BASE_URL,
    DEFAULT_US_BASE_URL,
    HCompanyClient,
    h_skill_spec,
    live_view_url,
    trajectory_from_session,
)
from .hverify import HVerificationCase, verify_skill_hcompany
from .induce import induce_skills
from .io import read_json_records, write_json, write_records
from .models import EvaluationTask, Skill, Trajectory, VerificationCase, render_template
from .report import CONDITION_LABELS, write_reports
from .verify import behavior_key, verify_library
from .videoextract import evaluate_extraction, extract_video_trajectory
from .videofixture import generate_fixture_study, generate_synthetic_fixture
from .videostudy import run_video_study
from .voice import DEFAULT_MODEL_ID, DEFAULT_VOICE_ID, ElevenLabsClient


PACKAGE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_ROOT.parent
EXAMPLES_ROOT = REPOSITORY_ROOT / "examples"


def _add_input(parser: argparse.ArgumentParser, flag: str, help_text: str) -> None:
    parser.add_argument(flag, type=Path, required=True, help=help_text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skillforge",
        description="Induce, replay, and evaluate reusable GUI skills.",
    )
    parser.add_argument("--version", action="version", version="skillforge 0.3.0")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="run the complete bundled vertical slice")
    demo.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/demo"),
        help="artifact directory (default: artifacts/demo)",
    )
    demo.set_defaults(handler=_demo)

    induce = commands.add_parser("induce", help="merge repeated traces into candidates")
    _add_input(induce, "--traces", "JSON/JSONL trajectories")
    induce.add_argument("--output", type=Path, required=True, help="candidate JSON path")
    induce.set_defaults(handler=_induce)

    verify = commands.add_parser("verify", help="replay candidates and publish passing skills")
    _add_input(verify, "--skills", "candidate skill JSON/JSONL")
    _add_input(verify, "--cases", "independent verification case JSON/JSONL")
    verify.add_argument("--output", type=Path, required=True, help="verified-only JSON path")
    verify.add_argument(
        "--evidence", type=Path, required=True, help="full verification evidence JSON path"
    )
    verify.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 if any candidate is rejected (artifacts are still written)",
    )
    verify.set_defaults(handler=_verify)

    benchmark = commands.add_parser("evaluate", help="run the four-condition comparison")
    _add_input(benchmark, "--traces", "raw trajectory JSON/JSONL")
    _add_input(benchmark, "--skills", "all candidate skill JSON/JSONL")
    _add_input(benchmark, "--verified", "verified-only skill JSON/JSONL")
    _add_input(benchmark, "--tasks", "held-out evaluation task JSON/JSONL")
    benchmark.add_argument("--output", type=Path, required=True, help="evaluation JSON path")
    benchmark.set_defaults(handler=_evaluate)

    fixture = commands.add_parser("video-fixture", help="generate a controlled synthetic screen-recording fixture")
    fixture.add_argument("--output", type=Path, required=True, help="fixture artifact directory")
    fixture.add_argument("--query", default="Linux", help="search query shown in the synthetic recording")
    fixture.set_defaults(handler=_video_fixture)

    video = commands.add_parser("video-extract", help="extract a clean screen recording into a SkillForge trajectory")
    video.add_argument("--video", type=Path, required=True, help="input screen-recording video")
    video.add_argument("--output", type=Path, required=True, help="artifact directory")
    video.add_argument("--task-key", required=True, help="SkillForge task grouping key")
    video.add_argument("--params", default="{}", help="JSON object of trace input parameters")
    video.add_argument("--app", default="screen-video", help="application grouping key")
    video.add_argument("--variant", default="holo-video-v1", help="extractor variant grouping key")
    video.add_argument("--sample-fps", type=float, default=2.0, help="frame sampling rate (default: 2)")
    video.add_argument("--max-keyframes", type=int, default=5, help="vision frames per extraction request, maximum 5")
    video.set_defaults(handler=_video_extract)

    video_eval = commands.add_parser("video-eval", help="score extracted video actions against ground truth")
    video_eval.add_argument("--extraction", type=Path, required=True, help="video extraction evidence JSON")
    video_eval.add_argument("--ground-truth", type=Path, required=True, help="ground-truth action JSON array")
    video_eval.add_argument("--output", type=Path, required=True, help="metrics JSON path")
    video_eval.set_defaults(handler=_video_eval)

    study = commands.add_parser("video-study", help="generate and evaluate a parallel synthetic-video accuracy study")
    study.add_argument("--output", type=Path, required=True, help="study artifact directory")
    study.add_argument("--workers", type=int, default=5, help="concurrent Holo extraction calls")
    study.add_argument("--sample-fps", type=float, default=4.0)
    study.add_argument("--generate-only", action="store_true", help="write fixtures and manifest without live extraction")
    study.set_defaults(handler=_video_study)

    webdemo = commands.add_parser("webdemo", help="serve the hackathon control-room web demo")
    webdemo.add_argument("--host", default="127.0.0.1")
    webdemo.add_argument("--port", type=int, default=7860)
    webdemo.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    webdemo.set_defaults(handler=_webdemo)

    correct = commands.add_parser("correct-skill", help="store a demonstrated correction and revise a skill")
    correct.add_argument("--skills", type=Path, required=True, help="candidate skill JSON array")
    correct.add_argument("--skill-id", default=None, help="skill id when the file contains multiple candidates")
    correct.add_argument("--correction", type=Path, required=True, help="correction spec JSON object")
    correct.add_argument("--memory", type=Path, required=True, help="persistent correction-memory JSON path")
    correct.add_argument("--output", type=Path, required=True, help="revised skill JSON output path")
    correct.set_defaults(handler=_correct_skill)

    h_run = commands.add_parser("h-run", help="run one H Company computer-use session and export a trajectory")
    _add_h_common(h_run)
    h_run.add_argument("--task", required=True, help="instruction template, optionally containing {{parameter}} references")
    h_run.add_argument("--output", type=Path, required=True, help="artifact directory")
    h_run.set_defaults(handler=_h_run)

    h_batch = commands.add_parser("h-batch", help="run independent H Company sessions in parallel")
    _add_h_common(h_batch)
    h_batch.add_argument("--spec", type=Path, required=True, help="JSON array or object with a tasks array")
    h_batch.add_argument("--output", type=Path, required=True, help="artifact directory")
    h_batch.add_argument("--workers", type=int, default=4, help="maximum concurrent H sessions (default: 4)")
    h_batch.set_defaults(handler=_h_batch)

    h_export = commands.add_parser("h-export", help="export an existing H Company session as a trajectory")
    h_export.add_argument("--session-id", required=True, help="H session UUID")
    h_export.add_argument("--output", type=Path, required=True, help="artifact directory")
    h_export.add_argument("--task-key", required=True, help="SkillForge task grouping key")
    h_export.add_argument("--params", default="{}", help="JSON object of trace input parameters")
    h_export.add_argument("--preconditions", default="{}", help="JSON object of initial-state preconditions")
    h_export.add_argument("--expected", default=None, help="optional JSON object of expected final state")
    h_export.add_argument("--variant", default=None, help="override variant grouping key")
    h_export.add_argument("--app", default=None, help="override application grouping key")
    h_export.add_argument("--region", choices=("eu", "us"), default="eu")
    h_export.set_defaults(handler=_h_export)

    h_verify = commands.add_parser("h-verify", help="verify a candidate by agent-mediated H execution")
    h_verify.add_argument("--skill", type=Path, required=True, help="candidate SkillForge skill JSON array")
    h_verify.add_argument("--cases", type=Path, required=True, help="H verification case JSON array")
    h_verify.add_argument("--output", type=Path, required=True, help="artifact directory")
    h_verify.add_argument("--workers", type=int, default=2, help="maximum concurrent verification sessions")
    h_verify.add_argument("--wait-timeout-s", type=float, default=240.0)
    h_verify.add_argument("--poll-s", type=float, default=3.0)
    h_verify.add_argument("--region", choices=("eu", "us"), default="eu")
    h_verify.set_defaults(handler=_h_verify)

    h_publish = commands.add_parser("h-publish", help="publish verified skills to the H Company skill catalog")
    h_publish.add_argument("--skills", type=Path, required=True, help="verified SkillForge skill JSON/JSONL")
    h_publish.add_argument("--prefix", default="skillforge-", help="catalog name prefix")
    h_publish.add_argument("--dry-run", action="store_true", help="write planned H skill specs without API writes")
    h_publish.add_argument("--output", type=Path, default=None, help="dry-run spec JSON path")
    h_publish.add_argument("--region", choices=("eu", "us"), default="eu")
    h_publish.set_defaults(handler=_h_publish)

    voice = commands.add_parser("voice", help="generate ElevenLabs narration audio")
    voice_text = voice.add_mutually_exclusive_group(required=True)
    voice_text.add_argument("--text", help="text to synthesize")
    voice_text.add_argument("--text-file", type=Path, help="UTF-8 text file to synthesize")
    voice.add_argument("--output", type=Path, required=True, help="output MP3 path")
    voice.add_argument("--voice-id", default=DEFAULT_VOICE_ID, help="ElevenLabs voice id")
    voice.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="ElevenLabs model id")
    voice.set_defaults(handler=_voice)
    return parser


def _add_h_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--agent", default="h/web-surfer-flash", help="H agent id (default: h/web-surfer-flash)")
    parser.add_argument("--task-key", default="h_task", help="SkillForge task grouping key")
    parser.add_argument("--params", default="{}", help="JSON object of trace input parameters")
    parser.add_argument("--preconditions", default="{}", help="JSON object of initial-state preconditions")
    parser.add_argument("--expected", default=None, help="optional JSON object of expected final state")
    parser.add_argument("--variant", default=None, help="override variant grouping key")
    parser.add_argument("--app", default=None, help="override application grouping key")
    parser.add_argument("--start-url", default=None, help="override cloud-browser start URL")
    parser.add_argument("--max-steps", type=int, default=12, help="maximum H agent steps")
    parser.add_argument("--max-time-s", type=float, default=180.0, help="maximum H agent working seconds")
    parser.add_argument("--wait-timeout-s", type=float, default=300.0, help="local wait timeout")
    parser.add_argument("--poll-s", type=float, default=3.0, help="status polling interval")
    parser.add_argument("--region", choices=("eu", "us"), default="eu")
    parser.add_argument("--capture-end-state", action="store_true", help="ask H to capture browser end state")
    parser.add_argument("--workflow-type", default="skillforge", help="H workflow metadata key")


def _json_object(raw: Optional[str], field_name: str) -> Dict[str, Any]:
    if raw is None:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("{} must be a JSON object: {}".format(field_name, exc.msg)) from exc
    if not isinstance(value, dict):
        raise ValueError("{} must be a JSON object".format(field_name))
    return value


def _h_client(region: str) -> HCompanyClient:
    base_url = DEFAULT_EU_BASE_URL if region == "eu" else DEFAULT_US_BASE_URL
    return HCompanyClient(base_url=base_url)


def _h_session_payload(
    instruction: str,
    agent: str,
    start_url: Optional[str],
    max_steps: int,
    max_time_s: float,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "agent": agent,
        "messages": instruction,
        "max_steps": int(max_steps),
        "max_time_s": float(max_time_s),
        "queue": True,
    }
    if start_url:
        payload["overrides"] = {"agent.environments[kind=web].start_url": start_url}
    return payload


def _execute_h_job(
    client: HCompanyClient,
    job: Mapping[str, Any],
    output_dir: Path,
    region: str,
    wait_timeout_s: float,
    poll_s: float,
    capture_end_state: bool,
    workflow_type: Optional[str],
) -> Dict[str, Any]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    instruction_template = str(job.get("instruction", ""))
    params = dict(job.get("params", {}))
    instruction = render_template(instruction_template, params)
    agent = str(job.get("agent") or "h/web-surfer-flash")
    payload = _h_session_payload(
        instruction,
        agent=agent,
        start_url=job.get("start_url"),
        max_steps=int(job.get("max_steps", 12)),
        max_time_s=float(job.get("max_time_s", 180.0)),
    )
    created = client.create_session(
        payload,
        capture_end_state=capture_end_state,
        workflow_type=workflow_type,
    )
    session_id = str(created.get("id", ""))
    link = live_view_url(created, region=region)
    print("H session {} started: {}".format(session_id, link), flush=True)
    write_json(target / "session.created.json", created)

    session = client.wait_for_session(
        session_id,
        timeout_s=wait_timeout_s,
        poll_s=poll_s,
    )
    events = client.list_events(session_id)
    write_json(target / "session.json", session)
    write_json(target / "events.json", events)

    trajectory = trajectory_from_session(
        session,
        events,
        task=str(job.get("task_key") or "h_task"),
        inputs=params,
        variant=job.get("variant"),
        app=job.get("app"),
        preconditions=job.get("preconditions", {}),
        expected=job.get("expected"),
    )
    write_records(target / "trajectory.json", [trajectory])
    status = session.get("status", {})
    state = status.get("status") if isinstance(status, Mapping) else session.get("status")
    return {
        "session_id": session_id,
        "agent_view_url": live_view_url(session, region=region),
        "status": state,
        "outcome": status.get("outcome") if isinstance(status, Mapping) else None,
        "steps": status.get("steps") if isinstance(status, Mapping) else None,
        "task_key": trajectory.task,
        "variant": trajectory.variant,
        "action_count": len(trajectory.steps),
        "artifact_dir": str(target),
    }


def _h_run(args: argparse.Namespace) -> int:
    client = _h_client(args.region)
    params = _json_object(args.params, "--params")
    job = {
        "instruction": args.task,
        "task_key": args.task_key,
        "params": params,
        "preconditions": _json_object(args.preconditions, "--preconditions"),
        "expected": _json_object(args.expected, "--expected") if args.expected else None,
        "variant": args.variant,
        "app": args.app,
        "agent": args.agent,
        "start_url": args.start_url,
        "max_steps": args.max_steps,
        "max_time_s": args.max_time_s,
    }
    result = _execute_h_job(
        client,
        job,
        args.output,
        region=args.region,
        wait_timeout_s=args.wait_timeout_s,
        poll_s=args.poll_s,
        capture_end_state=args.capture_end_state,
        workflow_type=args.workflow_type,
    )
    write_json(args.output / "run_summary.json", result)
    print(
        "H run {}: {} action(s), artifacts → {}".format(
            result["status"], result["action_count"], args.output.resolve()
        )
    )
    return 0 if result["status"] in {"completed", "idle"} else 1


def _read_h_batch_spec(path: Path) -> List[Dict[str, Any]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("could not read H batch spec {}: {}".format(path, exc)) from exc
    if isinstance(data, dict):
        shared = {key: value for key, value in data.items() if key != "tasks"}
        tasks = data.get("tasks")
        if not isinstance(tasks, list):
            raise ValueError("H batch spec object must contain a tasks array")
        merged = []
        for item in tasks:
            if not isinstance(item, dict):
                raise ValueError("each H batch task must be an object")
            merged.append(dict(shared, **item))
        return merged
    if isinstance(data, list) and all(isinstance(item, dict) for item in data):
        return [dict(item) for item in data]
    raise ValueError("H batch spec must be a JSON array or an object with a tasks array")


def _h_batch(args: argparse.Namespace) -> int:
    jobs = _read_h_batch_spec(args.spec)
    if not jobs:
        raise ValueError("H batch spec contains no tasks")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    client = _h_client(args.region)
    defaults = {
        "task_key": args.task_key,
        "params": _json_object(args.params, "--params"),
        "preconditions": _json_object(args.preconditions, "--preconditions"),
        "expected": _json_object(args.expected, "--expected") if args.expected else None,
        "variant": args.variant,
        "app": args.app,
        "agent": args.agent,
        "start_url": args.start_url,
        "max_steps": args.max_steps,
        "max_time_s": args.max_time_s,
    }
    prepared = []
    for index, item in enumerate(jobs):
        job = dict(defaults)
        job.update({key: value for key, value in item.items() if value is not None})
        if "instruction" not in job and "task" in job:
            job["instruction"] = job["task"]
        if not str(job.get("instruction", "")).strip():
            raise ValueError("H batch task {} is missing instruction".format(index + 1))
        prepared.append(job)

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _execute_h_job,
                client,
                job,
                args.output / "sessions" / "{:02d}".format(index + 1),
                args.region,
                args.wait_timeout_s,
                args.poll_s,
                args.capture_end_state,
                args.workflow_type,
            ): (index, job)
            for index, job in enumerate(prepared)
        }
        for future in as_completed(futures):
            index, job = futures[future]
            try:
                result = future.result()
                result["batch_index"] = index + 1
                results.append(result)
                print(
                    "H batch task {} finished {} with {} action(s)".format(
                        index + 1, result["status"], result["action_count"]
                    ),
                    flush=True,
                )
            except Exception as exc:  # keep other independent H sessions useful
                errors.append({"batch_index": index + 1, "error": str(exc)})
                print("H batch task {} failed locally: {}".format(index + 1, exc), file=sys.stderr)

    trajectories = []
    for directory in sorted((args.output / "sessions").iterdir()):
        trajectory_path = directory / "trajectory.json"
        if trajectory_path.exists():
            trajectories.extend(read_json_records(trajectory_path, Trajectory))
    if trajectories:
        write_records(args.output / "trajectories.json", trajectories)
    summary = {
        "requested": len(prepared),
        "completed_results": len(results),
        "local_errors": errors,
        "results": sorted(results, key=lambda item: item["batch_index"]),
    }
    write_json(args.output / "batch_summary.json", summary)
    print(
        "H batch complete: {}/{} sessions exported → {}".format(
            len(results), len(prepared), args.output.resolve()
        )
    )
    return 0 if not errors else 1


def _h_export(args: argparse.Namespace) -> int:
    client = _h_client(args.region)
    session = client.get_session(args.session_id)
    events = client.list_events(args.session_id)
    trajectory = trajectory_from_session(
        session,
        events,
        task=args.task_key,
        inputs=_json_object(args.params, "--params"),
        variant=args.variant,
        app=args.app,
        preconditions=_json_object(args.preconditions, "--preconditions"),
        expected=_json_object(args.expected, "--expected") if args.expected else None,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "session.json", session)
    write_json(args.output / "events.json", events)
    write_records(args.output / "trajectory.json", [trajectory])
    print(
        "Exported {} action(s) from H session {} → {}".format(
            len(trajectory.steps), args.session_id, args.output.resolve()
        )
    )
    return 0


def _h_verify(args: argparse.Namespace) -> int:
    skills = read_json_records(args.skill, Skill)
    if len(skills) != 1:
        raise ValueError("h-verify currently expects exactly one candidate skill")
    cases = read_json_records(args.cases, HVerificationCase)
    client = _h_client(args.region)
    updated, results = verify_skill_hcompany(
        client,
        skills[0],
        cases,
        workers=args.workers,
        wait_timeout_s=args.wait_timeout_s,
        poll_s=args.poll_s,
    )
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for result in results:
        case_dir = output / "cases" / result["case_id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        write_json(case_dir / "evidence.json", result)
    compact_results = []
    for result in results:
        compact = dict(result)
        compact.pop("events", None)
        compact_results.append(compact)
    write_records(output / "verified_skill.json", [updated])
    write_json(
        output / "verification_summary.json",
        {
            "mode": "agent-mediated H execution verification",
            "candidate_id": skills[0].id,
            "verified": updated.verified,
            "pass_rate": updated.pass_rate,
            "passed": sum(1 for result in results if result["passed"]),
            "total": len(results),
            "results": compact_results,
        },
    )
    print(
        "H verification: {}/{} passed; skill {} → {}".format(
            sum(1 for result in results if result["passed"]),
            len(results),
            "verified" if updated.verified else "rejected",
            output.resolve(),
        )
    )
    return 0 if updated.verified else 1


def _h_publish(args: argparse.Namespace) -> int:
    skills = read_json_records(args.skills, Skill)
    verified = [skill for skill in skills if skill.verified]
    if not verified:
        raise ValueError("no verified skills found; refusing to publish unverified procedures")
    specs = [h_skill_spec(skill, prefix=args.prefix) for skill in verified]
    if args.dry_run:
        output = args.output or Path("artifacts/h_skill_specs.json")
        write_json(output, specs)
        print("Wrote {} H skill spec(s) without API writes → {}".format(len(specs), output))
        return 0

    client = _h_client(args.region)
    results = []
    for spec in specs:
        action = client.upsert_skill(spec, message="Publish verified SkillForge procedure")
        results.append({"name": spec["name"], "action": action})
        print("{} H skill {}".format(action, spec["name"]))
    return 0


def _voice(args: argparse.Namespace) -> int:
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    client = ElevenLabsClient()
    output = client.write_speech(
        text,
        args.output,
        voice_id=args.voice_id,
        model_id=args.model_id,
    )
    print("Wrote ElevenLabs narration ({} bytes) → {}".format(output.stat().st_size, output))
    return 0


def _webdemo(args: argparse.Namespace) -> int:
    from .webdemo import create_app

    artifacts = args.artifacts if args.artifacts.is_absolute() else REPOSITORY_ROOT / args.artifacts
    app = create_app(artifacts)
    print("Serving SkillForge control room at http://{}:{}".format(args.host, args.port))
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


def _video_study(args: argparse.Namespace) -> int:
    manifest = generate_fixture_study(args.output / "fixtures")
    manifest_path = args.output / "fixtures" / "study_manifest.json"
    print("Generated {} synthetic study fixtures → {}".format(manifest["case_count"], manifest_path))
    if args.generate_only:
        return 0
    result = run_video_study(
        manifest_path,
        args.output / "study",
        workers=args.workers,
        sample_fps=args.sample_fps,
    )
    aggregate = result["aggregate"]
    print(
        "Video study: {:.0f}% micro action accuracy ({}/{}), exact sequences {}/{}, mean click error {} → {}".format(
            aggregate["micro_action_type_accuracy"] * 100,
            aggregate["matched_actions"],
            aggregate["total_actions"],
            aggregate["exact_action_sequence_cases"],
            aggregate["successful_extractions"],
            (
                "{:.1f}px".format(aggregate["mean_case_click_error_px"])
                if aggregate["mean_case_click_error_px"] is not None
                else "n/a"
            ),
            args.output / "study" / "study_report.md",
        )
    )
    return 0 if aggregate["failed_extractions"] == 0 else 1


def _correct_skill(args: argparse.Namespace) -> int:
    skills = read_json_records(args.skills, Skill)
    if args.skill_id:
        selected = [skill for skill in skills if skill.id == args.skill_id]
    else:
        selected = skills
    if len(selected) != 1:
        raise ValueError("select exactly one skill with --skill-id")
    try:
        spec = json.loads(args.correction.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("correction spec is not valid JSON: {}".format(exc)) from exc
    if not isinstance(spec, dict):
        raise ValueError("correction spec must be a JSON object")
    revised, record, appended = learn_skill_correction(selected[0], spec, args.memory)
    write_records(args.output, [revised])
    print(
        "{} correction {} in memory; wrote unverified revised skill {} → {}".format(
            "Stored" if appended else "Reused",
            record["id"],
            revised.id,
            args.output,
        )
    )
    print("Re-run verification before publishing this revised skill.")
    return 0


def _video_fixture(args: argparse.Namespace) -> int:
    metadata = generate_synthetic_fixture(args.output, query=args.query)
    print("Generated synthetic video fixture → {}".format(metadata["video"]))
    print("Ground truth → {}".format(metadata["ground_truth"]))
    return 0


def _video_extract(args: argparse.Namespace) -> int:
    if args.max_keyframes > 5:
        raise ValueError("--max-keyframes cannot exceed 5 with the Holo vision API")
    trajectory, evidence = extract_video_trajectory(
        args.video,
        args.output,
        task=args.task_key,
        sample_fps=args.sample_fps,
        max_keyframes=args.max_keyframes,
        inputs=_json_object(args.params, "--params"),
        app=args.app,
        variant=args.variant,
    )
    write_records(args.output / "trajectories.json", [trajectory])
    write_json(args.output / "extraction.json", evidence)
    print(
        "Extracted {} canonical action(s) from {} → {}".format(
            len(trajectory.steps), args.video, args.output / "trajectories.json"
        )
    )
    print("Extraction evidence → {}".format(args.output / "extraction.json"))
    return 0


def _video_eval(args: argparse.Namespace) -> int:
    extraction = json.loads(args.extraction.read_text(encoding="utf-8"))
    truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    if not isinstance(truth, list):
        raise ValueError("ground truth must be a JSON array")
    actions = extraction.get("extraction", {}).get("actions", [])
    if not isinstance(actions, list):
        raise ValueError("extraction evidence does not contain an actions array")
    metrics = evaluate_extraction(actions, truth)
    metrics["predicted_action_count"] = len(actions)
    metrics["ground_truth_action_count"] = len(truth)
    write_json(args.output, metrics)
    print(
        "Video extraction action accuracy {:.0f}% ({}/{}) → {}".format(
            metrics["action_type_accuracy"] * 100,
            metrics["matched_actions"],
            metrics["total_actions"],
            args.output,
        )
    )
    return 0


def _induce(args: argparse.Namespace) -> int:
    traces = read_json_records(args.traces, Trajectory)
    skills = induce_skills(traces)
    if not skills:
        raise ValueError("no skills induced; each app/task/variant group needs at least two traces")
    write_records(args.output, skills)
    print("Induced {} candidate skill(s) from {} trajectories → {}".format(
        len(skills), len(traces), args.output
    ))
    return 0


def _verification_payload(updated, results, verified):
    verified_candidate_count = sum(1 for result in results if result.verified)
    return {
        "summary": {
            "candidate_count": len(updated),
            "verified_candidate_count": verified_candidate_count,
            "published_unique_count": len(verified),
            "deduplicated_count": verified_candidate_count - len(verified),
            "rejected_count": len(updated) - verified_candidate_count,
        },
        "candidates": [skill.to_dict() for skill in updated],
        "results": [result.to_dict() for result in results],
    }


def _verify(args: argparse.Namespace) -> int:
    skills = read_json_records(args.skills, Skill)
    cases = read_json_records(args.cases, VerificationCase)
    updated, results, verified = verify_library(skills, cases)
    write_records(args.output, verified)
    write_json(args.evidence, _verification_payload(updated, results, verified))
    verified_candidates = sum(1 for result in results if result.verified)
    print(
        "Verified {}/{} candidate skill(s); published {} unique → {}".format(
            verified_candidates, len(skills), len(verified), args.output
        )
    )
    return 1 if args.strict and verified_candidates != len(skills) else 0


def _with_verified_status(candidates: Sequence[Skill], published: Sequence[Skill]) -> List[Skill]:
    candidate_by_id = _unique_skills_by_id(candidates, "candidate")
    verified_by_id = _unique_skills_by_id(published, "published")
    for skill_id, verified in verified_by_id.items():
        candidate = candidate_by_id.get(skill_id)
        if candidate is None:
            raise ValueError(
                "published skill {!r} has no matching candidate".format(skill_id)
            )
        if not verified.verified:
            raise ValueError("published skill {!r} is not marked verified".format(skill_id))
        if behavior_key(candidate) != behavior_key(verified):
            raise ValueError(
                "published skill {!r} does not match candidate behavior".format(skill_id)
            )

    merged: List[Skill] = []
    for candidate in candidates:
        verified = verified_by_id.get(candidate.id)
        merged.append(
            dataclasses.replace(
                candidate,
                verified=verified is not None,
                pass_rate=verified.pass_rate if verified is not None else candidate.pass_rate,
            )
        )
    return merged


def _unique_skills_by_id(skills: Sequence[Skill], label: str):
    indexed = {}
    for skill in skills:
        if skill.id in indexed:
            raise ValueError("duplicate {} skill id {!r}".format(label, skill.id))
        indexed[skill.id] = skill
    return indexed


def _evaluate(args: argparse.Namespace) -> int:
    traces = read_json_records(args.traces, Trajectory)
    candidates = read_json_records(args.skills, Skill)
    published = read_json_records(args.verified, Skill)
    tasks = read_json_records(args.tasks, EvaluationTask)
    prepared = _with_verified_status(candidates, published)
    result = evaluate(traces, prepared, tasks)
    write_json(args.output, result)
    _print_evaluation(result)
    print("Evaluation evidence → {}".format(args.output))
    return 0


def _demo(args: argparse.Namespace) -> int:
    output = args.output
    traces = read_json_records(EXAMPLES_ROOT / "traces.json", Trajectory)
    cases = read_json_records(EXAMPLES_ROOT / "verification_cases.json", VerificationCase)
    tasks = read_json_records(EXAMPLES_ROOT / "evaluation_tasks.json", EvaluationTask)

    candidates = induce_skills(traces)
    updated, results, verified = verify_library(candidates, cases)
    evaluation = evaluate(traces, updated, tasks)

    write_records(output / "candidates.json", candidates)
    write_json(output / "verification.json", _verification_payload(updated, results, verified))
    write_records(output / "verified_skills.json", verified)
    write_json(output / "evaluation.json", evaluation)
    write_reports(output, traces, updated, results, verified, evaluation)

    print("SkillForge demo complete")
    verified_candidates = sum(1 for result in results if result.verified)
    print(
        "  {} trajectories → {} candidates → {}/{} verified → {} unique published".format(
            len(traces),
            len(candidates),
            verified_candidates,
            len(candidates),
            len(verified),
        )
    )
    _print_evaluation(evaluation)
    print("  Artifacts → {}".format(output.resolve()))
    return 0


def _print_evaluation(result) -> None:
    print("  Four-condition deterministic smoke benchmark:")
    for condition in CONDITIONS:
        item = result["conditions"][condition]
        print(
            "    {:18} {:>3}/{:<3} {:>4.0f}%".format(
                CONDITION_LABELS[condition],
                item["successes"],
                item["attempts"],
                item["success_rate"] * 100,
            )
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, ValueError) as exc:
        print("skillforge: error: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
