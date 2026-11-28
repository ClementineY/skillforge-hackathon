"""Flask control-room demo for the hackathon presentation.

The UI deliberately keeps humans in control: every reusable procedure is visible
as JSON, corrections are explicit, and verification is required before publish.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .correction import learn_skill_correction
from .io import read_json_records
from .models import Skill

try:
    from flask import Flask, jsonify, redirect, render_template_string, request, url_for
except Exception:  # pragma: no cover
    Flask = None

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS = ROOT / "artifacts"

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>SkillForge Control Room</title>
  <style>
    :root { color-scheme: light; --ink:#172033; --muted:#667085; --line:#d9e0ea; --accent:#2457d6; --good:#067647; --warn:#b54708; --bad:#b42318; --bg:#f5f7fb; --card:#fff; }
    * { box-sizing:border-box } body { margin:0; font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif; color:var(--ink); background:var(--bg); }
    header { padding:34px 5vw 26px; color:white; background:linear-gradient(135deg,#111a33,#244eaa 62%,#4077d6); }
    h1 { margin:0 0 8px; font-size:34px; letter-spacing:-.03em } h2 { margin:0 0 12px; font-size:18px } h3 { margin:0 0 8px; font-size:15px }
    header p { max-width:900px; margin:0; color:#dbe7ff; font-size:17px; line-height:1.45 }
    main { padding:24px 5vw 42px; display:grid; gap:18px } .grid { display:grid; grid-template-columns:repeat(12,1fr); gap:18px }
    .card { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:18px; box-shadow:0 8px 24px rgba(20,35,70,.06) }
    .span4{grid-column:span 4}.span6{grid-column:span 6}.span8{grid-column:span 8}.span12{grid-column:span 12}
    @media(max-width:900px){.span4,.span6,.span8{grid-column:span 12}}
    .status{display:inline-flex;align-items:center;border-radius:999px;padding:3px 9px;font-size:12px;font-weight:700}.ok{background:#dcfae6;color:var(--good)}.warn{background:#fef0c7;color:var(--warn)}.bad{background:#fee4e2;color:var(--bad)}
    .metric{font-size:30px;font-weight:800;letter-spacing:-.03em}.muted{color:var(--muted);font-size:13px;line-height:1.4} pre{white-space:pre-wrap;word-break:break-word;background:#101828;color:#e6edf7;border-radius:12px;padding:12px;max-height:280px;overflow:auto;font-size:12px}
    button,.button{border:0;border-radius:10px;background:var(--accent);color:white;font-weight:700;padding:10px 13px;cursor:pointer;text-decoration:none;display:inline-block;margin:3px 4px 3px 0} button.secondary,.button.secondary{background:#e9eef8;color:#203252} button:disabled{opacity:.5}
    input,select,textarea{width:100%;border:1px solid var(--line);border-radius:9px;padding:9px;margin:4px 0 10px;font:inherit} textarea{font-family:ui-monospace,monospace;min-height:92px}
    .steps{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}.step{padding:8px 10px;border-radius:9px;background:#edf2fa;border:1px solid #d6e0ef;font-size:13px}.step strong{display:block}.step.done{background:#dcfae6;border-color:#abefc6}
    a{color:var(--accent)} .inline{display:inline}.row{display:flex;gap:12px;align-items:end}.row>*{flex:1}
  </style>
</head>
<body>
<header>
  <h1>SkillForge Control Room</h1>
  <p>Turn repeated browser demonstrations into reusable H Company skills — with human correction, execution evidence, and a verified-only publishing gate.</p>
</header>
<main>
  <section class="card span12">
    <h2>Customer frustration</h2>
    <div class="muted">Operations and support users can show a browser workflow once, but conventional agents either copy it blindly or hide failures behind fluent answers. SkillForge makes the procedure inspectable, correctable, executable, and auditable before reuse.</div>
    <div class="steps">
      <div class="step done"><strong>1</strong>parallel H demonstrations</div>
      <div class="step done"><strong>2</strong>strict skill induction</div>
      <div class="step done"><strong>3</strong>human correction memory</div>
      <div class="step done"><strong>4</strong>H execution verification</div>
      <div class="step done"><strong>5</strong>verified-only catalog publish</div>
    </div>
  </section>

  <div class="grid">
    <section class="card span4">
      <h2>Video extraction study</h2>
      <div class="metric">{{ "%.0f"|format(study_accuracy) }}%</div>
      <div class="muted">micro action-type accuracy across {{ study_cases }} controlled synthetic clean-screen videos</div>
      <p><span class="status ok">{{ exact_cases }}/{{ study_cases }} exact sequences</span></p>
      <p class="muted">mean click error: {{ click_error }} px · mean temporal-overlap IoU: {{ temporal_iou }}</p>
      <a href="/artifact/video_study/study/study_report.md">Open evidence report</a>
    </section>

    <section class="card span4">
      <h2>H verification</h2>
      <div class="metric">{{ verification_passed }}/{{ verification_total }}</div>
      <div class="muted">live H browser cases passed by action equality plus final-URL observation</div>
      <p><span class="status ok">verified</span> <span class="status warn">agent-mediated</span></p>
      <a href="/artifact/h_verify_observation/verification_summary.json">Open verification evidence</a>
    </section>

    <section class="card span4">
      <h2>User control</h2>
      <div class="metric">{{ correction_count }}</div>
      <div class="muted">persistent correction record(s); revisions are forced unverified until replayed</div>
      <p><span class="status warn">human approval gate</span></p>
      <a href="/artifact/video_multi/correction_memory.json">Open correction memory</a>
    </section>

    <section class="card span8">
      <h2>Induced parameterized skill</h2>
      <div class="muted">Extracted demonstrations become a reusable contract rather than a brittle raw trajectory.</div>
      <pre>{{ skill_json }}</pre>
      <form class="inline" method="post" action="/induce"><button type="submit">Re-run strict induction</button></form>
      <a class="button secondary" href="/artifact/video_multi/candidates.json">Download candidate JSON</a>
    </section>

    <section class="card span4">
      <h2>Correct a step</h2>
      <form method="post" action="/correct">
        <label>Step index<input name="step_index" value="2" type="number" min="0"></label>
        <label>Error class<input name="error_class" value="enter_key_not_submitted"></label>
        <label>Corrected step JSON<textarea name="corrected_step">{"kind":"click","args":{"x":507,"y":106,"target":"Search button"}}</textarea></label>
        <button type="submit">Store correction + revise skill</button>
      </form>
      {% if correction_message %}<p class="status ok">{{ correction_message }}</p>{% endif %}
    </section>

    <section class="card span6">
      <h2>Run live H pipeline</h2>
      <div class="muted">These controls execute the real CLI pipeline. H batch/verification open cloud-browser sessions and may take about a minute.</div>
      <form class="inline" method="post" action="/job/h-batch"><button type="submit">Run parallel H demonstrations</button></form>
      <form class="inline" method="post" action="/job/h-verify"><button type="submit">Run H verification</button></form>
      <form class="inline" method="post" action="/job/h-publish"><button class="secondary" type="submit">Update verified H catalog skill</button></form>
      <h3>Jobs</h3>
      <pre id="jobs">{{ jobs_text }}</pre>
    </section>

    <section class="card span6">
      <h2>Extract a selected video</h2>
      <form method="post" action="/extract">
        <label>Fixture<select name="case_id">{% for case in fixture_cases %}<option value="{{ case.id }}">{{ case.id }} — {{ case.query }} ({{ case.submit_method }})</option>{% endfor %}</select></label>
        <button type="submit">Extract actions with Holo + CV</button>
      </form>
      <div class="muted">Extraction normally takes 20–60 seconds. The job list updates live; artifacts appear under <code>artifacts/webdemo/extractions</code>.</div>
      <h3>Latest extraction metrics</h3>
      <pre>{{ extraction_metrics }}</pre>
    </section>
  </div>
</main>
<script>
async function refreshJobs(){
  try{
    const r=await fetch('/api/jobs'); const data=await r.json();
    document.getElementById('jobs').textContent=data.text;
    if(data.active) setTimeout(refreshJobs,1800);
  }catch(e){setTimeout(refreshJobs,4000)}
}
refreshJobs();
</script>
</body></html>
"""


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


class JobRunner:
    def __init__(self, artifacts: Path) -> None:
        self.artifacts = artifacts
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.Lock()

    def start(self, name: str, command: list, cwd: Path = ROOT) -> str:
        job_id = uuid.uuid4().hex[:8]
        with self.lock:
            self.jobs[job_id] = {"id": job_id, "name": name, "status": "running", "output": "", "started": time.time()}
        thread = threading.Thread(target=self._run, args=(job_id, command, cwd), daemon=True)
        thread.start()
        return job_id

    def _run(self, job_id: str, command: list, cwd: Path) -> None:
        try:
            process = subprocess.Popen(
                command,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=os.environ.copy(),
            )
            output, _ = process.communicate()
            status = "completed" if process.returncode == 0 else "failed"
        except Exception as exc:
            output = str(exc)
            status = "failed"
        with self.lock:
            self.jobs[job_id]["status"] = status
            self.jobs[job_id]["output"] = output[-5000:]
            self.jobs[job_id]["finished"] = time.time()

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            jobs = list(self.jobs.values())
        jobs.sort(key=lambda job: job.get("started", 0), reverse=True)
        lines = []
        active = False
        for job in jobs[:8]:
            active = active or job["status"] == "running"
            lines.append("{} [{}]\n{}".format(job["name"], job["status"], job.get("output", "")[-900:]))
        return {"active": active, "text": "\n\n".join(lines) or "No jobs started in this server session."}


def create_app(artifacts: Path = DEFAULT_ARTIFACTS):
    if Flask is None:
        raise RuntimeError("Flask is required: python3 -m pip install '.[demo]'")
    app = Flask(__name__)
    artifacts = Path(artifacts)
    webdemo = artifacts / "webdemo"
    webdemo.mkdir(parents=True, exist_ok=True)
    runner = JobRunner(webdemo)

    def load_context(**extra):
        study = _read_json(artifacts / "video_study" / "study" / "study_metrics.json", {})
        verification = _read_json(artifacts / "h_verify_observation" / "verification_summary.json", {})
        correction_memory = _read_json(artifacts / "video_multi" / "correction_memory.json", [])
        candidates = _read_json(artifacts / "video_multi" / "candidates.json", [])
        study_cases = _read_json(artifacts / "video_study" / "study" / "study_cases.json", [])
        manifest = _read_json(artifacts / "video_study" / "fixtures" / "study_manifest.json", {"cases": []})
        click_error = study.get("mean_case_click_error_px")
        temporal = study.get("mean_case_temporal_overlap_iou")
        context = {
            "study_accuracy": float(study.get("micro_action_type_accuracy", 0.0)) * 100,
            "study_cases": study.get("case_count", 0),
            "exact_cases": study.get("exact_action_sequence_cases", 0),
            "click_error": "n/a" if click_error is None else "{:.1f}".format(click_error),
            "temporal_iou": "n/a" if temporal is None else "{:.2f}".format(temporal),
            "verification_passed": verification.get("passed", 0),
            "verification_total": verification.get("total", 0),
            "correction_count": len(correction_memory) if isinstance(correction_memory, list) else 0,
            "skill_json": json.dumps(candidates[0] if candidates else {}, indent=2)[:3500],
            "fixture_cases": manifest.get("cases", []),
            "extraction_metrics": json.dumps(study_cases[0].get("metrics", {}) if study_cases else {}, indent=2),
            "jobs_text": runner.snapshot()["text"],
        }
        context.update(extra)
        return context

    @app.get("/")
    def index():
        return render_template_string(PAGE, **load_context())

    @app.get("/api/jobs")
    def api_jobs():
        return jsonify(runner.snapshot())

    @app.get("/artifact/<path:relative>")
    def artifact(relative: str):
        from flask import send_from_directory

        return send_from_directory(str(artifacts), relative, as_attachment=False)

    @app.post("/induce")
    def induce():
        command = [
            sys.executable,
            "-m",
            "skillforge",
            "induce",
            "--traces",
            str(artifacts / "video_multi" / "trajectories.json"),
            "--output",
            str(webdemo / "candidates.json"),
        ]
        result = subprocess.run(command, cwd=str(ROOT), text=True, capture_output=True)
        runner.jobs[uuid.uuid4().hex[:8]] = {
            "name": "strict induction",
            "status": "completed" if result.returncode == 0 else "failed",
            "output": (result.stdout + result.stderr)[-5000:],
            "started": time.time(),
        }
        return redirect(url_for("index"))

    @app.post("/correct")
    def correct():
        try:
            corrected_step = json.loads(request.form["corrected_step"])
            spec = {
                "step_index": int(request.form["step_index"]),
                "error_class": request.form["error_class"],
                "corrected_steps": [corrected_step],
                "correction_source": "web-demo-user",
            }
            skills = read_json_records(artifacts / "video_multi" / "candidates.json", Skill)
            revised, record, appended = learn_skill_correction(
                skills[0], spec, webdemo / "correction_memory.json"
            )
            from .io import write_records

            write_records(webdemo / "revised_candidate.json", [revised])
            message = ("stored" if appended else "reused") + " " + record["id"]
        except Exception as exc:
            message = "error: " + str(exc)
        return render_template_string(PAGE, **load_context(correction_message=message))

    @app.post("/job/<name>")
    def job(name: str):
        commands = {
            "h-batch": [sys.executable, "-m", "skillforge", "h-batch", "--spec", str(ROOT / "examples" / "h_batch_wiki.json"), "--output", str(webdemo / "h_batch_wiki"), "--workers", "4"],
            "h-verify": [sys.executable, "-m", "skillforge", "h-verify", "--skill", str(artifacts / "h_batch_wiki" / "candidates.json"), "--cases", str(ROOT / "examples" / "h_verification_cases.json"), "--output", str(webdemo / "h_verify"), "--workers", "2"],
            "h-publish": [sys.executable, "-m", "skillforge", "h-publish", "--skills", str(artifacts / "h_verify_observation" / "verified_skill.json")],
        }
        if name not in commands:
            return "unknown job", 404
        runner.start(name, commands[name])
        return redirect(url_for("index"))

    @app.post("/extract")
    def extract():
        case_id = request.form.get("case_id", "")
        manifest = _read_json(artifacts / "video_study" / "fixtures" / "study_manifest.json", {"cases": []})
        matches = [case for case in manifest.get("cases", []) if case.get("id") == case_id]
        if matches:
            case = matches[0]
            output = webdemo / "extractions" / case_id
            command = [
                sys.executable,
                "-m",
                "skillforge",
                "video-extract",
                "--video",
                case["video"],
                "--task-key",
                "synthetic_search",
                "--params",
                json.dumps({"query": case["query"], "submit_method": case["submit_method"]}),
                "--sample-fps",
                "4",
                "--output",
                str(output),
            ]
            runner.start("extract " + case_id, command)
        return redirect(url_for("index"))

    return app


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Serve the SkillForge hackathon control-room demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    args = parser.parse_args()
    app = create_app(args.artifacts)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
