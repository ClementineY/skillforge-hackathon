"""Human-readable reports for the deterministic demo run."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from .models import Skill, VerificationResult


CONDITION_LABELS = {
    "no_library": "No library",
    "raw_trajectory": "Raw trajectory",
    "unverified_skill": "Unverified skill",
    "verified_skill": "Verified skill",
}


def _rate(value: Any) -> str:
    return "{:.0f}%".format(float(value) * 100.0)


def _first_failure(result: VerificationResult) -> str:
    for case in result.case_results:
        if not case.get("passed", False):
            return str(case.get("reason") or case.get("failure_reason") or "failed")
    return "—"


def build_markdown(
    trajectories: Sequence[Any],
    candidates: Sequence[Skill],
    results: Sequence[VerificationResult],
    verified: Sequence[Skill],
    evaluation: Mapping[str, Any],
) -> str:
    conditions = evaluation["conditions"]
    lines = [
        "# SkillForge demo report",
        "",
        "> **Deterministic smoke benchmark.** This validates the abstraction, replay,",
        "> filtering, and comparison plumbing; it is not a real GUI-agent uplift claim.",
        "",
        "## Run summary",
        "",
        "- Source trajectories: {}".format(len(trajectories)),
        "- Induced candidates: {}".format(len(candidates)),
        "- Verified skills published: {}".format(len(verified)),
        "- Verification cases per applicable skill: {}".format(
            max((result.total for result in results), default=0)
        ),
        "- Held-out evaluation tasks: {}".format(
            evaluation.get("metadata", {}).get("task_count", 0)
        ),
        "",
        "## Four-condition comparison",
        "",
        "| Condition | Successes | Attempts | Success rate |",
        "|---|---:|---:|---:|",
    ]
    for key in CONDITION_LABELS:
        item = conditions[key]
        lines.append(
            "| {} | {} | {} | {} |".format(
                CONDITION_LABELS[key],
                item["successes"],
                item["attempts"],
                _rate(item["success_rate"]),
            )
        )

    by_id = {result.skill_id: result for result in results}
    lines.extend(
        [
            "",
            "## Verification decisions",
            "",
            "| Candidate | Variant | Sources | Replay | Decision | First failure |",
            "|---|---|---:|---:|---|---|",
        ]
    )
    for skill in candidates:
        result = by_id[skill.id]
        decision = "published" if result.verified else "rejected"
        failure = _first_failure(result).replace("|", "\\|")
        lines.append(
            "| `{}` | `{}` | {} | {}/{} | **{}** | {} |".format(
                skill.id,
                skill.variant,
                len(skill.source_trace_ids),
                result.passed,
                result.total,
                decision,
                failure,
            )
        )

    lines.extend(
        [
            "",
            "## What happened",
            "",
            "Raw replay kept the training cells and values, so it could not satisfy held-out",
            "tasks. Unverified retrieval preferred the stale candidate because it had more",
            "source tutorials. The stale workflow typed `SUM(...)` as text, so independent",
            "state checks rejected it. Verified-only retrieval then selected the parameterized",
            "current workflow.",
            "",
            "Inspect `verification.json` for every rendered action and observed state, and",
            "`evaluation.json` for per-task plans and failure reasons.",
            "",
        ]
    )
    return "\n".join(lines)


def build_html(
    candidates: Sequence[Skill],
    results: Sequence[VerificationResult],
    evaluation: Mapping[str, Any],
) -> str:
    conditions = evaluation["conditions"]
    cards: List[str] = []
    for key, label in CONDITION_LABELS.items():
        item = conditions[key]
        width = max(2, int(round(float(item["success_rate"]) * 100)))
        cards.append(
            """<article class=\"metric\"><span>{label}</span><strong>{rate}</strong>
            <div class=\"bar\"><i style=\"width:{width}%\"></i></div>
            <small>{successes}/{attempts} held-out tasks</small></article>""".format(
                label=html.escape(label),
                rate=_rate(item["success_rate"]),
                width=width,
                successes=item["successes"],
                attempts=item["attempts"],
            )
        )

    by_id = {result.skill_id: result for result in results}
    rows: List[str] = []
    for skill in candidates:
        result = by_id[skill.id]
        accepted = result.verified
        rows.append(
            """<tr><td><code>{id}</code><small>{variant}</small></td><td>{sources}</td>
            <td>{passed}/{total}</td><td><span class=\"pill {state}\">{decision}</span></td>
            <td>{reason}</td></tr>""".format(
                id=html.escape(skill.id),
                variant=html.escape(skill.variant),
                sources=len(skill.source_trace_ids),
                passed=result.passed,
                total=result.total,
                state="ok" if accepted else "bad",
                decision="Published" if accepted else "Rejected",
                reason=html.escape(_first_failure(result)),
            )
        )

    return """<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width\">
<title>SkillForge demo report</title><style>
:root{{color-scheme:dark;--ink:#f4f1ea;--muted:#a6a29a;--panel:#171918;--line:#2c302e;--lime:#b7f36b;--red:#ff806e}}
*{{box-sizing:border-box}} body{{margin:0;background:#0c0e0d;color:var(--ink);font:15px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif}}
main{{width:min(1080px,calc(100% - 32px));margin:56px auto}} h1{{font-size:clamp(34px,7vw,72px);letter-spacing:-.055em;line-height:.95;margin:0 0 18px}}
.eyebrow{{color:var(--lime);text-transform:uppercase;letter-spacing:.14em;font-weight:700;font-size:12px}} .lede{{color:var(--muted);max-width:720px;font-size:18px}}
.warning{{border:1px solid #4f4b2d;background:#242312;padding:12px 16px;border-radius:10px;margin:28px 0}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:32px 0}} .metric{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px}}
.metric span,.metric small{{display:block;color:var(--muted)}} .metric strong{{display:block;font-size:36px;letter-spacing:-.04em;margin:8px 0}}
.bar{{height:5px;background:#303431;border-radius:9px;overflow:hidden;margin:10px 0}} .bar i{{display:block;height:100%;background:var(--lime)}}
h2{{margin-top:46px}} table{{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line)}} th,td{{text-align:left;padding:13px;border-bottom:1px solid var(--line);vertical-align:top}} th{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.08em}}
td small{{display:block;color:var(--muted)}} code{{color:var(--lime)}} .pill{{font-size:12px;font-weight:800;text-transform:uppercase;letter-spacing:.05em}} .ok{{color:var(--lime)}} .bad{{color:var(--red)}}
.note{{max-width:780px;color:var(--muted)}} @media(max-width:760px){{.metrics{{grid-template-columns:1fr 1fr}} table{{font-size:12px}}}} @media(max-width:440px){{.metrics{{grid-template-columns:1fr}}}}
</style></head><body><main><div class=\"eyebrow\">Verified reusable GUI skills</div><h1>SkillForge<br>smoke report</h1>
<p class=\"lede\">Repeated tutorial traces became parameterized candidates, each candidate was replayed, and only independently verified procedures reached the library.</p>
<div class=\"warning\"><strong>Deterministic smoke benchmark.</strong> This validates experimental plumbing—not real GUI-agent uplift.</div>
<section class=\"metrics\">{cards}</section><h2>Verification decisions</h2>
<table><thead><tr><th>Candidate</th><th>Sources</th><th>Replay</th><th>Decision</th><th>First failure</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Interpretation</h2><p class=\"note\">Literal trajectories failed on new cells and values. Naive skill retrieval preferred the more frequently observed stale procedure. Replay caught its plain-text formula, leaving the working parameterized procedure for verified-only retrieval.</p>
</main></body></html>""".format(cards="".join(cards), rows="".join(rows))


def write_reports(
    output_dir: Path,
    trajectories: Sequence[Any],
    candidates: Sequence[Skill],
    results: Sequence[VerificationResult],
    verified: Sequence[Skill],
    evaluation: Mapping[str, Any],
) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.md").write_text(
        build_markdown(trajectories, candidates, results, verified, evaluation),
        encoding="utf-8",
    )
    (target / "report.html").write_text(
        build_html(candidates, results, evaluation), encoding="utf-8"
    )


__all__ = ["build_html", "build_markdown", "write_reports"]
