# SkillForge

**Final narrated demo:** `artifacts/skillforge_final_demo_clementine_voice.mp4` (69 seconds, ElevenLabs cloned-voice narration).

**Hackathon pitch:** SkillForge fixes a practical browser-automation frustration:
people can demonstrate a repetitive web workflow, but agents either copy it
blindly, fail silently, or make correction feel like prompt roulette. SkillForge
turns demonstrations into an inspectable parameterized skill, lets a human store
a correction as procedural memory, verifies execution in real H cloud browsers,
and only then allows publication to the H skill catalog.

**Why H Company:** the implementation uses the H Agents API for parallel cloud
browser demonstrations, H Holo vision models for screen-video action extraction,
agent-mediated execution verification in real browser sessions, and the H skill
catalog as the governed distribution channel. ElevenLabs can narrate the demo
status, but is not required for the core workflow.

**Control-room demo:**

```bash
python3 -m pip install '.[video,demo]'
export HAI_API_KEY="hk-..."
python3 -m skillforge webdemo --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860`. The control room shows live extraction metrics,
the induced `{{query}}` skill, correction memory, real H verification evidence,
and controls for extraction, induction, correction, H verification, and catalog
update. The verified-only gate is the central UX rule: a correction can revise a
candidate, but cannot publish it without re-verification.

---

SkillForge is a small, executable proof of the **video/action extraction →
reusable skill → execution verification → benchmark** loop. It extracts actions
from constrained clean screen recordings, merges repeated demonstrations into
parameterized skills, replays candidates against independent test cases where a
sandbox is available, and only publishes candidates that reach the expected
state every time.

The included MiniCalc adapter is deliberately deterministic and dependency-free,
so the complete loop runs locally in seconds. It is an adapter seam, not a claim
that a toy spreadsheet is OSWorld.

## Run the complete demo

Requires Python 3.9+ and no third-party packages.

```bash
python3 -m skillforge demo --output artifacts/demo
```

The command writes:

- `candidates.json` — skills induced from multiple traces;
- `verification.json` — case- and step-level replay evidence;
- `verified_skills.json` — the publishable, verified-only library;
- `evaluation.json` — all held-out outcomes for four conditions;
- `report.md` and `report.html` — a compact, shareable result summary.

Run the checks with:

```bash
python3 -m pip install '.[dev,video]'
python3 -m pytest -q
```

## What the demo proves

```text
extracted traces ──► strict induction ──► candidate skills
                                               │
independent cases ──► deterministic replay ────┤
                                               ▼
                                    verified-only library
                                               │
held-out tasks ────────────────────────────────┴──► 4-way comparison
```

The fixtures contain two versions of the same spreadsheet procedure:

- a current version that enters a real `=SUM(...)` formula;
- a better-supported but stale version that types `SUM(...)` as plain text.

Naive retrieval favors the stale skill because it has more source tutorials.
Replay verification rejects it using an independent expected state. Held-out
task parameters differ from every training trace, so copying a raw trajectory
does not get accidental credit.

The four conditions are:

1. `no_library` — execute no reusable plan;
2. `raw_trajectory` — replay one tutorial literally;
3. `unverified_skill` — retrieve from all induced candidates;
4. `verified_skill` — retrieve only candidates that passed every replay case.

Results are labeled **deterministic smoke benchmark**. They validate the
experimental plumbing; they are not evidence of real GUI-agent uplift.

## Use the stages separately

```bash
python3 -m skillforge induce \
  --traces examples/traces.json \
  --output artifacts/candidates.json

python3 -m skillforge verify \
  --skills artifacts/candidates.json \
  --cases examples/verification_cases.json \
  --output artifacts/verified_skills.json \
  --evidence artifacts/verification.json

python3 -m skillforge evaluate \
  --traces examples/traces.json \
  --skills artifacts/candidates.json \
  --verified artifacts/verified_skills.json \
  --tasks examples/evaluation_tasks.json \
  --output artifacts/evaluation.json
```

Input files may be a JSON array or JSONL. Templates use `{{parameter_name}}`.
Induction is intentionally strict: aligned traces must have the same action
types and every varying value must be explainable by a named trace input.
Structural disagreement is reported instead of being silently hallucinated
into a procedure.

## Extract actions from clean screen recordings

This is a deliberately constrained proof of concept, not a Video2Action-scale
extractor. Supported input is a fixed-resolution continuous screen recording
with a visible cursor highlight, no jump cuts, no zooms, and one task. Local
OpenCV selects causally useful keyframes and grounds click coordinates from the
highlighted cursor; H's Holo vision model interprets the semantic actions.

Install the optional video dependencies:

```bash
python3 -m pip install '.[video]'
```

Generate controlled self-labeled videos, extract them in parallel, evaluate
against known ground truth, and induce a parameterized skill:

```bash
python3 -m skillforge video-fixture --output artifacts/video_multi/fixture_linux --query Linux
python3 -m skillforge video-fixture --output artifacts/video_multi/fixture_debian --query Debian

python3 -m skillforge video-extract \
  --video artifacts/video_multi/fixture_linux/synthetic_search_linux.mp4 \
  --task-key synthetic_search \
  --params '{"query":"Linux"}' \
  --sample-fps 4 \
  --output artifacts/video_multi/extract_linux

python3 -m skillforge video-eval \
  --extraction artifacts/video_multi/extract_linux/extraction.json \
  --ground-truth artifacts/video_multi/fixture_linux/ground_truth.json \
  --output artifacts/video_multi/extract_linux/metrics.json

python3 -m skillforge induce \
  --traces artifacts/video_multi/trajectories.json \
  --output artifacts/video_multi/candidates.json
```

The current controlled validation result on ten varied synthetic search videos
is **30/30 action types correct (100% micro accuracy), 8/10 exact sequences,
0 px mean click error, and 0.34 mean temporal-overlap IoU**. The click result
depends on the documented red cursor highlight; the temporal number is the
honest hard part because typing and key presses are only partially observable
in sparse frames. These are synthetic harness results, not tutorial-mining
accuracy claims. Video-induced candidates
are not yet execution-verified: the current verifier backends cover MiniCalc
and H web actions, not arbitrary local screen-video actions.

Extraction writes two artifact classes:

- `trajectories.json` — canonical SkillForge actions with timestamps and model
  confidence removed, suitable for strict induction;
- `extraction.json` — raw evidence, warnings, keyframes, confidence, timing,
  coordinate normalization, and cursor-grounding provenance.

Video2Action itself is not a practical one-hour CPU dependency: its public
pipeline depends on multi-GB vision-language models. This implementation uses
Holo as the semantic frame interpreter and keeps the extractor interface local,
so a future Video2Action/ScreenFilter backend can write the same evidence and
trajectory schema.

## Learn from demonstrated corrections

`correct-skill` implements the smallest persistent correction-memory loop: an
execution error is paired with the corrected human-demonstrated step sequence,
the correction is appended to durable memory, the skill is revised, and the
revision is explicitly forced back to `verified: false`/`pass_rate: 0` until
the ordinary verifier replays it. Repeating the same correction reuses the same
memory record rather than duplicating it.

```bash
python3 -m skillforge correct-skill \
  --skills artifacts/video_multi/candidates.json \
  --correction examples/correction_press_enter_to_click.json \
  --memory artifacts/correction_memory.json \
  --output artifacts/video_multi/revised_candidate.json
```

The correction spec names `step_index`, `error_class`, and replacement
`corrected_steps`. This is procedural memory, not model weight updating; the
safety invariant is that memory can revise a candidate but cannot publish it
without re-verification.

## Connect the real H Company + ElevenLabs stack

SkillForge now includes optional standard-library integrations; the deterministic
core still has no third-party dependency.

Set credentials in the shell only — never in files:

```bash
export HAI_API_KEY="hk-..."
export ELEVENLABS_API_KEY="xi-..."
```

### Collect real computer-use trajectories in parallel

`examples/h_batch_wiki.json` runs four independent Wikipedia demonstrations.
Each task uses the same instruction template with different `query` parameters.

```bash
python3 -m skillforge h-batch \
  --spec examples/h_batch_wiki.json \
  --output artifacts/h_batch_wiki \
  --workers 4

python3 -m skillforge induce \
  --traces artifacts/h_batch_wiki/trajectories.json \
  --output artifacts/h_batch_wiki/candidates.json
```

The H adapter preserves raw sessions/events for audit, but converts visual
actions into portable SkillForge actions: terminal `answer` calls are excluded,
incidental `x`/`y` coordinates are stripped, and target labels such as
`Wikipedia search input box` / `Wikipedia search in center of page` are reduced
to the semantic target `wikipedia search`. Without that adapter policy, strict
induction correctly rejects coordinate and label noise as procedural divergence.

### Verify a candidate in the real browser environment

H does not expose a raw remote action-replay API. `h-verify` therefore uses a
constrained H browser agent as an execution harness, then independently checks:

1. the observed environment-action sequence equals the rendered candidate; and
2. independent expectations match observable end state (for example final URL)
   and any structured answer fields supplied by the case.

This is deliberately labeled **agent-mediated H execution verification**, not
MiniCalc-style deterministic sandbox replay.

```bash
python3 -m skillforge h-verify \
  --skill artifacts/h_batch_wiki/candidates.json \
  --cases examples/h_verification_cases.json \
  --output artifacts/h_verify_wiki \
  --workers 2
```

The command writes `verified_skill.json`, compact verdicts, and per-case event
evidence. A candidate is marked verified only when every case passes. The live
Wikipedia example in `artifacts/h_verify_observation` passes 2/2 cases using
both action equality and final-URL observation matching.

### Publish verified procedures to H

Only records already marked `verified: true` can be published:

```bash
python3 -m skillforge h-publish \
  --skills artifacts/h_verify_wiki/verified_skill.json
```

The H catalog object is a Markdown instruction skill embedding the canonical
JSON procedure contract, parameters, verification pass rate, preconditions, and
source trace IDs. Use `--dry-run --output artifacts/h_skill_specs.json` to audit
the exact payload first.

### Generate an audio status report

```bash
python3 -m skillforge voice \
  --text "SkillForge verification completed successfully." \
  --output artifacts/verification-summary.mp3
```

## Connect other research stacks

The prototype also isolates the two replacements needed for other real
experiments:

- Convert Video2Action, ScreenFilter, TongUI, or logged demonstrations into the
  `Trajectory` schema in `skillforge/models.py`.
- Replace `MiniCalcSandbox` with an OSWorld adapter exposing `reset`, `execute`,
  `snapshot`, and `matches`. Keep the independent verification/evaluation cases.

For a credible first paper result, use one real app, version-pin the sandbox,
report extraction yield and rejection reasons, and run multiple agent seeds on
30–50 held-out tasks. The H integration now supplies a working real-browser
adapter seam; it does not by itself prove cross-app OSWorld uplift.

## Repository map

```text
skillforge/models.py    versioned JSON data contracts and template rendering
skillforge/induce.py    multi-trace abstraction and deterministic fingerprints
skillforge/sandbox.py   safe in-memory MiniCalc replay backend
skillforge/verify.py    evidence capture and verified-only promotion
skillforge/evaluate.py  four-condition held-out execution comparison
skillforge/hcompany.py  H Agents API client and portable trajectory conversion
skillforge/hverify.py   agent-mediated real-browser execution verification
skillforge/videoextract.py constrained video-to-action extraction and metrics
skillforge/videofixture.py deterministic self-labeled synthetic video generator
skillforge/correction.py persistent correction-memory and revision mechanics
skillforge/voice.py     ElevenLabs text-to-speech narration client
skillforge/cli.py       local, video, live-H, publishing, and voice commands
examples/               deterministic fixtures plus live H batch/verification examples
tests/                  dependency-free unit and end-to-end checks
```
