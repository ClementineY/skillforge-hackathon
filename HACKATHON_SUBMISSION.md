# SkillForge — verified browser skills that learn from correction

**Final narrated demo video:** `artifacts/skillforge_final_demo_clementine_voice.mp4` (69 seconds, ElevenLabs cloned-voice narration).

## One-liner

SkillForge turns repeated browser demonstrations into inspectable, parameterized H Company skills, then makes correction and verification explicit before anything is published for reuse.

## Customer frustration

Operations and support teams repeatedly perform the same browser workflows, but current agent automation is fragile in three ways:

1. raw demonstrations are copied with incidental coordinates, labels, and timing noise;
2. when the agent makes a mistake, the correction is conversational rather than durable procedural memory;
3. a fluent final answer can hide the fact that the browser never reached the required end state.

The result is that teams do not know which reusable automations are safe to trust.

## What SkillForge does

SkillForge is a control room for the complete skill lifecycle:

1. **Demonstrate:** run browser demonstrations in parallel with H Company cloud agents or extract actions from clean screen recordings using Holo vision plus local OpenCV cursor/frame analysis.
2. **Abstract:** strictly merge repeated demonstrations into a parameterized skill such as `type_text(text="{{query}}")`; structural divergence is rejected instead of hallucinated away.
3. **Correct:** a human can replace a wrong step. The correction is written to persistent procedural memory and the revised skill is immediately marked unverified.
4. **Verify:** H cloud-browser sessions execute the candidate while SkillForge independently checks both the exact environment-action sequence and observable final state such as the final URL.
5. **Publish:** only verified skills can be upserted into the H skill catalog.

## Demo path

Start the control room:

```bash
python3 -m pip install '.[video,demo]'
export HAI_API_KEY="hk-..."
python3 -m skillforge webdemo --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860`.

Recommended five-minute flow:

1. Show the control-room lifecycle and the customer problem.
2. Show the parameterized Wikipedia/search skill JSON: it is inspectable rather than a hidden prompt.
3. Edit the correction form and store the correction. Point out that the revised skill is forced back to `verified: false`.
4. Show the live H verification evidence: 2/2 browser cases passed using both action equality and final-URL observation.
5. Show the video extraction study: 10 controlled screen recordings processed in parallel, 100% micro action-type accuracy (30/30), 8/10 exact sequences, 0 px mean click error, and explicit temporal-overlap metrics.
6. Optionally press the live H demonstration or verification buttons and open the H agent-view links while they run.

## Technical execution evidence

- 62 automated tests pass locally.
- Four parallel H Wikipedia demonstrations induced one parameterized skill.
- Observation-based verification passes 2/2 live H cases.
- The verified Wikipedia skill was upserted in the H skill catalog as `skillforge-wikipedia-search-title-15d3b03bbd4a`.
- Ten synthetic screen-recording fixtures were generated with exact ground truth and extracted in parallel.
- The extractor combines Holo semantic frame interpretation with deterministic OpenCV cursor tracking, keyframe selection, coordinate normalization, and click grounding.
- Correction memory is deterministic and append/reuse-safe: identical corrections are deduplicated, and revisions cannot bypass verification.

## Originality

The contribution is not another raw video-to-trajectory extractor. It is a governance loop for reusable computer-use behavior:

```text
demonstration → canonical action evidence → parameterized skill
             → human correction memory → execution verification → catalog
```

The important design decision is separation of evidence from canonical procedure. Model confidence, timestamps, cursor provenance, and warnings are retained for audit, but are removed from the canonical skill before strict induction so noise does not become part of the reusable behavior.

## Limitations, honestly

- The video extractor is a constrained proof of concept for clean fixed-resolution screen recordings with a visible cursor highlight. It is not yet a noisy YouTube/tutorial miner.
- Video-induced skills are not yet executable-verified in a local OS desktop sandbox.
- H verification is agent-mediated because H does not expose raw remote action replay; SkillForge mitigates this by checking independently observable browser state rather than trusting the agent's answer.
- Temporal overlap remains harder than action type and click-position extraction because key presses and typing boundaries are only partially observable in sparse frames.

## What is next

1. Replace the synthetic cursor-highlight constraint with robust standard-cursor tracking.
2. Add an OSWorld or controlled desktop replay backend for video-induced skills.
3. Expand correction memory into retrieval by error class, application state, and UI-version fingerprint.
4. Evaluate whether verified skills improve H agent success more than raw trajectory exemplars on 30–50 held-out tasks.
