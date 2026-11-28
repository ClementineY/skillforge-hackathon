# Correction-Memory Loop — Design

Full spec saved to `correction_memory_loop.md` (shared). Here's the summary:

## Schema (single `corrections.json`, JSON Lines)

Three record types:
- **action** — id, skill, args, `expected` vs `actual` snapshot, outcome (ok/fail/diverged)
- **correction** — links to parent action, `error_class`, `original_step` → `corrected_step`, `verified` flag
- **skill** — name, version (bumps on revision), ordered step list, timestamps

## Algorithms

1. **Loop:** read skill steps → execute next step in the real environment → observe → compare `expected` vs `actual` → if diverged, record the action, apply the stored correction for that `error_class`, bump the skill version, then **re-verify** by replaying the full revised skill in a sandbox; only publish if the replay succeeds (max 3 retries).

2. **Divergence detection:** JSON-serialized environment snapshots compared via a `delta()` diff function; non-empty diff = divergence.

3. **Skill revision:** the loop looks up the most recent `error_class` for the skill and applies its `corrected_step` — this is the persistent procedural memory, no LLM needed.

## CLI Flow

```
correction-loop init --skill copy_files
correction-loop run --cycle        # one loop iteration
correction-loop status / log / diff
correction-loop patch --skill X --step ... --corrected ...
correction-loop verify --skill X
correction-loop reset
```

## Tests

- **Unit tests:** divergence detection, no-divergence, skill version bumping, replay success/failure.
- **Integration test:** end-to-end CLI run that seeds a clobbering skill, detects the error, applies a patch, and verifies version 2.

## Budget

~200 lines of Python, zero external dependencies, one JSON file as persistent store. Deliberately minimal: it has a real execute→observe→compare cycle, stored corrections, versioned skills, and a sandboxed re-verification replay — the smallest set that makes the loop do something useful rather than just log.
