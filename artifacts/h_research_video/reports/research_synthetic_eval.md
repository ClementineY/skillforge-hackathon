# Synthetic Screen-Video Evaluation Harness

## 1. Fixture format (JSONL, one line per action)

Each line is a JSON object describing a single synthetic action and its ground truth:

```json
{
  "scenario": "form_autofill",
  "video": "fixtures/form_autofill.mp4",
  "width": 1280,
  "height": 720,
  "fps": 30,
  "actions": [
    {
      "id": "a1",
      "type": "click",
      "label": "username_field",
      "gt_click": {"x": 400, "y": 250},
      "gt_action_type": "focus_input",
      "temporal_window": {"start": 1.0, "end": 3.0}
    },
    {
      "id": "a2",
      "type": "type",
      "label": "username",
      "gt_text": "user123",
      "temporal_window": {"start": 3.0, "end": 5.0}
    },
    {
      "id": "a3",
      "type": "click",
      "label": "submit_button",
      "gt_click": {"x": 900, "y": 600},
      "gt_action_type": "click_button",
      "temporal_window": {"start": 5.5, "end": 7.0}
    }
  ]
}
```

Fields:
- `type`: `click`, `type`, `hover`, `scroll`, `wait`, `right_click`.
- `gt_click`: ground-truth click in screen pixels (top-left origin).
- `gt_action_type`: the semantic action the click should trigger (e.g. `focus_input`, `click_button`, `open_menu`, `toggle_switch`).
- `gt_text`: expected typed string (for `type` actions).
- `temporal_window`: [start, end] seconds in the video within which the action must occur to count.

## 2. Concrete scenarios (5, each ~30s video, fits in 1h)

| # | Scenario | Actions | What it tests |
|---|----------|---------|---------------|
| 1 | Form auto-fill | click field → type username → click field → type password → click submit | click accuracy + type correctness |
| 2 | Dropdown navigation | click menu → hover item → click submenu → click link | action-type classification (click vs hover) |
| 3 | Scroll & reveal | scroll down → wait → click revealed card | temporal overlap + click accuracy |
| 4 | Modal dialog | click open → click cancel | action-type accuracy (button vs other) |
| 5 | Drag-select box | click start → drag to end → click confirm | click error (drag endpoints as clicks) |

## 3. Metrics & tolerances

- **Action-type accuracy** = # actions whose predicted `gt_action_type` matches ground truth / total. Tolerance: report per-type precision/recall; pass if macro-F1 ≥ 0.85.
- **Click error in pixels** = mean Euclidean distance (px) between predicted and ground-truth click centers, computed only over correctly-timed clicks. Tolerance: mean ≤ 20 px; 90th-percentile ≤ 50 px.
- **Temporal overlap** = IoU between predicted action interval and ground-truth window, averaged over actions. Tolerance: mean IoU ≥ 0.6.

## 4. Harness workflow (runs in <1 hour)

1. `python harness/generate.py --n 5` — render 5 synthetic videos (e.g. with a headless browser + screenshot sequence, or a scene-graph renderer) into `fixtures/`.
2. `python harness/run.py --video fixtures/*.mp4 --gt fixtures/fixtures.jsonl` — feed video through the action-detection pipeline; compare predictions to ground truth.
3. `python harness/report.py` — print metrics above and a per-scenario table.

Total wall-clock: ~30–40 min for generation + evaluation + reporting, well within the 1-hour budget.
