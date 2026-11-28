## Factual Assessment: VideoAgentTrek, Video2Action, ScreenFilter

### Components Overview

| Component | What it is | License | Model Size | GPU Required? |
|---|---|---|---|---|
| **ScreenFilter** | YOLOv8x cursor-detection preprocessor (filters videos by GUI interaction) | MIT | 137 MB | No (runs on CPU, slow) |
| **Video2Action** | Inverse dynamics pipeline: keyframe detection + action identification + GPT validation | MIT | Two 7B/8B VLMs (~14 GB each, BF16) | **Yes** |
| **VideoAgentTrek** | Full pipeline (mining → pretraining → SFT) | MIT | 26B + 8B token training | Yes (for training) |

### Blockers for CPU-only Ubuntu VM in 1 Hour

**1. Model download (Video2Action):** Two Qwen2.5-VL-7B fine-tunes (~28 GB total). Download alone exceeds 1 hour on typical connections.

**2. GPU dependency (Video2Action):** Both `VideoAgentTrek-IDM-s1-7B` (keyframe detection) and `VideoAgentTrek-IDM-s2-7B` (action identification) are 8B-parameter vision-language models. Inference on CPU is impractical — the pipeline config explicitly targets `available_gpus: [0]` with `processes_per_gpu: 2`. Even a single video clip would take minutes per frame on CPU.

**3. OpenAI API key required:** Stages 6 (action validation) and 8 (inner monologue generation) call GPT-4o or DashScope. No local fallback exists.

**4. ScreenFilter is the only CPU-viable piece:** The YOLOv8x cursor detector (137 MB) runs on CPU via `ultralytics`. But it is a narrow preprocessing step (keep/reject videos by cursor presence), not a reusable general-purpose component.

### Recommendation: **NO**

No component can be realistically reused in one hour on a CPU-only Ubuntu VM. ScreenFilter could be installed and run (it's the only CPU-capable piece), but it provides only video filtering, not the core Video2Action functionality. The two 7B VLMs in Video2Action are the heart of the pipeline and are GPU-bound.

**Links:**
- Repo: https://github.com/xlang-ai/VideoAgentTrek
- Paper: https://arxiv.org/abs/2510.19488
- ScreenFilter model: https://huggingface.co/xlangai/VideoAgentTrek-ScreenFilter
- IDM-s1 (keyframe detector): https://huggingface.co/xlangai/VideoAgentTrek-IDM-s1-7B
- IDM-s2 (action identifier): https://huggingface.co/xlangai/VideoAgentTrek-IDM-s2-7B
