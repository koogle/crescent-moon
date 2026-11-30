# Crescent Moon

[![Demo on Huggingface](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/jfrick/crescent-moon) live
detection on a camera or a video file, with the 4-bit version running in the browser and streamed video support.

**Fast object detection from a small vision-language model via slots.**

![Crescent Moon precision, recall, COCO F1, and VOC F1 against latency](https://huggingface.co/jfrick/crescent-moon/resolve/main/assets/paper-fig1-speed.png)

### Demo Video

*Crescent Moon (rank 128, all 80 COCO classes, 1-frame persistence tracker) on Louis Lumière's public-domain film [Départ de cyclistes (1896)](https://commons.wikimedia.org/wiki/File:D%C3%A9part_de_cyclistes_-_Film_1896.webm) — click to play MP4:*

[![Crescent Moon on Départ de cyclistes (1896)](https://huggingface.co/jfrick/crescent-moon/resolve/main/assets/crescent-moon-demo-1896-preview.jpg)](https://huggingface.co/jfrick/crescent-moon/resolve/main/assets/crescent-moon-demo-1896.mp4)

<video src="https://huggingface.co/jfrick/crescent-moon/resolve/main/assets/crescent-moon-demo-1896.mp4" controls width="100%"></video>

*Out-of-distribution animation: YOLO11x (left, 12 ms/pass) vs. Crescent Moon (right, rank 128 fast, 86 ms/pass, 1-frame persistence tracker) on the public-domain 1941 cartoon [Superman: The Mad Scientist](https://archive.org/details/superman-fleischer-brothers-animated-series-1941-1943) — click to play MP4:*

[![YOLO11x vs. Crescent Moon on Superman: The Mad Scientist (1941)](https://huggingface.co/jfrick/crescent-moon/resolve/main/assets/examples-superman.jpg)](https://huggingface.co/jfrick/crescent-moon/resolve/main/assets/superman_1941_yolo_vs_cm.mp4)

<video src="https://huggingface.co/jfrick/crescent-moon/resolve/main/assets/superman_1941_yolo_vs_cm.mp4" controls width="100%"></video>

### Abstract

During pretraining, small vision-language models (VLMs) learn a visual understanding of
the world, but due to the causal generation of responses VLMs are often too slow for
object detection. Inspired by diffusion-based drafting for language models, we implement
VLM object detection as a one-pass task: we add learnable slots to a frozen Moondream 2
model (1.9B), fill them in a single forward pass, and decode them through the model's
existing representations. We train a set of low-rank adapters and a linear objectness
head (predicting whether a slot holds an object) on 46k COCO and 17.7k teacher-labelled
images, and demonstrate that the result matches Moondream 3.1 (9.3B) F1, in less than
half the time on COCO val2017 (0.090 s vs. 0.204 s). It ties 3.1 on unseen Pascal VOC
2007 (0.857 vs. 0.862). Contrary to a dedicated model such as YOLO11x, this detector is
more robust to domain shift. Because of its flat sub-100 ms latency we can use it for
continuous detection on video streams regardless of category count. We found small-object
recall to be worse than either Moondream model, but we can close this gap through tiling,
which is a lever to trade off speed against recall.

### Precision–Recall & Area Under the PR Curve (AUC)

![Precision–recall curves on COCO and Pascal VOC](https://huggingface.co/jfrick/crescent-moon/resolve/main/assets/selection-precision-recall.png)

![Area under the precision–recall curve across trained slot models](https://huggingface.co/jfrick/crescent-moon/resolve/main/assets/selection-areas.png)

- Results: [`docs/results.md`](docs/results.md) (overview) and
  [`docs/training-log.md`](docs/training-log.md) (every run, negative results included).
- In the browser: [`docs/webgpu.md`](docs/webgpu.md).
- Paper: [`paper/main.tex`](paper/main.tex), two pages; editable copy as a
  [Claude Doc](https://claude.ai/artifact/SWvyTurEodiG2uWnKKQaWc).
- Weights: HF model repository
  [`jfrick/crescent-moon`](https://huggingface.co/jfrick/crescent-moon) (slot heads and,
  under `web/`, the 4-bit browser export).
- Run outputs: HF dataset
  [`jfrick/lm-exploration-results`](https://huggingface.co/datasets/jfrick/lm-exploration-results/tree/main/pr-167/post-training/detection),
  folder `pr-167/post-training/detection/<run id>/`.

## Setup

From the repository root, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --extra dev --extra modal     # add --extra model for PyTorch
git config core.hooksPath .githooks   # ruff before each commit
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Training and evaluation run on [Modal](https://modal.com) and need a Modal token and a
Hugging Face token in the environment; the demo is a Hugging Face Space.

## Inference

On one machine (the `model` extra; a GPU, or slowly on a CPU):

```python
from huggingface_hub import hf_hub_download
from PIL import Image

from crescent_moon.train_slots import SlotDetector

head = hf_hub_download("jfrick/crescent-moon", "slots-teacher-coco-rank64/head.pt")
detector = SlotDetector(head, "cuda", threshold=0.29, tiles=1)  # tiles=2 also reads a 2 x 2 grid
result = detector.detect(Image.open("photo.jpg"), ["person", "dog", "car"])
result["boxes"], result["scores"]  # per phrase: [x0, y0, x1, y1] in pixels, and scores
```

Phrases are COCO category names. `space/demo.json` lists the published heads with their
thresholds.

## Training

A head is one config in `configs/` and one Modal call (an H100, about three hours for
20,000 steps). The backbone stays frozen; image features are encoded once and cached on
the volume.

```sh
uv run modal run --detach modal_app.py::slots --run-id slots-teacher-coco-rank64 \
  --config configs/slots-teacher-coco-rank64.json
```

The head lands on the Modal volume `lm-exploration-parallel-detection` under
`slots/<run id>/`. Configs that train on teacher labels read the private datasets
`jfrick/crescent-moon-teacher-labels-gemini-4-*`; `configs/slots-rank64.json` needs COCO
only.

## Evaluation

```sh
# A trained head on the 500 COCO test images, then Pascal VOC.
uv run modal run --detach modal_app.py::main --run-id RUN-coco \
  --config configs/slots-coco.json --slots-run RUN --gpu L40S
uv run modal run --detach modal_app.py::main --run-id RUN-voc \
  --config configs/voc-slots.json --slots-run RUN --gpu L40S

# The baselines: Moondream 2 through Transformers, Moondream 3.1 through Photon.
uv run modal run --detach modal_app.py::main --run-id moondream2-001
uv run modal run --detach modal_app.py::photon --run-id moondream31-001 \
  --config configs/moondream3.1-photon.json

# Recompute scores from saved predictions.
uv run python -m crescent_moon.run score --predictions artifacts/RUN-coco/predictions.jsonl
```

`--threshold`, `--tiles`, `--max-crops` and `--weight-bits` override the head's settings;
`--all-slots --threshold 0 --tiles 2` records every candidate, which
`scripts/study_selection.py` uses to choose the threshold on `configs/slots-coco-tune.json`.
Results land on the volume under `evaluations/<run id>/` and the launching command saves
the summary under `artifacts/<run id>/`.
