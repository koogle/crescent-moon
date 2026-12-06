# Open-Vocabulary Prompt Detection (Zero-Training Checks & v2 Plan)

## Question

Can existing Crescent Moon slot heads detect arbitrary categories and phrases supplied in the
prompt—without being restricted to the 80 COCO classes and without new training?

Although every published head was trained on COCO category names, the Moondream 2 backbone
(`text.wte`, `text.lm_head`, and `region.*`) stays frozen. Two properties of the existing
architecture suggest zero-training transfer might be possible if inference does not filter to
`self.vocabulary`:

1. **Frozen full-vocabulary heads:** Label positions read out through Moondream 2's frozen
   51,200-token `lm_head`, and `slots-prompted-teacher-coco-rank64` already attends to category
   token blocks appended after the image prefix.
2. **Frozen native prompt and masked-diffusion conditioning:** The frozen prefix decoder
   understands Moondream 2's native `detect` prompt template, and heads trained with denoising
   (`diffusion_loss`) learned to predict boxes conditioned on revealed label tokens embedded
   through frozen `text.wte`.

## Implemented Checks

`SlotDetector` (`src/crescent_moon/train_slots.py`) now exposes two orthogonal inference axes
(`prompt_mode` and `label_mode`), configurable in JSON configs or via `modal_app.py::main`
(`--prompt-mode`, `--label-mode`, `--prompt-group-size`):

| `prompt_mode` | How requested phrases enter the head | Prefix cache |
|---|---|---|
| `none` | Unprompted single pass | Computed once per image |
| `blocks` | Requested phrases tokenized to `label_tokens`-wide blocks after the image prefix (arbitrary phrases, not filtered to COCO) | Per prompt group (`prompt_group_size`) |
| `detect` | Moondream 2's native `detect` prompt template (`prefix + phrase + suffix`), one phrase per pass | Per phrase |
| `reveal` | Masked-diffusion conditioning: phrase tokens revealed at every slot's label positions (`known`), box positions masked | Computed once per image and reused across phrases |

| `label_mode` | How each slot is matched to a requested phrase |
|---|---|
| `vocabulary` | Exact argmax match against the checkpoint's training vocabulary (existing behaviour) |
| `open` | Exact argmax match against the requested phrases' token blocks |
| `score` | Joint token probability $P(\text{phrase} \mid \text{slot})$ from full `lm_head` logits; each slot picks its best requested phrase |
| `prompt` | Assigns every slot directly to the single prompted phrase (`label_confidence = 1.0`), isolating localization from vocabulary bias (requires per-phrase mode: `detect`, `reveal`, or `blocks` with `prompt_group_size=1`) |

With `all_slots=true` and `label_mode != "vocabulary"`, each slot also records `raw_label` (the
decoded argmax tokens from `lm_head`) so post-hoc analysis can inspect whether the head emits
the prompted word, a COCO synonym, or noise.

## Evaluation Suite

`configs/open-vocab-slots.json` runs three progressive checks through the existing `run.evaluate`
harness (using the same seeds and splits as `configs/moondream2.json` so LVIS and RefCOCO-M are
directly comparable to the Moondream 2 and 3.1 baselines in `docs/training-log.md`):

1. **Level 1 — Synonyms (`coco_val2017_synonyms`):** 200 COCO val2017 images with 12 common
   categories renamed to non-COCO synonyms (`couch -> sofa`, `airplane -> aeroplane`,
   `motorcycle -> motorbike`, `person -> human`, `cup -> mug`, etc.; `tasks.rename_queries`).
   Visual concepts are seen; only the prompt words are unseen.
2. **Level 2 — Unseen categories (`lvis_minival`):** 300 LVIS v1 minival images (~1,200
   categories, mostly non-COCO).
3. **Level 3 — Referring expressions (`refcoco_m_val`):** 300 RefCOCO-M val images with
   free-form multi-word expressions.

> [!NOTE]
> The code, config, and unit tests are implemented and verified locally (`uv run pytest`).
> GPU evaluations on Modal have not been run yet.

## Commands to Run on Modal

Run the main zero-training matrix on an L40S (each run records all slots at threshold `0.0` so
thresholds and curves can be scored offline with `python -m crescent_moon.run score`):

```sh
# 1. Prompted head with open-vocab block prompts + logit scoring
uv run modal run --detach modal_app.py::main \
  --run-id openvocab-prompted-blocks-score \
  --config configs/open-vocab-slots.json \
  --slots-run slots-prompted-teacher-coco-rank64 \
  --prompt-mode blocks --label-mode score --gpu L40S

# 2. Prompted head with open-vocab block prompts + exact argmax decoding
uv run modal run --detach modal_app.py::main \
  --run-id openvocab-prompted-blocks-open \
  --config configs/open-vocab-slots.json \
  --slots-run slots-prompted-teacher-coco-rank64 \
  --prompt-mode blocks --label-mode open --gpu L40S

# 3. Native Moondream detect prompt (prompt-assigned boxes, bypassing COCO lm_head bias)
uv run modal run --detach modal_app.py::main \
  --run-id openvocab-prompted-detect-prompt \
  --config configs/open-vocab-slots.json \
  --slots-run slots-prompted-teacher-coco-rank64 \
  --prompt-mode detect --label-mode prompt --gpu L40S

# 4. Masked-diffusion label reveal (reuses unprompted prefix cache across phrases)
uv run modal run --detach modal_app.py::main \
  --run-id openvocab-rank64-reveal-prompt \
  --config configs/open-vocab-slots.json \
  --slots-run slots-teacher-coco-rank64 \
  --prompt-mode reveal --label-mode prompt --gpu L40S

# 5. Unprompted head with full-vocabulary phrase logit scoring (baseline control)
uv run modal run --detach modal_app.py::main \
  --run-id openvocab-rank64-none-score \
  --config configs/open-vocab-slots.json \
  --slots-run slots-teacher-coco-rank64 \
  --prompt-mode none --label-mode score --gpu L40S
```

Score any finished run across thresholds:

```sh
uv run python -m crescent_moon.run score \
  --predictions artifacts/<RUN_ID>/predictions.jsonl \
  --min-score 0.01 0.05 0.1 0.2 0.3 0.5
```

## Decision Criteria & Crescent Moon v2 Plan

- **Zero-training works** if one of the modes above achieves strong F1 on `coco_val2017_synonyms`
  (near COCO-class performance) and meaningful recall/F1 on non-COCO LVIS categories (comparable
  to Moondream 2's 0.644 LVIS F1) without collapsing precision.
- **Partial transfer (synonyms work, unseen categories fail):** `text.wte` / `lm_head` semantics
  survive, but the slot adapters learned to propose only COCO-like foreground objects.
- **No transfer (even synonyms fail):** the adapters overfit to the 80 COCO token IDs in the
  prompt/label positions and ignore out-of-distribution prompt tokens.

If zero-training fails or only partially transfers, **Crescent Moon v2** will train an
open-vocabulary prompted head using Moondream itself as the teacher:

1. **Open-vocabulary label generation with Moondream:** Prompt Moondream 2 / 3.1 (via the
   existing `PhotonDetector` / `MoondreamDetector` path) on diverse images with broad phrase
   lists (LVIS categories, Objects365 categories, Open Images labels, and referring expressions)
   to generate open-vocabulary `(image, phrase, boxes)` training data—including verified absent
   phrases so the head learns to return no boxes when a prompted phrase is not in the image.
2. **Prompt-conditioned slot training:** Extend `train_slots.py` (`Features` and `batch_prompts`)
   from a fixed `COCO_NAMES` table to per-image arbitrary phrase lists tokenized on the fly with
   `encode_phrase` (or variable-length prompt blocks with phrase index supervision / contrastive
   matching against prompt token hidden states so phrases longer than 3 tokens work cleanly).
3. **Evaluation:** Measure on the exact same `configs/open-vocab-slots.json` suite plus COCO
   val2017 to verify open-vocabulary generalization without regressing closed-set COCO speed or
   accuracy.
