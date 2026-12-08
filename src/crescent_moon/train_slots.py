"""Train and evaluate the slot head on cached Moondream 2 image features.

Two stages, both writing under one run folder:

- `encode` runs the frozen vision encoder over one shard of images, from a COCO Parquet
  shard (`coco_items`) or from images labelled by `crescent_moon.teacher`
  (`teacher_items`), and saves the 729 image embeddings per image (raw BF16 bits) with the
  image's kept objects.
- `train` loads those shards, trains the slot head and writes `metrics.jsonl`,
  `heldout.jsonl`, `head.pt`, `report.json` and a head snapshot every `snapshot_every`
  steps (default 5,000) under `snapshots/`.

Labels are filtered to the ones worth learning from: objects covering at least
`min_area` of the image, in images with at most `max_objects` of them. The task is to
find some objects reliably, not to enumerate every annotated one.

This is a single-GPU loop for a set-prediction loss. `training/trainer/loop.py` is
built around token-weighted language-model objectives and packed token data, so it does
not host this experiment.
"""

import copy
import importlib
import json
import math
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from crescent_moon.merge import select, tile_grid
from crescent_moon.slots import (
    COORDINATES,
    PREFIX,
    SlotHead,
    boxes_of,
    diffusion_loss,
    generalized_iou,
    loss_options,
    prefix_cache,
    sample,
    set_loss,
    to_corners,
    total,
)
from crescent_moon.tasks import COCO_NAMES

IMAGE_TOKENS = PREFIX - 1
# Objects covering less than this share of the image are reported as small.
SMALL_AREA = 0.01


def load_backbone(repo, revision, device):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=revision,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map={"": device},
    ).eval()
    model.requires_grad_(False)
    inner = model.model
    # The model's Hub code: its text functions sit next to the model class, rope beside it.
    module = type(inner).__module__
    functions = SimpleNamespace(
        text_encoder=sys.modules[module].text_encoder,
        apply_rotary_emb=sys.modules[module.rsplit(".", 1)[0] + ".rope"].apply_rotary_emb,
    )
    return model, inner, functions


def configure_backbone(inner, weight_bits=None, max_crops=None, weight_group=32):
    """Change a loaded backbone in place to the configuration a head runs on:
    `weight_bits` rounds every Linear weight to that many bits per group of
    `weight_group` (`quantize.round_weights_`), `max_crops` limits the vision encoder's
    high-resolution crops."""
    if weight_bits is not None:
        from crescent_moon.quantize import round_weights_

        layers, weights = round_weights_(inner, weight_bits, weight_group)
        print(f"Rounded {layers} Linear layers ({weights:,} weights) to {weight_bits} bits")
    if max_crops is not None:
        vision = replace(inner.config.vision, max_crops=max_crops)
        inner.config = replace(inner.config, vision=vision)


def feature_variant(config):
    """Name suffix of the image features a training config reads: features depend on the
    backbone's weight rounding and crop limit."""
    bits, crops = config.get("weight_bits"), config.get("max_crops")
    return (f"-w{bits}" if bits else "") + (f"-crops{crops}" if crops else "")


def kept_objects(objects, width, height, min_area, names=COCO_NAMES):
    """Objects covering at least `min_area` of the image, as (name, [cx, cy, w, h] in 0..1)."""
    kept = []
    for category, (x0, y0, x1, y1) in zip(objects["category"], objects["bbox"], strict=True):
        w, h = (x1 - x0) / width, (y1 - y0) / height
        if w * h >= min_area:
            kept.append((names[category], [(x0 + x1) / 2 / width, (y0 + y1) / 2 / height, w, h]))
    return kept


def encode(items, out, config, device="cuda"):
    """Write `<out>.npy` ([N, 729, D] BF16 bits as int16) and `<out>.json` (objects).

    `items` yields (image bytes, record) with records already filtered to usable images.
    """
    import io

    from PIL import Image

    items = list(items)
    _, inner, _ = load_backbone(**config["model"], device=device)
    configure_backbone(inner, config.get("weight_bits"), config.get("max_crops"))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    features = np.lib.format.open_memmap(
        out.with_suffix(".npy"), mode="w+", dtype=np.int16, shape=(len(items), IMAGE_TOKENS, 2048)
    )
    order = []
    for index, (data, record) in enumerate(items):
        image = Image.open(io.BytesIO(data() if callable(data) else data)).convert("RGB")
        with torch.inference_mode():
            embedding = inner._run_vision_encoder(image)
        features[index] = embedding.to(torch.bfloat16).view(torch.int16).cpu().numpy()
        order.append(record)
    features.flush()
    out.with_suffix(".json").write_text(json.dumps(order))
    return len(order)


def usable(objects, config):
    return 1 <= len(objects) <= config["max_objects"]


def coco_items(parquet, config):
    """(image bytes, record) for the usable images of a detection-datasets/coco shard."""
    import pyarrow.parquet as pq

    table = pq.ParquetFile(parquet)
    records = {}
    for group in range(table.metadata.num_row_groups):
        columns = ["image_id", "width", "height", "objects"]
        for row in table.read_row_group(group, columns=columns).to_pylist():
            objects = kept_objects(row["objects"], row["width"], row["height"], config["min_area"])
            if usable(objects, config):
                records[row["image_id"]] = {"image_id": row["image_id"], "objects": objects}
    for group in range(table.metadata.num_row_groups):
        for row in table.read_row_group(group, columns=["image_id", "image"]).to_pylist():
            if row["image_id"] in records:
                yield row["image"]["bytes"], records[row["image_id"]]


def tile_records(image_id, width, height, objects, settings, config):
    """(crop box, record) for each usable tile of an image.

    `objects` are (name, [x0, y0, x1, y1]) in pixels, before any size filter. An object
    belongs to a tile when at least `min_inside` of it lies inside; its box is clipped
    to the tile. The size filter and object count apply at the tile's scale.
    """
    out = []
    for k, (x0, y0, x1, y1) in enumerate(
        tile_grid(width, height, settings["tiles"], settings["overlap"])
    ):
        tw, th = x1 - x0, y1 - y0
        kept = []
        for name, (a0, b0, a1, b1) in objects:
            c0, d0, c1, d1 = max(a0, x0), max(b0, y0), min(a1, x1), min(b1, y1)
            area = max(a1 - a0, 0) * max(b1 - b0, 0)
            inside = max(c1 - c0, 0) * max(d1 - d0, 0)
            if not area or inside / area < settings["min_inside"]:
                continue
            w, h = (c1 - c0) / tw, (d1 - d0) / th
            if w * h >= config["min_area"]:
                kept.append((name, [((c0 + c1) / 2 - x0) / tw, ((d0 + d1) / 2 - y0) / th, w, h]))
        if usable(kept, config):
            out.append(([x0, y0, x1, y1], {"image_id": f"{image_id}#tile{k}", "objects": kept}))
    return out


def coco_tile_items(parquet, config, settings, limit):
    """(crop reader, record) for the tiles of up to `limit` images of a COCO shard that
    hold an object smaller than `small_area` of the image; see `tile_records`."""
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.ParquetFile(parquet)
    tiles = {}
    for group in range(table.metadata.num_row_groups):
        columns = ["image_id", "width", "height", "objects"]
        for row in table.read_row_group(group, columns=columns).to_pylist():
            if len(tiles) >= limit:
                break
            o, w, h = row["objects"], row["width"], row["height"]
            objects = [(COCO_NAMES[c], b) for c, b in zip(o["category"], o["bbox"], strict=True)]
            small = any(
                (b[2] - b[0]) * (b[3] - b[1]) < settings["small_area"] * w * h for _, b in objects
            )
            if small:
                found = tile_records(row["image_id"], w, h, objects, settings, config)
                if found:
                    tiles[row["image_id"]] = found
    for group in range(table.metadata.num_row_groups):
        for row in table.read_row_group(group, columns=["image_id", "image"]).to_pylist():
            for crop, record in tiles.get(row["image_id"], []):
                data = row["image"]["bytes"]

                def read(data=data, crop=crop):
                    buffer = io.BytesIO()
                    Image.open(io.BytesIO(data)).convert("RGB").crop(crop).save(
                        buffer, "JPEG", quality=95
                    )
                    return buffer.getvalue()

                yield read, record


def teacher_items(labels, images, config):
    """(image reader, record) for usable images labelled by `crescent_moon.teacher`.

    `labels` is the teacher's JSONL file and `images` the folder its manifest paths are
    relative to. Boxes are in pixels of the stored image.
    """
    for line in Path(labels).read_text().splitlines():
        reply = json.loads(line)
        if "error" in reply:
            continue
        objects = {
            "category": [COCO_NAMES.index(o["label"]) for o in reply["objects"]],
            "bbox": [o["box"] for o in reply["objects"]],
        }
        kept = kept_objects(objects, reply["width"], reply["height"], config["min_area"])
        if usable(kept, config):
            path = Path(images) / f"{reply['image_id']}.jpg"
            yield path.read_bytes, {"image_id": reply["image_id"], "objects": kept}


class Features:
    """Memory-mapped encoded shards, with labels tokenized into fixed-length blocks."""

    def __init__(self, stems, tokenizer, label_tokens, pad):
        self.arrays = [np.load(Path(stem).with_suffix(".npy"), mmap_mode="r") for stem in stems]
        self.records = [
            r for stem in stems for r in json.loads(Path(stem).with_suffix(".json").read_text())
        ]
        self.index = [(a, i) for a, array in enumerate(self.arrays) for i in range(len(array))]
        self.vocabulary, self.label_tokens = {}, label_tokens
        for name in COCO_NAMES:
            ids = tokenizer.encode(" " + name).ids
            if len(ids) > label_tokens:
                raise ValueError(f"{name!r} needs {len(ids)} label tokens")
            self.vocabulary[name] = ids + [pad] * (label_tokens - len(ids))

    def __len__(self):
        return len(self.index)

    def batch(self, indices, device, prompts=None):
        """Image embeddings, targets as (boxes, tokens) per image, the prompt token ids
        [B, 3 x categories] (None without prompts) and each image's (name, box) truth.

        `prompts` lists each image's categories to ask for; its targets are then the
        objects of those categories only."""
        arrays = [self.arrays[self.index[i][0]][self.index[i][1]] for i in indices]
        embeddings = torch.from_numpy(np.stack(arrays)).to(device).view(torch.bfloat16)
        targets, truths = [], []
        for n, i in enumerate(indices):
            objects = self.records[i]["objects"]
            if prompts is not None:
                objects = [(name, box) for name, box in objects if name in prompts[n]]
            boxes = torch.tensor([box for _, box in objects], device=device, dtype=torch.float32)
            tokens = torch.tensor(
                [self.vocabulary[name] for name, _ in objects], device=device, dtype=torch.long
            ).view(len(objects), self.label_tokens)
            targets.append((boxes.view(-1, 4), tokens))
            truths.append(objects)
        ids = None
        if prompts is not None:
            ids = torch.tensor(
                [[t for name in names for t in self.vocabulary[name]] for names in prompts],
                device=device,
            )
        return embeddings, targets, ids, truths


def pool_embeddings(embeddings, pool):
    """Image embeddings [B, 729, D] averaged over `pool` x `pool` cells of their 27 x 27
    grid (the last cell of a row or column is smaller): [B, ceil(27 / pool) ** 2, D]."""
    batch, tokens, dim = embeddings.shape
    side = math.isqrt(tokens)
    grid = embeddings.float().view(batch, side, side, dim).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(grid, pool, ceil_mode=True, count_include_pad=False)
    return pooled.flatten(2).transpose(1, 2).to(embeddings.dtype)


def image_cache(inner, functions, embeddings, prompt=None, trace=None, pool=1, adapters=None):
    """Prefix keys and values for a batch of image embeddings [B, 729, D], followed by
    the prompt token ids [B, L] when given. `pool` above 1 shortens the image prefix with
    `pool_embeddings` (a head's `prefix_pool`); `adapters` (a head's `prefix_adapters`)
    and `trace` are passed to `prefix_cache`."""
    if pool > 1:
        embeddings = pool_embeddings(embeddings, pool)
    bos = functions.text_encoder(
        torch.tensor([[inner.config.tokenizer.bos_id]], device=embeddings.device), inner.text
    )
    parts = [bos.expand(embeddings.size(0), -1, -1), embeddings.to(bos.dtype)]
    if prompt is not None:
        parts.append(functions.text_encoder(prompt, inner.text).to(bos.dtype))
    return prefix_cache(
        inner.text, torch.cat(parts, dim=1), functions.apply_rotary_emb, trace, adapters
    )


def prompt_categories(present, count, keep, rng):
    """`count` categories to prompt, shuffled: present ones, each kept with probability
    `keep` (at most `count`), and absent ones for the rest."""
    kept = [name for name in sorted(present) if rng.random() < keep]
    rng.shuffle(kept)
    kept = kept[:count]
    absent = [name for name in COCO_NAMES if name not in present]
    chosen = kept + rng.sample(absent, count - len(kept))
    rng.shuffle(chosen)
    return chosen


def batch_prompts(data, indices, settings, rng, heldout=False):
    """Each image's prompt. In training, one random count per batch, present categories
    kept with probability `keep`; held out, every present category (up to the maximum)
    and two absent ones."""
    if settings is None:
        return None
    presents = [{name for name, _ in data.records[i]["objects"]} for i in indices]
    most = settings["max_categories"]
    if heldout:
        count = min(most, max(len(p) for p in presents) + 2)
        return [prompt_categories(p, count, 1.0, rng) for p in presents]
    count = rng.randint(1, most)
    return [prompt_categories(p, count, settings["keep_present"], rng) for p in presents]


def encode_phrase(tokenizer, phrase, label_tokens, pad):
    """Tokenize `phrase` into a fixed-length `label_tokens` block (leading space, padded
    with `pad`, truncated if longer than `label_tokens`)."""
    ids = tokenizer.encode(" " + phrase).ids[:label_tokens]
    return ids + [pad] * (label_tokens - len(ids))


def decode_names(tokens, vocabulary):
    """Map label token blocks [.., T] to category names; None where no category matches."""
    names = {tuple(ids): name for name, ids in vocabulary.items()}
    flat = tokens.reshape(-1, tokens.size(-1)).tolist()
    return [names.get(tuple(ids)) for ids in flat]


def decode_text(tokens, tokenizer, pad):
    """Decode label token blocks [.., T] to stripped text, stopping at `pad`."""
    flat = tokens.reshape(-1, tokens.size(-1)).tolist()
    out = []
    for ids in flat:
        kept = []
        for token_id in ids:
            if token_id == pad:
                break
            kept.append(token_id)
        out.append(tokenizer.decode(kept).strip() if kept else "")
    return out


def score_phrases(logits, phrase_tokens):
    """Joint probability [B, K, P] of each candidate phrase's token block [P, T] under
    the slots' label logits [B, K, T, V]."""
    log_probs = logits.log_softmax(-1)
    positions = torch.arange(phrase_tokens.size(1), device=logits.device)
    return log_probs[:, :, positions[None, :], phrase_tokens].sum(-1).exp()


@torch.no_grad()
def heldout_scores(
    head,
    inner,
    functions,
    data,
    indices,
    batch_size,
    device,
    thresholds,
    options,
    prompting=None,
    pool=1,
):
    """Loss terms, box and label quality by sampler passes, and one-pass F1 at IoU 0.5 per
    objectness threshold.

    A detection counts when its box overlaps an unmatched truth box of the same decoded
    label by at least 0.5.
    """
    from crescent_moon.boxes import match as match_boxes

    head.eval()
    sums, counts = {}, 0
    tallies = {t: [0, 0, 0] for t in thresholds}  # tp, fp, fn
    by_size = {t: {"small": [0, 0], "large": [0, 0]} for t in thresholds}  # found, total
    undecodable = decoded = 0
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        prompts = batch_prompts(data, chunk, prompting, random.Random(start), heldout=True)
        embeddings, targets, prompt, truths = data.batch(chunk, device, prompts)
        cache = image_cache(
            inner, functions, embeddings, prompt, pool=pool, adapters=head.prefix_adapters
        )
        rotate = functions.apply_rotary_emb
        objectness, box_logits, logits = head(inner.text, inner.region, cache, rotate)
        terms, (b_index, s_index, truth_tokens, truth_bins), stats = set_loss(
            objectness, box_logits, logits, targets, **options
        )
        values = {k: v.item() for k, v in terms.items()} | stats
        truth = to_corners(boxes_of(truth_bins))
        for steps in (2, 3):
            _, sampled, tokens, _ = sample(head, inner.text, inner.region, cache, rotate, steps)
            _, iou = generalized_iou(to_corners(sampled[b_index, s_index]), truth)
            values[f"matched_iou_{steps}_steps"] = iou.diagonal().mean().item()
            values[f"label_exact_{steps}_steps"] = (
                (tokens[b_index, s_index] == truth_tokens).all(-1).float().mean().item()
            )
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + value * len(chunk)
        counts += len(chunk)
        names = decode_names(logits.argmax(-1), data.vocabulary)
        scores = objectness.sigmoid()
        corners = to_corners(boxes_of(box_logits.argmax(-1))).cpu().numpy()
        for b, truth in enumerate(truths):
            for threshold in thresholds:
                keep = [k for k in range(head.slots) if scores[b, k] >= threshold]
                decoded += len(keep) * (threshold == thresholds[0])
                undecodable += sum(names[b * head.slots + k] is None for k in keep) * (
                    threshold == thresholds[0]
                )
                for name in {n for n, _ in truth} | {names[b * head.slots + k] for k in keep}:
                    predicted = [corners[b][k] for k in keep if names[b * head.slots + k] == name]
                    wanted = [box for n, box in truth if n == name]
                    pairs = (
                        match_boxes(
                            predicted,
                            [to_corners(torch.tensor(box)).numpy() for box in wanted],
                            0.5,
                        )
                        if predicted and wanted
                        else []
                    )
                    tallies[threshold][0] += len(pairs)
                    tallies[threshold][1] += len(predicted) - len(pairs)
                    tallies[threshold][2] += len(wanted) - len(pairs)
                    found = {t for _, t in pairs}
                    for index, box in enumerate(wanted):
                        size = "small" if box[2] * box[3] < SMALL_AREA else "large"
                        by_size[threshold][size][0] += index in found
                        by_size[threshold][size][1] += 1
    head.train()
    out = {key: value / counts for key, value in sums.items()}
    out["undecodable_label_rate"] = undecodable / max(decoded, 1)
    out["f1_iou_0.5"] = {
        str(t): 2 * tp / max(2 * tp + fp + fn, 1) for t, (tp, fp, fn) in tallies.items()
    }
    out["precision_iou_0.5"] = {str(t): tp / max(tp + fp, 1) for t, (tp, fp, _) in tallies.items()}
    out["recall_iou_0.5"] = {str(t): tp / max(tp + fn, 1) for t, (tp, _, fn) in tallies.items()}
    out["recall_by_size_iou_0.5"] = {
        str(t): {size: found / max(count, 1) for size, (found, count) in sizes.items()}
        for t, sizes in by_size.items()
    }
    return out


def save_head(path, head, config, data, heldout_row):
    """Save the head with the objectness threshold that maximised held-out F1 in
    `heldout_row`; returns that threshold."""
    threshold = float(max(heldout_row["f1_iou_0.5"], key=heldout_row["f1_iou_0.5"].get))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "head": head.state_dict(),
            "config": config,
            "vocabulary": data.vocabulary,
            "threshold": threshold,
        },
        path,
    )
    return threshold


def train(config, features, out, device="cuda", saved=lambda: None, deadline=None):
    """Train the slot head; `features` lists encoded shard stems. Returns the report.

    With `weight_bits` in the config the head trains on the backbone rounded to that many
    bits, so its adapters see the weights a low-bit runtime holds."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config["seed"])
    generator = torch.Generator(device=device).manual_seed(config["seed"])
    _, inner, functions = load_backbone(**config["model"], device=device)
    configure_backbone(inner, config.get("weight_bits"))
    tokens = inner.config.tokenizer
    data = Features(features, inner.tokenizer, config["label_tokens"], tokens.eos_id)
    order = torch.randperm(
        len(data), generator=torch.Generator().manual_seed(config["seed"])
    ).tolist()
    heldout, training = order[: config["heldout_images"]], order[config["heldout_images"] :]
    head = SlotHead(
        inner.text,
        config["slots"],
        config["label_tokens"],
        config["rank"],
        prefix_rank=config.get("prefix_rank", 0),
    ).to(device)
    adapted = ("adapters.", "prefix_adapters.")
    adapters = [p for name, p in head.named_parameters() if name.startswith(adapted)]
    others = [p for name, p in head.named_parameters() if not name.startswith(adapted)]
    groups = [
        {"params": adapters, "base": config["learning_rate"]},
        {"params": others, "base": config["head_learning_rate"]},
    ]
    optimizer = torch.optim.AdamW(groups, lr=config["learning_rate"], weight_decay=0.01)
    sampler = random.Random(config["seed"])
    # Self-training: a slowly averaged copy of the head marks unmatched slots where it
    # confidently sees a COCO category; those slots get no "nothing here" gradient.
    self_ignore = config.get("self_ignore")
    teacher = copy.deepcopy(head).requires_grad_(False) if self_ignore else None
    names = torch.tensor(list(data.vocabulary.values()), device=device)
    steps, warmup = config["steps"], config["warmup_steps"]

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1)))

    options = loss_options(config)
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    first_step, elapsed = 0, 0.0
    state_path = out / "state.pt"
    if state_path.exists():
        # A preempted run continues from its last evaluation boundary.
        # On CPU: generator states must be CPU byte tensors even for a CUDA generator, and
        # load_state_dict moves the weights and optimizer state to the parameters' device.
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        head.load_state_dict(state["head"])
        if teacher is not None:
            teacher.load_state_dict(state["teacher"])
        optimizer.load_state_dict(state["optimizer"])
        sampler.setstate(state["sampler"])
        generator.set_state(state["generator"])
        first_step, elapsed = state["step"], state["seconds"]
        for name in ("metrics.jsonl", "heldout.jsonl"):
            kept = [r for r in map(json.loads, (out / name).read_text().splitlines())]
            kept = [r for r in kept if r["step"] < first_step]
            (out / name).write_text("".join(json.dumps(r) + "\n" for r in kept))
    started = time.time() - elapsed
    stop_reason = "completed"
    with (out / "metrics.jsonl").open("a") as metrics, (out / "heldout.jsonl").open("a") as scores:
        for step in range(first_step, steps + 1):
            if step % config["evaluate_every"] == 0 or step == steps:
                torch.save(
                    {
                        "head": head.state_dict(),
                        "teacher": teacher.state_dict() if teacher is not None else None,
                        "optimizer": optimizer.state_dict(),
                        "sampler": sampler.getstate(),
                        "generator": generator.get_state(),
                        "step": step,
                        "seconds": time.time() - started,
                    },
                    state_path,
                )
                row = heldout_scores(
                    head,
                    inner,
                    functions,
                    data,
                    heldout,
                    config["batch_size"],
                    device,
                    thresholds,
                    options,
                    config.get("prompts"),
                    config.get("prefix_pool", 1),
                )
                scores.write(
                    json.dumps({"step": step, "seconds": time.time() - started} | row) + "\n"
                )
                scores.flush()
                if step and step % config.get("snapshot_every", 5000) == 0:
                    # Intermediate heads stay for later study; state.pt is only for resuming.
                    save_head(
                        out / "snapshots" / f"head-step{step:05d}.pt", head, config, data, row
                    )
                saved()
            if step == steps:
                break
            if deadline is not None and time.time() > deadline:
                stop_reason = "deadline"
                break
            for group in optimizer.param_groups:
                group["lr"] = group["base"] * rate(step)
            picks = sampler.sample(training, config["batch_size"])
            # Seeded by step, so a resumed run draws the same prompts.
            prompt_rng = random.Random(config["seed"] * 1_000_003 + step)
            prompts = batch_prompts(data, picks, config.get("prompts"), prompt_rng)
            embeddings, targets, prompt, _ = data.batch(picks, device, prompts)
            cache = image_cache(
                inner,
                functions,
                embeddings,
                prompt,
                pool=config.get("prefix_pool", 1),
                adapters=head.prefix_adapters,
            )
            rotate = functions.apply_rotary_emb
            objectness, box_logits, logits = head(inner.text, inner.region, cache, rotate)
            ignore = None
            if teacher is not None and step >= self_ignore["start_step"]:
                with torch.no_grad():
                    seen, _, labels = teacher(inner.text, inner.region, cache, rotate)
                tokens = labels.argmax(-1)
                category = (tokens[:, :, None, :] == names[None, None]).all(-1).any(-1)
                ignore = (seen.sigmoid() >= self_ignore["threshold"]) & category
            terms, matching, stats = set_loss(
                objectness, box_logits, logits, targets, **options, ignore=ignore
            )
            # `denoise: false` trains the one-pass set loss alone, without the second,
            # partly revealed pass.
            denoise = (
                diffusion_loss(head, inner.text, inner.region, cache, rotate, matching, generator)
                if config.get("denoise", True)
                else torch.zeros((), device=device)
            )
            loss = total(terms) + denoise
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            if teacher is not None:
                with torch.no_grad():
                    for averaged, current in zip(
                        teacher.parameters(), head.parameters(), strict=True
                    ):
                        averaged.lerp_(current, 1 - self_ignore["decay"])
            if step % config["log_every"] == 0:
                row = {"step": step, "seconds": time.time() - started, "loss": loss.item()}
                row |= {k: v.item() for k, v in terms.items()} | {"denoise": denoise.item()} | stats
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
    final = json.loads((out / "heldout.jsonl").read_text().splitlines()[-1])
    threshold = save_head(out / "head.pt", head, config, data, final)
    report = {
        "config": config,
        "stop_reason": stop_reason,
        "training_images": len(training),
        "heldout_images": len(heldout),
        "trainable_parameters": sum(p.numel() for p in head.parameters()),
        "train_seconds": time.time() - started,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "threshold": float(threshold),
        "final_heldout": final,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    state_path.unlink()
    saved()
    return report


# How a slot is ranked, from its objectness and the sampler's label and box confidence.
SLOT_SCORES = {
    "objectness": lambda objectness, label, box, power: objectness,
    "objectness_label_box": lambda objectness, label, box, power: objectness * label * box**power,
}
# How requested phrases enter the slot head, and how slots are matched back to phrases.
PROMPT_MODES = ("auto", "none", "blocks", "detect", "reveal")
LABEL_MODES = ("vocabulary", "open", "score", "prompt")


class SlotDetector:
    """The trained slot head behind the evaluation harness's detector interface.

    One pass over the full image, plus one per tile when tiling, yields every candidate;
    `merge.select` chooses each phrase's boxes. All time is reported as shared.
    """

    def __init__(
        self,
        checkpoint,
        device,
        steps=1,
        max_crops=None,
        threshold=None,
        all_slots=False,
        score="objectness_label_box",
        duplicate_iou=0.5,
        backbone=None,
        box_power=0.25,
        merge="fuse",
        aliases=None,
        tiles=2,
        tile_overlap=0.25,
        tile_max_cells=4,
        weight_bits=None,
        weight_group=32,
        prompt_mode="auto",
        label_mode="vocabulary",
        prompt_group_size=None,
    ):
        """`score` ranks a slot by "objectness" alone or by "objectness_label_box", the
        product of objectness and the sampler's confidence in its label and box; a slot is
        kept when that reaches `threshold`. The checkpoint's threshold was chosen for
        objectness, so another score needs an explicit threshold. Kept boxes of the same
        label overlapping a higher-scoring one by at least `duplicate_iou` are dropped
        (None keeps them). `max_crops` overrides how many high-resolution crops the
        vision encoder reads; `all_slots` also returns every slot's box, objectness,
        label and confidences. `backbone` is the (model, inner, functions) of
        `load_backbone` to share with other detectors.

        `box_power` raises the box confidence to that power in the combined score.
        `merge` ("nms" or "fuse"), `aliases` (phrase -> head labels it covers) and
        `tile_max_cells` are passed to `merge.select`. `tiles` > 1 also runs the head on
        a `tiles` x `tiles` grid of crops overlapping by `tile_overlap` of a tile, for
        objects too small for the full image's grid. `weight_bits` rounds the backbone's
        Linear weights to that many bits per group of `weight_group`
        (`quantize.round_weights_`), to measure low-bit weights; it needs its own backbone.

        Open-vocabulary prompt and label modes (zero-training checks):
        - `prompt_mode`: "auto" (checkpoint default: "none" if unprompted else "blocks"),
          "none" (no prompt prefix), "blocks" (requested phrases as fixed-width token blocks
          after the image prefix, chunked by `prompt_group_size`), "detect" (Moondream 2's
          native detect prompt template, one phrase per pass), or "reveal" (condition every
          slot's label positions on the phrase's `text.wte` tokens via masked diffusion,
          reusing the unprompted image cache).
        - `label_mode`: "vocabulary" (exact argmax match against the checkpoint's training
          vocabulary), "open" (exact argmax match against the requested phrases' token blocks),
          "score" (score each slot against requested phrases via full `lm_head` joint token
          probabilities), or "prompt" (assign every slot directly to the single prompted
          phrase with label confidence 1.0)."""
        if score not in SLOT_SCORES:
            raise ValueError(f"Unknown slot score {score!r}")
        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"Unknown prompt mode {prompt_mode!r}")
        if label_mode not in LABEL_MODES:
            raise ValueError(f"Unknown label mode {label_mode!r}")
        if threshold is None and score != "objectness":
            raise ValueError("A score other than objectness needs an explicit threshold")
        state = torch.load(checkpoint, map_location=device)
        config = state["config"]
        self.model, self.inner, self.functions = backbone or load_backbone(
            **config["model"], device=device
        )
        if weight_bits is not None and backbone is not None:
            raise ValueError("weight_bits would change a shared backbone")
        if backbone is None:
            # A head trained on a rounded backbone or a crop limit runs on the same by
            # default; a shared backbone comes as its owner configured it.
            weight_bits = config.get("weight_bits") if weight_bits is None else weight_bits
            max_crops = config.get("max_crops") if max_crops is None else max_crops
        configure_backbone(self.inner, weight_bits, max_crops, weight_group)
        self.prefix_pool = config.get("prefix_pool", 1)
        self.head = SlotHead(
            self.inner.text,
            config["slots"],
            config["label_tokens"],
            config["rank"],
            prefix_rank=config.get("prefix_rank", 0),
        )
        self.head.load_state_dict(state["head"])
        self.head.to(device).eval()
        self.vocabulary = state["vocabulary"]
        self.prompting = config.get("prompts")
        self.eos_id = self.inner.config.tokenizer.eos_id
        self.threshold = state["threshold"] if threshold is None else threshold
        self.device, self.steps = torch.device(device), steps
        self.all_slots, self.score, self.duplicate_iou = all_slots, score, duplicate_iou
        self.box_power, self.merge, self.aliases = box_power, merge, aliases
        self.tiles, self.tile_overlap, self.tile_max_cells = tiles, tile_overlap, tile_max_cells
        self.prompt_mode, self.label_mode = prompt_mode, label_mode
        self.prompt_group_size = prompt_group_size

    def _clock(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def views(self, width, height):
        """(name, [x0, y0, x1, y1]) of the full image and of each tile."""
        out = [("full", [0.0, 0.0, float(width), float(height)])]
        if self.tiles > 1:
            out += [
                ("tile", box) for box in tile_grid(width, height, self.tiles, self.tile_overlap)
            ]
        return out

    def _effective_prompt_mode(self):
        if self.prompt_mode != "auto":
            return self.prompt_mode
        return "none" if self.prompting is None else "blocks"

    def prompt_runs(self, phrases):
        """Each decoding pass as (prompt_ids, known_tokens, target_phrases)."""
        mode = self._effective_prompt_mode()
        unique = list(dict.fromkeys(phrases))
        if mode == "none":
            if self.label_mode == "prompt":
                raise ValueError("label_mode='prompt' requires a single-phrase prompt mode")
            return [(None, None, unique)]
        if mode == "blocks":
            if self.prompt_mode == "auto" and self.label_mode == "vocabulary":
                items = [p for p in unique if p in self.vocabulary]
                encoded = {p: self.vocabulary[p] for p in items}
            else:
                items = unique
                encoded = {
                    p: encode_phrase(self.inner.tokenizer, p, self.head.label_tokens, self.eos_id)
                    for p in items
                }
            size = self.prompt_group_size or (
                self.prompting["max_categories"] if self.prompting else 12
            )
            if self.label_mode == "prompt" and size != 1:
                raise ValueError(
                    "label_mode='prompt' with prompt_mode='blocks' requires prompt_group_size=1"
                )
            return [
                (
                    torch.tensor(
                        [[t for p in items[i : i + size] for t in encoded[p]]], device=self.device
                    ),
                    None,
                    items[i : i + size],
                )
                for i in range(0, len(items), size)
            ]
        if mode == "detect":
            template = self.inner.config.tokenizer.templates["detect"]
            runs = []
            for p in unique:
                ids = (
                    template["prefix"]
                    + self.inner.tokenizer.encode(" " + p).ids
                    + template["suffix"]
                )
                runs.append((torch.tensor([ids], device=self.device), None, [p]))
            return runs
        if mode == "reveal":
            runs = []
            for p in unique:
                toks = encode_phrase(self.inner.tokenizer, p, self.head.label_tokens, self.eos_id)
                runs.append((None, torch.tensor(toks, device=self.device, dtype=torch.long), [p]))
            return runs
        raise ValueError(f"Unknown prompt mode {mode!r}")

    def _encode(self, images):
        """Image embeddings [len(images), 729, D]: every image's crops go through the
        vision encoder in one batch, then each image's are pooled and projected as in
        Moondream's own `_run_vision_encoder`."""
        module = type(self.inner).__module__.rsplit(".", 1)[0]
        vision = importlib.import_module(f"{module}.vision")
        crops_module = importlib.import_module(f"{module}.image_crops")
        config = self.inner.config.vision
        prepared = [vision.prepare_crops(image, config, device=self.device) for image in images]
        outputs = self.inner._vis_enc(torch.cat([crops for crops, _ in prepared]))
        embeddings = []
        counts = [crops.size(0) for crops, _ in prepared]
        for out, (_, tiling) in zip(outputs.split(counts), prepared, strict=True):
            local = out[1:].view(-1, config.enc_n_layers, config.enc_n_layers, config.enc_dim)
            rebuilt = crops_module.reconstruct_from_crops(
                local, tiling, patch_size=1, overlap_margin=config.overlap_margin
            )
            embeddings.append(self.inner._vis_proj(out[0], rebuilt))
        return torch.stack(embeddings)

    def _decode(self, embeddings, prompt, known_tokens=None, target_phrases=(), cache=None):
        """Every slot of each view [B] under one prompt or revealed label: corners in
        [0, 1] of that view, label and confidences."""
        if cache is None:
            if prompt is not None:
                prompt = prompt.expand(embeddings.size(0), -1)
            cache = image_cache(
                self.inner,
                self.functions,
                embeddings,
                prompt,
                pool=self.prefix_pool,
                adapters=self.head.prefix_adapters,
            )
        known = None
        if known_tokens is not None:
            batch, slots = embeddings.size(0), self.head.slots
            reveal = torch.zeros(
                (batch, slots, self.head.width), dtype=torch.bool, device=self.device
            )
            reveal[:, :, COORDINATES:] = True
            bins = torch.zeros((batch, slots, 4), dtype=torch.long, device=self.device)
            tokens_in = known_tokens[None, None, :].expand(batch, slots, -1)
            known = (reveal, bins, tokens_in)
        need_logits = self.label_mode == "score"
        sampled = sample(
            self.head,
            self.inner.text,
            self.inner.region,
            cache,
            self.functions.apply_rotary_emb,
            self.steps,
            known=known,
            return_logits=need_logits,
        )
        if need_logits:
            objectness, boxes, tokens, confidence, logits = sampled
        else:
            objectness, boxes, tokens, confidence = sampled
            logits = None
        objectness = objectness.sigmoid()
        box_confidence = confidence[..., :COORDINATES].min(-1).values
        if self.label_mode == "vocabulary":
            label_confidence = confidence[..., COORDINATES:].prod(-1)
            per_view_names = [
                decode_names(tokens[b], self.vocabulary) for b in range(embeddings.size(0))
            ]
        elif self.label_mode == "open":
            label_confidence = confidence[..., COORDINATES:].prod(-1)
            phrase_vocab = {
                p: encode_phrase(self.inner.tokenizer, p, self.head.label_tokens, self.eos_id)
                for p in target_phrases
            }
            per_view_names = [
                decode_names(tokens[b], phrase_vocab) for b in range(embeddings.size(0))
            ]
        elif self.label_mode == "score":
            if target_phrases:
                phrase_tokens = torch.tensor(
                    [
                        encode_phrase(self.inner.tokenizer, p, self.head.label_tokens, self.eos_id)
                        for p in target_phrases
                    ],
                    device=self.device,
                    dtype=torch.long,
                )
                best_prob, best_idx = score_phrases(logits, phrase_tokens).max(-1)
                label_confidence = best_prob
                per_view_names = [
                    [target_phrases[idx] for idx in best_idx[b].tolist()]
                    for b in range(embeddings.size(0))
                ]
            else:
                label_confidence = torch.zeros_like(objectness)
                per_view_names = [[None] * self.head.slots for _ in range(embeddings.size(0))]
        elif self.label_mode == "prompt":
            label_confidence = torch.ones_like(objectness)
            per_view_names = [
                [target_phrases[0]] * self.head.slots for _ in range(embeddings.size(0))
            ]
        else:
            raise ValueError(f"Unknown label mode {self.label_mode!r}")
        score = SLOT_SCORES[self.score](
            objectness, label_confidence, box_confidence, self.box_power
        ).tolist()
        corners = to_corners(boxes).clamp(0, 1).tolist()
        views = []
        record_raw = self.all_slots and self.label_mode != "vocabulary"
        for b, names in enumerate(per_view_names):
            raw = decode_text(tokens[b], self.inner.tokenizer, self.eos_id) if record_raw else None
            views.append(
                [
                    {
                        "corners": corners[b][k],
                        "label": names[k],
                        "score": score[b][k],
                        "objectness": objectness[b, k].item(),
                        "box_confidence": box_confidence[b, k].item(),
                        "label_confidence": label_confidence[b, k].item(),
                    }
                    | ({"raw_label": raw[k]} if raw is not None else {})
                    for k in range(len(names))
                ]
            )
        return views

    @torch.inference_mode()
    def detect(self, image, phrases):
        width, height = image.size
        start = self._clock()
        views = self.views(width, height)
        crops = [image if v == "full" else image.crop(tuple(box)) for v, box in views]
        embeddings = self._encode(crops)
        encoded = self._clock()
        per_view = [[] for _ in views]
        runs = self.prompt_runs(phrases)
        shared_cache = (
            image_cache(
                self.inner,
                self.functions,
                embeddings,
                None,
                pool=self.prefix_pool,
                adapters=self.head.prefix_adapters,
            )
            if self._effective_prompt_mode() == "reveal" and runs
            else None
        )
        for prompt, known_tokens, target_phrases in runs:
            for index, slots in enumerate(
                self._decode(embeddings, prompt, known_tokens, target_phrases, cache=shared_cache)
            ):
                per_view[index] += slots
        decoded = self._clock()
        candidates = []
        for (view, (x0, y0, x1, y1)), slots in zip(views, per_view, strict=True):
            edges = (x0 > 0, y0 > 0, x1 < width, y1 < height)  # inner edges of this view
            for slot in slots:
                c = slot.pop("corners")
                near = (c[0] < 0.01, c[1] < 0.01, c[2] > 0.99, c[3] > 0.99)
                slot["box"] = [
                    x0 + c[0] * (x1 - x0),
                    y0 + c[1] * (y1 - y0),
                    x0 + c[2] * (x1 - x0),
                    y0 + c[3] * (y1 - y0),
                ]
                slot["view"] = view
                slot["cut"] = any(e and n for e, n in zip(edges, near, strict=True))
                candidates.append(slot)
        found, scores = select(
            candidates,
            phrases,
            width,
            height,
            self.threshold,
            self.duplicate_iou,
            self.merge,
            self.aliases,
            self.tile_max_cells,
        )
        shared = self._clock() - start
        slots = {"slots": candidates} if self.all_slots else {}
        return slots | {
            "boxes": found,
            "scores": scores,
            "shared_seconds": shared,
            "phrase_seconds": [0.0] * len(phrases),
            "components": {
                "vision_encoder": encoded - start,
                "slots": decoded - encoded,
                "selection": shared - (decoded - start),
            },
        }
