import json

import torch
from torch import nn

from crescent_moon.slots import (
    BINS,
    SlotHead,
    bins_of,
    boxes_of,
    diffusion_loss,
    loss_options,
    match,
    prefix_cache,
    sample,
    set_loss,
    total,
)
from crescent_moon.train_slots import (
    decode_names,
    kept_objects,
    pool_embeddings,
    teacher_items,
)

DIM, VOCABULARY = 64, 50


def tiny_region():
    """Moondream's region modules at a small width."""

    def decoder(outputs):
        return nn.ModuleDict({"fc1": nn.Linear(DIM, 2 * DIM), "fc2": nn.Linear(2 * DIM, outputs)})

    region = nn.ModuleDict(
        {
            "coord_encoder": nn.Linear(8, DIM),
            "coord_decoder": decoder(BINS),
            "size_encoder": nn.Linear(16, DIM),
            "size_decoder": decoder(2 * BINS),
        }
    )
    region.coord_features = nn.Parameter(torch.randn(1, 4))
    region.size_features = nn.Parameter(torch.randn(2, 8))
    return region.requires_grad_(False)


def tiny_text():
    """A two-block decoder with Moondream's module layout."""

    def block():
        return nn.ModuleDict(
            {
                "ln": nn.LayerNorm(DIM),
                "attn": nn.ModuleDict(
                    {"qkv": nn.Linear(DIM, 3 * DIM), "proj": nn.Linear(DIM, DIM)}
                ),
                "mlp": nn.ModuleDict(
                    {"fc1": nn.Linear(DIM, 4 * DIM), "fc2": nn.Linear(4 * DIM, DIM)}
                ),
            }
        )

    text = nn.ModuleDict(
        {
            "blocks": nn.ModuleList([block(), block()]),
            "post_ln": nn.LayerNorm(DIM),
            "lm_head": nn.Linear(DIM, VOCABULARY),
        }
    )
    text.wte = nn.Parameter(torch.randn(VOCABULARY, DIM))
    text.freqs_cis = None
    return text.requires_grad_(False)


def no_rotation(x, freqs, positions, heads):
    return x


def test_bins_follow_moondreams_decoding():
    boxes = torch.tensor([[0.5, 0.25, 0.5, 1 / 1024], [0.999, 0.0, 1.0, 0.1]])
    bins = bins_of(boxes)
    assert bins.tolist()[0] == [512, 256, 921, 0] and bins.tolist()[1][:3] == [1022, 0, 1023]
    decoded = boxes_of(bins)
    assert torch.allclose(decoded[:, :2], boxes[:, :2], atol=1 / BINS)
    assert torch.allclose(decoded[:, 2:].log2(), boxes[:, 2:].log2(), atol=10 / (BINS - 1))


def test_slot_head_trains_on_a_set_loss_and_leaves_the_backbone_frozen():
    torch.manual_seed(0)
    text, region = tiny_text(), tiny_region()
    head = SlotHead(text, slots=5, label_tokens=3, rank=2)
    cache = prefix_cache(text, torch.randn(2, 7, DIM), no_rotation)
    objectness, box_logits, logits = head(text, region, cache, no_rotation)
    assert objectness.shape == (2, 5) and box_logits.shape == (2, 5, 4, BINS)
    assert logits.shape == (2, 5, 3, 50)
    targets = [
        (
            torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]),
            torch.tensor([[3, 4, 0], [7, 0, 0]]),
        ),
        (torch.tensor([[0.7, 0.3, 0.4, 0.4]]), torch.tensor([[9, 9, 9]])),
    ]
    terms, matching, stats = set_loss(objectness, box_logits, logits, targets)
    assert matching[0].tolist() == [0, 0, 1] and len(set(matching[1][:2].tolist())) == 2
    assert matching[3].shape == (3, 4) and 0 <= stats["matched_iou"] <= 1
    generator = torch.Generator().manual_seed(0)
    denoise = diffusion_loss(head, text, region, cache, no_rotation, matching, generator)
    (total(terms) + denoise).backward()
    assert head.queries.grad.abs().sum() > 0 and head.roles.grad.abs().sum() > 0
    assert all(p.grad is None for p in [*text.parameters(), *region.parameters()])


def test_sampler_keeps_revealed_positions_between_passes():
    torch.manual_seed(0)
    text, region = tiny_text(), tiny_region()
    head = SlotHead(text, slots=4, label_tokens=3, rank=2)
    cache = prefix_cache(text, torch.randn(1, 7, DIM), no_rotation)
    _, boxes, tokens, confidence = sample(head, text, region, cache, no_rotation, steps=1)
    assert confidence.shape == (1, 4, 6)
    assert boxes.shape == (1, 4, 4) and tokens.shape == (1, 4, 3)
    # A position revealed after the first pass keeps its value in every later pass.
    _, first_boxes, first_tokens, _ = sample(head, text, region, cache, no_rotation, steps=1)
    _, later_boxes, later_tokens, _ = sample(head, text, region, cache, no_rotation, steps=6)
    same = (first_tokens == later_tokens).sum() + (first_boxes == later_boxes).sum()
    assert same >= 4  # at least the first revealed position of each slot


def test_label_filter_and_decoding():
    objects = {"category": [0, 1], "bbox": [[0, 0, 50, 50], [0, 0, 2, 2]]}
    kept = kept_objects(objects, 100, 100, min_area=0.002, names=["person", "bicycle"])
    assert kept == [("person", [0.25, 0.25, 0.5, 0.5])]
    vocabulary = {"person": [5, 0, 0], "fire hydrant": [6, 7, 8]}
    tokens = torch.tensor([[[5, 0, 0], [6, 7, 0], [6, 7, 8]]])
    assert decode_names(tokens, vocabulary) == ["person", None, "fire hydrant"]


def test_size_groups_send_small_objects_to_the_small_slots():
    torch.manual_seed(0)
    boxes = torch.rand(6, 4)
    truth = torch.tensor([[0.5, 0.5, 0.05, 0.05], [0.5, 0.5, 0.6, 0.6], [0.2, 0.2, 0.02, 0.1]])
    tokens = torch.zeros(3, 2, dtype=torch.long)
    log_probs = torch.zeros(6, 2, 4).log_softmax(-1)
    slots, objects = match(torch.zeros(6), boxes, log_probs, truth, tokens, size_groups=(0.01, 2))
    assignment = dict(zip(objects.tolist(), slots.tolist(), strict=True))
    assert {assignment[0], assignment[2]} == {0, 1} and assignment[1] >= 2


def test_near_label_negatives_and_iou_targets():
    torch.manual_seed(0)
    text, region = tiny_text(), tiny_region()
    head = SlotHead(text, slots=6, label_tokens=3, rank=2)
    cache = prefix_cache(text, torch.randn(1, 7, DIM), no_rotation)
    objectness, box_logits, logits = head(text, region, cache, no_rotation)
    targets = [(torch.tensor([[0.5, 0.5, 0.3, 0.3]]), torch.tensor([[3, 4, 0]]))]
    options = loss_options({"objectness_target": "iou", "negatives": "near_labels"})
    terms, _, stats = set_loss(objectness, box_logits, logits, targets, **options)
    # Only unmatched slots near the labelled object are supervised as empty.
    assert 0.0 <= stats["supervised_empty_share"] <= 1.0
    everything = set_loss(objectness, box_logits, logits, targets)[2]
    assert everything["supervised_empty_share"] == 1.0
    # With IoU targets the matched slot is pushed toward its box quality, not to 1.
    assert torch.isfinite(terms["objectness"])
    assert loss_options({})["negatives"] == "all"


def test_teacher_items_filter_and_convert_labels(tmp_path):
    (tmp_path / "openimages").mkdir()
    (tmp_path / "openimages" / "1-2.jpg").write_bytes(b"jpeg")
    replies = [
        {
            "image_id": "openimages/1-2",
            "width": 200,
            "height": 100,
            "objects": [
                {"label": "dog", "box": [0, 0, 100, 50]},
                {"label": "cup", "box": [0, 0, 1, 1]},  # below the area floor
            ],
        },
        {"image_id": "openimages/3-4", "error": "HTTPError"},
        {"image_id": "openimages/5-6", "width": 10, "height": 10, "objects": []},
    ]
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps(r) + "\n" for r in replies))
    config = {"min_area": 0.001, "max_objects": 30}
    ((read, record),) = list(teacher_items(labels, tmp_path, config))
    assert read() == b"jpeg"
    assert record == {"image_id": "openimages/1-2", "objects": [("dog", [0.25, 0.25, 0.5, 0.5])]}


def test_ignored_slots_get_no_empty_gradient():
    torch.manual_seed(0)
    text, region = tiny_text(), tiny_region()
    head = SlotHead(text, slots=6, label_tokens=3, rank=2)
    cache = prefix_cache(text, torch.randn(1, 7, DIM), no_rotation)
    objectness, box_logits, logits = head(text, region, cache, no_rotation)
    targets = [(torch.tensor([[0.5, 0.5, 0.3, 0.3]]), torch.tensor([[3, 4, 0]]))]
    ignore = torch.ones(1, 6, dtype=torch.bool)
    terms, (_, slot, _, _), stats = set_loss(objectness, box_logits, logits, targets, ignore=ignore)
    assert stats["ignored_empty_share"] == 1.0
    terms["objectness"].backward()
    gradient = head.objectness.weight.grad
    # Only the matched slot contributes, so the gradient equals that slot's alone.
    assert gradient is not None and torch.isfinite(gradient).all()
    head.zero_grad()
    objectness, box_logits, logits = head(text, region, cache, no_rotation)
    only = objectness[:, slot]
    expected = (
        torch.nn.functional.binary_cross_entropy_with_logits(
            only, torch.ones_like(only), reduction="sum"
        )
        / objectness.numel()
    )
    expected.backward()
    assert torch.allclose(gradient, head.objectness.weight.grad, atol=1e-6)


def test_size_weight_counts_small_objects_more():
    torch.manual_seed(0)
    text, region = tiny_text(), tiny_region()
    head = SlotHead(text, slots=6, label_tokens=3, rank=2)
    cache = prefix_cache(text, torch.randn(1, 7, DIM), no_rotation)
    outputs = head(text, region, cache, no_rotation)
    large = [(torch.tensor([[0.5, 0.5, 0.3, 0.3]]), torch.tensor([[3, 4, 0]]))]
    weight = {"reference_area": 0.01, "max": 4.0}
    # Objects above the reference area keep weight 1: the loss is unchanged.
    plain, weighted = set_loss(*outputs, large)[0], set_loss(*outputs, large, size_weight=weight)[0]
    assert all(torch.allclose(plain[k], weighted[k]) for k in plain)
    pair = [
        (
            torch.tensor([[0.5, 0.5, 0.3, 0.3], [0.2, 0.2, 0.02, 0.02]]),
            torch.tensor([[3, 4, 0], [7, 0, 0]]),
        )
    ]
    plain, weighted = set_loss(*outputs, pair)[0], set_loss(*outputs, pair, size_weight=weight)[0]
    # The small object (0.04% of the image) gets weight 4, the large one 1.
    assert not torch.allclose(plain["label"], weighted["label"])


def test_prompted_batches_cache_and_heldout_scores(tmp_path):
    import random
    from types import SimpleNamespace

    import numpy as np

    from crescent_moon.tasks import COCO_NAMES
    from crescent_moon.train_slots import (
        Features,
        batch_prompts,
        heldout_scores,
        image_cache,
        prompt_categories,
    )

    rng = random.Random(0)
    chosen = prompt_categories({"cup", "dog"}, 4, 1.0, rng)
    assert {"cup", "dog"} <= set(chosen) and len(set(chosen)) == 4
    assert prompt_categories({"cup"}, 2, 0.0, rng).count("cup") == 0

    embeddings = torch.randn(3, 729, DIM).to(torch.bfloat16).view(torch.int16).numpy()
    np.save(tmp_path / "shard.npy", embeddings)
    records = [
        {
            "image_id": "a",
            "objects": [["cup", [0.5, 0.5, 0.2, 0.2]], ["dog", [0.3, 0.3, 0.1, 0.1]]],
        },
        {"image_id": "b", "objects": [["dog", [0.6, 0.6, 0.3, 0.3]]]},
        {"image_id": "c", "objects": [["person", [0.4, 0.4, 0.5, 0.5]]]},
    ]
    (tmp_path / "shard.json").write_text(json.dumps(records))
    tokenizer = SimpleNamespace(
        encode=lambda text: SimpleNamespace(ids=[1 + COCO_NAMES.index(text.strip()) % 40])
    )
    data = Features([tmp_path / "shard"], tokenizer, label_tokens=3, pad=0)
    prompts = [["cup", "car"], ["car", "bus"], ["person", "cup"]]
    _, targets, ids, truths = data.batch([0, 1, 2], "cpu", prompts)
    # Objects of categories not asked for are not targets; prompts are 3 tokens a category.
    assert [len(t[1]) for t in targets] == [1, 0, 1] and ids.shape == (3, 6)
    assert truths[1] == []

    text, region = tiny_text(), tiny_region()
    inner = SimpleNamespace(
        text=text, region=region, config=SimpleNamespace(tokenizer=SimpleNamespace(bos_id=0))
    )
    functions = SimpleNamespace(
        text_encoder=lambda ids, text: text.wte[ids], apply_rotary_emb=no_rotation
    )
    embedded, _, ids, _ = data.batch([0, 1], "cpu", prompts[:2])
    cache = image_cache(inner, functions, embedded.float(), ids)
    assert cache[0][0].size(2) == 730 + 6  # the slots start after the prompt
    head = SlotHead(text, slots=4, label_tokens=3, rank=2)
    settings = {"max_categories": 3, "keep_present": 0.8}
    assert len(batch_prompts(data, [0, 1, 2], settings, random.Random(1))[0]) <= 3
    row = heldout_scores(
        head, inner, functions, data, [0, 1, 2], 2, "cpu", [0.5], loss_options({}), settings
    )
    assert 0.0 <= row["f1_iou_0.5"]["0.5"] <= 1.0


def test_set_loss_without_any_object_is_finite():
    torch.manual_seed(0)
    text, region = tiny_text(), tiny_region()
    head = SlotHead(text, slots=4, label_tokens=3, rank=2)
    cache = prefix_cache(text, torch.randn(2, 7, DIM), no_rotation)
    outputs = head(text, region, cache, no_rotation)
    empty = (torch.zeros(0, 4), torch.zeros(0, 3, dtype=torch.long))
    terms, matching, _ = set_loss(*outputs, [empty, empty])
    assert torch.isfinite(total(terms))
    generator = torch.Generator().manual_seed(0)
    assert torch.isfinite(
        diffusion_loss(head, text, region, cache, no_rotation, matching, generator)
    )


def test_tile_records_clip_objects_and_filter_at_tile_scale():
    from crescent_moon.train_slots import tile_records

    settings = {"tiles": 2, "overlap": 0.0, "min_inside": 0.5}
    config = {"min_area": 0.001, "max_objects": 30}
    objects = [
        ("cup", [10, 10, 20, 20]),  # inside the top-left tile
        ("dog", [40, 10, 70, 20]),  # two thirds in the top-right tile, a third in top-left
        ("car", [1, 1, 2, 2]),  # 1 px wide: below min_area even at tile scale
    ]
    tiles = {
        r["image_id"]: (crop, r["objects"])
        for crop, r in tile_records("7", 100, 100, objects, settings, config)
    }
    crop, kept = tiles["7#tile0"]
    assert crop == [0, 0, 50, 50] and [n for n, _ in kept] == ["cup"]
    assert kept[0][1] == [0.3, 0.3, 0.2, 0.2]  # [cx, cy, w, h] of the tile
    crop, kept = tiles["7#tile1"]
    assert [n for n, _ in kept] == ["dog"] and kept[0][1][2] == 0.4  # clipped to 20 px of 50
    assert "7#tile2" not in tiles  # no objects there


def test_feature_variant_names_the_backbone_configuration():
    from crescent_moon.train_slots import feature_variant

    assert feature_variant({}) == ""
    assert feature_variant({"weight_bits": 4}) == "-w4"
    assert feature_variant({"weight_bits": 4, "max_crops": 1}) == "-w4-crops1"


def test_pool_embeddings_averages_cells_and_keeps_partial_ones():
    grid = torch.arange(27 * 27, dtype=torch.float32).view(1, 27 * 27, 1)
    pooled = pool_embeddings(grid, 2)
    assert pooled.shape == (1, 14 * 14, 1)
    assert pooled[0, 0, 0] == (0 + 1 + 27 + 28) / 4
    # The last column holds one grid column, the last cell one position.
    assert pooled[0, 13, 0] == (26 + 53) / 2
    assert pooled[0, -1, 0] == 27 * 27 - 1


def test_prefix_adapters_receive_gradients_and_start_as_the_frozen_prefix():
    torch.manual_seed(0)
    text, region = tiny_text(), tiny_region()
    head = SlotHead(text, slots=4, label_tokens=3, rank=2, prefix_rank=2)
    embeddings = torch.randn(2, 7, DIM)
    frozen = prefix_cache(text, embeddings, no_rotation)
    adapted = prefix_cache(text, embeddings, no_rotation, adapters=head.prefix_adapters)
    assert not frozen[0][0].requires_grad and adapted[-1][0].requires_grad
    assert torch.allclose(frozen[-1][1], adapted[-1][1], atol=1e-5)
    objectness, _, _ = head(text, region, adapted, no_rotation)
    objectness.sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in head.prefix_adapters.parameters()
    )
    assert all(p.grad is None for p in text.parameters())


def test_sample_with_known_labels_keeps_revealed_tokens_and_returns_logits():
    torch.manual_seed(0)
    text, region = tiny_text(), tiny_region()
    head = SlotHead(text, slots=4, label_tokens=3, rank=2)
    cache = prefix_cache(text, torch.randn(1, 7, DIM), no_rotation)
    reveal = torch.zeros(1, 4, head.width, dtype=torch.bool)
    reveal[:, :, 3:] = True
    bins = torch.zeros(1, 4, 4, dtype=torch.long)
    tokens_in = torch.tensor([[[11, 12, 0]] * 4], dtype=torch.long)
    _, boxes, tokens, confidence, logits = sample(
        head,
        text,
        region,
        cache,
        no_rotation,
        steps=3,
        known=(reveal, bins, tokens_in),
        return_logits=True,
    )
    assert boxes.shape == (1, 4, 4) and logits.shape == (1, 4, 3, VOCABULARY)
    assert torch.equal(tokens, tokens_in)
    assert torch.all(confidence[:, :, 3:] == 1.0)


def test_encode_phrase_decode_text_and_score_phrases():
    from types import SimpleNamespace

    from crescent_moon.train_slots import decode_text, encode_phrase, score_phrases

    vocab = {"sofa": [11], "red guitar": [12, 13], "very long phrase here": [14, 15, 16, 17]}
    reverse = {11: "sofa", 12: "red", 13: " guitar", 14: "very", 15: " long", 16: " phrase"}
    tokenizer = SimpleNamespace(
        encode=lambda text: SimpleNamespace(ids=vocab[text.strip()]),
        decode=lambda ids: "".join(reverse[i] for i in ids),
    )
    assert encode_phrase(tokenizer, "sofa", 3, pad=0) == [11, 0, 0]
    assert encode_phrase(tokenizer, "red guitar", 3, pad=0) == [12, 13, 0]
    assert encode_phrase(tokenizer, "very long phrase here", 3, pad=0) == [14, 15, 16]
    assert decode_text(torch.tensor([[[11, 0, 0], [12, 13, 0], [0, 0, 0]]]), tokenizer, pad=0) == [
        "sofa",
        "red guitar",
        "",
    ]

    logits = torch.full((1, 2, 3, 20), -10.0)
    logits[0, 0, 0, 11] = 10.0
    logits[0, 0, 1, 0] = 10.0
    logits[0, 0, 2, 0] = 10.0
    logits[0, 1, 0, 12] = 10.0
    logits[0, 1, 1, 13] = 10.0
    logits[0, 1, 2, 0] = 10.0
    phrase_tokens = torch.tensor([[11, 0, 0], [12, 13, 0]])
    probs = score_phrases(logits, phrase_tokens)
    assert probs.shape == (1, 2, 2)
    assert probs[0, 0, 0] > 0.99 and probs[0, 0, 1] < 1e-4
    assert probs[0, 1, 1] > 0.99 and probs[0, 1, 0] < 1e-4


def test_slot_detector_open_vocab_modes(tmp_path):
    from types import SimpleNamespace

    import pytest
    from PIL import Image

    from crescent_moon.train_slots import SlotDetector

    torch.manual_seed(0)
    text, region = tiny_text(), tiny_region()
    head = SlotHead(text, slots=4, label_tokens=3, rank=2)
    checkpoint = tmp_path / "head.pt"
    torch.save(
        {
            "head": head.state_dict(),
            "config": {
                "model": {"repo": "unused", "revision": "unused"},
                "slots": 4,
                "label_tokens": 3,
                "rank": 2,
            },
            "vocabulary": {"couch": [5, 0, 0]},
            "threshold": 0.0,
        },
        checkpoint,
    )
    word_ids = {"couch": [5], "sofa": [6], "red guitar": [7, 8]}
    id_words = {5: "couch", 6: "sofa", 7: "red", 8: " guitar"}
    tokenizer = SimpleNamespace(
        encode=lambda s: SimpleNamespace(ids=word_ids[s.strip()]),
        decode=lambda ids: "".join(id_words.get(i, "?") for i in ids),
    )
    inner = SimpleNamespace(
        text=text,
        region=region,
        tokenizer=tokenizer,
        config=SimpleNamespace(
            tokenizer=SimpleNamespace(
                bos_id=0,
                eos_id=0,
                templates={"detect": {"prefix": [1, 2], "suffix": [3]}},
            )
        ),
    )
    functions = SimpleNamespace(
        text_encoder=lambda ids, text: text.wte[ids],
        apply_rotary_emb=no_rotation,
    )
    backbone = (SimpleNamespace(), inner, functions)
    image = Image.new("RGB", (64, 48))

    def make(prompt_mode, label_mode, **extra):
        detector = SlotDetector(
            checkpoint,
            "cpu",
            threshold=0.0,
            tiles=1,
            all_slots=True,
            backbone=backbone,
            prompt_mode=prompt_mode,
            label_mode=label_mode,
            **extra,
        )
        detector._encode = lambda crops: torch.randn(len(crops), 7, DIM)
        return detector

    # Vocabulary mode drops non-COCO phrases; open/score/prompt modes accept arbitrary phrases.
    phrases = ["sofa", "red guitar"]
    for prompt_mode, label_mode in [
        ("none", "score"),
        ("blocks", "open"),
        ("blocks", "score"),
        ("detect", "score"),
        ("detect", "prompt"),
        ("reveal", "open"),
        ("reveal", "prompt"),
        ("reveal", "score"),
    ]:
        result = make(prompt_mode, label_mode).detect(image, phrases)
        assert len(result["boxes"]) == len(phrases)
        assert all("raw_label" in slot for slot in result["slots"])
        if label_mode == "prompt":
            assert all(len(boxes) > 0 for boxes in result["boxes"])

    # Invalid prompt/label combinations fail loudly.
    with pytest.raises(ValueError, match="single-phrase"):
        make("none", "prompt").detect(image, phrases)
    with pytest.raises(ValueError, match="prompt_group_size=1"):
        make("blocks", "prompt", prompt_group_size=2).detect(image, phrases)
    # Single-phrase blocks allows label_mode="prompt".
    single = make("blocks", "prompt", prompt_group_size=1).detect(image, phrases)
    assert all(len(boxes) > 0 for boxes in single["boxes"])
