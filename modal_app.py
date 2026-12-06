"""Detection runs on one Modal GPU, each stopped within an hour of launch.

Run from the repository root:

    modal run --detach modal_app.py::main --run-id moondream2-001
    modal run --detach modal_app.py::decoders --run-id decoders-001
    modal run --detach modal_app.py::photon --run-id moondream31-001 \\
        --config configs/moondream3.1-photon.json

    modal run --detach modal_app.py::slots --run-id slots-001

`main` evaluates a config (default `configs/moondream2.json`) on an L4. `slots` trains
the slot head of a slots config on an H100 within eight hours of launch. `photon`
evaluates a config through Moondream's Photon engine on an L40S. `decoders` runs `configs/decoders.json`
once per decoder (PyTorch eager, this repository's loop, the custom CUDA kernels,
torch.compile) on the same images and reports how each agrees with eager.

Each launch is one GPU call with `retries=0`, writing predictions image by image and
summaries to the `lm-exploration-parallel-detection` volume under
`evaluations/<run id>/`. If Modal preempts the container, the rescheduled call
continues from the recorded images inside the same deadline. An independent CPU
supervisor cancels the call if it is still queued or running at the launch deadline.
The local command waits for the result and saves it under `artifacts/<run id>/`.
"""

import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

LAUNCH_LIMIT_SECONDS = 60 * 60
TRAIN_LIMIT_SECONDS = 8 * 60 * 60
COMMIT_EVERY_IMAGES = 50

HERE = Path(__file__).parent
PACKAGE = HERE / "src" / "crescent_moon" if modal.is_local() else Path("/root/crescent_moon")
# The volume keeps the name it was created under; it holds the trained heads.
VOLUME = "lm-exploration-parallel-detection"

app = modal.App("crescent-moon")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
control_image = modal.Image.debian_slim(python_version="3.12").add_local_dir(
    PACKAGE, "/root/crescent_moon"
)
PACKAGES = (
    "torch==2.6.0",
    "transformers==4.52.4",
    "accelerate==1.7.0",
    "einops==0.8.1",
    "pyvips-binary==8.16.0",
    "pyvips==2.2.3",
    "numpy==2.2.6",
    "scipy==1.15.3",
    "pillow==11.2.1",
    "pyarrow==20.0.0",
    "huggingface-hub==0.32.4",
)
# The CUDA development image the decode kernels are built with.
CUDA_IMAGE = "nvidia/cuda@sha256:6617a625f4090c76c545a0e7d63f2e441718ef9af7f4efe7dd1242a29e289fd7"


def with_source(base):
    return (
        base.pip_install(*PACKAGES)
        .env({"HF_HOME": "/runs/hf-cache"})
        .add_local_dir(PACKAGE, "/root/crescent_moon")
    )


image = with_source(modal.Image.debian_slim(python_version="3.12"))
# Photon (the `moondream` package) brings its own PyTorch and precompiled kernels.
photon_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "moondream==2.6.1",
        *[p for p in PACKAGES if p.startswith(("numpy", "scipy", "pillow", "pyarrow"))],
    )
    .env({"HF_HOME": "/runs/hf-cache"})
    .add_local_dir(PACKAGE, "/root/crescent_moon")
)
# RF-DETR and OWLv2 bring their own PyTorch, as Ultralytics does.
baseline_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "rfdetr==1.12.1",
        "torchvision",
        *[p for p in PACKAGES if p.startswith(("scipy", "pillow", "pyarrow"))],
    )
    .env({"HF_HOME": "/runs/hf-cache"})
    .add_local_dir(PACKAGE, "/root/crescent_moon")
)
kernel_image = with_source(modal.Image.from_registry(CUDA_IMAGE, add_python="3.12"))
# Ultralytics brings its own PyTorch and torchvision; OpenCV needs these system libraries.
yolo_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "ultralytics==8.3.40",
        "onnx==1.17.0",
        "onnxscript",
        "onnxslim",
        "onnxruntime",
        *[p for p in PACKAGES if p.startswith(("scipy", "pillow", "pyarrow", "huggingface"))],
    )
    .env({"HF_HOME": "/runs/hf-cache"})
    .add_local_dir(PACKAGE, "/root/crescent_moon")
)


# Chromium with WebGPU on the container's GPU through Vulkan, for the browser runtime's
# tests and speed (`web/tests/run.cjs --gpu vulkan`).
browser_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("nodejs", "npm", "libvulkan1", "vulkan-tools", "libegl1", "libgl1")
    .run_commands(
        "npm install -g playwright@1.56.1",
        "npx playwright install --with-deps chromium",
    )
    .env({"NODE_PATH": "/usr/local/lib/node_modules", "NVIDIA_DRIVER_CAPABILITIES": "all"})
    .add_local_dir(HERE / "web", "/root/repo/web")
)


def run_evaluation(run_id, config, provenance, deadline):
    from crescent_moon.run import evaluate as run

    out, saved = start(run_id, deadline)
    if (out / "summary.json").exists():
        raise ValueError(f"Run {run_id} already has results")
    try:
        return run(config, out, "cuda", provenance, saved)
    finally:
        volume.commit()


def start(run_id, deadline):
    """Refuse late work and return the run folder and the per-image volume commit."""
    if time.time() >= deadline:
        raise RuntimeError("Launch deadline reached; refusing new work")
    out = Path("/runs/evaluations") / run_id

    def saved(images):
        if images % COMMIT_EVERY_IMAGES == 0:
            volume.commit()

    return out, saved


@app.function(
    image=image,
    gpu="L4",
    timeout=LAUNCH_LIMIT_SECONDS,
    retries=0,
    max_containers=1,
    volumes={"/runs": volume},
)
def evaluate(run_id, config, provenance, deadline):
    return run_evaluation(run_id, config, provenance, deadline)


@app.function(
    image=photon_image,
    gpu="L40S",
    timeout=LAUNCH_LIMIT_SECONDS,
    retries=0,
    max_containers=2,
    volumes={"/runs": volume},
)
def evaluate_photon(run_id, config, provenance, deadline):
    return run_evaluation(run_id, config, provenance, deadline)


@app.function(
    image=yolo_image,
    gpu="L40S",
    timeout=LAUNCH_LIMIT_SECONDS,
    retries=0,
    max_containers=2,
    volumes={"/runs": volume},
)
def evaluate_yolo(run_id, config, provenance, deadline):
    return run_evaluation(run_id, config, provenance, deadline)


@app.function(
    image=baseline_image,
    gpu="L40S",
    timeout=LAUNCH_LIMIT_SECONDS,
    retries=0,
    max_containers=4,
    volumes={"/runs": volume},
)
def evaluate_baseline(run_id, config, provenance, deadline):
    return run_evaluation(run_id, config, provenance, deadline)


@app.function(
    image=kernel_image,
    gpu="L4",
    timeout=LAUNCH_LIMIT_SECONDS,
    retries=0,
    max_containers=1,
    volumes={"/runs": volume},
)
def compare_decoders(run_id, config, provenance, deadline):
    """Evaluate the same tasks with each decoder; a decoder that fails records its error."""
    import gc
    import traceback

    import torch

    from crescent_moon.metrics import agreement
    from crescent_moon.run import evaluate as run
    from crescent_moon.run import read_records

    out, saved = start(run_id, deadline)
    if (out / "comparison.json").exists():
        raise ValueError(f"Run {run_id} already has results")
    comparison = {"provenance": provenance, "decoders": {}}
    try:
        for decoder in config["decoders"]:
            folder = out / decoder
            try:
                if (folder / "summary.json").exists():
                    summary = json.loads((folder / "summary.json").read_text())
                else:
                    summary = run(
                        config,
                        folder,
                        "cuda",
                        provenance,
                        saved,
                        decoder=decoder,
                        kernel_library="/tmp/decode_step.so",
                    )
                reference = read_records(out / config["decoders"][0] / "predictions.jsonl")
                comparison["decoders"][decoder] = {
                    "datasets": summary["datasets"],
                    "environment": summary["environment"],
                    "agreement_with_first": agreement(
                        reference, read_records(folder / "predictions.jsonl")
                    ),
                }
            except Exception:  # noqa: BLE001 - the failure is the recorded result
                comparison["decoders"][decoder] = {"error": traceback.format_exc()[-4000:]}
            gc.collect()
            torch.cuda.empty_cache()
        (out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        return comparison
    finally:
        volume.commit()


@app.function(
    image=image,
    gpu="H100",
    memory=(65536, 65536),
    timeout=TRAIN_LIMIT_SECONDS,
    retries=0,
    max_containers=4,
    volumes={"/runs": volume},
)
def train_slots(run_id, config, provenance, deadline):
    """Encode the configured data sources once, then train the slot head on them.

    `config["data"]` lists sources: {"kind": "coco", Hub repo, revision and Parquet
    files} or {"kind": "teacher", "name", "labels", "images", "shard_size"} with paths on
    the runs volume, or {"kind": "coco_tiles", "name", COCO files, tile settings,
    "images", "shard_size"} for tiles of COCO images with small objects. Encoded shards
    are cached by source and label filter.
    """
    from itertools import islice

    from huggingface_hub import hf_hub_download

    from crescent_moon.train_slots import (
        coco_items,
        coco_tile_items,
        encode,
        feature_variant,
        teacher_items,
        train,
    )

    if time.time() >= deadline:
        raise RuntimeError("Launch deadline reached; refusing new work")
    out = Path("/runs/slots") / run_id
    if (out / "report.json").exists():
        raise ValueError(f"Run {run_id} already has results")
    stems = []
    for source in config["data"]:
        name = f"features-{config['min_area']}-{config['max_objects']}{feature_variant(config)}"
        folder = Path("/runs/slots") / name
        if source["kind"] == "coco":
            for name in source["files"]:
                stem = folder / Path(name).stem
                if not stem.with_suffix(".json").exists():
                    parquet = hf_hub_download(
                        source["repo"],
                        name,
                        repo_type=source["repo_type"],
                        revision=source["revision"],
                    )
                    encode(coco_items(parquet, config), stem, config)
                    volume.commit()
                stems.append(stem)
        elif source["kind"] == "teacher":
            items = teacher_items(source["labels"], source["images"], config)
            index = 0
            while True:
                stem = folder / f"{source['name']}-{index:03d}"
                chunk = list(islice(items, source["shard_size"]))
                if not chunk:
                    break
                if not stem.with_suffix(".json").exists():
                    encode(chunk, stem, config)
                    volume.commit()
                stems.append(stem)
                index += 1
        elif source["kind"] == "coco_tiles":
            # Tiles of COCO images with small objects, so the head also trains at the scale
            # tiled inference shows it; boxes are cut from COCO's unfiltered objects.
            def tile_stream(source=source):
                left = source["images"]
                for name in source["files"]:
                    parquet = hf_hub_download(
                        source["repo"], name, repo_type="dataset", revision=source["revision"]
                    )
                    taken = set()
                    for item in coco_tile_items(parquet, config, source, left):
                        taken.add(item[1]["image_id"].split("#")[0])
                        yield item
                    left -= len(taken)
                    if left <= 0:
                        return

            items = tile_stream()
            index = 0
            while True:
                stem = folder / f"{source['name']}-{index:03d}"
                chunk = list(islice(items, source["shard_size"]))
                if not chunk:
                    break
                if not stem.with_suffix(".json").exists():
                    encode(chunk, stem, config)
                    volume.commit()
                stems.append(stem)
                index += 1
        else:
            raise ValueError(f"Unknown data source {source['kind']!r}")
    # Training reads random images, so the shards are memory-mapped from local disk.
    local = Path("/tmp/features")
    local.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        files = [stem.with_suffix(suffix) for stem in stems for suffix in (".npy", ".json")]
        list(pool.map(lambda path: shutil.copy(path, local / path.name), files))
    stems = [local / stem.name for stem in stems]
    # Stop training early enough to write the checkpoint and report.
    report = train(config, stems, out, saved=volume.commit, deadline=deadline - 900)
    report["provenance"] = provenance
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.function(
    image=browser_image,
    gpu="L4",
    timeout=LAUNCH_LIMIT_SECONDS,
    retries=0,
    max_containers=1,
    volumes={"/runs": volume},
)
def run_browser(run_id, config, provenance, deadline):
    """Run suites of `web/tests/` in Chromium on this container's GPU against an export on
    the volume (`web/<export>/`). config: {"export", "suites": [[suite, {option: value}]]}.
    Each suite's results go to `evaluations/<run id>/<suite>.json`."""
    out, _ = start(run_id, deadline)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path("/root/repo")
    served = repo / "artifacts" / "web"
    served.mkdir(parents=True, exist_ok=True)
    (served / config["export"]).symlink_to(Path("/runs/web") / config["export"])
    gpu = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, check=False)
    report = {"provenance": provenance, "vulkan": (gpu.stdout + gpu.stderr)[-3000:], "suites": {}}
    for suite, options in config["suites"]:
        command = ["node", "web/tests/run.cjs", suite, "--gpu", "vulkan"]
        command += [
            "--export",
            f"artifacts/web/{config['export']}",
            "--out",
            str(out / f"{suite}.json"),
        ]
        for name, value in options.items():
            command += [f"--{name}", str(value)]
        seconds = max(60, int(deadline - time.time()) - 60)
        done = subprocess.run(
            command, cwd=repo, capture_output=True, text=True, timeout=seconds, check=False
        )
        print(done.stdout[-6000:], done.stderr[-3000:])
        result = out / f"{suite}.json"
        report["suites"][suite] = {
            "exit": done.returncode,
            "log": done.stdout[-6000:],
            "results": json.loads(result.read_text()) if result.exists() else None,
        }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.function(
    image=control_image, cpu=0.25, memory=512, timeout=TRAIN_LIMIT_SECONDS + 600, retries=0
)
def enforce_deadline(call_ids, deadline):
    """Independent supervisor: cancel every call of this launch still running at its deadline."""
    from crescent_moon.deadline import calls_finished, cancel_at_deadline

    cancelled = cancel_at_deadline(
        deadline, lambda: call_ids, lambda: calls_finished(call_ids), poll_seconds=60
    )
    return {"stage": "completed"} if cancelled is None else {"cancelled": cancelled}


def launch(function, run_id, config, result_name, gpu="L4", limit=LAUNCH_LIMIT_SECONDS):
    deadline = time.time() + limit
    git = ["git", "-C", str(HERE)]
    provenance = {
        "run_id": run_id,
        "git_commit": subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output([*git, "status", "--porcelain", "."], text=True)),
        "gpu": gpu,
    }
    remaining = int(deadline - time.time())
    settings = config if isinstance(config, dict) else json.loads(Path(config).read_text())
    call = function.with_options(timeout=remaining, gpu=gpu).spawn(
        run_id, settings, provenance, deadline
    )
    supervisor = enforce_deadline.spawn([call.object_id], deadline)
    out = HERE / "artifacts" / run_id
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "call": call.object_id,
        "supervisor": supervisor.object_id,
        "deadline_unix": deadline,
        "results": f"{VOLUME}/evaluations/{run_id}/",
    }
    (out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    result = call.get(timeout=limit)
    (out / result_name).write_text(json.dumps(result, indent=2) + "\n")


@app.local_entrypoint()
def main(
    run_id: str,
    config: str = "configs/moondream2.json",
    slots_run: str = "",
    max_crops: int = 0,
    threshold: float = -1.0,
    all_slots: bool = False,
    gpu: str = "L4",
    tiles: int = 0,
    weight_bits: int = 0,
    prompt_mode: str = "",
    label_mode: str = "",
    prompt_group_size: int = 0,
):
    """`--slots-run` evaluates that training run's head with a slots config; `--max-crops`
    limits its vision encoder's crops, `--threshold` sets its score threshold and `--tiles`
    sets its grid of image tiles (1 for the full image only; default the detector's) and
    `--weight-bits` rounds its backbone's weights to that many bits per group of 32.
    `--prompt-mode`, `--label-mode` and `--prompt-group-size` override open-vocabulary
    prompting and label matching."""
    settings = json.loads(Path(config).read_text())
    if slots_run:
        settings["model"]["checkpoint"] = f"/runs/slots/{slots_run}/head.pt"
    if max_crops:
        settings["model"]["max_crops"] = max_crops
    if threshold >= 0:
        settings["model"]["threshold"] = threshold
    if all_slots:
        settings["model"]["all_slots"] = True
    if tiles:
        settings["model"]["tiles"] = tiles
    if weight_bits:
        settings["model"]["weight_bits"] = weight_bits
    if prompt_mode:
        settings["model"]["prompt_mode"] = prompt_mode
    if label_mode:
        settings["model"]["label_mode"] = label_mode
    if prompt_group_size:
        settings["model"]["prompt_group_size"] = prompt_group_size
    launch(evaluate, run_id, settings, "summary.json", gpu=gpu)


@app.local_entrypoint()
def decoders(run_id: str, config: str = "configs/decoders.json"):
    launch(compare_decoders, run_id, config, "comparison.json")


@app.local_entrypoint()
def photon(run_id: str, config: str = "configs/moondream3.1-photon.json"):
    launch(evaluate_photon, run_id, config, "summary.json", gpu="L40S")


@app.function(image=yolo_image, timeout=LAUNCH_LIMIT_SECONDS, retries=0, volumes={"/runs": volume})
def export_yolo(names, folder):
    """ONNX files of Ultralytics models under `/runs/web/<folder>/`, for the browser
    runtime's `yolo` suite."""
    import shutil

    from ultralytics import YOLO

    out = Path("/runs/web") / folder
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        exported = YOLO(f"{name}.pt").export(format="onnx", imgsz=640, opset=17)
        shutil.copy(exported, out / f"{name}.onnx")
    volume.commit()
    return sorted(p.name for p in out.iterdir())


@app.local_entrypoint()
def yolo_onnx(names: str = "yolo11n,yolo11x", folder: str = "yolo11"):
    print(export_yolo.remote(names.split(","), folder))


@app.local_entrypoint()
def yolo(run_id: str, config: str = "configs/yolo11n.json"):
    """A closed-set reference detector on the tuning split, COCO and VOC."""
    launch(evaluate_yolo, run_id, config, "summary.json", gpu="L40S")


@app.local_entrypoint()
def baseline(run_id: str, config: str = "configs/full-rf-detr.json"):
    """A reference detector (RF-DETR, OWLv2) on a config's datasets."""
    launch(evaluate_baseline, run_id, config, "summary.json", gpu="L40S")


@app.local_entrypoint()
def slots(run_id: str, config: str = "configs/slots-4-shards.json"):
    launch(train_slots, run_id, config, "report.json", gpu="H100", limit=TRAIN_LIMIT_SECONDS)


@app.local_entrypoint()
def browser(
    run_id: str,
    export: str,
    frames: int = 6,
    gpu: str = "L4",
    suites: str = "bench",
    tuning: str = "",
):
    """The browser runtime on a Modal GPU: `--suites bench,reference` times the pass and
    compares it with the export's PyTorch reference. `--tuning` (JSON, see TUNING in
    `web/kernels.js`) sets the kernels' tuning in both; without it bench times the choices."""
    chosen = {"tuning": tuning} if tuning else {}
    options = {
        "bench": {"frames": frames} | chosen,
        "reference": {"timeout": 30} | chosen,
        "kernels": {},
        "yolo": {"frames": frames},
    }
    config = {"export": export, "suites": [[name, options[name]] for name in suites.split(",")]}
    launch(run_browser, run_id, config, "report.json", gpu=gpu)
