"""Compare local vision models on golden-set images without touching the real index."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden_set.json"


def _read_registry():
    with open(PROJECT_ROOT / "config" / "model_tiers.json", encoding="utf-8-sig") as file:
        registry = json.load(file)
    return registry["models"] + registry.get("optional_models", [])


def _progress_printer(name):
    last_percent = [-1]

    def report(done, total, _speed):
        percent = int(done * 100 / total) if total else 100
        if percent != last_percent[0]:
            last_percent[0] = percent
            print(f"Downloading {name}: {percent}% ({done}/{total} bytes)", flush=True)

    return report


def _gpu_memory_used_bytes(torch_module):
    free_bytes, total_bytes = torch_module.cuda.mem_get_info()
    return max(0, total_bytes - free_bytes)


def _ensure_model(model):
    from app_paths import find_model
    from indexing.model_downloader import download_model, set_huggingface_offline

    if find_model(model["repo_id"]) is not None:
        return
    set_huggingface_offline(False)
    size = int(
        model.get("download_size_bytes")
        or sum(model.get("files", {}).values())
    )
    print(
        f"Downloading {model['repo_id']} ({size / 1_000_000_000:.3f} GB) "
        "after explicit comparison consent.",
        flush=True,
    )
    download_model(
        model,
        progress_cb=_progress_printer(model["name"]),
        download_source="vision_comparison",
    )


def _worker(args):
    from app.hardware_profile import set_current_tier
    from app_paths import normalize_path
    from indexing.backfill_index import index_one_file
    from indexing.background_mode import (
        GENTLE_MODE,
        IndexingLoadController,
        normalize_background_mode,
    )
    from indexing.embedder import preload_model
    from indexing.vision_pipeline import VISION_MODELS, unload_vision_model
    from indexing import vision_pipeline
    from storage.metadata_store import get_file_metadata
    from storage.vector_db.vector_store import _get_collection

    set_current_tier(args.tier)
    selected_model = next(
        model for model in VISION_MODELS
        if model.get("repo_id") == args.repo
    )
    if args.repo == "google/gemma-4-E2B-it":
        vision_pipeline.get_vision_model_override = lambda: args.repo
    if args.tier == "small":
        for model in VISION_MODELS:
            if (
                model.get("candidate_tier") == "small"
                or "small" in model.get("tiers", [])
            ):
                model["tiers"] = (
                    ["small"] if model["repo_id"] == args.repo else []
                )

    with open(GOLDEN_SET_PATH, encoding="utf-8-sig") as file:
        cases = json.load(file)
    image_names = {
        name
        for case in cases
        for name in (
            case.get("acceptable_files")
            or ([case["expected_file"]] if case.get("expected_file") else [])
        )
        if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    }
    image_names.update(
        path.name
        for path in (PROJECT_ROOT / "test_data").iterdir()
        if path.is_file()
        and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    image_names = sorted(image_names)
    image_paths = [
        Path(normalize_path(PROJECT_ROOT / "test_data" / name))
        for name in image_names
    ]

    import psutil

    process = psutil.Process()
    peak_rss = [process.memory_info().rss]
    peak_vram = [0]
    try:
        initial_gpu_used = (
            _gpu_memory_used_bytes(vision_pipeline.torch)
            if vision_pipeline.torch.cuda.is_available()
            else None
        )
    except (AttributeError, RuntimeError) as error:
        print(f"Physical GPU memory sampling unavailable: {error}", flush=True)
        initial_gpu_used = None
    cpu_samples = []
    load_seconds = [0.0]
    stop_sampling = threading.Event()
    original_loader = vision_pipeline._load_model

    def sample_memory():
        while not stop_sampling.is_set():
            try:
                peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
                cpu_samples.append(psutil.cpu_percent(interval=0.1))
                try:
                    cuda_available = vision_pipeline.torch.cuda.is_available()
                except RuntimeError as error:
                    print(f"CUDA metric sampling failed: {error}", flush=True)
                    cuda_available = False
                if cuda_available and initial_gpu_used is not None:
                    used_bytes = _gpu_memory_used_bytes(
                        vision_pipeline.torch
                    )
                    peak_vram[0] = max(
                        peak_vram[0],
                        used_bytes - initial_gpu_used,
                    )
            except (psutil.Error, RuntimeError):
                return

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    durations = {}
    benchmark_started = time.perf_counter()
    try:
        controller = IndexingLoadController(
            mode=normalize_background_mode(args.background_mode)
        )

        def timed_loader(*loader_args, **loader_kwargs):
            started = time.perf_counter()
            try:
                return original_loader(*loader_args, **loader_kwargs)
            finally:
                load_seconds[0] += time.perf_counter() - started

        vision_pipeline._load_model = timed_loader
        with controller:
            preload_model()
            for image_path in image_paths:
                controller.before_file()
                started = time.perf_counter()
                status = index_one_file(
                    image_path, force=True, retain_vision_model=True
                )
                durations[image_path.name] = time.perf_counter() - started
                if status.startswith("[ERROR]"):
                    raise RuntimeError(status)
                controller.after_file()
        total_seconds = time.perf_counter() - benchmark_started
        peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
        if vision_pipeline.torch.cuda.is_available():
            if initial_gpu_used is not None:
                used_bytes = _gpu_memory_used_bytes(vision_pipeline.torch)
                peak_vram[0] = max(
                    peak_vram[0],
                    used_bytes - initial_gpu_used,
                )
        stop_sampling.set()
        sampler.join(timeout=2)
        vision_pipeline._load_model = original_loader
        unload_vision_model()

        descriptions = {}
        collection = _get_collection()
        for image_path in image_paths:
            stored_path = normalize_path(image_path)
            stored = collection.get(
                ids=[stored_path], include=["metadatas"]
            )
            metadata = (stored.get("metadatas") or [None])[0]
            model_used = (
                (get_file_metadata(image_path) or {}).get("vision_model")
            )
            if model_used != args.repo:
                raise RuntimeError(
                    f"{args.repo} was not used for {image_path.name}; "
                    f"active vision model was {model_used or 'filename-only'}."
                )
            descriptions[image_path.name] = {
                "text": metadata.get("description", "[filename-only]")
                if metadata else "[filename-only]",
                "vision_model": model_used,
            }

        from app import query_handler

        image_cases = []
        for case in cases:
            expected_names = case.get("acceptable_files")
            if expected_names is None:
                expected_names = [case.get("expected_file")] if case.get(
                    "expected_file"
                ) else []
            if any(
                Path(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
                for name in expected_names
            ):
                image_cases.append(case)
        hit_count = 0
        shown_hit_count = 0
        for case in image_cases:
            attempts = []
            original_retrieve = query_handler.retrieve

            def capture_retrieve(query):
                result = original_retrieve(query)
                attempts.append(result)
                return result

            query_handler.retrieve = capture_retrieve
            try:
                outcome = query_handler.handle_query(case["query"])
            finally:
                query_handler.retrieve = original_retrieve

            acceptable = {
                normalize_path(PROJECT_ROOT / "test_data" / name).casefold()
                for name in (
                    case.get("acceptable_files")
                    or [case["expected_file"]]
                )
            }
            options = outcome.get("options", [])
            returned = (
                [normalize_path(option["path"]) for option in options]
                if outcome.get("action") == "options"
                else (
                    [normalize_path(outcome["path"])]
                    if outcome.get("found") else []
                )
            )
            first = returned[0].casefold() if returned else None
            hit_count += first in acceptable
            shown_hit_count += bool(
                acceptable & {path.casefold() for path in returned}
            )

        result = {
            "model": selected_model["name"],
            "repo_id": args.repo,
            "tier": args.tier,
            "seconds_per_image": (
                sum(durations.values()) / len(durations) if durations else 0
            ),
            "load_seconds": load_seconds[0],
            "seconds_by_image": durations,
            "total_seconds": total_seconds,
            "peak_rss_mb": peak_rss[0] / 1_000_000,
            "peak_vram_mb": peak_vram[0] / 1_000_000,
            "average_cpu_percent": (
                sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0
            ),
            "background_mode": normalize_background_mode(args.background_mode),
            "image_count": len(image_paths),
            "image_cases": len(image_cases),
            "top1_hits": hit_count,
            "shown_hits": shown_hit_count,
            "top1_hit": hit_count / len(image_cases) if image_cases else 0,
            "shown_hit": shown_hit_count / len(image_cases) if image_cases else 0,
            "descriptions": descriptions,
        }
        Path(args.output).write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
    finally:
        vision_pipeline._load_model = original_loader
        stop_sampling.set()
        sampler.join(timeout=2)
        unload_vision_model()


def _build_comparisons(registry):
    smol = next(
        model for model in registry
        if model.get("purpose") == "vision"
        and model.get("repo_id") == "HuggingFaceTB/SmolVLM-500M-Instruct"
    )
    qwen = next(
        model for model in registry
        if model.get("purpose") == "vision"
        and model.get("repo_id")
        == "unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit"
    )
    gemma = next(
        model for model in registry
        if model.get("purpose") == "vision"
        and model.get("repo_id") == "google/gemma-4-E2B-it"
    )
    return [(smol, "small"), (qwen, "mid"), (gemma, "mid")]


def _run_worker(model, tier, background_mode, data_dir, output_path):
    environment = os.environ.copy()
    environment["SMART_FILE_FINDER_EVAL_DATA_DIR"] = str(data_dir)
    environment["HF_HUB_OFFLINE"] = "1"
    if tier == "small":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    else:
        environment.pop("CUDA_VISIBLE_DEVICES", None)
    command = [
        sys.executable,
        "-m",
        "eval.compare_vision_tiers",
        "--worker",
        "--repo",
        model["repo_id"],
        "--tier",
        tier,
        "--output",
        str(output_path),
        "--background-mode",
        background_mode,
    ]
    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )
    return json.loads(output_path.read_text(encoding="utf-8"))


def choose_default_vision_model(qwen_hits, gemma_hits):
    """Keep Qwen unless it trails Gemma by more than one top-1 case."""
    return "qwen" if qwen_hits >= gemma_hits - 1 else "gemma"


def _run_parent(
    allow_download=False,
    background_mode="gentle",
    compare_background_modes=False,
):
    from app_paths import find_model
    registry = _read_registry()
    comparisons = _build_comparisons(registry)

    for model, _tier in comparisons:
        if find_model(model["repo_id"]) is None:
            if not allow_download:
                size = int(
                    model.get("download_size_bytes")
                    or sum(model.get("files", {}).values())
                )
                raise RuntimeError(
                    f"{model['repo_id']} is not downloaded "
                    f"({size / 1_000_000_000:.3f} GB). Re-run with "
                    "--download-missing only after consenting to the download."
                )
            _ensure_model(model)

    with tempfile.TemporaryDirectory(prefix="sff-vision-eval-") as temp_root:
        outputs = []
        for index, (model, tier) in enumerate(comparisons):
            data_dir = Path(temp_root) / f"data-{index}"
            output_path = Path(temp_root) / f"result-{index}.json"
            outputs.append(
                _run_worker(
                    model,
                    tier,
                    background_mode,
                    data_dir,
                    output_path,
                )
            )
        mode_results = []
        if compare_background_modes:
            qwen_model = next(
                model for model, _tier in comparisons
                if model["repo_id"]
                == "unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit"
            )
            for index, mode in enumerate(("gentle", "full")):
                mode_results.append(
                    _run_worker(
                        qwen_model,
                        "mid",
                        mode,
                        Path(temp_root) / f"mode-data-{index}",
                        Path(temp_root) / f"mode-result-{index}.json",
                    )
                )

    print("\nImage-set comparison")
    print(
        "| Model | Load (s) | Seconds/image | Peak RAM (MB) | "
        "Peak VRAM (MB) | Avg CPU (%) | Top-1 hit | Shown hit |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for result in outputs:
        print(
            f"| {result['model']} | {result['load_seconds']:.2f} | "
            f"{result['seconds_per_image']:.2f} | {result['peak_rss_mb']:.0f} | "
            f"{result['peak_vram_mb']:.0f} | "
            f"{result['average_cpu_percent']:.1f} | "
            f"{result['top1_hit']:.0%} ({result['top1_hits']}/"
            f"{result['image_cases']}) | "
            f"{result['shown_hit']:.0%} ({result['shown_hits']}/"
            f"{result['image_cases']}) |"
        )
    for result in outputs:
        print(f"\n{result['model']} descriptions:")
        for name, description in result["descriptions"].items():
            print(
                f"- {name} [{description['vision_model'] or 'filename-only'}]: "
                f"{description['text']}"
            )
    by_repo = {result["repo_id"]: result for result in outputs}
    qwen = by_repo["unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit"]
    gemma = by_repo["google/gemma-4-E2B-it"]
    decision = choose_default_vision_model(
        qwen["top1_hits"], gemma["top1_hits"]
    )
    print(
        "\nDecision rule: Qwen3-VL is eligible if it trails Gemma E2B "
        "by no more than one top-1 case."
    )
    print(
        f"Decision: {decision.upper()} default "
        f"(Qwen {qwen['top1_hits']}/{qwen['image_cases']}; "
        f"Gemma {gemma['top1_hits']}/{gemma['image_cases']})."
    )
    if compare_background_modes:
        print("\nQwen indexing: gentle versus full")
        print(
            "| Mode | Peak RAM (MB) | Peak VRAM (MB) | "
            "Average CPU (%) | Total time (s) |"
        )
        print("|---|---:|---:|---:|---:|")
        for result in mode_results:
            print(
                f"| {result['background_mode']} | "
                f"{result['peak_rss_mb']:.0f} | "
                f"{result['peak_vram_mb']:.0f} | "
                f"{result['average_cpu_percent']:.1f} | "
                f"{result['total_seconds']:.2f} |"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo")
    parser.add_argument("--tier")
    parser.add_argument("--output")
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Permit downloads after explicit user consent.",
    )
    parser.add_argument(
        "--background-mode",
        choices=("gentle", "full"),
        default="gentle",
    )
    parser.add_argument(
        "--compare-background-modes",
        action="store_true",
        help="Also measure Qwen indexing in both gentle and full modes.",
    )
    args = parser.parse_args()
    if args.worker:
        _worker(args)
    else:
        _run_parent(
            allow_download=args.download_missing,
            background_mode=args.background_mode,
            compare_background_modes=args.compare_background_modes,
        )


if __name__ == "__main__":
    main()
