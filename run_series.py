import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from data import DATASET, DATASET_REVISION, MAX_LENGTH
from train import (
    EFFECTIVE_BATCH, LEARNING_RATE, MODEL, MODEL_REVISION, VARIANTS,
    audit_trainable, configure_model, evaluate, write_json,
)

SEEDS = (42, 43, 44)
MAIN_VARIANTS = ("baseline", "q", "v", "qv", "qkvo")
CONTROL_VARIANTS = ("qkvo-r4", "qv-r16")
# Each pair lists Q+V first and Q+K+V+O second.
CONTROL_PAIRS = (("qv", "qkvo-r4"), ("qv-r16", "qkvo"))
PILOT_VARIANTS = ("baseline", "qv")
FILES = ("metrics.json", "splits.json", "best.safetensors")
MICROBATCH = 8
OFFICIAL_SIZE = 872
RESULTS = Path(__file__).resolve().with_name("results")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_run(path, variant, seed, split, reference):
    metrics = read_json(path / "metrics.json")
    config = VARIANTS[variant]
    expected = {
        "variant": variant, "seed": seed, "smoke": False, "model": MODEL,
        "model_revision": MODEL_REVISION, "microbatch_size": MICROBATCH,
        "effective_batch_size": EFFECTIVE_BATCH, "learning_rate": LEARNING_RATE,
        "device": reference["device"], "versions": reference["versions"],
        "precision": "amp-fp16",
        "trainable_parameters": config.parameter_counts(),
    }
    if variant in CONTROL_VARIANTS:
        expected.update(lora_rank=config.rank, lora_alpha=config.alpha)
    for key, value in expected.items():
        if metrics[key] != value:
            raise ValueError(f"{path}: unexpected {key}: {metrics[key]!r} (expected {value!r})")
    if read_json(path / "splits.json") != split:
        raise ValueError(f"{path}: split differs from the pilot")
    history = metrics["history"]
    if [item["epoch"] for item in history] != [1, 2]:
        raise ValueError(f"{path}: expected two completed epochs")
    best = max(history, key=lambda item: item["dev_accuracy"])
    if best["epoch"] != metrics["best_epoch"]:
        raise ValueError(f"{path}: checkpoint selection differs from the protocol")
    if not (path / "best.safetensors").is_file():
        raise FileNotFoundError(path / "best.safetensors")
    return metrics


def import_pilot(pilot, runs):
    with ZipFile(pilot) as archive:
        for variant in PILOT_VARIANTS:
            target = runs / f"{variant}-42"
            target.mkdir(exist_ok=True)
            for name in FILES:
                data = archive.read(f"{variant}/{name}")
                path = target / name
                if path.exists():
                    if path.read_bytes() != data:
                        raise ValueError(f"{path}: differs from the pilot archive")
                else:
                    path.write_bytes(data)

    baseline = runs / "baseline-42"
    reference = read_json(baseline / "metrics.json")
    split = read_json(baseline / "splits.json")
    validate_split(split)
    return reference, split


def validate_split(split):
    if (split["dataset"], split["revision"], split["split_seed"]) != (DATASET, DATASET_REVISION, 42):
        raise ValueError("Unexpected pilot dataset or split seed")
    train_ids, dev_ids = set(split["train_idx"]), set(split["dev_idx"])
    if len(train_ids) != 8000 or len(dev_ids) != 2000 or train_ids & dev_ids:
        raise ValueError("Invalid pilot split")


def collect_runs(runs, reference, split, variants, expected_split=None):
    all_runs = []
    for seed in SEEDS:
        for variant in variants:
            path = runs / f"{variant}-{seed}"
            if path.exists():
                print(f"Reusing {path.name}", flush=True)
            else:
                print(f"Training {path.name}", flush=True)
                with TemporaryDirectory(prefix=".training-", dir=runs) as staging:
                    pending = Path(staging) / "run"
                    command = [
                        sys.executable, "-u", str(Path(__file__).with_name("train.py")),
                        "--variant", variant, "--seed", str(seed),
                        "--batch-size", str(MICROBATCH), "--output", str(pending),
                    ]
                    if expected_split is not None:
                        command.extend(("--expected-split", str(expected_split)))
                    subprocess.run(command, check=True)
                    read_run(pending, variant, seed, split, reference)
                    pending.rename(path)
            all_runs.append((path, read_run(path, variant, seed, split, reference)))
    return all_runs


def evaluate_checkpoints(all_runs):
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, padding_side="right")
    filename = hf_hub_download(
        DATASET, "data/validation-00000-of-00001.parquet",
        repo_type="dataset", revision=DATASET_REVISION,
    )
    holdout = load_dataset("parquet", data_files={"validation": filename}, split="validation")
    if len(holdout) != OFFICIAL_SIZE or set(holdout["label"]) != {0, 1}:
        raise ValueError("Unexpected official validation split")
    holdout = holdout.map(
        lambda batch: tokenizer(batch["sentence"], truncation=True, max_length=MAX_LENGTH),
        batched=True, remove_columns=["sentence", "idx"],
    ).rename_column("label", "labels")
    loader = DataLoader(holdout, batch_size=MICROBATCH,
                        collate_fn=DataCollatorWithPadding(tokenizer))
    rows = []
    for path, metrics in all_runs:
        variant, seed = metrics["variant"], metrics["seed"]
        model = configure_model(AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=MODEL_REVISION, num_labels=2, pad_token_id=tokenizer.pad_token_id,
            use_safetensors=True,
        ), variant, seed)
        audit_trainable(model, variant)
        weights = load_file(path / "best.safetensors")
        trainable = {name for name, param in model.named_parameters() if param.requires_grad}
        if set(weights) != trainable:
            raise ValueError(f"{path}: checkpoint keys do not match the trainable parameters")
        model.load_state_dict(weights, strict=False)
        accuracy = evaluate(model.to(device), loader, device)
        del model
        best = metrics["history"][metrics["best_epoch"] - 1]
        row = {
            "variant": variant, "seed": seed, "best_epoch": metrics["best_epoch"],
            "internal_accuracy": best["dev_accuracy"], "official_accuracy": accuracy,
            "official_correct": round(accuracy * len(holdout)), "official_size": len(holdout),
            "trainable_parameters": metrics["trainable_parameters"]["total"],
            "lora_parameters": metrics["trainable_parameters"]["lora"],
            "train_and_dev_seconds": metrics["elapsed_train_and_dev_seconds"],
            "peak_cuda_allocated_bytes": metrics["peak_cuda_allocated_bytes"],
        }
        rows.append(row)
        print(f"{path.name}: official accuracy {accuracy:.2%}", flush=True)
    return rows


def write_per_run(output, rows):
    with (output / "per_run.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_results(output, rows):
    write_per_run(output, rows)
    summary = {}
    baseline = {row["seed"]: row["official_accuracy"] for row in rows if row["variant"] == "baseline"}
    for variant in MAIN_VARIANTS:
        selected = [row for row in rows if row["variant"] == variant]
        accuracies = [row["official_accuracy"] for row in selected]
        summary[variant] = {
            "mean_official_accuracy": statistics.mean(accuracies),
            "sample_std_official_accuracy": statistics.stdev(accuracies),
            "paired_deltas_vs_baseline_pp": {
                row["seed"]: 100 * (row["official_accuracy"] - baseline[row["seed"]])
                for row in selected
            },
        }
    write_json(output / "summary.json", summary)
    for variant, metrics in summary.items():
        print(f"{variant:>8}: {metrics['mean_official_accuracy']:.2%} "
              f"± {metrics['sample_std_official_accuracy'] * 100:.2f} pp")


def read_control_reference():
    pilot = RESULTS / "gpu-pilot-seed42" / "qv"
    split_path = pilot / "splits.json"
    reference = read_json(pilot / "metrics.json")
    split = read_json(split_path)
    validate_split(split)
    for name, expected in reference["versions"].items():
        installed = version(name)
        if installed != expected:
            raise SystemExit(f"Use the same {name} as the pilot: {expected} (installed: {installed}).")

    expected_keys = {(variant, seed) for variant in ("qv", "qkvo") for seed in SEEDS}
    original = {}
    with (RESULTS / "main-series" / "per_run.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            variant, seed = row["variant"], int(row["seed"])
            key = (variant, seed)
            if key not in expected_keys:
                continue
            counts = VARIANTS[variant].parameter_counts()
            correct = int(row["official_correct"])
            if (key in original or int(row["official_size"]) != OFFICIAL_SIZE
                    or not 0 <= correct <= OFFICIAL_SIZE
                    or int(row["lora_parameters"]) != counts["lora"]
                    or int(row["trainable_parameters"]) != counts["total"]):
                raise ValueError(f"Invalid main-series reference for {variant}, seed {seed}")
            original[key] = correct
    if original.keys() != expected_keys:
        raise ValueError("Main-series reference is missing Q+V or Q+K+V+O results")
    return reference, split, split_path, original


def export_control_results(output, rows, original):
    write_per_run(output, rows)
    correct_counts = original | {(row["variant"], row["seed"]): row["official_correct"] for row in rows}
    comparisons = []
    for qv, qkvo in CONTROL_PAIRS:
        pairs = []
        for seed in SEEDS:
            qv_correct = correct_counts[qv, seed]
            qkvo_correct = correct_counts[qkvo, seed]
            pairs.append({
                "seed": seed,
                "qv_correct": qv_correct,
                "qkvo_correct": qkvo_correct,
                "delta_qkvo_minus_qv_pp": 100 * (qkvo_correct - qv_correct) / OFFICIAL_SIZE,
            })
        deltas = [pair["delta_qkvo_minus_qv_pp"] for pair in pairs]
        comparisons.append({
            "lora_parameters": VARIANTS[qv].adapter_parameters,
            "trainable_parameters": VARIANTS[qv].parameter_counts()["total"],
            "official_size": OFFICIAL_SIZE,
            "qv_variant": qv,
            "qkvo_variant": qkvo,
            "pairs": pairs,
            "mean_delta_pp": statistics.mean(deltas),
            "sample_std_delta_pp": statistics.stdev(deltas),
        })
    write_json(output / "paired_comparisons.json", comparisons)


def main():
    parser = argparse.ArgumentParser(description="Run and score the main or control LoRA series.")
    series = parser.add_mutually_exclusive_group(required=True)
    series.add_argument("--pilot", type=Path, help="Pilot ZIP for the original series.")
    series.add_argument("--control", action="store_true", help="Train the six matched-budget control runs.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    output = args.output.resolve()
    runs = output / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    if args.control:
        reference, split, split_path, original = read_control_reference()
    else:
        reference, split = import_pilot(args.pilot, runs)
    if torch.cuda.get_device_name() != reference["device"]:
        raise SystemExit(f"Use the same GPU as the pilot: {reference['device']}.")
    if args.control:
        all_runs = collect_runs(runs, reference, split, CONTROL_VARIANTS, expected_split=split_path)
        export_control_results(output, evaluate_checkpoints(all_runs), original)
    else:
        all_runs = collect_runs(runs, reference, split, MAIN_VARIANTS)
        export_results(output, evaluate_checkpoints(all_runs))
    archive = shutil.make_archive(str(output) + "_results", "zip", root_dir=output)
    print(f"Download from Kaggle Output: {archive}", flush=True)


if __name__ == "__main__":
    main()
