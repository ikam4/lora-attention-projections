import argparse
import json
import math
import platform
import re
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from data import load_splits

MODEL = "Qwen/Qwen2.5-0.5B"
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DROPOUT = 0.05
LEARNING_RATE = 2e-4
EFFECTIVE_BATCH = 32
HEAD_PARAMETERS = 1792
Q_V = ("q_proj", "v_proj")
Q_K_V_O = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass(frozen=True)
class Variant:
    targets: tuple[str, ...]
    rank: int
    adapter_parameters: int

    @property
    def alpha(self):
        return 2 * self.rank

    def parameter_counts(self):
        return {"lora": self.adapter_parameters, "total": self.adapter_parameters + HEAD_PARAMETERS}


VARIANTS = {
    "baseline": Variant((), 0, 0),
    "q": Variant(("q_proj",), 8, 344064),
    "v": Variant(("v_proj",), 8, 196608),
    "qv": Variant(Q_V, 8, 540672),
    "qkvo": Variant(Q_K_V_O, 8, 1081344),
    "qkvo-r4": Variant(Q_K_V_O, 4, 540672),
    "qv-r16": Variant(Q_V, 16, 1081344),
}


def configure_model(model, variant, seed):
    config = VARIANTS[variant]
    model.requires_grad_(False)
    model.config.use_cache = False
    head_generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.score.weight.normal_(std=model.config.initializer_range, generator=head_generator)
    model.score.requires_grad_(True)
    if not config.targets:
        return model
    return get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS,
        target_modules=list(config.targets),
        modules_to_save=["score"],
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=DROPOUT,
        bias="none",
    ))


def audit_trainable(model, variant):
    config = VARIANTS[variant]
    adapters = {}
    heads = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        match = re.search(r"\.layers\.(\d+)\.self_attn\.(\w+)\.lora_([AB])\.default\.weight$", name)
        if match:
            layer, projection, matrix = match.groups()
            rank_axis = 0 if matrix == "A" else 1
            if parameter.ndim != 2 or parameter.shape[rank_axis] != config.rank:
                raise RuntimeError(f"Unexpected LoRA rank: {name} {tuple(parameter.shape)}")
            adapters[int(layer), projection, matrix] = parameter.numel()
        elif name == "score.weight" or name.endswith(".score.modules_to_save.default.weight"):
            heads[name] = parameter.numel()
        else:
            raise RuntimeError(f"Unexpected trainable tensor: {name}")

    expected_keys = {
        (layer, projection, matrix)
        for layer in range(24) for projection in config.targets for matrix in ("A", "B")
    }
    head_parameters = sum(heads.values())
    if adapters.keys() != expected_keys or len(heads) != 1 or head_parameters != HEAD_PARAMETERS:
        raise RuntimeError("Trainable projection or head layout disagrees with the protocol")
    adapter_parameters = sum(adapters.values())
    if adapter_parameters != config.adapter_parameters:
        raise RuntimeError("Trainable adapter parameter count disagrees with the protocol")
    return {"lora": adapter_parameters, "total": adapter_parameters + head_parameters}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    count = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        labels = batch.pop("labels")
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            predictions = model(**batch).logits.argmax(dim=-1)
        correct += (predictions == labels).sum().item()
        count += labels.numel()
    return correct / count


def train_epoch(model, loader, device, optimizer, scaler, accumulation):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    microbatches = len(loader)
    for step, batch in enumerate(loader):
        batch = {key: value.to(device) for key, value in batch.items()}
        labels = batch.pop("labels")
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**batch).logits
            loss = F.cross_entropy(logits.float(), labels, reduction="sum") / EFFECTIVE_BATCH
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite training loss at microbatch {step + 1}")
        scaler.scale(loss).backward()
        if (step + 1) % accumulation == 0 or (step + 1) == microbatches:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)


def write_json(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def run(args):
    device = torch.device("cpu" if args.cpu else "cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use a CUDA environment or --smoke --cpu.")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, padding_side="right")
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=MODEL_REVISION, num_labels=2, pad_token_id=tokenizer.pad_token_id,
        use_safetensors=True,
    )
    model = configure_model(base_model, args.variant, args.seed)
    counts = audit_trainable(model, args.variant)
    print(f"{args.variant}: {counts}", flush=True)
    model.to(device)
    train_size, dev_size, epochs = (32, 16, 1) if args.smoke else (8000, 2000, 2)
    train, dev, manifest = load_splits(tokenizer, train_size, dev_size)
    if args.expected_split is not None:
        expected = json.loads(args.expected_split.read_text(encoding="utf-8"))
        if manifest != expected:
            raise ValueError(f"Data split differs from {args.expected_split}")
    collator = DataCollatorWithPadding(tokenizer)
    order = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              generator=order, collate_fn=collator)
    dev_loader = DataLoader(dev, batch_size=args.batch_size, collate_fn=collator)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "splits.json", manifest)
    best_accuracy = -math.inf
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_epoch(model, train_loader, device, optimizer, scaler, EFFECTIVE_BATCH // args.batch_size)
        accuracy = evaluate(model, dev_loader, device)
        history.append({"epoch": epoch, "dev_accuracy": accuracy})
        print(f"epoch {epoch}: dev_accuracy={accuracy:.4f}", flush=True)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            checkpoint = {name: parameter.detach().cpu() for name, parameter in trainable.items()}
            save_file(checkpoint, args.output / "best.tmp")
            (args.output / "best.tmp").replace(args.output / "best.safetensors")

    config = VARIANTS[args.variant]
    write_json(args.output / "metrics.json", {
        "variant": args.variant,
        "seed": args.seed,
        "smoke": args.smoke,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "lora_rank": config.rank,
        "lora_alpha": config.alpha,
        "trainable_parameters": counts,
        "best_epoch": best_epoch,
        "history": history,
        "elapsed_train_and_dev_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "precision": "amp-fp16" if device.type == "cuda" else "fp32",
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "datasets")},
        "microbatch_size": args.batch_size,
        "effective_batch_size": EFFECTIVE_BATCH,
        "learning_rate": LEARNING_RATE,
    })


def main():
    parser = argparse.ArgumentParser(description="Train a Qwen2.5 SST-2 classification variant.")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8, 16, 32), default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-split", type=Path, help="Verify the saved split before training.")
    parser.add_argument("--smoke", action="store_true", help="Use 32 train and 16 dev rows for one epoch.")
    parser.add_argument("--cpu", action="store_true", help="Use CPU FP32 for the smoke run.")
    args = parser.parse_args()
    if args.cpu and not args.smoke:
        parser.error("--cpu requires --smoke")
    run(args)


if __name__ == "__main__":
    main()
