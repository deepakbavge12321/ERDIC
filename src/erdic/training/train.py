import argparse
import importlib.util
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

from erdic.core.config import get_settings
from erdic.core.tracking import track
from erdic.routing.quantization import nf4_configuration
from erdic.routing.router import LABELS
from erdic.training.dataset import Example, classification_metrics, dataset


class EncodedExamples:
    def __init__(self, tokenizer: Any, examples: list[Example]) -> None:
        self.tokens = tokenizer([item["question"] for item in examples], truncation=True, max_length=192)
        self.labels = [LABELS.index(item["label"]) for item in examples]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {**{key: item[index] for key, item in self.tokens.items()}, "labels": self.labels[index]}


def write_json(path: Path, value: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return path


def train(args: argparse.Namespace) -> None:
    import torch
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    start = perf_counter()
    splits, digest = dataset()
    if args.train_limit:
        # Preserve representation of all routing classes in a small smoke run.
        splits["train"] = [item for label in LABELS for item in
                           [row for row in splits["train"] if row["label"] == label][:args.train_limit]]
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    cuda = torch.cuda.is_available()
    available = importlib.util.find_spec("bitsandbytes") is not None
    quantized = args.mode == "qlora" or (args.mode == "auto" and cuda and available)
    if quantized and not available:
        raise SystemExit("QLoRA requires the erdic[qlora] extra and a supported bitsandbytes device")
    device = "cuda" if cuda else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_options: dict[str, Any] = {
        "num_labels": len(LABELS), "id2label": dict(enumerate(LABELS)),
        "label2id": {label: idx for idx, label in enumerate(LABELS)},
        "pad_token_id": tokenizer.pad_token_id, "revision": args.revision,
    }
    quantization = None
    quantized_layers = 0
    if quantized:
        quantization = nf4_configuration(device)
        model_options.update(
            quantization_config=quantization,
            device_map={"": 0 if cuda else "cpu"},
        )
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **model_options)
    if quantized:
        from bitsandbytes.nn import Linear4bit

        quantized_layers = sum(
            isinstance(layer, Linear4bit) and layer.weight.quant_state is not None for layer in model.modules()
        )
        if not quantized_layers:
            raise RuntimeError("bitsandbytes did not produce any quantized NF4 layers")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, target_modules="all-linear",
        task_type=TaskType.SEQ_CLS, revision=args.revision,
    ))
    params = model.get_nb_trainable_parameters()

    def metrics(result) -> dict[str, float]:
        guesses = result.predictions.argmax(axis=1)
        summary = classification_metrics([LABELS[i] for i in result.label_ids], [LABELS[i] for i in guesses])
        return {key: summary[key] for key in ("accuracy", "macro_f1")}

    output = args.output_dir
    encoded = {split: EncodedExamples(tokenizer, examples) for split, examples in splits.items() if split != "held_out"}
    trainer = Trainer(
        model=model, train_dataset=encoded["train"], eval_dataset=encoded["validation"],
        processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics,
        args=TrainingArguments(
            output_dir=str(output / "checkpoints"), num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size * 2,
            learning_rate=args.learning_rate, seed=args.seed, data_seed=args.seed, eval_strategy="no",
            save_strategy="no", report_to=[], logging_strategy="epoch", dataloader_pin_memory=cuda,
            use_cpu=quantized and not cuda,
        ),
    )
    trainer.train()
    scores = {}
    for split in ("validation", "test"):
        result = trainer.evaluate(encoded[split], metric_key_prefix=split)
        scores[split] = {key: result[f"{split}_{key}"] for key in ("loss", "accuracy", "macro_f1")}
    adapter_dir = output / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    backend: dict[str, Any] = {
        "mode": "qlora" if quantized else "lora", "device": str(trainer.args.device),
        "torch": torch.__version__, "transformers": version("transformers"), "peft": version("peft"),
    }
    quantization_path = adapter_dir / "quantization_config.json"
    if quantization is not None:
        quantization.to_json_file(str(quantization_path))
        backend.update({
            "bitsandbytes": version("bitsandbytes"), "quantized_layers": quantized_layers,
            "quantization": quantization.to_diff_dict(),
        })
    else:
        quantization_path.unlink(missing_ok=True)
    manifest = {
        "model": args.model,
        "revision": args.revision or getattr(model.config, "_commit_hash", None),
        "backend": backend,
        "hyperparameters": {"epochs": args.epochs, "learning_rate": args.learning_rate, "seed": args.seed,
                            "rank": args.rank, "batch_size": args.batch_size, "max_steps": args.max_steps},
        "parameters": {"trainable": params[0], "total": params[1]},
        "dataset": {"sha256": digest, "splits": {key: len(value) for key, value in splits.items()},
                    "split_method": "disjoint templates plus separate hand-authored held-out questions",
                    "smoke": bool(args.train_limit or args.max_steps > 0)},
        "duration_seconds": perf_counter() - start,
    }
    paths = [write_json(output / "training_manifest.json", manifest), write_json(output / "metrics.json", scores)]
    track(get_settings(), "router-training",
          {"model": args.model, "dataset_sha256": digest, "quantized": str(quantized), "seed": args.seed},
          {f"{split}.{key}": value for split, values in scores.items() for key, value in values.items()}, paths)
    print(json.dumps(scores, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the ERDIC query router with LoRA or QLoRA")
    parser.add_argument("--model", default="google/bert_uncased_L-2_H-128_A-2")
    parser.add_argument("--revision")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/router"))
    parser.add_argument("--mode", choices=["auto", "lora", "qlora"], default="auto")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--train-limit", type=int, help="examples per class for a smoke run")
    args = parser.parse_args()
    if min(args.epochs, args.rank, args.batch_size, args.learning_rate, args.threads) <= 0 or (
        args.train_limit is not None and args.train_limit < 1
    ) or args.max_steps == 0 or args.max_steps < -1:
        parser.error("training settings must be positive (max-steps may also be -1)")
    train(args)
