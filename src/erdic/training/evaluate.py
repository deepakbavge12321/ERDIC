import argparse
import json
from pathlib import Path
from typing import Any

from erdic.core.config import get_settings
from erdic.core.tracking import track
from erdic.routing.router import adapter_predict, heuristic
from erdic.training.dataset import classification_metrics, dataset
from erdic.training.train import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the heuristic and adapter query routers")
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/router"))
    parser.add_argument("--heuristic-only", action="store_true")
    args = parser.parse_args()
    adapter_dir = args.adapter_dir or args.output_dir / "adapter"
    if not args.heuristic_only and not (adapter_dir / "adapter_config.json").is_file():
        parser.error("adapter missing; train it first or use --heuristic-only")
    splits, digest = dataset()
    result: dict[str, Any] = {
        "dataset_sha256": digest, "adapter": None if args.heuristic_only else str(adapter_dir), "splits": {},
    }
    flat = {}
    for split in ("test", "held_out"):
        questions = [row["question"] for row in splits[split]]
        labels = [row["label"] for row in splits[split]]
        outcomes = {"heuristic": classification_metrics(labels, [heuristic(question) for question in questions])}
        if not args.heuristic_only:
            outcomes["adapter"] = classification_metrics(labels, [adapter_predict(adapter_dir, q) for q in questions])
        result["splits"][split] = outcomes
        for name, values in outcomes.items():
            print(f"{split} {name} | n={values['count']} | accuracy={values['accuracy']:.4f} | "
                  f"macro F1={values['macro_f1']:.4f}")
            for metric in ("accuracy", "macro_f1"):
                flat[f"{split}.{name}.{metric}"] = values[metric]
    filename = "heuristic_evaluation.json" if args.heuristic_only else "evaluation.json"
    path = write_json(args.output_dir / filename, result)
    track(get_settings(), "router-evaluation", {"dataset_sha256": digest}, flat, [path])
    print(json.dumps({"output": str(path), "dataset_sha256": digest}))
