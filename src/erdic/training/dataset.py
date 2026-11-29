import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

from erdic.routing.router import LABELS

DATA_DIR = Path(__file__).with_name("data")


class Example(TypedDict):
    question: str
    label: str


def dataset() -> tuple[dict[str, list[Example]], str]:
    raw = (DATA_DIR / "templates.json").read_bytes()
    curated = (DATA_DIR / "held_out.json").read_bytes()
    content = json.loads(raw)
    splits: dict[str, list[Example]] = {"train": [], "validation": [], "test": [], "held_out": json.loads(curated)}
    for label, templates in content["templates"].items():
        if label not in LABELS or len(templates) < 3:
            raise ValueError("invalid routing dataset template")
        for index, template in enumerate(templates):
            name = "train" if index < len(templates) - 2 else "validation" if index == len(templates) - 2 else "test"
            splits[name].extend({"question": template.format(topic=topic), "label": label}
                                for topic in content["topics"])
    observed: set[str] = set()
    for name, examples in splits.items():
        for example in examples:
            question = " ".join(example["question"].casefold().split())
            if question in observed or example["label"] not in LABELS:
                raise ValueError(f"duplicate or invalid example in {name}: {example}")
            observed.add(question)
    sha = hashlib.sha256(raw.replace(b"\r\n", b"\n") + b"\0" + curated.replace(b"\r\n", b"\n"))
    return splits, sha.hexdigest()


def classification_metrics(expected: Sequence[str], guesses: Sequence[str]) -> dict:
    confusion = {label: {candidate: 0 for candidate in LABELS} for label in LABELS}
    for label, guess in zip(expected, guesses, strict=True):
        confusion[label][guess] += 1
    f1: dict[str, float] = {}
    for label in LABELS:
        truth = sum(confusion[label].values())
        prediction = sum(row[label] for row in confusion.values())
        f1[label] = 2 * confusion[label][label] / (truth + prediction) if truth + prediction else 0.0
    return {
        "accuracy": sum(confusion[label][label] for label in LABELS) / len(expected),
        "macro_f1": sum(f1.values()) / len(LABELS), "count": len(expected),
        "per_class_f1": f1, "confusion": confusion,
    }
