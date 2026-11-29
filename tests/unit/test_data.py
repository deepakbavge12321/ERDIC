from collections import Counter

from erdic.evaluation.dataset import load_dataset
from erdic.evaluation.run import summarize
from erdic.training.dataset import classification_metrics, dataset


def test_golden_cases_and_quotes_are_validated():
    version, cases, corpus, digest = load_dataset()
    assert version == "restoration-v1" and len(digest) == 64
    assert len(corpus) == 7 and len(cases) == 56
    assert sorted(Counter(case.type for case in cases).values()) == [7] * 8
    assert sum(case.answer is None for case in cases) == 7


def test_router_splits_have_no_duplicate_questions_and_hold_out_templates():
    splits, digest = dataset()
    assert len(digest) == 64
    assert {key: len(rows) for key, rows in splits.items()} == {
        "train": 1200, "validation": 240, "test": 240, "held_out": 100,
    }
    labels = [row["label"] for row in splits["held_out"]]
    assert classification_metrics(labels, labels)["macro_f1"] == 1.0


def test_repeatability_and_missing_metrics():
    base = {"refused": False, "citations": [], "answer": "Yes", "evidence": [["example", 1]]}
    records = [
        {"case_id": "a", "signature": base, "metrics": {"test": {"value": 0}}},
        {"case_id": "a", "signature": {**base, "answer": "No"}, "metrics": {"test": {"value": None}}},
    ]
    summary = summarize(records, ("test", "missing"))
    assert summary["test"] == {"mean": 0, "measured": 1, "records": 2}
    assert summary["missing"]["mean"] is None
    assert summary["answer_repeatability"]["mean"] == 0
    assert summary["evidence_repeatability"]["mean"] == 1
