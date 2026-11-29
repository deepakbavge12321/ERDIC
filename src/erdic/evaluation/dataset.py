import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from erdic.schemas.research import StrictModel

DATA_DIR = Path(__file__).with_name("data")


class RequiredEvidence(StrictModel):
    source: str
    quote: str


class Case(StrictModel):
    id: str
    type: Literal[
        "factual", "definition", "comparison", "temporal", "procedural", "multi_hop", "calculation", "unanswerable",
    ]
    question: str
    answer: str | None
    evidence: list[RequiredEvidence]

    @model_validator(mode="after")
    def check_ground_truth(self) -> "Case":
        if self.type == "unanswerable" and (self.answer is not None or self.evidence):
            raise ValueError("an unanswerable case cannot supply a reference answer or evidence")
        if self.type != "unanswerable" and (not self.answer or not self.evidence):
            raise ValueError("an answerable case needs a reference answer and evidence")
        return self


def load_dataset(path: Path = DATA_DIR) -> tuple[str, list[Case], dict[str, str], str]:
    raw = (path / "golden.json").read_bytes()
    data = json.loads(raw)
    cases = [Case.model_validate(row) for row in data["cases"]]
    corpus = {item.name: item.read_text(encoding="utf-8") for item in sorted((path / "corpus").glob("*.md"))}
    if not cases or not corpus:
        raise ValueError("golden cases and corpus are required")
    if len({case.id for case in cases}) != len(cases) or len({case.question for case in cases}) != len(cases):
        raise ValueError("golden questions and IDs must be unique")
    for case in cases:
        for required in case.evidence:
            if not required.quote or required.quote not in corpus.get(required.source, ""):
                raise ValueError(f"{case.id} has a missing or non-verbatim reference in {required.source}")
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n"))
    for name, content in corpus.items():
        digest.update(name.encode() + b"\0" + content.encode() + b"\0")
    return str(data["version"]), cases, corpus, digest.hexdigest()
