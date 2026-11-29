import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from erdic.agents.workflow import research
from erdic.cli import migrate
from erdic.core import observability
from erdic.core.config import JudgeSettings, Settings, get_settings, postgres_url
from erdic.core.errors import ProviderError
from erdic.core.tracking import track
from erdic.db.session import engine_for
from erdic.embeddings.providers import Embeddings, build_embeddings
from erdic.evaluation.dataset import DATA_DIR, load_dataset
from erdic.evaluation.external import ExternalJudges
from erdic.evaluation.metrics import score
from erdic.ingestion.service import Ingestion
from erdic.llm.providers import Model
from erdic.repositories.base import DocumentRepository
from erdic.retrieval.service import Retrieval
from erdic.schemas.research import ResearchRequest, ResearchResponse, SearchFilters
from erdic.synthesis import single_pass

CONFIGURATIONS = ("baseline", "improved")
MEASURES = (
    "context_precision", "context_recall", "reciprocal_rank", "citation_correctness", "refusal_correctness",
    "latency_ms", "input_tokens", "output_tokens", "faithfulness", "answer_relevance", "hallucination_rate",
    "answer_correctness",
)


def seed_corpus(session: Session, settings: Settings, embeddings: Embeddings, corpus: dict[str, str]) -> list[UUID]:
    ids = []
    importer = Ingestion(session, settings, embeddings)
    for name, content in corpus.items():
        raw = content.encode("utf-8")
        (settings.upload_dir / name).write_bytes(raw)
        document = importer.documents.create(
            title=name, content_hash=hashlib.sha256(raw).hexdigest(), storage_key=name,
            byte_size=len(raw), media_type="text/markdown",
        )
        importer.ingest(document.id)
        ids.append(document.id)
    return ids


def signature(response: ResearchResponse) -> dict[str, Any]:
    return {
        "answer": " ".join(response.final_answer.split()),
        "refused": response.refused,
        "router": response.workflow.get("router"),
        "query_type": response.workflow.get("query_type"),
        "citations": [[citation.document_title, citation.label, citation.quote] for citation in response.citations],
        "evidence": [[hit.document_title, hit.position] for hit in response.evidence],
    }


def summarize(records: list[dict[str, Any]], configured_metrics: tuple[str, ...]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in configured_metrics:
        values = [item["metrics"][key]["value"] for item in records
                  if key in item.get("metrics", {}) and item["metrics"][key]["value"] is not None]
        summary[key] = {"mean": mean(values) if values else None, "measured": len(values), "records": len(records)}
    by_case: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_case.setdefault(record["case_id"], []).append(record)
    comparable = [group for group in by_case.values() if len(group) > 1 and all("signature" in row for row in group)]
    for key, fields in (
        ("answer_repeatability", ("answer", "refused", "citations")),
        ("evidence_repeatability", ("evidence",)),
    ):
        stable = sum(all(
            all(row["signature"][field] == group[0]["signature"][field] for field in fields)
            for row in group[1:]
        ) for group in comparable)
        summary[key] = {"mean": stable / len(comparable) if comparable else None,
                        "measured": len(comparable), "records": len(by_case)}
    return summary


def run(
    settings: Settings, judge_settings: Settings, dataset: Path, repeat: int, limit: int | None,
    external: ExternalJudges | None,
) -> dict[str, Any]:
    dataset_version, cases, corpus, digest = load_dataset(dataset)
    cases = cases[:limit]
    url = settings.test_database_url.get_secret_value()
    name = postgres_url(url).database or ""
    if not name.endswith(("_test", "_eval")) or not name:
        raise ValueError("evaluation requires ERDIC_TEST_DATABASE_URL ending _test or _eval")
    engine = engine_for(url)
    migrate(engine)
    embeddings = build_embeddings(settings)
    provider = Model(settings).identity
    records: dict[str, list[dict[str, Any]]] = {name: [] for name in CONFIGURATIONS}
    with tempfile.TemporaryDirectory(prefix="erdic-eval-") as directory, Session(engine) as session:
        local = settings.model_copy(update={"upload_dir": Path(directory)})
        pg_version, vector_version = session.execute(text(
            "SELECT current_setting('server_version'), extversion FROM pg_extension WHERE extname = 'vector'"
        )).one()
        session.execute(text("LOCK TABLE documents IN SHARE ROW EXCLUSIVE MODE"))
        if DocumentRepository(session).count():
            raise ValueError("evaluation database must have an empty document corpus to keep BM25 statistics isolated")
        ids = seed_corpus(session, local, embeddings, corpus)
        filters = SearchFilters(document_ids=ids)
        for case in cases:
            request = ResearchRequest(question=case.question, filters=filters)
            for iteration in range(1, repeat + 1):
                for configuration in CONFIGURATIONS:
                    record: dict[str, Any] = {
                        "case_id": case.id, "type": case.type, "question": case.question,
                        "reference": case.answer, "iteration": iteration,
                    }
                    try:
                        with session.begin_nested():
                            retrieval, model = Retrieval(session, local, embeddings), Model(local)
                            if configuration == "baseline":
                                response, searches = single_pass(request, retrieval, model, dense_only=True)
                            else:
                                response, searches = research(request, retrieval, model, local)
                            measures = score(case, response, Model(judge_settings))
                            if external:
                                measures.update(external.score(case, response))
                            record.update(
                                metrics={key: metric.model_dump() for key, metric in measures.items()},
                                signature=signature(response), workflow=response.workflow,
                                searches=[item.model_dump(mode="json", exclude={"query_id", "hits"}) for item in searches],
                                citations=[citation.model_dump(mode="json") for citation in response.citations],
                            )
                    except ProviderError as exc:
                        record["failure"] = {"code": exc.code, "message": str(exc)}
                    records[configuration].append(record)
        session.rollback()
    configured_metrics = MEASURES + (external.metric_names if external else ())
    summaries = {name: summarize(rows, configured_metrics) for name, rows in records.items()}
    deltas = {}
    for metric, baseline in summaries["baseline"].items():
        improved = summaries["improved"][metric]["mean"]
        if baseline["mean"] is not None and improved is not None:
            deltas[metric] = improved - baseline["mean"]
    return {
        "context": {
            "dataset": dataset_version, "dataset_sha256": digest, "cases": len(cases), "repeat": repeat,
            "question_types": dict(Counter(case.type for case in cases)),
            "provider": provider, "judge_provider": Model(judge_settings).identity, "embedding": embeddings.identity,
            "reranker": settings.reranker, "reranker_model": settings.reranker_model if settings.reranker != "none" else None,
            "external_judges": bool(external), "erdic_version": version("erdic"),
            "postgres": pg_version, "pgvector": vector_version,
            "settings": settings.model_dump(mode="json", include={
                "retrieval_top_k", "fusion_dense_weight", "fusion_bm25_weight", "fusion_rrf_k", "fusion_candidates",
                "agent_max_retries", "bm25_k1", "bm25_b", "tokenizer", "chunk_size_tokens", "chunk_overlap_tokens",
                "llm_structured_mode", "llm_max_tokens",
            }),
        },
        "configurations": {name: {"summary": summaries[name], "records": rows} for name, rows in records.items()},
        "deltas": deltas,
    }


def write_reports(result: dict[str, Any], output: Path) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / f"comparison.{extension}" for extension in ("json", "csv", "md")]
    paths[0].write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with paths[1].open("w", encoding="utf-8", newline="") as data:
        writer = csv.writer(data)
        writer.writerow(["configuration", "case_id", "type", "iteration", "metric", "value", "reason"])
        for config, block in result["configurations"].items():
            for row in block["records"]:
                if "failure" in row:
                    writer.writerow([config, row["case_id"], row["type"], row["iteration"], "", "",
                                     row["failure"]["message"]])
                for metric, values in row.get("metrics", {}).items():
                    writer.writerow([config, row["case_id"], row["type"], row["iteration"],
                                     metric, values["value"], values["reason"]])
    ctx = result["context"]
    report = [
        "# ERDIC evaluation", "",
        f"Dataset `{ctx['dataset']}` · {ctx['cases']} questions · {ctx['repeat']} run(s) per configuration.",
        f"Generation `{ctx['provider']}` · Judge `{ctx['judge_provider']}` · Embedding `{ctx['embedding']}`.",
        f"Reranker `{ctx['reranker_model'] or ctx['reranker']}`.",
        f"Dataset SHA-256 `{ctx['dataset_sha256']}`.", "",
    ]
    if ctx["embedding"] == "fake":
        report += ["**Hash embeddings are active. Retrieval scores are for smoke testing.**", ""]
    if ctx["provider"] == "fake":
        report += ["**The fake generator refuses every question. Use this run for retrieval and workflow checks.**", ""]
    elif ctx["judge_provider"] == "fake":
        report += ["**A real judge was unavailable. Judge-based answer quality scores are omitted.**", ""]
    report += ["| Metric | Baseline mean (n/N) | Improved mean (n/N) |", "|---|---:|---:|"]
    all_metrics = result["configurations"]["baseline"]["summary"]
    for metric in all_metrics:
        row = [metric]
        for block in result["configurations"].values():
            value = block["summary"][metric]
            display = "N/A" if value["mean"] is None else f"{value['mean']:.4f}"
            row.append(f"{display} ({value['measured']}/{value['records']})")
        report.append("| " + " | ".join(row) + " |")
    for name, block in result["configurations"].items():
        failures = [f"{row['case_id']} #{row['iteration']}: {row['failure']['message']}"
                    for row in block["records"] if "failure" in row]
        if failures:
            report.extend(["", f"## {name} failures", "", *(f"- {failure}" for failure in failures)])
    paths[2].write_text("\n".join(report) + "\n", encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and agentic RAG using the ERDIC golden set")
    parser.add_argument("--dataset", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--external-judges", action="store_true")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.repeat < 1:
        parser.error("limit and repeat must be positive")
    settings = get_settings()
    judge = JudgeSettings().apply(settings)
    external = ExternalJudges(judge) if args.external_judges else None
    result = run(settings, judge, args.dataset, args.repeat, args.limit, external)
    paths = write_reports(result, args.output_dir)
    metrics = {}
    for config, values in result["configurations"].items():
        for metric, entry in values["summary"].items():
            if entry["mean"] is not None:
                observability.evaluation.labels(config=config, metric=metric).set(entry["mean"])
                metrics[f"{config}.{metric}"] = entry["mean"]
    context = result["context"]
    track(settings, "rag-evaluation", {
        "dataset_sha256": context["dataset_sha256"], "provider": context["provider"], "judge": context["judge_provider"],
        "embedding": context["embedding"], "reranker": context["reranker"], "cases": context["cases"], "repeat": args.repeat,
    }, metrics, paths)
    print(paths[2].read_text(encoding="utf-8"))
    if any("failure" in row for block in result["configurations"].values() for row in block["records"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
