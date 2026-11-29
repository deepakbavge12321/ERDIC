# Evaluation

## Golden set and comparison

The replacement [golden dataset](../src/erdic/evaluation/data/golden.json) includes seven questions in each of eight categories and seven [synthetic enterprise documents](../src/erdic/evaluation/data/corpus/). Every answerable case has at least one exact annotated excerpt. Questions about April net revenue, for example, require applying the documented definition and reconciling gross sales, refunds, and credits. Unanswerable cases exercise abstention.

```bash
python -m evaluation.run --repeat 2
```

The runner expects an empty disposable PostgreSQL database whose name ends in `_test` or `_eval`, selected via `ERDIC_TEST_DATABASE_URL`. It migrates the schema, ingests the fixture documents in an isolated transaction, and rolls back corpus writes after each benchmark run. Holding the corpus constant matters because BM25 document frequency depends on the entire indexed corpus.

Baseline uses dense-only retrieval followed by one generation pass with citation validation. Improved uses full agentic retrieval, configured reranking, citation validation, evidence verification, and bounded retries. Both arms use the same corpus, model, and question. The improved arm's checked evidence is what reaches its generator. Comparing precision or recall therefore evaluates the end-to-end evidence supplied to each generator, including evidence selection.

The runner writes `comparison.json`, `comparison.csv`, and `comparison.md` under `artifacts/evaluation/`. JSON records the dataset hash, providers, database version, per-question evidence, citations, and stage summaries. `--limit` truncates the case list for a quick smoke test. `--repeat 2` or higher compares normalized answer and citation output and ranked evidence. Repeatability measures observed stability for the selected configuration.

| Metric | Method |
|---|---|
| Context precision | Fraction of supplied passages containing a matching annotated excerpt |
| Context recall | Fraction of required excerpts present in the supplied passages |
| Citation correctness | Fraction of delivered citations that are verbatim and overlap matching ground truth |
| Refusal correctness | Agreement with whether the fixture has a reference answer |
| Faithfulness, answer relevance, hallucination rate | Structured model judgments with supporting reasons |
| Latency and tokens | Per-request wall time and provider-reported generation/workflow token counts |
| Answer and evidence repeatability | Exact agreement across repeats after answer whitespace normalization and removal of transient IDs |

A metric that cannot be evaluated has a null value and an explicit reason. Reported aggregates include the count measured. Fake providers are useful for end-to-end smoke tests and carry no semantic quality claim. Use a real encoder, reranker, and generator for a model-quality evaluation.

## Reproduced offline smoke run

`python -m evaluation.run --repeat 2` completed 224 invocations, with 112 baseline and 112 improved. Both configurations returned identical ranked evidence on all 56 repeat pairs. The fake generator refused all 56 questions in each repeat, including the seven expected refusal cases. Citation correctness and answer-quality metrics were unavailable. This run verifies the benchmark plumbing and observed repeatability with deterministic providers.

## External judges and MLflow

```bash
python -m pip install -e '.[judges,tracking]'
export ERDIC_JUDGE_PROVIDER=openai
export ERDIC_JUDGE_MODEL=your-judge-model
export ERDIC_JUDGE_API_KEY=your-judge-api-key
export ERDIC_MLFLOW_TRACKING_URI=http://127.0.0.1:5001
python -m evaluation.run --external-judges --repeat 2
```

Set `ERDIC_JUDGE_BASE_URL` for a compatible endpoint. Judge settings inherit the generator configuration by default. Choosing another provider resets the inherited model, credentials, and endpoint. A separate endpoint uses its own API key. RAGAS faithfulness and DeepEval faithfulness and answer relevancy are separate metric columns. MLflow records measured aggregates, configuration provenance, and the three report files. If calling a remote judge, the provider receives the chosen evidence and responses. Run the benchmark over data that the provider is authorized to receive.

## Historical claims

The [original README](https://github.com/deepakbavge12321/ERDIC/blob/8d129070c99413739af6b700f7e01f970f2b7b15/README.md) described a 56-question Ollama/Qwen benchmark and reported context precision of 0.25 → 0.76, refusal correctness of 0.29 → 0.77, and roughly 5.8× latency. The archived commit contains only prose about the run. The underlying report files and corpus were unavailable during restoration, so those numbers remain historical claims.
