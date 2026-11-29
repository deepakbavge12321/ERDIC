# Restoration audit

The original checkout and GitHub history contained one commit with the README and five Streamlit Python files. The frontend entry point, HTTP client, connection helper, result loaders, and package initialization were recovered and moved into their documented paths. The rest of the implementation and its reproducibility assets were reconstructed from the README.

| Documented area | Initial gap | Restoration |
|---|---|---|
| Python and setup | No package manifest, environment template, Makefile, CLI, or dependencies | Editable package and optional extras, typed settings, administration and migration commands |
| API and storage | No backend, API schemas, schema revisions, repositories, or ingestion pipeline | FastAPI routes, auth and errors, PostgreSQL/pgvector schema, transactional document operations |
| Retrieval | No vector or sparse retrieval, rank fusion, reranker, or persisted retrieval trace | Dense cosine search, PostgreSQL-backed BM25, RRF, cross-encoder integration, auditable stage scores |
| Research | No graph, router, model providers, prompts, tools, or citation validation | Twelve-node LangGraph workflow, provider options, bounded retries, citation and evidence verification |
| Evaluation | No golden data, reports, evaluation scripts, or tracking | Replacement 56-question annotated dataset, comparative runner, repeatability checks, optional RAGAS/DeepEval and MLflow |
| Router training | No datasets, PEFT scripts, adapter, or metrics | Replacement generated and held-out datasets, LoRA/QLoRA training, heuristic comparison, manifests |
| UI and operations | Only five flattened Python files, with missing views | Recovered files placed into a working Streamlit application, Docker images and Compose, HTTP smoke scripts |
| Tests and docs | No test suite and five broken documentation links | Unit and PostgreSQL integration tests, CI workflow, and the five linked guides |

The original benchmark artifacts and trained adapter were unavailable. The restored test sets have distinct provenance from [the historical RAG results](evaluation.md#historical-claims) and [router claims](fine-tuning.md#historical-claims).
