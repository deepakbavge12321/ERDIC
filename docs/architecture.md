# Architecture

```mermaid
flowchart LR
  Upload --> Validate --> Parse --> Chunk --> Store[(PostgreSQL)]
  Store --> Dense[pgvector cosine]
  Store --> Sparse[Okapi BM25]
  Dense --> Fuse[Reciprocal rank fusion]
  Sparse --> Fuse
  Fuse --> Rerank[Optional cross-encoder]
  Rerank --> Generate[Generate with cited evidence]
  Generate --> Cite[Validate inline citations]
  Cite --> Verify[Verify claim support]
  Verify --> Finish[Publish answer or refuse]
  Cite -->|Invalid citation and budget remains| Generate
  Verify -->|Unsupported and budget remains| Rewrite[Reformulate query]
  Rewrite --> Dense
  Rewrite --> Sparse
```

## Ingestion and storage

The API streams a single multipart file to a private temporary file, validates length and content, hashes bytes with SHA-256, and atomically moves them beneath a sharded UUID path. A unique content hash resolves duplicate uploads, including concurrent writers. The database transaction records an upload as `PENDING`. Parsing and indexing produce `CHUNKED` rows, and embedding sets `READY` after verifying the stored vector count. Reprocessing acquires a document row lock. A failed combined ingest rolls back chunk and term writes.

PDF chunks include one-based pages. Markdown chunks include heading paths. Plain-text chunks include neither. Character offsets refer to the cleaned spans concatenated with two newlines. Chunking preserves page and section boundaries, prefers whole sentences, and falls back to smaller splits for over-budget sentences. The default heuristic tokenizer is local. The `tiktoken` extra selects `cl100k_base`.

The seven durable tables are `documents`, `document_chunks`, `chunk_terms`, `queries`, `retrieval_results`, `answers`, and `evaluations`. Table access belongs in repositories. Services own transactions. Chunk deletion cascades to its terms. A retrieval audit row retains the title, rank, and stage scores when its chunk foreign key becomes null. Evaluation reports are written to files and optionally MLflow. The DB evaluation table is available for attaching metrics to persisted query and answer IDs.

## Retrieval

Dense retrieval uses pgvector cosine distance against a 1,024-dimensional HNSW index. It returns both distance and similarity, calculated as `1 - distance`. It selects vectors from the active embedding provider and model. Approximate search may return fewer rows than requested under selective filters. ERDIC raises `hnsw.ef_search` locally inside the transaction for those requests.

BM25 uses PostgreSQL's English text configuration, term frequencies in `chunk_terms`, and chunk lexeme counts. It computes document frequency and average chunk length over the indexed corpus before filtering candidates. Repeated query terms contribute once. The expression GIN index is retained, while BM25 scores come from the term table.

Hybrid retrieval fuses ranked lists as `sum(normalized_weight / (k + rank))`. Default weights are 0.65 dense and 0.35 BM25, with `k=60`, 20 candidates, and eight final results. Cross-encoder scores can replace the fused order on the candidate set. Scores and ranks retain their original stage, so a reviewer can diagnose where the ordering changed.

## Research workflow

The twelve nodes cover understanding, classification, decomposition, strategy selection, retrieval, reranking, tool execution, generation, citation validation, evidence verification, reformulation, and finalization. LangChain chat templates and named runnables compose the prompts and call the configured model with a validated output schema. The router tries the configured PEFT adapter, then the model classifier, then a deterministic heuristic. Complex questions can add up to four subqueries. A shared retry budget caps generation and retrieval loops.

The calculator accepts bounded numeric expressions through an AST allowlist. A separate metadata lookup supplies file titles, media types, and page counts. The citation validator checks every marker and its referenced chunk ID and quote. The agent then asks the model whether the cited evidence entails the claims. Audit records include the selected router, subqueries, stages, verification outcome, retries, generated answer, and provider-reported usage.

## Limits

Ingestion is synchronous and scanned PDFs require external OCR. Semantic evidence verification depends on judge reliability. The system is scoped to a single authenticated corpus. The fake vector encoder is a deterministic hash, and the fake generator exercises refusals. Retrieval quality should be measured with a real encoder, trained reranker, and an independently checked test corpus.
