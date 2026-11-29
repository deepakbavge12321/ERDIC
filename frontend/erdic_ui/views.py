import os
from pathlib import Path

import streamlit as st

from erdic_ui.client import BackendClient, BackendError
from erdic_ui.results import (
    ResultsError,
    load_evaluation_comparison,
    load_mlflow_runs,
    load_training_run,
    uses_fake_provider,
)


def render_chat(client: BackendClient) -> None:
    st.title("Research Chat")
    with st.form("research"):
        question = st.text_area("Question", placeholder="What notice period does the vendor agreement require?")
        submitted = st.form_submit_button("Research")
    if submitted and question.strip():
        try:
            with st.spinner("Retrieving and verifying evidence…"):
                st.session_state["research_result"] = client.ask(question.strip())
        except BackendError as exc:
            st.session_state.pop("research_result", None)
            st.error(exc.message)
    answer = st.session_state.get("research_result")
    if answer is None:
        return
    st.subheader(answer.question)
    st.markdown(answer.final_answer)
    for caveat in answer.caveats:
        st.caption(caveat)
    for item in answer.citations:
        with st.expander(f"[{item.index}] {item.label}"):
            st.write(item.quote)
    with st.expander("Workflow and tools"):
        st.json({
            "router": answer.router, "query_type": answer.query_type, "subqueries": answer.subqueries,
            "evidence_status": answer.evidence_status, "verification": answer.verification_verdict,
            "retrieved": answer.retrieved, "evidence": answer.evidence, "retries": answer.retry_count,
            "confidence": answer.confidence, "duration_ms": answer.duration_ms, "tools": answer.tool_results,
        })


def render_documents(client: BackendClient) -> None:
    st.title("Documents")
    with st.form("upload"):
        file = st.file_uploader("PDF, text, or Markdown", type=["pdf", "txt", "md", "markdown"])
        submitted = st.form_submit_button("Upload")
    try:
        if submitted and file is not None:
            doc, duplicate = client.upload_document(file.name, file.getvalue(), file.type)
            st.info(f"{doc.title} is already stored." if duplicate else f"Uploaded {doc.title}.")
        documents, count = client.list_documents()
        st.caption(f"Showing {len(documents)} of {count} documents")
        for doc in documents:
            with st.expander(f"{doc.title} · {doc.status}"):
                st.write(doc.media_type)
                if doc.page_count is not None:
                    st.write(f"{doc.page_count} pages")
                first, second = st.columns(2)
                if first.button("Ingest" if doc.status == "PENDING" else "Re-ingest", key=f"ingest-{doc.id}"):
                    client.ingest_document(doc.id, replace=doc.status != "PENDING")
                    st.rerun()
                if second.checkbox("Confirm deletion", key=f"confirm-{doc.id}"):
                    if second.button("Delete", key=f"delete-{doc.id}"):
                        client.delete_document(doc.id)
                        st.rerun()
    except BackendError as exc:
        st.error(exc.message)


def render_retrieval(client: BackendClient) -> None:
    st.title("Retrieval Inspector")
    with st.form("search"):
        question = st.text_input("Search query")
        strategy = st.selectbox("Retriever", ["hybrid", "dense", "bm25"])
        limit = st.number_input("Results", min_value=1, max_value=200, value=8)
        submitted = st.form_submit_button("Search")
    if not submitted or not question.strip():
        return
    try:
        result = client.search(question, retriever=strategy, top_k=limit)
    except BackendError as exc:
        st.error(exc.message)
        return
    st.caption(f"{result.searchable_chunks} searchable chunks · {result.duration_ms:.1f} ms")
    st.json(result.stages or {})
    for hit in result.hits:
        with st.expander(f"{hit.rank}. {hit.document_title} · {hit.score:.4f}"):
            if hit.section or hit.page_number:
                st.caption(" · ".join(filter(None, [hit.section, f"p.{hit.page_number}" if hit.page_number else None])))
            st.write(hit.content)
            st.json({"scores": hit.scores, "ranks": hit.ranks})


def render_results() -> None:
    st.title("Evaluation and Fine-tuning")
    directory = Path(os.getenv("ERDIC_UI_ARTIFACTS_DIR", "artifacts"))
    evaluation, router, tracking = st.tabs(["RAG evaluation", "Query router", "MLflow"])
    with evaluation:
        try:
            comparison = load_evaluation_comparison(directory / "evaluation" / "comparison.json")
            if comparison is None:
                st.code("python -m evaluation.run --repeat 2")
            else:
                if uses_fake_provider(comparison):
                    st.info("These results are from the offline smoke configuration.")
                st.json(comparison["context"])
                for name, values in comparison["configurations"].items():
                    st.subheader(name.capitalize())
                    st.dataframe([{"metric": key, **value} for key, value in values["summary"].items()])
        except ResultsError as exc:
            st.error(str(exc))
    with router:
        try:
            training = load_training_run(directory / "router")
            if training is None:
                st.code("python scripts/train_router.py\npython scripts/evaluate_router.py")
            else:
                st.subheader(training.model)
                st.json({"backend": training.backend, "dataset": training.dataset, "metrics": training.metrics})
                if training.router_evaluation is None:
                    st.code("python scripts/evaluate_router.py")
                else:
                    st.json(training.router_evaluation)
        except ResultsError as exc:
            st.error(str(exc))
    with tracking:
        uri = os.getenv("ERDIC_UI_MLFLOW_TRACKING_URI") or os.getenv("ERDIC_MLFLOW_TRACKING_URI")
        if not uri:
            st.info("Set ERDIC_UI_MLFLOW_TRACKING_URI to display tracked runs.")
            return
        try:
            runs = load_mlflow_runs(uri)
            if runs is None:
                st.code("python -m pip install -e '.[tracking]'")
            elif runs:
                st.dataframe(runs)
            else:
                st.info("No MLflow runs recorded yet.")
        except ResultsError as exc:
            st.error(str(exc))
