import os
import tempfile

import streamlit as st

from ingest import get_vectorstore, ingest_folder, ingest_pdf
from crag import Config, run, standalone_question, NOT_FOUND

REASONS = {
    "no_relevant_evidence": "No passage in the documents was relevant enough, even after retrying with reworded searches.",
    "model_abstained": "The retrieved passages did not contain the answer.",
    "failed_verification": "A draft answer was written, but it could not be verified against the documents.",
}

st.set_page_config(page_title="University AI Assistant", page_icon="🎓")
st.title("🎓 University AI Assistant")
st.caption("Corrective RAG: checks its evidence, retries weak searches, and verifies answers")


@st.cache_resource
def load_vectorstore():
    vs = get_vectorstore()
    ingest_folder(vs)
    return vs


vectorstore = load_vectorstore()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("📄 Upload PDFs")
    uploaded = st.file_uploader(
        "Add your own documents", type="pdf", accept_multiple_files=True
    )
    if uploaded and st.button("Process uploaded PDFs"):
        with st.spinner("Reading and indexing..."):
            for f in uploaded:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(f.getbuffer())
                    tmp_path = tmp.name
                n = ingest_pdf(tmp_path, f.name, vectorstore)
                os.remove(tmp_path)
                if n == 0:
                    st.info(f"{f.name}: already indexed")
                else:
                    st.success(f"{f.name}: {n} chunks added")

    data = vectorstore.get(include=["metadatas"])
    sources = sorted({m["source"] for m in data["metadatas"]})

    st.subheader("Knowledge base")
    if sources:
        selected = st.multiselect("Search only in (leave empty for all):", sources)
        to_delete = st.selectbox("Remove a document:", ["-"] + sources)
        if to_delete != "-" and st.button(f"Remove {to_delete}"):
            vectorstore._collection.delete(where={"source": to_delete})
            st.rerun()
    else:
        selected = []
        st.write("No documents yet.")

    st.subheader("Pipeline")
    st.caption("Turn everything off to get the baseline RAG.")
    use_checker = st.checkbox("Retrieval-quality checker", value=True,
                              help="An LLM grades each retrieved chunk as relevant or not.")
    use_retry = st.checkbox("Retry with reworded query", value=True,
                            help="If retrieval is poor, rewrite the query and search again.")
    use_verifier = st.checkbox("Evidence verifier", value=True,
                               help="Check the answer against the evidence before showing it.")
    on_fail = st.radio("If verification fails", ["abstain", "warn"], horizontal=True)

    with st.expander("Thresholds"):
        max_retries = st.slider("Max retries", 0, 3, 2)
        max_distance = st.slider("Baseline distance cut-off", 0.2, 2.0, 1.0, 0.05,
                                 help="Used when the checker is off.")
        skip_distance = st.slider("Checker skip distance", 0.5, 2.0, 1.3, 0.05,
                                  help="Chunks further than this are rejected without asking the LLM.")
        show_trace = st.checkbox("Expand the trace while working", value=True)

    if st.button("🧹 Clear chat"):
        st.session_state.messages = []
        st.rerun()
    if st.button("🗑️ Clear all documents"):
        vectorstore.delete_collection()
        st.cache_resource.clear()
        st.rerun()

cfg = Config(
    max_retries=max_retries,
    max_distance=max_distance,
    skip_distance=skip_distance,
    use_checker=use_checker,
    use_retry=use_retry,
    use_verifier=use_verifier,
    on_verify_fail=on_fail,
)


# ---------- Rendering ----------
def render_assistant(msg):
    if msg["abstained"]:
        st.warning(f"{NOT_FOUND}\n\n{REASONS.get(msg['reason'], '')}")
    else:
        st.markdown(msg["content"])
        if msg["reason"] == "failed_verification":
            st.warning("Some claims in this answer could not be verified against the documents.")
        elif msg["verdict"] == "SUPPORTED":
            st.caption("✅ Verified against the retrieved evidence")
    if msg.get("sources"):
        with st.expander("Sources"):
            for s in msg["sources"]:
                st.write(s)
    if msg.get("trace"):
        with st.expander(f"How this was checked ({msg['meta']})"):
            for t in msg["trace"]:
                st.write(f"**{t['step']}** {t['detail']}")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_assistant(m)

question = st.chat_input("Ask your university question...")

if question:
    history = "\n".join(
        f"{m['role']}: {m['content'][:300]}" for m in st.session_state.messages[-4:]
    )
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not sources:
            st.markdown("No documents are indexed yet. Please upload a PDF.")
            st.session_state.messages.append({
                "role": "assistant", "content": "No documents are indexed yet.",
                "abstained": True, "reason": "", "verdict": "SKIPPED",
                "sources": [], "trace": [], "meta": "",
            })
        else:
            with st.status("Working on it...", expanded=show_trace) as status:
                standalone = standalone_question(history, question)
                flt = {"source": {"$in": selected}} if selected else None
                res = run(standalone, vectorstore, cfg, flt, on_event=status.write)
                outcome = "Abstained" if res.abstained else "Answered"
                status.update(
                    label=f"{outcome} in {res.latency:.1f}s with {res.llm_calls} LLM calls",
                    state="complete",
                )

            msg = {
                "role": "assistant",
                "content": res.answer,
                "abstained": res.abstained,
                "reason": res.reason,
                "verdict": res.verdict,
                "sources": sorted({f"{s['file']} (page {s['page']})" for s in res.sources}),
                "trace": res.trace,
                "meta": f"{res.attempts} retries, {res.llm_calls} LLM calls, {res.latency:.1f}s",
            }
            render_assistant(msg)
            st.session_state.messages.append(msg)