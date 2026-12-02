import os
import tempfile

import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from ingest import get_vectorstore, ingest_folder, ingest_pdf

LLM_MODEL = "llama3.2:3b"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 4                    # chunks sent to the LLM
FETCH_K = 15                 # candidates pulled from the vector search before reranking
DEFAULT_MAX_DISTANCE = 1.0   # vector mode: lower = stricter
DEFAULT_MIN_RERANK = -3.0    # rerank mode: higher = stricter
NOT_FOUND = "I could not find this in the provided documents."

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are a university assistant. Use ONLY the context below to answer.
- Be concise. Use bullet points for lists.
- Mention the page number when you state a fact.
- If the context does not contain the answer, reply exactly: "I could not find this in the provided documents."

Context:
{context}

Question: {question}

Answer:"""
)

REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """Given the chat history and the latest question, rewrite the latest question
as a single standalone question that can be understood without the history.
If it is already standalone, return it unchanged. Return ONLY the question.

Chat history:
{history}

Latest question: {question}

Standalone question:"""
)

st.set_page_config(page_title="University AI Assistant", page_icon="🎓")
st.title("🎓 University AI Assistant")
st.caption("Ask questions based on university documents")


@st.cache_resource
def load_resources():
    vs = get_vectorstore()
    ingest_folder(vs)  # loads all PDFs in ./docs (skips ones already stored)
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0,
        num_ctx=4096,       # room for the retrieved chunks
        keep_alive="30m",   # keep the model loaded between questions
    )
    return vs, llm


@st.cache_resource
def load_reranker():
    # Imported here so the app still starts if sentence-transformers is missing.
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


vectorstore, llm = load_resources()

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
        selected = st.multiselect(
            "Search only in (leave empty for all):", sources
        )
        to_delete = st.selectbox("Remove a document:", ["-"] + sources)
        if to_delete != "-" and st.button(f"Remove {to_delete}"):
            vectorstore._collection.delete(where={"source": to_delete})
            st.rerun()
    else:
        selected = []
        st.write("No documents yet.")

    st.subheader("Settings")
    use_rerank = st.checkbox(
        "Rerank results", value=True,
        help="Fetch more candidates, then re-score each with a cross-encoder "
             "and keep the best ones. More accurate, slightly slower.",
    )
    if use_rerank:
        min_score = st.slider(
            "Minimum rerank score", -10.0, 10.0, DEFAULT_MIN_RERANK, 0.5,
            help="Chunks scoring below this are ignored. Higher = stricter.",
        )
    else:
        max_distance = st.slider(
            "Relevance cut-off (max distance)", 0.2, 2.0, DEFAULT_MAX_DISTANCE, 0.05,
            help="Chunks further away than this are ignored. Lower = stricter.",
        )
    show_debug = st.checkbox("Show retrieval details")

    if st.button("🧹 Clear chat"):
        st.session_state.messages = []
        st.rerun()

    if st.button("🗑️ Clear all documents"):
        vectorstore.delete_collection()
        st.cache_resource.clear()
        st.rerun()


# ---------- Helpers ----------
def make_standalone(question: str) -> str:
    """Rewrite follow-up questions using recent chat history."""
    prior = st.session_state.messages[:-1][-4:]  # exclude the question just added
    if not prior:
        return question
    history = "\n".join(
        f"{m['role']}: {m['content'][:300]}" for m in prior
    )
    try:
        rewritten = (REWRITE_PROMPT | llm).invoke(
            {"history": history, "question": question}
        ).content.strip()
        return rewritten or question
    except Exception:
        return question


def page_label(d):
    return f"{d.metadata['source']} (page {d.metadata.get('page', 0) + 1})"


def retrieve(query, flt):
    """
    Returns (candidates, mode).
    Each candidate: {"doc", "distance", "vec_rank", "score"}.
    mode is "rerank" (higher score = better) or "vector" (lower distance = better).
    """
    reranker = None
    if use_rerank:
        try:
            reranker = load_reranker()
        except Exception as e:
            st.warning(
                "Reranker could not be loaded, using plain vector search instead. "
                f"({type(e).__name__}: {e})"
            )

    k = FETCH_K if reranker else TOP_K
    results = vectorstore.similarity_search_with_score(query, k=k, filter=flt)
    candidates = [
        {"doc": d, "distance": dist, "vec_rank": i + 1, "score": None}
        for i, (d, dist) in enumerate(results)
    ]
    if not candidates:
        return [], "vector"

    if reranker is None:
        return candidates, "vector"

    scores = reranker.predict([(query, c["doc"].page_content) for c in candidates])
    for c, s in zip(candidates, scores):
        c["score"] = float(s)
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates, "rerank"


# ---------- Chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.write(s)

question = st.chat_input("Ask your university question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        srcs = []

        if not sources:
            answer = "No documents are indexed yet. Please upload a PDF."
            st.markdown(answer)
        else:
            with st.spinner("Searching documents..."):
                query = make_standalone(question)
                flt = {"source": {"$in": selected}} if selected else None
                candidates, mode = retrieve(query, flt)

                top = candidates[:TOP_K]
                if mode == "rerank":
                    relevant = [c for c in top if c["score"] >= min_score]
                else:
                    relevant = [c for c in top if c["distance"] <= max_distance]

            if show_debug:
                with st.expander("Retrieval details"):
                    st.write(f"Search query: {query}")
                    st.write(f"Mode: {mode}")
                    keep_ids = {id(c) for c in relevant}
                    for i, c in enumerate(candidates[:8], start=1):
                        if mode == "rerank":
                            line = (
                                f"#{i}  rerank {c['score']:.2f}  "
                                f"(vector rank {c['vec_rank']}, distance {c['distance']:.3f})"
                            )
                        else:
                            line = f"#{i}  distance {c['distance']:.3f}"
                        status = "sent to LLM" if id(c) in keep_ids else "not used"
                        st.write(f"{line} - {status} - {page_label(c['doc'])}")

            if not relevant:
                answer = NOT_FOUND
                st.markdown(answer)
            else:
                context = "\n\n".join(
                    f"[{page_label(c['doc'])}]\n{c['doc'].page_content}"
                    for c in relevant
                )
                chain = ANSWER_PROMPT | llm
                answer = st.write_stream(
                    chunk.content
                    for chunk in chain.stream(
                        {"context": context, "question": query}
                    )
                )
                srcs = sorted({page_label(c["doc"]) for c in relevant})
                with st.expander("Sources"):
                    for s in srcs:
                        st.write(s)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": srcs}
    )