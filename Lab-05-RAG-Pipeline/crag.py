"""
crag.py - Corrective and evidence-verified RAG pipeline.

Flow:
  retrieve -> retrieval-quality checker -> retry with a reformulated query ->
  generate -> evidence verifier -> strict regeneration -> answer or abstain

Every stage can be switched off through Config. That is how the baseline and
the ablation variants are produced for the evaluation.
"""
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

LLM_MODEL = "llama3.2:3b"
NOT_FOUND = "I could not find this in the provided documents."


def _make_llm(num_predict=None):
    kwargs = dict(model=LLM_MODEL, temperature=0, num_ctx=4096, keep_alive="30m")
    if num_predict:
        kwargs["num_predict"] = num_predict
    return ChatOllama(**kwargs)


# Separate model handles so short-output tasks stay fast.
generator_llm = _make_llm()
grader_llm = _make_llm(num_predict=5)
verifier_llm = _make_llm(num_predict=150)
rewriter_llm = _make_llm(num_predict=80)


@dataclass
class Config:
    top_k: int = 4              # chunks sent to the LLM
    retry_top_k: int = 8        # wider search on retries
    max_distance: float = 1.0   # no checker: chunks further than this are irrelevant
    skip_distance: float = 1.3  # checker: chunks further than this skip the LLM grader
    min_relevant: int = 1       # relevant chunks needed to call retrieval "good"
    max_retries: int = 2
    use_checker: bool = True    # LLM grades each retrieved chunk
    use_retry: bool = True      # reformulate the query when retrieval is poor
    use_verifier: bool = True   # check the answer against the evidence
    on_verify_fail: str = "abstain"   # "abstain" or "warn"


@dataclass
class Result:
    answer: str
    abstained: bool
    reason: str                 # "", "no_relevant_evidence", "model_abstained", "failed_verification"
    verdict: str                # SUPPORTED / PARTIAL / UNSUPPORTED / SKIPPED
    sources: list = field(default_factory=list)   # [{"file", "page"}]
    context: str = ""
    trace: list = field(default_factory=list)     # [{"step", "detail"}]
    queries: list = field(default_factory=list)
    attempts: int = 0           # number of retries used
    llm_calls: int = 0
    latency: float = 0.0


# ------------------------------------------------------------------ prompts
BASE_RULES = (
    "- Be concise. Use bullet points for lists.\n"
    "- Mention the page number when you state a fact.\n"
    f'- If the context does not contain the answer, reply exactly: "{NOT_FOUND}"'
)

STRICT_RULES = (
    "\n- State ONLY facts that are written in the context. Do not add, infer or guess anything."
    "\n- Do not mention any number, course code or name that is not in the context."
    "\n- Problems found in your previous answer: {issues}"
)

GENERATE_PROMPT = ChatPromptTemplate.from_template(
    """You are a university assistant. Use ONLY the context below to answer.
{rules}

Context:
{context}

Question: {question}

Answer:"""
)

GRADE_PROMPT = ChatPromptTemplate.from_template(
    """You are grading search results for a university handbook assistant.

Question: {question}

Passage:
{passage}

Does this passage directly contain facts needed to answer the question? Topic overlap alone is not enough.
Answer with exactly one word: yes or no."""
)

VERIFY_PROMPT = ChatPromptTemplate.from_template(
    """You are a strict fact-checker. Compare the ANSWER with the CONTEXT.

CONTEXT:
{context}

ANSWER:
{answer}

Is every factual claim in the ANSWER stated in the CONTEXT?
Reply on the first line with exactly one word: SUPPORTED, PARTIAL or UNSUPPORTED.
On the next lines, list any claims that are not in the context (write "none" if there are none)."""
)

REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """A search over a university handbook returned no useful passages for this question.
Rewrite it as a better search query: use formal terms and likely synonyms
(for example subjects -> modules or courses, fees -> tuition, requirements -> eligibility).
Do not repeat any of the queries already tried.

Question: {question}
Queries already tried: {tried}

Return ONLY the new query."""
)

KEYWORD_PROMPT = ChatPromptTemplate.from_template(
    """Extract the 3 to 6 most important keywords from this question as a search query.
Return ONLY the keywords separated by spaces.

Question: {question}"""
)

STANDALONE_PROMPT = ChatPromptTemplate.from_template(
    """Given the chat history and the latest question, rewrite the latest question
as a single standalone question that can be understood without the history.
If it is already standalone, return it unchanged. Return ONLY the question.

Chat history:
{history}

Latest question: {question}

Standalone question:"""
)


# ------------------------------------------------------------------ helpers
class _Tracker:
    """Counts LLM calls and records a human-readable trace."""

    def __init__(self, on_event: Optional[Callable[[str], None]] = None):
        self.calls = 0
        self.trace = []
        self.on_event = on_event

    def log(self, step, detail=""):
        self.trace.append({"step": step, "detail": detail})
        if self.on_event:
            self.on_event(f"**{step}** {detail}".strip())

    def ask(self, prompt, llm, **variables):
        self.calls += 1
        return (prompt | llm).invoke(variables).content.strip()


def standalone_question(history: str, question: str) -> str:
    """Rewrite a follow-up question into a standalone one (used by the app)."""
    if not history.strip():
        return question
    try:
        out = (STANDALONE_PROMPT | rewriter_llm).invoke(
            {"history": history, "question": question}
        ).content.strip()
        return out or question
    except Exception:
        return question


def page_of(doc) -> int:
    return doc.metadata.get("page", 0) + 1


def _chunk_label(doc) -> str:
    return f"{doc.metadata.get('source')} (page {page_of(doc)})"


def _assess(tr, cfg, question, new_chunks):
    """Decide which newly retrieved chunks are relevant."""
    if not cfg.use_checker:
        # Baseline behaviour: a plain distance cut-off.
        for c in new_chunks:
            c["relevant"] = c["distance"] <= cfg.max_distance
        return

    for c in new_chunks:
        if c["distance"] > cfg.skip_distance:      # too far: skip the LLM call
            c["relevant"] = False
            continue
        verdict = tr.ask(
            GRADE_PROMPT, grader_llm,
            question=question, passage=c["doc"].page_content[:1500],
        ).lower()
        c["relevant"] = verdict.startswith("yes")
    kept = sum(1 for c in new_chunks if c["relevant"])
    tr.log("Retrieval checker", f"{kept} of {len(new_chunks)} new chunk(s) judged relevant")


def _reformulate(tr, question, tried, attempt):
    try:
        if attempt == 1:
            q = tr.ask(REWRITE_PROMPT, rewriter_llm, question=question, tried="; ".join(tried))
        else:
            q = tr.ask(KEYWORD_PROMPT, rewriter_llm, question=question)
        q = q.strip().strip('"').split("\n")[0].strip()
        return q or question
    except Exception:
        return question


_CODE_RE = re.compile(r"\b[A-Z]{2,4}\s?\d{3,4}(?:\.\d)?\b")
_NUM_RE = re.compile(r"\b\d{2,}(?:\.\d+)?%?|\b\d+\.\d+%?")


def ungrounded_tokens(answer: str, context: str):
    """Deterministic check: course codes and numbers in the answer must appear in the context."""
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", "", answer)   # drop list numbering
    ctx = re.sub(r"\s+", "", context).lower()
    tokens = set(_CODE_RE.findall(cleaned)) | set(_NUM_RE.findall(cleaned))
    return sorted(t for t in tokens if re.sub(r"\s+", "", t).lower() not in ctx)


def _verify(tr, context, answer):
    out = tr.ask(VERIFY_PROMPT, verifier_llm, context=context, answer=answer)
    m = re.match(r"\W*(UNSUPPORTED|PARTIAL|SUPPORTED)", out.upper())
    verdict = m.group(1) if m else "PARTIAL"      # unparseable output is not trusted
    issues = out.split("\n", 1)[1].strip() if "\n" in out else ""
    return verdict, issues


def _is_abstention(answer: str) -> bool:
    return "could not find" in answer.lower()[:100]


# ------------------------------------------------------------------ pipeline
def run(question, vectorstore, cfg: Optional[Config] = None, flt=None,
        on_event: Optional[Callable[[str], None]] = None) -> Result:
    cfg = cfg or Config()
    tr = _Tracker(on_event)
    t0 = time.time()
    queries = [question]
    seen = {}
    attempt = 0
    relevant = []

    def finish(answer, abstained, reason, verdict="SKIPPED", context=""):
        pairs = sorted({(c["doc"].metadata.get("source"), page_of(c["doc"])) for c in relevant})
        return Result(
            answer=answer, abstained=abstained, reason=reason, verdict=verdict,
            sources=[] if abstained else [{"file": f, "page": p} for f, p in pairs],
            context=context, trace=tr.trace, queries=queries, attempts=attempt,
            llm_calls=tr.calls, latency=time.time() - t0,
        )

    # ---- 1. retrieve, check, retry -------------------------------------
    while True:
        query = queries[-1]
        k = cfg.top_k if attempt == 0 else cfg.retry_top_k
        tr.log("Search", f'"{query}" (top {k})')
        results = vectorstore.similarity_search_with_score(query, k=k, filter=flt)

        new_chunks = []
        for doc, dist in results:
            key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content[:80])
            if key in seen:
                seen[key]["distance"] = min(seen[key]["distance"], dist)
            else:
                seen[key] = {"doc": doc, "distance": dist, "relevant": None}
                new_chunks.append(seen[key])

        _assess(tr, cfg, question, new_chunks)
        relevant = sorted(
            (c for c in seen.values() if c["relevant"]), key=lambda c: c["distance"]
        )[: cfg.top_k]

        if len(relevant) >= cfg.min_relevant:
            break
        if not cfg.use_retry or attempt >= cfg.max_retries:
            break

        new_query = _reformulate(tr, question, queries, attempt + 1)
        if new_query in queries:
            tr.log("Retry", "no new query could be produced, stopping")
            break
        attempt += 1
        queries.append(new_query)
        tr.log("Retry", f"attempt {attempt} with a reformulated query")

    if len(relevant) < cfg.min_relevant:
        tr.log("Abstain", "no relevant evidence found")
        return finish(NOT_FOUND, True, "no_relevant_evidence")

    context = "\n\n".join(f"[{_chunk_label(c['doc'])}]\n{c['doc'].page_content}" for c in relevant)

    # ---- 2. generate ----------------------------------------------------
    tr.log("Generate", f"answering from {len(relevant)} chunk(s)")
    answer = tr.ask(GENERATE_PROMPT, generator_llm,
                    rules=BASE_RULES, context=context, question=question)
    if _is_abstention(answer):
        tr.log("Abstain", "the model reported the answer is not in the context")
        return finish(NOT_FOUND, True, "model_abstained", context=context)

    if not cfg.use_verifier:
        return finish(answer, False, "", context=context)

    # ---- 3. verify, regenerate once, otherwise abstain -------------------
    regenerated = False
    while True:
        verdict, issues = _verify(tr, context, answer)
        missing = ungrounded_tokens(answer, context)
        tr.log("Evidence verifier",
               f"{verdict}" + (f"; not in context: {', '.join(missing)}" if missing else ""))
        if verdict == "SUPPORTED" and not missing:
            return finish(answer, False, "", verdict=verdict, context=context)

        if not regenerated:
            regenerated = True
            problems = issues if issues and issues.lower() != "none" else "some claims were not supported"
            if missing:
                problems += f" (not found in context: {', '.join(missing)})"
            tr.log("Regenerate", "rewriting the answer with stricter rules")
            answer = tr.ask(GENERATE_PROMPT, generator_llm,
                            rules=BASE_RULES + STRICT_RULES.format(issues=problems),
                            context=context, question=question)
            if _is_abstention(answer):
                return finish(NOT_FOUND, True, "model_abstained", context=context)
            continue

        if cfg.on_verify_fail == "warn":
            tr.log("Verification failed", "returning the answer with a warning")
            return finish(answer, False, "failed_verification", verdict=verdict, context=context)
        tr.log("Abstain", "the answer could not be verified against the documents")
        return finish(NOT_FOUND, True, "failed_verification", verdict=verdict, context=context)