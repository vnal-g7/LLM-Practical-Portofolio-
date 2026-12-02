"""
evaluate.py - compare baseline RAG with the corrective variants.

Usage:
    python evaluate.py                          # all configurations
    python evaluate.py --configs baseline,full  # selected configurations
    python evaluate.py --limit 10               # first 10 questions (quick test)

Input : eval_dataset.csv
Output: results_per_question.csv, results_summary.csv
"""
import argparse
import csv

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from crag import Config, run
from ingest import get_vectorstore

DATASET = "eval_dataset.csv"
# A separate, larger model is a fairer judge than the model being tested.
# Example: "llama3.1:8b". Using the same 3B model is circular, so say so in the report.
JUDGE_MODEL = "llama3.2:3b"

CONFIGS = {
    "baseline":      Config(use_checker=False, use_retry=False, use_verifier=False),
    "checker":       Config(use_checker=True,  use_retry=False, use_verifier=False),
    "checker+retry": Config(use_checker=True,  use_retry=True,  use_verifier=False),
    "verifier":      Config(use_checker=False, use_retry=False, use_verifier=True),
    "full":          Config(use_checker=True,  use_retry=True,  use_verifier=True),
}

judge = ChatOllama(model=JUDGE_MODEL, temperature=0, num_ctx=4096, num_predict=8)

CORRECT_PROMPT = ChatPromptTemplate.from_template(
    """Question: {question}
Reference answer: {reference}
Candidate answer: {answer}

Does the candidate answer agree with the reference answer on the key facts?
Reply with exactly one word: CORRECT or INCORRECT."""
)
SUPPORT_PROMPT = ChatPromptTemplate.from_template(
    """Context:
{context}

Answer: {answer}

Is every factual claim in the answer stated in the context?
Reply with exactly one word: SUPPORTED or UNSUPPORTED."""
)


def ask_judge(prompt, **kw):
    out = (prompt | judge).invoke(kw).content.strip().upper()
    return out


def rate(a, b):
    return round(a / b, 3) if b else ""


def gold_hit(row, sources):
    """True if any final evidence chunk comes from a gold page."""
    gold = {p.strip() for p in row["gold_page"].split(";") if p.strip()}
    if not gold:
        return ""
    return any(str(s["page"]) in gold and
               (not row["gold_file"] or row["gold_file"] in s["file"]) for s in sources)


def summarise(name, recs):
    ans = [r for r in recs if r["answerable"] == "yes"]
    una = [r for r in recs if r["answerable"] == "no"]
    answered = [r for r in recs if r["answered"]]
    ans_answered = [r for r in ans if r["answered"]]

    true_abstain = sum(1 for r in una if not r["answered"])
    false_abstain = sum(1 for r in ans if not r["answered"])
    all_abstain = sum(1 for r in recs if not r["answered"])
    decision_ok = true_abstain + len(ans_answered)

    prec = rate(true_abstain, all_abstain)
    rec = rate(true_abstain, len(una))
    f1 = round(2 * prec * rec / (prec + rec), 3) if prec and rec else ""

    correct = sum(1 for r in ans_answered if r["judge_correct"] == "yes")
    unsupported = sum(1 for r in answered if r["judge_supported"] == "no")
    hits = [r["retrieval_hit"] for r in ans if r["retrieval_hit"] != ""]

    n = len(recs)
    return {
        "config": name, "n": n, "answerable": len(ans), "unanswerable": len(una),
        "abstention_accuracy": rate(decision_ok, n),
        "abstain_precision": prec, "abstain_recall": rec, "abstain_f1": f1,
        "false_abstain_rate": rate(false_abstain, len(ans)),
        "answered_when_unanswerable": rate(len(una) - true_abstain, len(una)),
        "correct_of_answerable": rate(correct, len(ans)),
        "correct_when_answered": rate(correct, len(ans_answered)),
        "unsupported_answer_rate": rate(unsupported, len(answered)),
        "retrieval_hit_rate": rate(sum(1 for h in hits if h), len(hits)),
        "avg_latency_s": round(sum(r["latency_s"] for r in recs) / n, 2),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in recs) / n, 2),
        "avg_retries": round(sum(r["retries"] for r in recs) / n, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with open(DATASET, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    vs = get_vectorstore()
    per_q, summary = [], []

    for name in args.configs.split(","):
        cfg = CONFIGS[name.strip()]
        recs = []
        for i, row in enumerate(rows, 1):
            res = run(row["question"], vs, cfg)
            answered = not res.abstained
            rec = {
                "config": name, "id": row["id"], "question": row["question"],
                "answerable": row["answerable"].strip().lower(),
                "answered": answered, "abstain_reason": res.reason if res.abstained else "",
                "answer": res.answer.replace("\n", " "),
                "reference_answer": row["reference_answer"], "gold_page": row["gold_page"],
                "retrieval_hit": gold_hit(row, res.sources) if row["answerable"].strip().lower() == "yes" else "",
                "sources": "; ".join(f"{s['file']} p.{s['page']}" for s in res.sources),
                "verifier_verdict": res.verdict, "retries": res.attempts,
                "llm_calls": res.llm_calls, "latency_s": round(res.latency, 2),
                "judge_correct": "", "judge_supported": "",
                "human_correct": "", "human_supported": "",   # fill in by hand for a sample
            }
            if answered:
                if rec["answerable"] == "yes":
                    verdict = ask_judge(CORRECT_PROMPT, question=row["question"],
                                        reference=row["reference_answer"], answer=res.answer)
                    rec["judge_correct"] = "yes" if verdict.startswith("CORRECT") else "no"
                verdict = ask_judge(SUPPORT_PROMPT, context=res.context, answer=res.answer)
                rec["judge_supported"] = "yes" if verdict.startswith("SUPPORTED") else "no"
            recs.append(rec)
            print(f"[{name}] {i}/{len(rows)} {'answered' if answered else 'abstained'} "
                  f"({res.latency:.1f}s, {res.llm_calls} calls)")
        per_q.extend(recs)
        summary.append(summarise(name, recs))

    with open("results_per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_q[0].keys()))
        w.writeheader()
        w.writerows(per_q)
    with open("results_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("\n=== Summary ===")
    cols = ["config", "abstention_accuracy", "abstain_recall", "false_abstain_rate",
            "unsupported_answer_rate", "correct_of_answerable", "retrieval_hit_rate",
            "avg_latency_s", "avg_llm_calls"]
    print(" | ".join(cols))
    for s in summary:
        print(" | ".join(str(s[c]) for c in cols))
    print("\nSaved results_per_question.csv and results_summary.csv")


if __name__ == "__main__":
    main()