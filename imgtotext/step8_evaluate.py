"""Step 8: run both pipelines on the golden test set and compute the five metrics."""
import csv
import re
import time

import config
from step6_retrieve import tokenize


def simple(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def is_relevant(chunk, row):
    """Right page, and at least 80% of the evidence words (so one OCR error does not matter)."""
    if chunk["page"] != int(row["page"]):
        return False
    words = simple(row["evidence"]).split()
    found = set(simple(chunk["text"]).split())
    return sum(w in found for w in words) >= 0.8 * len(words)


def reciprocal_rank(chunks, row):
    return next((1 / r for r, c in enumerate(chunks, 1) if is_relevant(c, row)), 0.0)


def correctness(answer, row):
    """Share of the key facts in the answer. Facts are split by ';', accepted spellings by '|'."""
    text = re.sub(r"\[page[^\]]*\]", "", answer).lower().replace("’", "'")
    facts = row["key_facts"].lower().split(";")
    def present(spelling):
        return re.search(r"(?<![a-z0-9])" + re.escape(spelling.strip()), text)
    return sum(any(present(s) for s in fact.split("|")) for fact in facts) / len(facts)


def faithfulness(answer, chunks):
    """Share of answer sentences supported by the chunks: every number and 60% of the words."""
    answer = re.sub(r"\[page[^\]]*\]", "", answer)
    context = set(tokenize(" ".join(c["text"] for c in chunks)))
    sentences = [tokenize(s) for s in re.split(r"(?<=[.!?])\s+", answer)]
    sentences = [s for s in sentences if len(s) > 1]  # skips a bare "Yes." or "No."
    if not sentences:
        return 1.0
    def supported(words):
        numbers_ok = all(w in context for w in words if any(ch.isdigit() for ch in w))
        return numbers_ok and sum(w in context for w in words) >= 0.6 * len(words)
    return sum(supported(s) for s in sentences) / len(sentences)


def load_golden(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate(name, search, answerer, golden):
    rows = []
    for row in golden:
        waited, start = answerer.waited, time.perf_counter()
        chunks, score = search(row["question"])
        answer, refused = answerer.answer(row["question"], chunks, score)
        seconds = time.perf_counter() - start - (answerer.waited - waited)
        result = {"pipeline": name, "id": row["id"], "question": row["question"],
                  "in_scope": row["in_scope"], "hit_at_3": "", "reciprocal_rank": "",
                  "correctness": "", "faithfulness": "", "refused": "yes" if refused else "no",
                  "top_score": round(score, 3), "seconds": round(seconds, 2),
                  "sources": " ".join(c["id"] for c in chunks), "answer": answer}
        if row["in_scope"] == "yes":
            rr = reciprocal_rank(chunks, row)
            # A wrongly refused question has no correct answer, so it scores 0 for correctness.
            # It also makes no claims, so faithfulness is left blank and not averaged.
            result.update(hit_at_3=int(rr > 0), reciprocal_rank=round(rr, 2),
                          correctness=0.0 if refused else round(correctness(answer, row), 2),
                          faithfulness="" if refused else round(faithfulness(answer, chunks), 2))
        rows.append(result)
    return rows


def mean(values):
    values = [v for v in values if v != ""]
    return sum(values) / len(values) if values else 0.0


def summarize(rows):
    inside = [r for r in rows if r["in_scope"] == "yes"]
    outside = [r for r in rows if r["in_scope"] == "no"]
    return {"hit": mean([r["hit_at_3"] for r in inside]), "mrr": mean([r["reciprocal_rank"] for r in inside]),
            "correct": mean([r["correctness"] for r in inside]),
            "faithful": mean([r["faithfulness"] for r in inside]),
            "refused": sum(r["refused"] == "yes" for r in outside), "out_total": len(outside),
            "wrong_refusals": sum(r["refused"] == "yes" for r in inside),
            "seconds": mean([r["seconds"] for r in rows])}


def save_results(rows):
    with open(config.RESULTS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
