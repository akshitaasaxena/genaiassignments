"""RAG over scanned documents.

python main.py                  run steps 0-8 from a fresh start
python main.py --ask            ask your own questions on the saved index
python main.py --doc FILE --golden CSV   use another scanned PDF, page image, or folder of page images
python main.py --no-llm         return the best passage instead of calling Gemini
"""
import argparse
import platform
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pytesseract

import config
from step1_load import load_document
from step2_clean import clean_pages
from step3_chunk import chunk_pages
from step4_5_index import build_store, embed, model, open_store
from step6_retrieve import Retriever
from step7_answer import Answerer
from step8_evaluate import evaluate, load_golden, save_results, summarize


class Tee:
    """Write to the terminal and to terminal_output.txt at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def heading(text):
    print(f"\n========== {text} ==========")


def table(header, rows):
    rows = [[str(c) for c in r] for r in [header, *rows]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for r in rows:
        print(" | ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


def show_answer(label, question, retriever, answerer, n):
    chunks, score = retriever.hybrid_search(question)
    answer, refused = answerer.answer(question, chunks, score)
    print(f"{label}: {question}")
    print(f"A{n}: {answer}")
    print("Sources:", ", ".join(c["id"] for c in chunks))
    reason = f"; {answerer.reason}" if refused else ""
    print(f"Refused: {'YES' if refused else 'NO'} (top score {score:.2f}, threshold {answerer.threshold}{reason})")
    print("-" * 10)


def run(doc, golden_path, answerer):
    started = time.perf_counter()
    print("========== STEP 0: RUN INFO ==========")
    libraries = ["pymupdf", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25"]
    print("Student / team :", config.STUDENT)
    print("Document       :", doc.name)
    print("Python version :", platform.python_version())
    print("Libraries      :", ", ".join(f"{n}=={version(n)}" for n in libraries))
    print("OCR engine     : Tesseract", pytesseract.get_tesseract_version())
    print("LLM used       :", answerer.name)
    print("Run started    :", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    heading("STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)")
    pages = load_document(doc)
    print("File:", doc.name)
    print("Pages loaded:", len(pages))
    table(["Page", "Text layer chars", "Images", "OCR chars", "Method"],
          [[p["page"], p["layer_chars"], p["images"], p["ocr_chars"], p["method"]] for p in pages])
    before = sum(len(p["text"]) for p in pages)
    print("Total characters:", before)

    heading("STEP 2: CLEAN")
    cleaned, counts = clean_pages(pages)
    print("Characters before cleaning:", before)
    print("Characters after cleaning :", sum(len(p["text"]) for p in cleaned))
    table(["Method", "Count"], counts.items())
    print("--- Sample BEFORE (page 1, first 300 characters) ---")
    print(pages[0]["text"][:300])
    print("--- Sample AFTER (page 1, first 300 characters) ---")
    print(cleaned[0]["text"][:300])

    heading("STEP 3: CHUNK (SEMANTIC)")
    model()
    chunks = chunk_pages(cleaned, embed)
    if not chunks:
        raise SystemExit("No text was found in the document, so there is nothing to index.")
    lengths = [len(c["text"]) for c in chunks]
    print("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    print(f"Parameters: model={config.EMBED_MODEL.split('/')[-1]}, "
          f"similarity_threshold={config.SIMILARITY_THRESHOLD}, min_chars={config.MIN_CHARS}, "
          f"max_chars={config.MAX_CHARS}, never across pages")
    print("Number of chunks:", len(chunks))
    print(f"Chunk length (characters): min {min(lengths)} | avg {sum(lengths) // len(lengths)} | max {max(lengths)}")
    for n, c in enumerate(chunks[:2], 1):
        print(f"--- Sample chunk {n} ---")
        print(f"id: {c['id']} | metadata: page {c['page']}")
        print(c["text"])

    heading("STEP 4: EMBED")
    t = time.perf_counter()
    vectors = embed([c["text"] for c in chunks])
    print(f"Model: {config.EMBED_MODEL} (SBERT)")
    print("Embedding dimension:", vectors.shape[1])
    print("Vectors created:", len(vectors))
    print(f"Time taken: {time.perf_counter() - t:.2f} s")

    heading("STEP 5: VECTOR STORE")
    store = build_store(chunks, vectors)
    print("Store: ChromaDB")
    print("Collection / index name:", store.name)
    print("Vectors stored:", store.count())
    print("Distance metric: cosine")

    retriever = Retriever(store)
    heading("STEP 6: RETRIEVE (HYBRID SEARCH)")
    print("Question:", config.RETRIEVAL_DEMO)
    found, _ = retriever.hybrid_search(config.RETRIEVAL_DEMO)
    table(["Rank", "Chunk id", "Page", "Dense rank", "BM25 rank", "RRF score"],
          [[r, c["id"], c["page"], c["dense_rank"] or "-", c["bm25_rank"] or "-", f"{c['rrf']:.4f}"]
           for r, c in enumerate(found, 1)])

    heading("STEP 7: ANSWERS")
    for n, (question, in_scope) in enumerate(config.DEMO_QUESTIONS, 1):
        show_answer(f"Q{n}" + ("" if in_scope else " (out of scope)"), question, retriever, answerer, n)

    heading(f"STEP 8: EVALUATION (K = {config.TOP_K})")
    if golden_path is None:
        print("Skipped: golden_test_set.csv belongs to another document. Pass --golden FILE for this one.")
        heading(f"RUN COMPLETE: {time.perf_counter() - started:.1f} s")
        return
    golden = load_golden(golden_path)
    pipelines = [("Naive RAG", retriever.naive_search), ("Required (Hybrid)", retriever.hybrid_search)]
    results, summaries = [], []
    for name, search in pipelines:
        rows = evaluate(name, search, answerer, golden)
        results += rows
        summaries.append((name, summarize(rows)))
        def cell(value, places=2):
            return "-" if value == "" else f"{value:.{places}f}"
        print("Pipeline:", name)
        table(["ID", "Hit@3", "RR", "Correctness", "Faithfulness", "Refused"],
              [[r["id"], cell(r["hit_at_3"], 0), cell(r["reciprocal_rank"]), cell(r["correctness"]),
                cell(r["faithfulness"]), r["refused"]] for r in rows])
        print()
    print("---------- SUMMARY ----------")
    table(["Pipeline", "Hit@3", "MRR", "Correctness", "Faithfulness", "Refusal rate"],
          [[n, f"{s['hit']:.2f}", f"{s['mrr']:.2f}", f"{s['correct']:.2f}", f"{s['faithful']:.2f}",
            f"{s['refused'] / max(1, s['out_total']):.2f} ({s['refused']} of {s['out_total']})"]
           for n, s in summaries])
    naive, required = summaries[0][1], summaries[1][1]
    print(f"Wrongly refused in-scope questions: Naive {naive['wrong_refusals']} | Required {required['wrong_refusals']}")
    print(f"Average time per question: Naive {naive['seconds']:.2f} s | Required {required['seconds']:.2f} s")
    save_results(results)
    print("Saved per-question results to", config.RESULTS.name)
    heading(f"RUN COMPLETE: {time.perf_counter() - started:.1f} s")


def ask_loop(answerer):
    retriever = Retriever(open_store())
    print("Ask a question about the document. Type exit to stop.")
    n = 0
    while True:
        try:
            question = input("question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() == "exit":
            break
        if question:
            n += 1
            show_answer(f"Q{n}", question, retriever, answerer, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ask", action="store_true", help="ask your own questions on the saved index")
    parser.add_argument("--doc", type=Path, default=config.DOCUMENT, help="scanned PDF, image or folder")
    parser.add_argument("--golden", type=Path, help="golden test set for the document")
    parser.add_argument("--no-llm", action="store_true", help="return the best passage as the answer")
    args = parser.parse_args()
    answerer = Answerer(use_llm=not args.no_llm)
    if args.ask:
        ask_loop(answerer)
        return
    golden = args.golden or (config.GOLDEN_SET if args.doc == config.DOCUMENT else None)
    with open(config.TERMINAL_LOG, "w", encoding="utf-8") as log:
        terminal = sys.stdout
        sys.stdout = Tee(terminal, log)
        try:
            run(args.doc, golden, answerer)
        finally:
            sys.stdout = terminal


if __name__ == "__main__":
    main()
