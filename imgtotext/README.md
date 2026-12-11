# RAG over scanned documents (image to text)

Ask questions about a document whose text is inside images. The answer comes only from the document,
cites the page, and is refused when the document does not contain it.

## Run it

```bash
brew install tesseract            # Windows/Linux: install Tesseract 5 and put it on PATH
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GOOGLE_API_KEY=your-key" > .env
python main.py                    # steps 0-8, also saved to terminal_output.txt and results.csv
python main.py --ask              # ask your own questions on the saved index
```

`python main.py --no-llm` needs no key and returns the best passage as the answer.
It overwrites `terminal_output.txt` and `results.csv`, like any other full run.

To use another document: `python main.py --doc FILE --golden CSV`. `FILE` can be a scanned PDF, a page
image, or a folder of page images. Without `--golden`, step 8 is skipped.

## Pipeline

| Step | File | Method |
|---|---|---|
| 1 Load & extract | `step1_load.py` | Tesseract OCR at 300 dpi, page number kept |
| 2 Clean | `step2_clean.py` | Whitespace, header and footer, page number, duplicate text, normalization |
| 3 Chunk | `step3_chunk.py` | Semantic chunking: split where neighbouring sentences have similarity below 0.3 |
| 4 Embed | `step4_5_index.py` | SBERT `all-MiniLM-L6-v2`, 384 dimensions |
| 5 Vector store | `step4_5_index.py` | ChromaDB, cosine distance |
| 6 Retrieve | `step6_retrieve.py` | BM25 + dense search, merged with Reciprocal Rank Fusion (k = 60), top 3 |
| 7 Answer | `step7_answer.py` | Gemini (`gemini-3.5-flash-lite`): context only, page cited, refuses if not found |
| 8 Evaluate | `step8_evaluate.py` | Naive RAG and the required pipeline on `golden_test_set.csv` |

Settings are in `config.py`.

**Refusing** happens in two places. A question with a best cosine similarity below 0.15 and no BM25 match
is refused without calling the LLM. Otherwise the LLM refuses if the three chunks do not hold the answer.
With `--no-llm` there is only a similarity threshold, 0.3.

## Document

`data/hostel_handbook_recreated.pdf` is a made-up three-page handbook produced by
`tools/make_sample_scan.py`. Each page is one image with a slight tilt, blur and speckle, and no text layer.

## Results (K = 3)

10 questions the handbook answers and 4 it does not, from the run in `terminal_output.txt`:

| Pipeline | Hit@3 | MRR | Correctness | Faithfulness | Refusal rate |
|---|---|---|---|---|---|
| Naive RAG (dense top 3) | 0.90 | 0.73 | 0.90 | 1.00 | 4 of 4 |
| Required (hybrid) | 1.00 | 0.90 | 1.00 | 1.00 | 4 of 4 |

The difference comes from three questions. For "What does form M-12 do?" dense search misses the right
chunk and BM25 finds it by the form number. For the broken fan (Q6) and the deposit (Q8), BM25 moves the
right chunk higher.

### How the metrics are computed

- **Hit Rate @ 3**: a top-3 chunk is on the right page and holds at least 80% of the evidence words.
- **MRR**: average of 1 / rank of the first such chunk.
- **Answer Correctness**: share of the `key_facts` found in the answer. A wrongly refused question scores 0.
- **Faithfulness**: share of answer sentences whose numbers all appear in the retrieved chunks, along with
  at least 60% of their words. Refusals are left out.
- **Refusal Rate**: share of out-of-scope questions that were refused.

### Limits

- The document and test set are small, so one question changes a score by 0.10.
- The BM25 word rules and the refusal rule were corrected after looking at errors on this same test set,
  so the scores are likely a little better than on new questions.
- Correctness and Faithfulness compare words, not meaning. They can miss a correct paraphrase.
- Gemini's wording varies between runs. Correctness moved by up to 0.05 across repeated runs.
- The times include Gemini's response time and any wait for its rate limit, so they do not compare the
  speed of the two searches.
