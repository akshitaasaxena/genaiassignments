

from load import load_pdf
from embedding import built_vector_store
from retriver import retrieve
from split import split_text
from ask import ask

import time
import re


pdf_path = "sample pdf/07-Diameter.pdf"


# GOLDEN DATASET
golden_set = [
    {
        "question": "What is the purpose of document loading?",
        "ground_truth": (
            "Document loading extracts text from PDFs and "
            "spreadsheets. Extracting text cleanly is the first "
            "step in building RAG and NLP pipelines."
        ),
        "expected_chunk": (
            "This sample PDF provides structured text for testing "
            "document loaders and text splitters in Python. "
            "Extracting text cleanly from PDFs and spreadsheets "
            "is the first step in building RAG and NLP pipelines."
        )
    },

    {
        "question": (
            "What are the key topics covered in document "
            "loading and text splitting?"
        ),
        "ground_truth": (
            "Loading PDF documents page by page using PyPDF or "
            "LangChain loaders, reading Excel data using pandas "
            "or openpyxl, splitting long documents into "
            "overlapping chunks for embeddings, and preserving "
            "metadata such as source filename and page number."
        ),
        "expected_chunk": (
            "Loading PDF documents page by page using PyPDF or "
            "LangChain loaders. Reading tabular data from Excel "
            "files with pandas or openpyxl. Splitting long "
            "documents into overlapping chunks for embeddings. "
            "Preserving metadata such as source filename and page number."
        )
    },

    {
        "question": (
            "What is the example workflow for document loading "
            "and text splitting?"
        ),
        "ground_truth": (
            "First, load sample.pdf and sample.xlsx. Next, pass "
            "the extracted text into a recursive character text "
            "splitter with chunk size 500 and overlap 50. "
            "Finally, inspect the generated chunks to verify "
            "clean boundaries."
        ),
        "expected_chunk": (
            "First, load sample.pdf and sample.xlsx from the "
            "project directory. Next, pass the extracted text "
            "into a recursive character text splitter with a "
            "chunk size of 500 characters and an overlap of "
            "50 characters. Finally, inspect the generated "
            "chunks to verify clean boundaries."
        )
    }
]


# TEXT NORMALIZATION
def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


# CALCULATE WORD OVERLAP
def calculate_score(expected, actual):

    expected_words = set(normalize(expected).split())
    actual_words = set(normalize(actual).split())

    if not expected_words:
        return 0

    common_words = expected_words.intersection(actual_words)

    return len(common_words) / len(expected_words)


# MAIN PROGRAM
if __name__ == "__main__":

    print("\nLoading PDF...")

    text = load_pdf(pdf_path)

    print("\nSplitting PDF...")

    texts = split_text(text)

    print("Total chunks:", len(texts))

    print("\nBuilding Vector Store...")

    store = built_vector_store(texts)

    hits = []
    rrs = []
    groundness = []
    correctness = []
    times = []

    # EVALUATE GOLDEN DATASET
    for item in golden_set:

        question = item["question"]
        ref_answer = item["ground_truth"]
        ref_chunk = item["expected_chunk"]

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)

        start = time.time()

        # RETRIEVE RELEVANT CHUNKS
        chunks = retrieve(store, question)

        # Your retrieve function returns a string
        context = chunks

        print("\nRETRIEVED RELEVANT CHUNKS:")
        print(context)

        # GENERATE ANSWER
        answer = ask(question, context)

        elapsed = time.time() - start
        times.append(elapsed)

        print("\nGENERATED ANSWER:")
        print(answer)

        # RETRIEVAL EVALUATION
        chunk_score = calculate_score(ref_chunk, context)

        rank = 1 if chunk_score >= 0.50 else None

        hit = 1 if rank else 0

        reciprocal_rank = 1 / rank if rank else 0

        hits.append(hit)
        rrs.append(reciprocal_rank)

        # GROUNDNESS EVALUATION
        ground_score = calculate_score(ref_chunk, context)

        groundness.append(ground_score)

        # ANSWER CORRECTNESS
        correct_score = calculate_score(ref_answer, answer)

        correctness.append(correct_score)

        # PRINT RESULTS
        print("\nEVALUATION RESULTS:")

        print("Rank:", rank)
        print("Hit:", hit)
        print("RRS:", reciprocal_rank)
        print("Groundness:", round(ground_score, 2))
        print("Correctness:", round(correct_score, 2))
        print("Time:", round(elapsed, 2), "seconds")

    # FINAL EVALUATION
    total = len(golden_set)

    print("\n" + "=" * 60)
    print("FINAL RAG EVALUATION RESULTS")
    print("=" * 60)

    print("Total Questions:", total)

    print(
        "Hit Rate:",
        round(sum(hits) / total, 2)
    )

    print(
        "MRR:",
        round(sum(rrs) / total, 2)
    )

    print(
        "Average Groundness:",
        round(sum(groundness) / total, 2)
    )

    print(
        "Average Correctness:",
        round(sum(correctness) / total, 2)
    )

    print(
        "Average Response Time:",
        round(sum(times) / total, 2),
        "seconds"
    )

    print("\nRAG EVALUATION COMPLETED!")