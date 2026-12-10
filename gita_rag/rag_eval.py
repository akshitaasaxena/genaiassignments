

from load import load_pdf
from embedding import built_vector_store
from retriver import retrieve
from split import split_text
from ask import ask

import time
import re


pdf_path = "sample pdf/bhagavad-gita-as-it-is.pdf"


# GOLDEN DATASET
golden_set = [
    {
        "question": "What are the two classes of men who try to realize the self?",
        "ground_truth": (
            "There are two classes of men who try to realize the self: some "
            "are inclined to understand it by empirical, philosophical "
            "speculation (jnana-yoga or sankhya-yoga), and others by "
            "devotional service (karma-yoga or buddhi-yoga)."
        ),
        "expected_chunk": (
            "I have already explained that there are two classes of men who "
            "try to realize the self. Some are inclined to understand it by "
            "empirical, philosophical speculation, and others by devotional service."
        )
    },

    {
        "question": "What happens to whoever quits their body remembering Krishna alone?",
        "ground_truth": (
            "Whoever, at the end of his life, quits his body remembering "
            "the Lord alone at once attains His transcendental nature."
        ),
        "expected_chunk": (
            "And whoever, at the end of his life, quits his body, remembering "
            "Me alone, at once attains My nature. Of this there is no doubt."
        )
    },

    {
        "question": "Why are heroes like Jayadratha, Krtavarma, and Salya mentioned?",
        "ground_truth": (
            "They are heroes prepared to lay down their lives for "
            "Duryodhana's sake, well equipped with weapons and experienced "
            "in military science, who would die in the Battle of Kuruksetra."
        ),
        "expected_chunk": (
            "There are many other heroes who are prepared to lay down their "
            "lives for my sake. All of them are well equipped with different "
            "kinds of weapons, and all are experienced in military science."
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