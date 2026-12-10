from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from load import load_pdf
from split import split_text
from embedding import built_vector_store
from retriver import retrieve

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


def ask(question, context):
    prompt = (
        "You are a wise, compassionate guide answering questions using the Bhagavad Gita context below. "
        "For factual questions about the text, answer directly and accurately from the context. "
        "For personal life problems or philosophical questions (even if the exact modern situation isn't named in the text), "
        "apply the relevant principles, verses, and teachings from the context to give thoughtful, practical, and comforting guidance.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )
    answer = llm.invoke(prompt)
    if isinstance(answer.content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in answer.content
        )
    return answer.content


if __name__ == "__main__":
    text = load_pdf("sample pdf/bhagavad-gita-as-it-is.pdf")
    texts = split_text(text)
    store = built_vector_store(texts)
    print("chat with your pdf : type exit.")

    while True:
        question = input("question: ")
        if question.lower() == "exit":
            break
        print(ask(question, retrieve(store, question, k=5)))