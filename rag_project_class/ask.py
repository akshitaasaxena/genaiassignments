from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from load import load_pdf
from split import split_text
from embedding import built_vector_store
from retriver import retrieve

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


def ask(question, context):
    prompt = f"Answer from the context.\n\nContext:\n{context}\n\nQuestion: {question}"
    answer = llm.invoke(prompt)
    return answer.content


if __name__ == "__main__":
    text = load_pdf("sample pdf/07-Diameter.pdf")
    texts = split_text(text)
    store = built_vector_store(texts)
    print("chat with your pdf : type exit.")

    while True:
        question = input("question: ")
        if question.lower() == "exit":
            break
        print(ask(question, retrieve(store, question)))