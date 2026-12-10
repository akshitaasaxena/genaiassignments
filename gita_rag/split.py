from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf

def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=300
    )

    chunks = splitter.create_documents([text])
    return chunks


if __name__ == "__main__":
    chunks = split_text(
        load_pdf("sample pdf/bhagavad-gita-as-it-is.pdf")
    )

    print(len(chunks))
    if chunks:
        print(chunks[0].page_content)