from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf

def split_txt(text, chunk_size=3000, chunk_overlap=300):
    """Split text into overlapping document chunks for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.create_documents([text])

if __name__ == "__main__":
    text = load_pdf("sample pdf/bhagavad-gita-as-it-is.pdf")

    chunks = split_txt(text)

    print(len(chunks))
    print(chunks[0].page_content)
