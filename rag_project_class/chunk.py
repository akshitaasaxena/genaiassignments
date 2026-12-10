from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf

def split_txt(text, chunk_size=500, chunk_overlap=100):
    """Split text into overlapping document chunks for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.create_documents([text])

if __name__ == "__main__":
    text = load_pdf("sample pdf/07-Diameter.pdf")

    chunks = split_txt(text)

    print(len(chunks))
    print(chunks[0].page_content)
