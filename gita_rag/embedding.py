import hashlib
import os
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from load import load_pdf
from split import split_text

load_dotenv()


class LocalEmbeddings(Embeddings):
    def __init__(self):
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts):
        return [[float(x) for x in v] for v in self._ef(texts)]

    def embed_query(self, text):
        return [float(x) for x in self._ef([text])[0]]


def built_vector_store(chunks):
    embeddings = LocalEmbeddings()
    texts = [chunk.page_content for chunk in chunks]
    cache_hash = hashlib.sha256(("local-minilm\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    cache_path = f"vector_store_{cache_hash}.json"
    if os.path.exists(cache_path):
        return InMemoryVectorStore.load(cache_path, embeddings)

    vector_store = InMemoryVectorStore(embedding=embeddings)
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        vector_store.add_texts(texts[i : i + batch_size])
        print(f"Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks", flush=True)
    vector_store.dump(cache_path)
    return vector_store

if __name__ == "__main__":
    chunks = split_text(load_pdf("sample pdf/bhagavad-gita-as-it-is.pdf"))
    store = built_vector_store(chunks)
    print(store)