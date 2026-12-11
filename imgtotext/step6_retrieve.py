"""Step 6: hybrid search. BM25 and dense search merged with Reciprocal Rank Fusion."""
import re

from rank_bm25 import BM25Okapi

import config
from step4_5_index import embed

STOPWORDS = set("""a am an and any are as at be been but by can do does for from get has have how i if in is it
its me my of on or should so that the their them there they this to was what when where which who why will
with you your""".split())


def tokenize(text):
    """Lowercase words without stopwords or plural endings.

    Codes such as m-12 and times such as 11:30 stay whole. "am" is a stopword because "I am"
    would otherwise match every time such as "7:30 am".
    """
    words = re.findall(r"[a-z0-9]+(?:[-:,.][a-z0-9]+)*", text.lower())
    return [re.sub(r"(?<=[a-z]{2}[a-rt-z])s$", "", w) for w in words if w not in STOPWORDS]


class Retriever:
    def __init__(self, store):
        self.store = store
        data = store.get(include=["documents", "metadatas"])
        self.chunks = {i: {"id": i, "text": t, "page": m["page"]}
                       for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])}
        self.ids = sorted(self.chunks)
        self.bm25 = BM25Okapi([tokenize(self.chunks[i]["text"]) for i in self.ids])

    def dense(self, question, k):
        result = self.store.query(query_embeddings=embed([question]).tolist(),
                                  n_results=min(k, len(self.ids)), include=["distances"])
        return [(i, 1 - d) for i, d in zip(result["ids"][0], result["distances"][0])]

    def keyword(self, question, k):
        scores = zip(self.ids, self.bm25.get_scores(tokenize(question)))
        return sorted(((i, s) for i, s in scores if s > 0), key=lambda x: -x[1])[:k]

    def naive_search(self, question, k=config.TOP_K):
        """Baseline: plain top-k dense search."""
        hits = self.dense(question, k)
        return [dict(self.chunks[i], dense_rank=r, bm25_rank=None, rrf=None)
                for r, (i, _) in enumerate(hits, 1)], hits[0][1]

    def hybrid_search(self, question, k=config.TOP_K):
        """Return the top-k chunks and the best cosine similarity, which is used for refusing."""
        hits = self.dense(question, config.CANDIDATES)
        dense = {i: r for r, (i, _) in enumerate(hits, 1)}
        bm25 = {i: r for r, (i, _) in enumerate(self.keyword(question, config.CANDIDATES), 1)}
        rrf = {i: sum(1 / (config.RRF_K + ranks[i]) for ranks in (dense, bm25) if i in ranks)
               for i in dense | bm25}
        best = sorted(rrf, key=lambda i: (-rrf[i], dense.get(i, 999)))[:k]
        return [dict(self.chunks[i], dense_rank=dense.get(i), bm25_rank=bm25.get(i), rrf=rrf[i])
                for i in best], hits[0][1]
