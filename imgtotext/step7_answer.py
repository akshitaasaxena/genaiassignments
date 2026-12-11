"""Step 7: answer only from the retrieved chunks, cite the page, refuse when it is not there."""
import os
import re
import time

from dotenv import load_dotenv

import config

load_dotenv(config.ROOT / ".env")

PROMPT = """You answer questions about a document, using only the context below.

Rules:
- Use only facts stated in the context. Do not add outside knowledge or advice.
- Answer in one to three short sentences, with the exact numbers, times and form names.
- End with the page the answer came from, written as [page N].
- If the context does not contain the answer, reply with exactly: {refusal}

Context:
{context}

Question: {question}
Answer:"""


class Answerer:
    """Uses Gemini. With use_llm=False the best passage is returned as the answer instead."""

    def __init__(self, use_llm=True):
        self.llm = None
        self.reason = ""
        self.threshold = config.REFUSE_BELOW_NO_LLM
        self.name = "none (best passage returned as the answer)"
        if use_llm:
            if not os.getenv("GOOGLE_API_KEY"):
                raise SystemExit("GOOGLE_API_KEY is missing from .env. Add it, or run with --no-llm.")
            from langchain_google_genai import ChatGoogleGenerativeAI
            self.llm = ChatGoogleGenerativeAI(model=config.LLM_MODEL)
            self.name = config.LLM_MODEL
            self.threshold = config.REFUSE_BELOW_WITH_LLM
        self.waited = 0.0  # seconds spent waiting on rate limits, left out of the timings

    def call_llm(self, prompt):
        for attempt in range(5):
            try:
                content = self.llm.invoke(prompt).content
                if isinstance(content, list):
                    content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
                return content.strip()
            except Exception as error:
                temporary = re.search(r"\b(429|500|503)\b|RESOURCE_EXHAUSTED|UNAVAILABLE", str(error))
                if not temporary or attempt == 4:
                    raise
                delay = 15 * (attempt + 1)
                self.waited += delay
                time.sleep(delay)

    def answer(self, question, chunks, top_score):
        """Return (answer, refused). The reason for a refusal is kept in self.reason."""
        # An exact keyword match (a form number, say) can be right even when the dense score is low,
        # so with the LLM a question that BM25 matched is passed on for the LLM to judge.
        keyword_match = self.llm is not None and any(c["bm25_rank"] for c in chunks)
        self.reason = "below threshold"
        if top_score < self.threshold and not keyword_match:
            return config.REFUSAL, True
        if self.llm is None:
            return f"{chunks[0]['text']} [page {chunks[0]['page']}]", False
        context = "\n\n".join(f"[page {c['page']}]\n{c['text']}" for c in chunks)
        text = self.call_llm(PROMPT.format(refusal=config.REFUSAL, context=context, question=question))
        if config.REFUSAL.lower().rstrip(".") in text.lower().replace("’", "'"):
            self.reason = "LLM found no answer in the context"
            return config.REFUSAL, True
        return text, False
