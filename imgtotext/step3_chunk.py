"""Step 3: semantic chunking. Start a new chunk where neighbouring sentences stop being similar."""
import re

import config


def split_sentences(text):
    sentences = []
    for paragraph in text.split("\n\n"):
        sentences += re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", paragraph)
    return [s.strip() for s in sentences if s.strip()]


def is_heading(sentence):
    return len(sentence) < 80 and sentence[-1] not in ".!?"


def group_sentences(sentences, vectors):
    groups = [[sentences[0]]]
    for i in range(1, len(sentences)):
        current = " ".join(groups[-1])
        similarity = float(vectors[i - 1] @ vectors[i])
        too_long = len(current) + 1 + len(sentences[i]) > config.MAX_CHARS
        topic_changed = similarity < config.SIMILARITY_THRESHOLD and len(current) >= config.MIN_CHARS
        # A heading always stays with the sentence that follows it.
        if too_long or (topic_changed and not is_heading(sentences[i - 1])):
            groups.append([])
        groups[-1].append(sentences[i])
    texts = [" ".join(g) for g in groups]
    # A short last piece joins the chunk before it when there is room.
    if len(texts) > 1 and len(texts[-1]) < config.MIN_CHARS \
            and len(texts[-2]) + 1 + len(texts[-1]) <= config.MAX_CHARS:
        texts[-2:] = [" ".join(texts[-2:])]
    return texts


def chunk_pages(pages, embed):
    """Chunks never cross a page, so every chunk has exactly one page to cite."""
    chunks = []
    for page in pages:
        sentences = split_sentences(page["text"])
        if not sentences:
            continue
        for text in group_sentences(sentences, embed(sentences)):
            chunks.append({"id": f"p{page['page']}_c{len(chunks):02d}", "page": page["page"], "text": text})
    return chunks
