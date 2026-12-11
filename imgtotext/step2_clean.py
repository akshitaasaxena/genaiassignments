"""Step 2: the five required cleaning methods. Each one counts what it changed."""
import re
import unicodedata
from difflib import SequenceMatcher

PAGE_NUMBER = re.compile(r"^\W*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\W*$", re.I)
REPLACEMENTS = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "­": "",
}


def normalize_text(text):
    """Unicode form, quotes and dashes, and words hyphenated across a line break."""
    count = 0
    for old, new in REPLACEMENTS.items():
        count += text.count(old)
        text = text.replace(old, new)
    fixed = unicodedata.normalize("NFKC", text)
    count += sum(1 for c in text if unicodedata.normalize("NFKC", c) != c)
    fixed, joined = re.subn(r"([a-z])-\n([a-z])", r"\1\2", fixed)
    return fixed, count + joined


def remove_page_numbers(lines):
    """Only at the page edges, so a number alone on a line in the body is kept."""
    drop = {i for i in edge_indexes(lines, 2) if PAGE_NUMBER.match(lines[i].strip())}
    return [line for i, line in enumerate(lines) if i not in drop], len(drop)


def edge_indexes(lines, depth):
    """Positions of the first and last few lines that are not blank."""
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return sorted(set(filled[:depth] + filled[-depth:]))


def similar(a, b):
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio() >= 0.85


def remove_headers_footers(pages):
    """Drop the first or last line of a page if it repeats on at least half of the pages.

    The match is fuzzy because of OCR errors. Only the outermost line is checked: looking deeper
    also removes real notices that are printed at the bottom of several pages.
    """
    edges = [[(i, lines[i]) for i in edge_indexes(lines, 1)] for lines in pages]
    needed = max(2, (len(pages) + 1) // 2)
    result, removed = [], 0
    for lines, own in zip(pages, edges):
        drop = {i for i, text in own
                if sum(any(similar(text, other) for _, other in page) for page in edges) >= needed}
        removed += len(drop)
        result.append([line for i, line in enumerate(lines) if i not in drop])
    return result, removed


def fix_whitespace(lines):
    """Collapse spaces, drop extra blank lines, and join wrapped lines into paragraphs."""
    text = "\n".join(lines)
    count = 0
    for pattern, new in ((r"[ \t]+", " "), (r" ?\n ?", "\n"), (r"\n{3,}", "\n\n")):
        count += sum(1 for m in re.finditer(pattern, text) if m.group() != new)
        text = re.sub(pattern, new, text)
    text = text.strip()
    text, joined = re.subn(r"(?<!\n)\n(?!\n)", " ", text)
    return text, count + joined


def remove_duplicates(texts):
    """Keep the first copy of a paragraph that appears again anywhere in the document."""
    seen, result, removed = set(), [], 0
    for text in texts:
        kept = []
        for paragraph in text.split("\n\n"):
            key = re.sub(r"\W+", " ", paragraph.lower()).strip()
            if key and key in seen:
                removed += 1
                continue
            seen.add(key)
            kept.append(paragraph)
        result.append("\n\n".join(kept))
    return result, removed


def clean_pages(pages):
    """Return cleaned pages, and the number of changes made by each method."""
    counts = dict.fromkeys(["Whitespace Removal", "Header and Footer Removal", "Page Number Removal",
                            "Duplicate Text Removal", "Text Normalization"], 0)
    all_lines = []
    for page in pages:
        text, n = normalize_text(page["text"])
        counts["Text Normalization"] += n
        lines, n = remove_page_numbers(text.splitlines())
        counts["Page Number Removal"] += n
        all_lines.append(lines)
    all_lines, counts["Header and Footer Removal"] = remove_headers_footers(all_lines)
    texts = []
    for lines in all_lines:
        text, n = fix_whitespace(lines)
        counts["Whitespace Removal"] += n
        texts.append(text)
    texts, counts["Duplicate Text Removal"] = remove_duplicates(texts)
    return [{"page": p["page"], "text": t} for p, t in zip(pages, texts)], counts
