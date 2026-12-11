"""Step 1: image to text with OCR, keeping the page number."""
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

import config

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def ocr(image):
    return pytesseract.image_to_string(image, lang=config.OCR_LANG)


def load_pdf(path):
    pages = []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, 1):
            layer = page.get_text()
            info = {"page": number, "layer_chars": len(layer.strip()), "images": len(page.get_images())}
            if info["layer_chars"] >= config.MIN_TEXT_LAYER_CHARS:
                info.update(text=layer, ocr_chars=0, method="Text layer")
            else:
                pix = page.get_pixmap(dpi=config.OCR_DPI, colorspace=pymupdf.csRGB, alpha=False)
                text = ocr(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
                info.update(text=text, ocr_chars=len(text),
                            method=f"OCR (Tesseract, {config.OCR_DPI} dpi)")
            pages.append(info)
    return pages


def load_images(paths):
    pages = []
    for number, path in enumerate(paths, 1):
        with Image.open(path) as image:
            text = ocr(image.convert("RGB"))
        pages.append({"page": number, "layer_chars": 0, "images": 1, "text": text,
                      "ocr_chars": len(text), "method": "OCR (Tesseract, page image)"})
    return pages


def load_document(path):
    """Accept a PDF, one page image, or a folder of page images in name order."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Document not found: {path}")
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_TYPES)
        if not files:
            raise SystemExit(f"No page images in {path}")
        return load_images(files)
    if path.suffix.lower() in IMAGE_TYPES:
        return load_images([path])
    return load_pdf(path)
