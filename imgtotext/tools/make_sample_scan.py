"""Create a stand-in scanned handbook: every page is one image, with no text layer.

The wording is made up for testing. Replace the PDF with your own scan if you have one.
Run:  python tools/make_sample_scan.py
"""
import io
import random
import textwrap
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "data" / "hostel_handbook_recreated.pdf"
HEADER = "GREENFIELD COLLEGE | Hostel Handbook 2026-27"
FOOTER = "For official use by hostel residents only"
EMERGENCY = "In any emergency, call the security desk on extension 100 at once."

PAGES = [
    ("Section 1: Rooms and Timings", [
        "Hostel gates close at 10:30 pm on weekdays and at 11:30 pm on Saturdays and Sundays. "
        "Students returning after closing time must sign the late-entry register at the security desk.",
        "Each room is shared by two students. Room changes are allowed only once per semester, "
        "through a request to the hostel warden.",
        "Guests may visit only in the common lounge, between 4 pm and 8 pm. "
        "Guests are not allowed inside student rooms at any time.",
        "A lost room key must be reported to the warden the same day. "
        "A replacement key costs Rs 250.",
        EMERGENCY,
    ]),
    ("Section 2: Mess and Fees", [
        "Breakfast is served from 7:30 am to 9:00 am, lunch from 12:30 pm to 2:00 pm, "
        "and dinner from 7:30 pm to 9:30 pm.",
        "The mess fee is Rs 3,600 per month and must be paid by the 5th of each month. "
        "Late payment attracts a fine of Rs 50 per day.",
        "A mess rebate is given to students who are away for five or more days in a row. "
        "The rebate form must be submitted to the mess office at least two days before leaving.",
        "The security deposit of Rs 5,000 is refunded within 30 days of vacating the room, "
        "after deducting the cost of any damage.",
        EMERGENCY,
    ]),
    ("Section 3: Rules and Safety", [
        "Electric kettles, heaters and induction cooktops are not allowed in rooms. "
        "They will be confiscated and a fine of Rs 1,000 will be charged.",
        "Quiet hours are from 11 pm to 6 am. Loud music during quiet hours leads to a written warning.",
        "Repairs to lights, fans and plumbing are requested through form M-12 at the maintenance "
        "office. Most repairs are completed within 48 hours.",
        "The medical room on the ground floor is open from 8 am to 8 pm. "
        "A nurse is on duty during these hours.",
        "Smoking and alcohol are banned everywhere in the hostel. "
        "A second offence leads to removal from the hostel.",
    ]),
]


def font(size):
    # DejaVu/Arial if present, otherwise Pillow's bundled scalable font.
    for name in ("Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def draw_page(number, title, paragraphs):
    img = Image.new("L", (1654, 2339), 250)  # A4 at 200 dpi
    d = ImageDraw.Draw(img)
    d.text((150, 110), HEADER, font=font(30), fill=40)
    d.text((150, 230), title, font=font(44), fill=20)
    y = 340
    for p in paragraphs:
        for line in textwrap.wrap(p, 78):
            d.text((150, y), line, font=font(34), fill=30)
            y += 50
        y += 45
    d.text((150, 2170), FOOTER, font=font(26), fill=60)
    d.text((1330, 2230), f"Page {number} of {len(PAGES)}", font=font(26), fill=60)
    return img


def scan_effect(img, seed):
    """Small tilt, blur and speckle so that OCR has real work to do."""
    rng = random.Random(seed)
    img = img.rotate(rng.uniform(-0.4, 0.4), fillcolor=250, resample=Image.Resampling.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    px = img.load()
    for _ in range(6000):
        px[rng.randrange(img.width), rng.randrange(img.height)] = rng.randint(90, 200)
    return img


def main():
    pdf = pymupdf.open()
    for i, (title, paragraphs) in enumerate(PAGES, 1):
        buf = io.BytesIO()
        scan_effect(draw_page(i, title, paragraphs), i).save(buf, "JPEG", quality=70)
        page = pdf.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=buf.getvalue())
    OUT.parent.mkdir(exist_ok=True)
    pdf.save(OUT)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
