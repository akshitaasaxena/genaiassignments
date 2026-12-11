"""All settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STUDENT = "YOUR NAME (ROLL NO)"  # printed in step 0: change this before submitting
DOCUMENT = ROOT / "data" / "hostel_handbook_recreated.pdf"
GOLDEN_SET = ROOT / "golden_test_set.csv"
RESULTS = ROOT / "results.csv"
TERMINAL_LOG = ROOT / "terminal_output.txt"

# Step 1
OCR_DPI = 300
OCR_LANG = "eng"
MIN_TEXT_LAYER_CHARS = 50  # a page with less real text than this is sent to OCR

# Step 3
SIMILARITY_THRESHOLD = 0.3
MIN_CHARS = 120
MAX_CHARS = 700

# Steps 4 and 5
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "hostel_handbook"

# Step 6
TOP_K = 3
CANDIDATES = 10  # how many results each search passes to Reciprocal Rank Fusion
RRF_K = 60

# Step 7
LLM_MODEL = "gemini-3.5-flash-lite"
# Refuse straight away when the best cosine similarity is under the threshold. With the LLM this only
# catches unrelated questions, because the LLM also refuses when the context has no answer.
REFUSE_BELOW_WITH_LLM = 0.15
REFUSE_BELOW_NO_LLM = 0.3
REFUSAL = "I couldn't find this in the document."

RETRIEVAL_DEMO = "I am going home for a week. Can I get money back for meals?"
DEMO_QUESTIONS = [
    ("What time do the hostel gates close on a Saturday?", True),
    ("Can I keep an electric kettle in my room?", True),
    ("What is the placement record of the college?", False),
]
