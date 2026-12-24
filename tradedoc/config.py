"""Central settings. Every path can be overridden with an environment variable."""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("TRADEDOC_DATA_DIR", ROOT / "data"))
STORAGE_DIR = Path(os.getenv("TRADEDOC_STORAGE_DIR", ROOT / "storage"))
MODEL_PATH = Path(os.getenv("TRADEDOC_MODEL_PATH", ROOT / "models" / "classifier.pt"))
PRETRAINED_PATH = ROOT / "models" / "pretrained" / "resnet18_imagenet.pth"
DB_URL = os.getenv("TRADEDOC_DB_URL", f"sqlite:///{(STORAGE_DIR / 'tradedoc.db').as_posix()}")
API_URL = os.getenv("TRADEDOC_API_URL", "http://127.0.0.1:8000")

CATEGORIES = ["commercial_invoice", "letter_of_credit", "bill_of_lading", "packing_list"]
CONFIDENCE_THRESHOLD = float(os.getenv("TRADEDOC_CONFIDENCE_THRESHOLD", "0.70"))
# Preprocessing strategy used by the application; chosen on the validation split.
PREPROCESS_STRATEGY = os.getenv("TRADEDOC_PREPROCESS", "standard")
DPI = 200
SEED = 42
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PAGES = 5
MAX_PIXELS = 25_000_000
ALLOWED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg"}


def tesseract_cmd() -> str:
    """Locate Tesseract: TESSERACT_CMD, then PATH, then the default Windows folder."""
    candidates = [os.getenv("TESSERACT_CMD"), shutil.which("tesseract"),
                  r"C:\Program Files\Tesseract-OCR\tesseract.exe"]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return "tesseract"
