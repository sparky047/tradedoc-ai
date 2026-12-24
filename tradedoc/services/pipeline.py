"""The processing chain shared by the API and the evaluation: classify -> OCR -> extract."""
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from tradedoc import config
from tradedoc.classification.inference import get_classifier
from tradedoc.dataset.render import pdf_to_images
from tradedoc.extraction.extractor import ExtractedField, extract
from tradedoc.ocr.engine import OCRResult, run_ocr

TITLE_KEYWORDS = {"commercial_invoice": r"commercial\s+invoice", "letter_of_credit": r"letter\s+of\s+credit",
                  "bill_of_lading": r"bill\s+of\s+lading", "packing_list": r"packing\s+list"}


class InvalidDocument(ValueError):
    """The upload is not a readable PDF or image."""


@dataclass
class Analysis:
    predicted_category: str
    confidence: float
    category: str           # category actually used for extraction
    category_source: str    # model | title_rule | user
    review_reasons: list[str]
    ocr: OCRResult
    fields: dict[str, ExtractedField]


def load_images(path: Path | str) -> list[np.ndarray]:
    path = Path(path)
    if path.suffix.lower() not in config.ALLOWED_SUFFIXES:
        raise InvalidDocument(f"Unsupported file type: {path.suffix or 'none'}")
    try:
        if path.suffix.lower() == ".pdf":
            images = pdf_to_images(path)
        else:
            with Image.open(io.BytesIO(path.read_bytes())) as image:
                if image.width * image.height > config.MAX_PIXELS:
                    raise ValueError("Image is too large")
                images = [np.array(image.convert("RGB"))]
    except Exception as error:
        raise InvalidDocument(f"Could not read the document: {error}") from error
    if not images or min(images[0].shape[:2]) < 32:
        raise InvalidDocument("The document has no usable page")
    return images


def title_category(text: str) -> str | None:
    """The one category whose title appears near the top of the page, else None."""
    head = "\n".join(text.splitlines()[:8]).lower()
    found = [c for c, pattern in TITLE_KEYWORDS.items() if re.search(pattern, head)]
    return found[0] if len(found) == 1 else None


def analyze(images: list[np.ndarray], document_id: str = "", category: str | None = None,
            strategy: str = config.PREPROCESS_STRATEGY) -> Analysis:
    prediction = get_classifier().predict(images[0])
    ocr = run_ocr(images, strategy)
    used, source, reasons = prediction["category"], "model", []
    title = title_category(ocr.text)
    if category:
        if category not in config.CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        used, source = category, "user"
    else:
        if prediction["needs_review"]:
            reasons.append("Classification confidence is below the threshold.")
        if title is None:
            reasons.append("No supported document title was recognised on the page.")
        elif title != used:
            reasons.append(f"Page title indicates {title}, but the model predicted {used}.")
            used, source = title, "title_rule"
    if ocr.is_empty:
        reasons.append("OCR found no readable text.")
    fields = extract(used, ocr, document_id)
    # If neither a printed title nor the user confirms the category, the fields may have been read
    # with the wrong rules, so they must not drive an automatic discrepancy. The document-level
    # review flag above is kept either way.
    if source != "user" and title != used:
        for item in fields.values():
            if item.value is not None:
                item.confidence, item.status = min(item.confidence, 0.5), "review"
    return Analysis(prediction["category"], prediction["confidence"], used, source, reasons, ocr, fields)
