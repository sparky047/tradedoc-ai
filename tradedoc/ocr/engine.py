"""Tesseract wrapper that keeps word positions and confidences, grouped into lines and segments."""
from dataclasses import asdict, dataclass, field

import numpy as np
import pytesseract

from tradedoc import config
from tradedoc.ocr.preprocess import preprocess

pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd()
PSM = 3  # Tesseract page segmentation mode, chosen on the validation split


@dataclass
class Word:
    text: str
    left: float
    top: float
    width: float
    height: float
    confidence: float

    @property
    def middle(self) -> float:
        return self.top + self.height / 2


@dataclass
class Segment:
    """Words that sit close together on one line, such as one table cell."""
    text: str
    left: float
    top: float
    right: float
    height: float
    confidence: float
    page: int
    line: int


@dataclass
class OCRResult:
    text: str = ""
    confidence: float = 0.0
    segments: list[Segment] = field(default_factory=list)
    pages: list[dict] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    def to_dict(self) -> dict:
        return asdict(self)


def group_lines(words: list[Word]) -> list[list[Word]]:
    """Chain words left to right so that slightly rotated lines stay together."""
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: w.left):
        best, best_gap = None, None
        for line in lines:
            gap = abs(line[-1].middle - word.middle)
            if gap < 0.6 * max(line[-1].height, word.height) and (best_gap is None or gap < best_gap):
                best, best_gap = line, gap
        if best is None:
            lines.append([word])
        else:
            best.append(word)
    return sorted(lines, key=lambda line: line[0].middle)


def split_segments(line: list[Word], page: int, number: int) -> list[Segment]:
    height = float(np.median([w.height for w in line]))
    groups = [[line[0]]]
    for word in line[1:]:
        previous = groups[-1][-1]
        if word.left - (previous.left + previous.width) > 1.8 * height:
            groups.append([])
        groups[-1].append(word)
    return [Segment(" ".join(w.text for w in g), g[0].left, min(w.top for w in g), g[-1].left + g[-1].width,
                    height, float(np.mean([w.confidence for w in g])), page, number) for g in groups]


def read_words(image: np.ndarray, psm: int = PSM) -> list[Word]:
    data = pytesseract.image_to_data(image, config=f"--oem 1 --psm {psm}", output_type=pytesseract.Output.DICT,
                                     timeout=60)
    words = []
    for i, text in enumerate(data["text"]):
        confidence = float(data["conf"][i])
        cleaned = text.strip().strip("|[]")
        if cleaned and confidence >= 0:
            words.append(Word(cleaned, data["left"][i], data["top"][i], data["width"][i],
                              data["height"][i], confidence / 100))
    return words


def run_ocr(images: list[np.ndarray], strategy: str = config.PREPROCESS_STRATEGY, psm: int = PSM) -> OCRResult:
    """OCR one or more pages. An unreadable page yields empty text, not an exception."""
    result, texts, confidences = OCRResult(), [], []
    for page, image in enumerate(images, start=1):
        words = read_words(preprocess(image, strategy), psm)
        lines = group_lines(words)
        for number, line in enumerate(lines):
            result.segments.extend(split_segments(line, page, number))
        page_text = "\n".join(" ".join(w.text for w in line) for line in lines)
        page_confidence = float(np.mean([w.confidence for w in words])) if words else 0.0
        result.pages.append({"page": page, "text": page_text, "confidence": round(page_confidence, 3)})
        texts.append(page_text)
        confidences.extend(w.confidence for w in words)
    result.text = "\n".join(texts).strip()
    result.confidence = round(float(np.mean(confidences)), 3) if confidences else 0.0
    return result
