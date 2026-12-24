import random

import numpy as np
import pytest

from tradedoc.classification.model import EVAL_TRANSFORM, build_model, to_pil
from tradedoc.dataset.degrade import degrade
from tradedoc.dataset.generator import make_transaction
from tradedoc.extraction import normalize as n
from tradedoc.extraction.extractor import extract
from tradedoc.ocr.engine import OCRResult, Segment, Word, group_lines, run_ocr
from tradedoc.ocr.preprocess import STRATEGIES, preprocess

from conftest import needs_model

PAGE = np.full((300, 400, 3), 255, np.uint8)


def segment(text, top=10, left=10, line=0, confidence=0.95):
    return Segment(text, left, top, left + 8 * len(text), 20, confidence, 1, line)


@pytest.mark.parametrize("bad", [None, np.zeros((5, 5), np.uint8), np.zeros((64, 64, 3, 1), np.uint8)])
def test_classifier_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        to_pil(bad)


def test_model_output_shape():
    batch = EVAL_TRANSFORM(to_pil(PAGE)).unsqueeze(0)
    assert batch.shape == (1, 3, 224, 224)
    assert build_model().eval()(batch).shape == (1, 4)


@needs_model
def test_classifier_flags_low_confidence():
    from tradedoc.classification.inference import get_classifier
    result = get_classifier().predict(PAGE, threshold=1.01)
    assert result["needs_review"] and abs(sum(result["probabilities"].values()) - 1) < 1e-3


@pytest.mark.parametrize("strategy", list(STRATEGIES))
def test_preprocessing_returns_gray_uint8(strategy):
    out = preprocess(PAGE, strategy)
    assert out.ndim == 2 and out.dtype == np.uint8


def test_unknown_strategy():
    with pytest.raises(ValueError):
        preprocess(PAGE, "magic")


def test_degradation_is_reproducible_and_switchable():
    first, params = degrade(PAGE, 7)
    second, again = degrade(PAGE, 7)
    assert np.array_equal(first, second) and params == again
    untouched, only_seed = degrade(PAGE, 7, {})
    assert np.array_equal(untouched, PAGE) and only_seed == {"seed": 7}


def test_generator_is_reproducible():
    assert make_transaction(1, random.Random(5)) == make_transaction(1, random.Random(5))


def test_blank_page_gives_empty_ocr():
    result = run_ocr([PAGE])
    assert result.is_empty and result.confidence == 0 and result.pages[0]["page"] == 1


def test_slightly_skewed_line_stays_together():
    words = [Word(str(i), i * 100, 50 + i * 6, 60, 20, 1.0) for i in range(5)]
    assert len(group_lines(words)) == 1


@pytest.mark.parametrize("text,expected", [("14 Mar 2026", "2026-03-14"), ("14/03/2026", "2026-03-14"),
                                           ("2026-03-14", "2026-03-14"), ("14-Mar-2026", "2026-03-14"),
                                           ("31/02/2026", None), ("soon", None)])
def test_parse_date(text, expected):
    assert n.parse_date(text) == expected


def test_money_quantity_weight_tolerance():
    assert n.parse_money("USD 12,500.00") == (12500.0, "USD")
    assert n.parse_money("USD 12 500")[0] is None
    assert n.parse_quantity("1,200 PCS") == (1200.0, "PCS")
    assert n.parse_weight_kg("1.5 MT") == 1500
    assert n.parse_weight_kg("1500") is None
    assert n.parse_tolerance("+/- 5 PCT") == 5 and n.parse_tolerance("NIL") == 0
    assert n.parse_tolerance("as agreed") is None
    assert n.normalize_name("Acme Private Limited.") == n.normalize_name("ACME Pvt Ltd")


def test_extraction_same_line_and_below():
    ocr = OCRResult(text="x", segments=[segment("Invoice No: INV-12345"), segment("Seller", top=60, line=1),
                                        segment("Acme Exports", top=92, line=2)])
    fields = extract("commercial_invoice", ocr)
    assert fields["invoice_number"].value == "INV-12345"
    assert fields["exporter"].value == "Acme Exports"
    assert fields["total_amount"].value is None and fields["total_amount"].status == "missing"


def test_extraction_never_invents_from_empty_ocr():
    assert all(f.value is None for f in extract("bill_of_lading", OCRResult()).values())
    with pytest.raises(ValueError):
        extract("receipt", OCRResult())


@pytest.mark.parametrize("template", ["T1", "T2", "T3", "T4"])
def test_clean_page_extraction_on_every_layout(template, tmp_path):
    """Regression: crisp boxed forms once lost values printed below their labels."""
    from tradedoc.dataset.render import pdf_to_images, render_pdf
    rng = random.Random(3)
    truth = make_transaction(1, rng, [])["documents"]["bill_of_lading"]
    render_pdf("bill_of_lading", truth, template, tmp_path / "bl.pdf", rng)
    fields = extract("bill_of_lading", run_ocr(pdf_to_images(tmp_path / "bl.pdf")))
    wrong = [k for k, f in fields.items() if truth.get(k) is not None and f.value != truth[k]]
    assert len(wrong) <= 1, wrong
