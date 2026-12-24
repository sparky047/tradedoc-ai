"""Deterministic cross-document checks. No model makes a verification decision here.

These are simplified portfolio-level consistency checks, not UCP 600 examination.
"""
import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

from tradedoc.extraction.extractor import ExtractedField
from tradedoc.extraction.normalize import normalize_name

MATCH, DISCREPANCY, REVIEW = "MATCH", "DISCREPANCY", "REQUIRES_REVIEW"
NOT_APPLICABLE, INSUFFICIENT = "NOT_APPLICABLE", "INSUFFICIENT_INFORMATION"
SEVERITY = [NOT_APPLICABLE, MATCH, INSUFFICIENT, REVIEW, DISCREPANCY]
CHECKS = ["currency", "amount", "quantity", "shipment_date", "goods", "party", "weight"]
LOW_CONFIDENCE = 0.6
INV, LC, BL, PL = "commercial_invoice", "letter_of_credit", "bill_of_lading", "packing_list"

Documents = dict[str, dict[str, ExtractedField]]


@dataclass
class CheckResult:
    check: str
    field: str
    documents: list[str]
    values: dict
    status: str
    explanation: str
    evidence: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _get(docs: Documents, category: str, name: str) -> ExtractedField | None:
    item = docs.get(category, {}).get(name)
    return None if item is None or item.value is None else item


def _result(check, name, pairs, status, explanation) -> CheckResult:
    """pairs: [(category, field_name, ExtractedField|None)]"""
    values = {f"{c}.{f}": (item.value if item else None) for c, f, item in pairs}
    evidence = {f"{c}.{f}": {"source_text": item.source_text, "confidence": item.confidence,
                             "document_id": item.document_id} for c, f, item in pairs if item}
    # A mismatch built on poorly read text is referred to a person instead of asserted.
    if status == DISCREPANCY and any(i and i.confidence < LOW_CONFIDENCE for _, _, i in pairs):
        status, explanation = REVIEW, f"Possible mismatch, but the text was read with low confidence. {explanation}"
    return CheckResult(check, name, sorted({c for c, _, _ in pairs}), values, status, explanation, evidence)


def _collect(docs, check, name, wanted):
    """Fetch fields; return (pairs, None) or (pairs, INSUFFICIENT result)."""
    pairs = [(c, f, _get(docs, c, f)) for c, f in wanted]
    missing = [f"{c}.{f}" for c, f, item in pairs if item is None]
    if missing:
        return pairs, _result(check, name, pairs, INSUFFICIENT, f"Not available: {', '.join(missing)}.")
    return pairs, None


def check_currency(docs: Documents) -> list[CheckResult]:
    pairs, problem = _collect(docs, "currency", "currency", [(INV, "currency"), (LC, "currency")])
    if problem:
        return [problem]
    a, b = pairs[0][2].value, pairs[1][2].value
    status = MATCH if a == b else DISCREPANCY
    return [_result("currency", "currency", pairs, status, f"Invoice currency {a}; credit currency {b}.")]


def check_amount(docs: Documents) -> list[CheckResult]:
    pairs, problem = _collect(docs, "amount", "amount", [(INV, "total_amount"), (LC, "lc_amount")])
    if problem:
        return [problem]
    invoice, credit = pairs[0][2].value, pairs[1][2].value
    currencies = [_get(docs, c, "currency") for c in (INV, LC)]
    if not all(currencies) or currencies[0].value != currencies[1].value:
        return [_result("amount", "amount", pairs, REVIEW,
                        "Amounts cannot be compared because the currencies differ or are unknown.")]
    if invoice <= credit + 0.005:
        return [_result("amount", "amount", pairs, MATCH, f"Invoice {invoice:,.2f} is within credit {credit:,.2f}.")]
    tolerance = _get(docs, LC, "tolerance_percent")
    if tolerance is None:
        return [_result("amount", "amount", pairs, REVIEW,
                        "Invoice exceeds the credit and no tolerance clause could be read.")]
    pairs.append((LC, "tolerance_percent", tolerance))
    limit = credit * (1 + tolerance.value / 100)
    status = MATCH if invoice <= limit + 0.005 else DISCREPANCY
    return [_result("amount", "amount", pairs, status,
                    f"Invoice {invoice:,.2f}; permitted maximum {limit:,.2f} (stated tolerance {tolerance.value:g}%).")]


def _convert(value: float, unit: str, target: str) -> float | None:
    if unit == target:
        return value
    factors = {("MT", "KG"): 1000.0, ("KG", "MT"): 0.001}
    return value * factors[(unit, target)] if (unit, target) in factors else None


def check_quantity(docs: Documents) -> list[CheckResult]:
    results = []
    for other, other_field in ((PL, "quantity"), (LC, "permitted_quantity")):
        name = "quantity" if other == PL else "permitted quantity"
        pairs, problem = _collect(docs, "quantity", name,
                                  [(INV, "quantity"), (INV, "unit"), (other, other_field), (other, "unit")])
        if problem:
            results.append(problem)
            continue
        quantity, unit, limit, other_unit = (p[2].value for p in pairs)
        converted = _convert(limit, other_unit, unit)
        if converted is None:
            results.append(_result("quantity", name, pairs, REVIEW, f"No conversion from {other_unit} to {unit}."))
            continue
        if other == PL:
            ok = abs(quantity - converted) < 1e-6
            text = f"Invoice {quantity:g} {unit}; packing list {converted:g} {unit}."
        else:
            tolerance = _get(docs, LC, "tolerance_percent")
            if tolerance is None or tolerance.value is None:
                results.append(_result(
                    "quantity", name, pairs, REVIEW,
                    "LC quantity tolerance is unavailable; the permitted quantity allowance cannot be determined."
                ))
                continue
            maximum = converted * (1 + tolerance.value / 100)
            ok = quantity <= maximum + 1e-6
            text = f"Invoice {quantity:g} {unit}; credit permits up to {maximum:g} {unit}."
        results.append(_result("quantity", name, pairs, MATCH if ok else DISCREPANCY, text))
    return results


def check_shipment_date(docs: Documents) -> list[CheckResult]:
    pairs, problem = _collect(docs, "shipment_date", "shipment date",
                              [(BL, "on_board_date"), (LC, "latest_shipment_date")])
    if problem:
        return [problem]
    shipped, latest = pairs[0][2].value, pairs[1][2].value  # ISO strings sort by date
    status = MATCH if shipped <= latest else DISCREPANCY
    return [_result("shipment_date", "shipment date", pairs, status,
                    f"Shipped on {shipped}; latest permitted {latest}.")]


def compare_goods(first: str, second: str) -> tuple[str, str]:
    a, b = (" ".join(re.sub(r"[^a-z0-9 -]", " ", t.lower()).split()) for t in (first, second))
    if a == b:
        return MATCH, "Descriptions are identical after normalisation."
    codes = [{t for t in s.split() if any(ch.isdigit() for ch in t)} for s in (a, b)]
    similarity = SequenceMatcher(None, a, b).ratio()
    if codes[0] != codes[1]:
        return DISCREPANCY, f"Model/grade identifiers differ: {sorted(codes[0])} vs {sorted(codes[1])}."
    if similarity >= 0.92:
        return MATCH, f"Descriptions agree (similarity {similarity:.2f}, identifiers equal)."
    if similarity < 0.6:
        return DISCREPANCY, f"Descriptions differ (similarity {similarity:.2f})."
    return REVIEW, f"Descriptions are only partly similar ({similarity:.2f})."


def check_goods(docs: Documents) -> list[CheckResult]:
    pairs, problem = _collect(docs, "goods", "goods description",
                              [(INV, "goods_description"), (LC, "goods_description")])
    if problem:
        return [problem]
    status, explanation = compare_goods(pairs[0][2].value, pairs[1][2].value)
    return [_result("goods", "goods description", pairs, status, explanation)]


def compare_party(first: str, second: str) -> tuple[str, str]:
    a, b = normalize_name(first), normalize_name(second)
    if a == b:
        return MATCH, "Names are the same after normalising legal-form spellings."
    similarity = SequenceMatcher(None, a, b).ratio()
    if similarity >= 0.75:
        return REVIEW, f"Names are close but not identical ({similarity:.2f})."
    return DISCREPANCY, f"Names differ ({similarity:.2f}): '{first}' vs '{second}'."


def check_party(docs: Documents) -> list[CheckResult]:
    results = []
    mapping = [("exporter", (INV, "exporter"), (LC, "beneficiary")), ("importer", (INV, "importer"), (LC, "applicant")),
               ("exporter", (INV, "exporter"), (PL, "exporter")), ("importer", (INV, "importer"), (PL, "importer"))]
    for role, first, second in mapping:
        pairs, problem = _collect(docs, "party", role, [first, second])
        if problem:
            results.append(problem)
            continue
        status, explanation = compare_party(pairs[0][2].value, pairs[1][2].value)
        results.append(_result("party", role, pairs, status, explanation))
    # A third party may legitimately ship, so a different shipper is never an automatic discrepancy.
    pairs, problem = _collect(docs, "party", "shipper", [(BL, "shipper"), (LC, "beneficiary")])
    if problem:
        results.append(problem)
    else:
        status, explanation = compare_party(pairs[0][2].value, pairs[1][2].value)
        if status != MATCH:
            status, explanation = REVIEW, f"Shipper differs from beneficiary; confirm this is acceptable. {explanation}"
        results.append(_result("party", "shipper", pairs, status, explanation))
    consignee = _get(docs, BL, "consignee")
    if consignee and consignee.value.lower().startswith("to order"):
        results.append(_result("party", "consignee", [(BL, "consignee", consignee)], NOT_APPLICABLE,
                               "Consignment is 'to order', so no importer comparison applies."))
    return results


def check_weight(docs: Documents) -> list[CheckResult]:
    results = []
    for name in ("gross_weight", "net_weight"):
        if name == "net_weight" and docs.get(BL) and not docs[BL].get(name, ExtractedField(name, None, 0, "")).source_text:
            results.append(_result("weight", name, [(BL, name, None), (PL, name, _get(docs, PL, name))],
                                   NOT_APPLICABLE, "No net weight line was found on the bill of lading."))
            continue
        pairs, problem = _collect(docs, "weight", name, [(BL, name), (PL, name)])
        if problem:
            results.append(problem)
            continue
        a, b = pairs[0][2].value, pairs[1][2].value  # both already in kilograms
        status = MATCH if abs(a - b) <= 0.5 else DISCREPANCY
        results.append(_result("weight", name, pairs, status, f"Bill of lading {a:,.1f} KG; packing list {b:,.1f} KG."))
    return results


RULES = [check_currency, check_amount, check_quantity, check_shipment_date, check_goods, check_party, check_weight]


def verify(docs: Documents) -> list[CheckResult]:
    return [result for rule in RULES for result in rule(docs)]


def summarize(results: list[CheckResult]) -> dict:
    """Worst status per check, plus the overall outcome."""
    per_check = {}
    for result in results:
        current = per_check.get(result.check, NOT_APPLICABLE)
        per_check[result.check] = max(current, result.status, key=SEVERITY.index)
    overall = max(per_check.values(), key=SEVERITY.index, default=INSUFFICIENT)
    counts = {status: sum(r.status == status for r in results) for status in SEVERITY}
    return {"overall": overall, "checks": per_check, "counts": counts}
