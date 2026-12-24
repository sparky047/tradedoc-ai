"""Rule-based, layout-aware field extraction from OCR segments (no machine learning)."""
import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

from tradedoc.extraction import normalize as n
from tradedoc.ocr.engine import OCRResult, Segment


@dataclass
class ExtractedField:
    name: str
    value: str | float | int | None
    confidence: float
    source_text: str
    document_id: str = ""
    page: int = 1
    status: str = "ok"  # ok | review | missing

    def to_dict(self) -> dict:
        return asdict(self)


GOODS = ("description of goods", "goods description", "merchandise", "said to contain")
SELLER, BUYER = ("exporter", "seller"), ("importer", "buyer")
GROSS, NET = ("gross weight", "gross wt"), ("net weight", "net wt")

# category -> printed key -> (accepted labels, value kind)
SPECS: dict[str, dict[str, tuple[tuple[str, ...], str]]] = {
    "commercial_invoice": {
        "invoice_number": (("invoice number", "invoice no", "inv. ref"), "id"),
        "invoice_date": (("invoice date", "date of invoice", "dated"), "date"),
        "exporter": (SELLER, "text"), "importer": (BUYER, "text"), "goods_description": (GOODS, "text"),
        "quantity": (("quantity", "total quantity", "qty shipped"), "quantity"),
        "unit_price": (("unit price", "price per unit", "rate"), "price"),
        "total_amount": (("total amount", "invoice total", "amount payable"), "money"),
        "country_of_origin": (("country of origin", "origin", "goods origin"), "text")},
    "letter_of_credit": {
        "lc_number": (("lc number", "credit number", "lc no", "documentary credit no"), "id"),
        "applicant": (("applicant", "opened by order of"), "text"),
        "beneficiary": (("beneficiary", "in favour of"), "text"),
        "lc_amount": (("lc amount", "credit amount", "amount of credit", "credit value"), "money"),
        "goods_description": (GOODS, "text"),
        "permitted_quantity": (("permitted quantity", "maximum quantity", "quantity allowed"), "quantity"),
        "latest_shipment_date": (("latest shipment date", "latest date of shipment", "ship not later than"), "date"),
        "expiry_date": (("expiry date", "date of expiry", "valid until"), "date"),
        "tolerance_percent": (("tolerance", "permitted variation"), "tolerance")},
    "bill_of_lading": {
        "bl_number": (("b/l number", "b/l no", "bill of lading no", "bl reference"), "id"),
        "shipper": (("shipper", "consignor"), "text"), "consignee": (("consignee", "consigned to"), "text"),
        "notify_party": (("notify party", "also notify"), "text"),
        "vessel_name": (("vessel name", "vessel", "ocean vessel", "carrying vessel"), "text"),
        "port_of_loading": (("port of loading", "loading port"), "text"),
        "port_of_discharge": (("port of discharge", "discharge port"), "text"),
        "goods_description": (GOODS, "text"), "gross_weight": (GROSS, "weight"), "net_weight": (NET, "weight"),
        "on_board_date": (("shipped on board date", "on board date", "shipped on board", "laden on board"), "date")},
    "packing_list": {
        "packing_list_number": (("packing list number", "packing list no", "pl reference"), "id"),
        "exporter": (SELLER, "text"), "importer": (BUYER, "text"), "goods_description": (GOODS, "text"),
        "package_count": (("number of packages", "total packages", "no of packages", "package count"), "count"),
        "quantity": (("quantity", "total quantity", "qty packed"), "quantity"),
        "gross_weight": (GROSS, "weight"), "net_weight": (NET, "weight"),
        "dimensions": (("dimensions", "carton dimensions", "carton size"), "text")},
}


def match_label(text: str, spec: dict) -> tuple[str, float, str] | None:
    """If the segment starts with a known label, return (field, similarity, remainder)."""
    lowered, best = text.lower(), None
    for key, (labels, _) in spec.items():
        for label in labels:
            head, rest = lowered[:len(label)], lowered[len(label):]
            if rest and rest[0] not in " :.;-":
                continue
            score = SequenceMatcher(None, head, label).ratio()
            if score >= 0.87 and (best is None or score * len(label) > best[0]):
                best = (score * len(label), key, score, text[len(label):].lstrip(" :.;-"))
    return None if best is None else (best[1], best[2], best[3])


def find_value(label: Segment, segments: list[Segment], spec: dict) -> Segment | None:
    """Value printed below the label (boxed forms) or to its right (tables)."""
    others = [s for s in segments if s.page == label.page and s is not label and not match_label(s.text, spec)]
    below = [s for s in others if 0 < s.top - label.top <= 4.5 * label.height
             and abs(s.left - label.left) <= 1.5 * label.height]
    if below:
        return min(below, key=lambda s: s.top)
    right = [s for s in others if s.line == label.line and s.left > label.right]
    return min(right, key=lambda s: s.left) if right else None


def parse(kind: str, key: str, raw: str) -> dict:
    """Return {field_name: typed value}; one printed field can yield two."""
    if kind == "date":
        return {key: n.parse_date(raw)}
    if kind == "id":
        return {key: n.parse_identifier(raw)}
    if kind == "money":
        amount, currency = n.parse_money(raw)
        return {key: amount, "currency": currency}
    if kind == "price":
        return {key: n.parse_money(raw)[0]}
    if kind == "quantity":
        value, unit = n.parse_quantity(raw)
        return {key: value, "unit": unit}
    if kind == "weight":
        return {key: n.parse_weight_kg(raw)}
    if kind == "tolerance":
        return {key: n.parse_tolerance(raw)}
    if kind == "count":
        value = n.parse_number(raw)
        return {key: None if value is None else int(value)}
    return {key: n.clean_text(raw)}


def field_names(category: str) -> list[str]:
    names = []
    for key, (_, kind) in SPECS[category].items():
        names.append(key)
        if kind == "money":
            names.append("currency")
        if kind == "quantity":
            names.append("unit")
    return names


def extract(category: str, ocr: OCRResult, document_id: str = "") -> dict[str, ExtractedField]:
    """Every expected field is returned; unreadable ones are marked, never guessed."""
    if category not in SPECS:
        raise ValueError(f"Unsupported document category: {category}")
    spec = SPECS[category]
    fields = {name: ExtractedField(name, None, 0.0, "", document_id, 1, "missing") for name in field_names(category)}
    best_label_score: dict[str, float] = {}
    for segment in ocr.segments:
        found = match_label(segment.text, spec)
        if not found:
            continue
        key, score, remainder = found
        if score <= best_label_score.get(key, 0):
            continue
        source, confidence, raw = segment.text, segment.confidence, remainder
        if not re.search(r"[A-Za-z0-9]", raw):
            value_segment = find_value(segment, ocr.segments, spec)
            if value_segment is None:
                continue
            raw, confidence = value_segment.text, value_segment.confidence
            source = f"{segment.text} -> {raw}"
        best_label_score[key] = score
        for name, value in parse(spec[key][1], key, raw).items():
            reliability = round(confidence * score, 3) if value is not None else 0.0
            status = "review" if value is None or reliability < 0.6 else "ok"
            fields[name] = ExtractedField(name, value, reliability, source, document_id, segment.page, status)
    return fields
