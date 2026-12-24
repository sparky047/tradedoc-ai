"""Turn raw strings into typed values. Every function returns None when unsure."""
import re
from datetime import datetime

CURRENCIES = ("USD", "EUR", "GBP", "AED", "INR")
SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}
UNITS = {"PCS": "PCS", "PC": "PCS", "PIECES": "PCS", "PIECE": "PCS", "NOS": "PCS", "SETS": "SETS", "SET": "SETS",
         "KG": "KG", "KGS": "KG", "MT": "MT", "TONNES": "MT", "CARTONS": "CARTONS", "CTNS": "CARTONS"}
DATE_FORMATS = ("%d %b %Y", "%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%d %B %Y", "%d-%m-%Y")
NUMBER = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"


def parse_date(text: str) -> str | None:
    """ISO date. Slash dates are read as day/month/year."""
    match = re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}[ /-](?:[A-Za-z]{3,9}|\d{1,2})[ /-]\d{4}", text)
    if not match:
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(match.group(), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_number(text: str) -> float | None:
    matches = re.findall(NUMBER, text)
    if len(matches) != 1:  # zero or several numbers is ambiguous
        return None
    return float(matches[0].replace(",", ""))


def parse_currency(text: str) -> str | None:
    found = {code for code in CURRENCIES if re.search(rf"\b{code}(?![A-Z])", text.upper())}
    found |= {code for symbol, code in SYMBOLS.items() if symbol in text}
    return found.pop() if len(found) == 1 else None


def parse_money(text: str) -> tuple[float | None, str | None]:
    currency = parse_currency(text)
    match = re.search(NUMBER, text)
    complete = match and len(re.findall(NUMBER, text)) == 1
    return (float(match.group().replace(",", "")) if complete else None), currency


def parse_quantity(text: str) -> tuple[float | None, str | None]:
    match = re.fullmatch(rf"\s*({NUMBER})\s*([A-Za-z]+)\.?\s*", text)
    if not match:
        return parse_number(text), None
    return float(match.group(1).replace(",", "")), UNITS.get(match.group(2).upper())


def parse_weight_kg(text: str) -> float | None:
    """Weight in kilograms. A weight without a recognised unit is rejected."""
    value, unit = parse_quantity(text)
    if value is None or unit not in ("KG", "MT"):
        return None
    return value * 1000 if unit == "MT" else value


def parse_tolerance(text: str) -> float | None:
    if re.search(r"\b(NIL|NONE|NOT PERMITTED)\b", text.upper()):
        return 0.0
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|PCT|PERCENT)", text.upper())
    return float(match.group(1)) if match else None


def parse_identifier(text: str) -> str | None:
    match = re.search(r"[A-Z]{1,4}-\d{4,8}", text.upper())
    return match.group() if match else None


def clean_text(text: str) -> str | None:
    value = re.sub(r"\s+", " ", text).strip(" :|[]_-.")
    return value if len(value) >= 2 else None


def normalize_name(name: str) -> str:
    """Company name for comparison: case, punctuation and legal-form spelling removed."""
    value = re.sub(r"[^a-z0-9 ]", " ", name.lower())
    for long, short in (("private", "pvt"), ("limited", "ltd"), ("incorporated", "inc"), ("company", "co")):
        value = re.sub(rf"\b{long}\b", short, value)
    return " ".join(value.split())
