"""Creates fictitious transactions, injects discrepancies and records ground truth."""
import copy
import random
from datetime import date, timedelta

EXPORTERS = ["Kaveri Textiles Private Limited", "Nilgiri Agro Exports Limited", "Coromandel Auto Parts Private Limited",
             "Pearl Harbourline Trading LLC", "Sahyadri Leather Works Limited", "Marina Electricals Private Limited",
             "Vaigai Ceramics Limited", "Deccan Pumps Private Limited"]
IMPORTERS = ["Northstar Retail GmbH", "Bluewater Imports Limited", "Atlas Distribution Inc", "Meridian Supplies BV",
             "Falcon General Trading LLC", "Oakridge Wholesale Limited", "Sunline Commerce Pte Limited",
             "Harbor Gate Industries Inc"]
GOODS = [("Cotton T-Shirts Model CT-200", "PCS", 4.5), ("Leather Wallets Style LW-31", "PCS", 8.0),
         ("Ceramic Floor Tiles Grade A1", "PCS", 2.2), ("Centrifugal Water Pumps Type CP-75", "SETS", 140.0),
         ("Brake Pad Assemblies Part BP-908", "SETS", 22.0), ("Basmati Rice Crop 2026", "MT", 950.0),
         ("LED Panel Lights Model LP-18W", "PCS", 6.5), ("Turmeric Powder Lot TP-5", "KG", 3.1)]
CURRENCIES = ["USD", "EUR", "GBP", "AED", "INR"]
PORTS_LOAD = ["Chennai", "Nhava Sheva", "Tuticorin", "Mundra"]
PORTS_DISCHARGE = ["Hamburg", "Rotterdam", "Jebel Ali", "Singapore", "Felixstowe"]
VESSELS = ["MV Ocean Lark", "MV Coral Trader", "MV Eastern Crest", "MV Silver Tern"]
ORIGINS = ["India"]
DISCREPANCY_TYPES = ["amount", "currency", "quantity", "shipment_date", "goods", "party", "weight"]


def make_transaction(index: int, rng: random.Random, discrepancies: list[str] | None = None) -> dict:
    """Return ground truth for one transaction. `discrepancies=None` picks them at random."""
    exporter, importer = rng.choice(EXPORTERS), rng.choice(IMPORTERS)
    goods, unit, price = rng.choice(GOODS)
    quantity = rng.randrange(20, 400) * (1 if unit == "MT" else 10)
    currency = rng.choice(CURRENCIES)
    unit_price = round(price * rng.uniform(0.9, 1.2), 2)
    total = round(quantity * unit_price, 2)
    tolerance = rng.choice([0, 0, 5])
    ship = date(2026, 1, 10) + timedelta(days=rng.randrange(0, 300))
    latest = ship + timedelta(days=rng.randrange(2, 20))
    net = round(rng.uniform(500, 9000), 1)
    gross = round(net * rng.uniform(1.05, 1.15), 1)
    truth = {
        "commercial_invoice": {
            "invoice_number": f"INV-{rng.randrange(10000, 99999)}", "exporter": exporter, "importer": importer,
            "invoice_date": (ship - timedelta(days=rng.randrange(1, 8))).isoformat(),
            "goods_description": goods, "quantity": quantity, "unit": unit, "unit_price": unit_price,
            "total_amount": total, "currency": currency, "country_of_origin": rng.choice(ORIGINS)},
        "letter_of_credit": {
            "lc_number": f"LC-{rng.randrange(100000, 999999)}", "applicant": importer, "beneficiary": exporter,
            "lc_amount": total, "currency": currency, "goods_description": goods,
            "permitted_quantity": quantity, "unit": unit, "latest_shipment_date": latest.isoformat(),
            "expiry_date": (latest + timedelta(days=21)).isoformat(), "tolerance_percent": tolerance},
        "bill_of_lading": {
            "bl_number": f"BL-{rng.randrange(100000, 999999)}", "shipper": exporter,
            "consignee": rng.choice(["To Order of Issuing Bank", importer]), "notify_party": importer,
            "vessel_name": rng.choice(VESSELS), "port_of_loading": rng.choice(PORTS_LOAD),
            "port_of_discharge": rng.choice(PORTS_DISCHARGE), "goods_description": goods,
            "gross_weight": gross, "net_weight": net if rng.random() < 0.5 else None,
            "on_board_date": ship.isoformat()},
        "packing_list": {
            "packing_list_number": f"PL-{rng.randrange(10000, 99999)}", "exporter": exporter, "importer": importer,
            "goods_description": goods, "package_count": rng.randrange(10, 200), "quantity": quantity, "unit": unit,
            "gross_weight": gross, "net_weight": net,
            "dimensions": f"{rng.randrange(30, 90)} x {rng.randrange(30, 90)} x {rng.randrange(20, 60)} CM"
            if rng.random() < 0.6 else None},
    }
    if discrepancies is None:
        discrepancies = rng.sample(DISCREPANCY_TYPES, rng.choice([0, 1, 1, 2, 2]))
    for kind in discrepancies:
        inject(truth, kind, rng)
    return {"transaction_id": f"TXN-{index:04d}", "documents": truth, "discrepancies": sorted(discrepancies)}


def inject(docs: dict, kind: str, rng: random.Random) -> None:
    """Change one document so that exactly the named check should fail."""
    invoice, lc = docs["commercial_invoice"], docs["letter_of_credit"]
    bl, packing = docs["bill_of_lading"], docs["packing_list"]
    if kind == "amount":
        invoice["total_amount"] = round(lc["lc_amount"] * rng.uniform(1.12, 1.35), 2)
    elif kind == "currency":
        invoice["currency"] = rng.choice([c for c in CURRENCIES if c != lc["currency"]])
    elif kind == "quantity":
        packing["quantity"] = int(packing["quantity"] * rng.uniform(0.6, 0.9))
    elif kind == "shipment_date":
        late = date.fromisoformat(lc["latest_shipment_date"]) + timedelta(days=rng.randrange(1, 15))
        bl["on_board_date"] = late.isoformat()
    elif kind == "goods":
        other = rng.choice([g[0] for g in GOODS if g[0] != lc["goods_description"]])
        invoice["goods_description"] = other
    elif kind == "party":
        packing["exporter"] = rng.choice([e for e in EXPORTERS if e != invoice["exporter"]])
    elif kind == "weight":
        bl["gross_weight"] = round(packing["gross_weight"] * rng.uniform(1.08, 1.3), 1)


def clone(transaction: dict) -> dict:
    return copy.deepcopy(transaction)
