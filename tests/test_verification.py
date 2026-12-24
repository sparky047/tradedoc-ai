"""Independent tests for every rule, built from hand-written values."""
from tradedoc.extraction.extractor import ExtractedField
from tradedoc.verification import engine as e

INV, LC, BL, PL = e.INV, e.LC, e.BL, e.PL


def docs(**groups):
    names = {"inv": INV, "lc": LC, "bl": BL, "pl": PL}
    return {names[k]: {n: ExtractedField(n, v, 0.95, f"{n}: {v}") for n, v in values.items()}
            for k, values in groups.items()}


def only(results):
    assert len(results) == 1
    return results[0]


def test_currency():
    assert only(e.check_currency(docs(inv={"currency": "USD"}, lc={"currency": "USD"}))).status == e.MATCH
    assert only(e.check_currency(docs(inv={"currency": "EUR"}, lc={"currency": "USD"}))).status == e.DISCREPANCY
    assert only(e.check_currency(docs(inv={"currency": "EUR"}))).status == e.INSUFFICIENT


def amount(total, tolerance, currency="USD"):
    lc = {"lc_amount": 1000.0, "currency": "USD"}
    if tolerance is not None:
        lc["tolerance_percent"] = tolerance
    return only(e.check_amount(docs(inv={"total_amount": total, "currency": currency}, lc=lc))).status


def test_amount_uses_only_stated_tolerance():
    assert amount(1000.0, 0) == e.MATCH
    assert amount(900.0, 0) == e.MATCH
    assert amount(1040.0, 5) == e.MATCH
    assert amount(1060.0, 5) == e.DISCREPANCY
    assert amount(1040.0, 0) == e.DISCREPANCY  # no universal 10 % tolerance
    assert amount(1040.0, None) == e.REVIEW
    assert amount(1000.0, 0, "EUR") == e.REVIEW


def test_quantity_units_and_explicit_tolerance():
    base = {"quantity": 2.0, "unit": "MT"}
    same = docs(inv=base, pl={"quantity": 2000.0, "unit": "KG"},
                lc={"permitted_quantity": 2.0, "unit": "MT", "tolerance_percent": 0.0})
    assert [r.status for r in e.check_quantity(same)] == [e.MATCH, e.MATCH]

    different = docs(inv=base, pl={"quantity": 2.0, "unit": "PCS"},
                     lc={"permitted_quantity": 1.0, "unit": "MT", "tolerance_percent": 0.0})
    assert [r.status for r in e.check_quantity(different)] == [e.REVIEW, e.DISCREPANCY]


def test_missing_lc_quantity_tolerance_requires_review():
    documents = docs(
        inv={"quantity": 2.0, "unit": "MT"},
        pl={"quantity": 2000.0, "unit": "KG"},
        lc={"permitted_quantity": 2.0, "unit": "MT"}
    )
    assert [r.status for r in e.check_quantity(documents)] == [e.MATCH, e.REVIEW]


def test_explicit_lc_quantity_tolerance_is_applied():
    documents = docs(
        inv={"quantity": 2.08, "unit": "MT"},
        pl={"quantity": 2080.0, "unit": "KG"},
        lc={"permitted_quantity": 2.0, "unit": "MT", "tolerance_percent": 5.0}
    )
    assert [r.status for r in e.check_quantity(documents)] == [e.MATCH, e.MATCH]


def test_shipment_date():
    def run(shipped):
        return only(e.check_shipment_date(docs(bl={"on_board_date": shipped},
                                               lc={"latest_shipment_date": "2026-03-31"}))).status
    assert run("2026-03-31") == e.MATCH
    assert run("2026-04-01") == e.DISCREPANCY


def test_goods_identifiers_override_similarity():
    assert e.compare_goods("Cotton Shirts Model CT-200", "COTTON SHIRTS, model CT-200")[0] == e.MATCH
    assert e.compare_goods("Cotton Shirts Model CT-200", "Cotton Shirts Model CT-250")[0] == e.DISCREPANCY
    assert e.compare_goods("Ceramic Tiles", "Water Pumps")[0] == e.DISCREPANCY


def test_party_roles_and_third_party_shipper():
    parties = docs(inv={"exporter": "Acme Private Limited", "importer": "Zed GmbH"},
                   lc={"beneficiary": "Acme Pvt Ltd", "applicant": "Zed GmbH"},
                   pl={"exporter": "Other Traders LLC", "importer": "Zed GmbH"},
                   bl={"shipper": "Freight House Inc", "consignee": "To Order of Issuing Bank"})
    statuses = [r.status for r in e.check_party(parties)]
    assert statuses == [e.MATCH, e.MATCH, e.DISCREPANCY, e.MATCH, e.REVIEW, e.NOT_APPLICABLE]


def test_weight_gross_with_gross_only():
    result = e.check_weight(docs(bl={"gross_weight": 1100.0}, pl={"gross_weight": 1100.0, "net_weight": 1000.0}))
    assert [r.status for r in result] == [e.MATCH, e.NOT_APPLICABLE]
    bad = e.check_weight(docs(bl={"gross_weight": 1300.0, "net_weight": 1000.0},
                              pl={"gross_weight": 1100.0, "net_weight": 1000.0}))
    assert [r.status for r in bad] == [e.DISCREPANCY, e.MATCH]


def test_low_confidence_mismatch_goes_to_review():
    documents = docs(inv={"currency": "EUR"}, lc={"currency": "USD"})
    documents[INV]["currency"].confidence = 0.3
    assert only(e.check_currency(documents)).status == e.REVIEW


def test_empty_input_and_evidence():
    assert e.summarize(e.verify({}))["overall"] == e.INSUFFICIENT
    result = only(e.check_currency(docs(inv={"currency": "USD"}, lc={"currency": "USD"})))
    assert result.explanation and result.evidence[f"{INV}.currency"]["source_text"]
