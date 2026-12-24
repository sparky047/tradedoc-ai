"""API, database and full-chain tests with real OCR and the trained model."""
import pytest

from conftest import needs_model


def create(client, reference="T-1"):
    response = client.post("/transactions", json={"reference": reference})
    assert response.status_code == 201
    return response.json()["id"]


def upload(client, transaction_id, path, name=None):
    with open(path, "rb") as handle:
        return client.post(f"/transactions/{transaction_id}/documents",
                           files={"file": (name or path.name, handle.read())})


def test_health_and_transactions(client):
    assert client.get("/health").json()["status"] == "ok"
    create(client)
    assert client.post("/transactions", json={"reference": "T-1"}).status_code == 409
    assert client.post("/transactions", json={"reference": ""}).status_code == 422
    assert client.get("/stats").json()["transactions"] == 1
    assert client.get("/transactions/99/documents").status_code == 404


def test_upload_validation_and_storage(client, make_pdfs, tmp_path):
    transaction_id = create(client)
    bad = tmp_path / "x.pdf"
    bad.write_bytes(b"not a pdf")
    assert upload(client, transaction_id, bad).status_code == 422
    assert upload(client, transaction_id, bad, "x.exe").status_code == 415
    _, paths = make_pdfs([])
    response = upload(client, transaction_id, paths["packing_list"], "../../escape.pdf")
    assert response.status_code == 201 and response.json()["filename"] == "escape.pdf"
    assert len(list((tmp_path / "storage" / "uploads" / str(transaction_id)).iterdir())) == 1
    assert client.post(f"/transactions/{transaction_id}/verify").status_code == 409
    assert client.get(f"/transactions/{transaction_id}/report").status_code == 404


@needs_model
@pytest.mark.parametrize("discrepancies", [[], ["currency", "shipment_date", "weight"],
                                           ["party", "quantity", "goods"], ["amount"]])
def test_end_to_end(client, make_pdfs, discrepancies):
    _, paths = make_pdfs(discrepancies)
    transaction_id = create(client)
    for category, path in paths.items():
        document_id = upload(client, transaction_id, path).json()["id"]
        processed = client.post(f"/documents/{document_id}/process")
        assert processed.status_code == 200, processed.text
        assert processed.json()["category"] == category
        assert client.get(f"/documents/{document_id}/entities").json()
    report = client.post(f"/transactions/{transaction_id}/verify")
    assert report.status_code == 200
    checks = report.json()["summary"]["checks"]
    assert sorted(k for k, v in checks.items() if v == "DISCREPANCY") == sorted(discrepancies)
    assert client.get(f"/transactions/{transaction_id}/report").json()["results"] == report.json()["results"]
