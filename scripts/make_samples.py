"""Create sample documents and their verification reports through the real API (in process)."""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from tradedoc import config  # noqa: E402
from tradedoc.api.main import create_app  # noqa: E402
from tradedoc.dataset.generator import make_transaction  # noqa: E402
from tradedoc.dataset.render import render_pdf  # noqa: E402

SAMPLES = {"consistent": ([], 11), "inconsistent": (["currency", "shipment_date", "goods", "weight"], 12)}


def main() -> None:
    out = config.ROOT / "samples"
    with tempfile.TemporaryDirectory() as temp:
        config.STORAGE_DIR = Path(temp)
        app = create_app(f"sqlite:///{(Path(temp) / 'samples.db').as_posix()}")
        with TestClient(app) as client:
            for number, (name, (discrepancies, seed)) in enumerate(SAMPLES.items(), start=1):
                rng = random.Random(seed)
                transaction = make_transaction(500 + number, rng, discrepancies)
                folder = out / name
                folder.mkdir(parents=True, exist_ok=True)
                created = client.post("/transactions", json={"reference": name}).json()
                for category, fields in transaction["documents"].items():
                    pdf = folder / f"{category}.pdf"
                    render_pdf(category, fields, "T1", pdf, rng)
                    with pdf.open("rb") as handle:
                        document = client.post(f"/transactions/{created['id']}/documents",
                                               files={"file": (pdf.name, handle.read())}).json()
                    client.post(f"/documents/{document['id']}/process").raise_for_status()
                report = client.post(f"/transactions/{created['id']}/verify").json()
                (folder / "ground_truth.json").write_text(json.dumps(transaction, indent=2))
                (folder / "verification_report.json").write_text(json.dumps(report, indent=2))
                print(name, report["summary"]["overall"], report["summary"]["checks"])
        app.state.sessions.kw["bind"].dispose()


if __name__ == "__main__":
    main()
