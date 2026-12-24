"""Shared fixtures. The API tests use a temporary database and upload folder."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from tradedoc import config  # noqa: E402
from tradedoc.api.main import create_app  # noqa: E402
from tradedoc.dataset.generator import make_transaction  # noqa: E402
from tradedoc.dataset.render import render_pdf  # noqa: E402

needs_model = pytest.mark.skipif(not Path(config.MODEL_PATH).exists(), reason="run scripts/train.py first")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STORAGE_DIR", tmp_path / "storage")
    with TestClient(create_app(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")) as test_client:
        yield test_client


@pytest.fixture
def make_pdfs(tmp_path):
    """Render a fresh transaction (template T1) with the requested discrepancies."""
    def build(discrepancies, seed=123):
        rng = random.Random(seed)
        transaction = make_transaction(900, rng, discrepancies)
        paths = {}
        for category, fields in transaction["documents"].items():
            paths[category] = tmp_path / f"{seed}_{category}.pdf"
            render_pdf(category, fields, "T1", paths[category], rng)
        return transaction, paths
    return build
