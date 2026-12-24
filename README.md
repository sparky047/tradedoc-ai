# TradeDoc AI

An AI-powered trade finance document intelligence and verification system (portfolio project).
It classifies four document types, reads them with OCR, extracts fields, and cross-checks them with
deterministic rules. All data is synthetic. **It does not implement UCP 600 and makes no compliance claim.**

## Problem and objectives
Comparing invoices, letters of credit, bills of lading and packing lists by hand is slow and error-prone.
The objective is a local, free, CPU-only application that automates a first-pass consistency check and
tells a person exactly which evidence to look at.

## Architecture
```
Streamlit -> FastAPI -> services -> ResNet18 (classify)  -> Tesseract (OCR) -> rules (extract)
                          |                                                        |
                        SQLite  <------------- verification engine (deterministic)-+
```
Details: `docs/ARCHITECTURE.md`. Results: `docs/EVALUATION.md`.

## Application Screenshots

### 1. Dashboard
![TradeDoc AI Dashboard](docs/Screenshots/dashboard.png)

### 2. Document Upload
![Document Upload](docs/Screenshots/document-upload.png)

### 3. Document Extraction Results
![Document Extraction Results](docs/Screenshots/extraction-results.png)

### 4. Cross-Document Verification Report
![Verification Report](docs/Screenshots/verification-report.png)

## Stack
Python 3.14.2 (tested), PyTorch 2.16.0 (CPU), Torchvision 0.29.2,
OpenCV, Tesseract OCR 5.3.4, PyMuPDF, ReportLab, FastAPI, SQLAlchemy,
SQLite, Streamlit and Pytest.

## Tested environment
Tested in GitHub Codespaces on Linux with CPU-only PyTorch.
Windows and Docker builds have not been verified.

## Installation (Linux / GitHub Codespaces)

    sudo apt-get update
    sudo apt-get install -y tesseract-ocr
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu

## Run

A trained models/classifier.pt checkpoint is included.

Open two terminals.

Terminal 1 - Backend:

    source .venv/bin/activate
    uvicorn tradedoc.api.main:app --host 0.0.0.0 --port 8000

Terminal 2 - Dashboard:

    source .venv/bin/activate
    streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501

Open forwarded port 8501 in Codespaces to access the dashboard.
API documentation is available at port 8000 under /docs.

Upload the four PDFs from samples/inconsistent to test discrepancy detection.

## Test, regenerate, train, evaluate

    pytest -q
    python scripts/generate_dataset.py
    python scripts/download_weights.py
    python scripts/train.py
    python scripts/select_ocr_settings.py
    python scripts/evaluate.py
    python scripts/make_samples.py

The test suite currently passes 46 tests in the verified environment.
Results may vary across systems and Tesseract versions.

## Docker (not build-tested)

The Docker configuration is included but has not been validated with a completed image build.

## API
| Method and path | Purpose |
|---|---|
| GET `/health`, `/stats` | status and dashboard counts |
| POST, GET `/transactions` | create, list |
| POST, GET `/transactions/{id}/documents` | upload, list |
| POST `/documents/{id}/process` (`?category=` optional) | classify, OCR, extract |
| GET `/documents/{id}`, `/documents/{id}/entities` | details and fields |
| POST `/transactions/{id}/verify`; GET `/transactions/{id}/report` | verification |

## Configuration (environment variables)
`TESSERACT_CMD`, `TRADEDOC_DATA_DIR`, `TRADEDOC_STORAGE_DIR`, `TRADEDOC_MODEL_PATH`, `TRADEDOC_DB_URL`,
`TRADEDOC_API_URL`, `TRADEDOC_CONFIDENCE_THRESHOLD`, `TRADEDOC_PREPROCESS`.

## Layout
```
tradedoc/  config.py
  dataset/ classification/ ocr/ extraction/ verification/ db/ services/ api/
frontend/app.py   scripts/   tests/   docs/   samples/   reports/   models/
Dockerfile  docker-compose.yml  requirements.txt
```

## Limitations
- The classifier achieved about 46-48% accuracy on held-out layouts. A title-keyword fallback
  can help when a supported English document title is clearly printed near the top, but it does
  not solve general unseen-layout classification.
- Extraction is label-based rules for known English wording; line items and multi-line values are unsupported.
- Only synthetic documents were tested. No claim is made about real trade documents.
- The pipeline asserts only part of the injected discrepancies; the rest are referred for review.
- A net weight line missed by OCR on a bill of lading appears as NOT_APPLICABLE.
- No authentication or encryption. Run it locally only, and do not upload confidential documents elsewhere.
- One category's extraction rules apply to a whole upload; mixed multi-document PDFs are unsupported.

## Future improvements
More layouts and region-aware classification; a layout-held-out validation set; a small real-world test set;
a reviewer screen for correcting fields; multi-line item tables.
