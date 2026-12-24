# Architecture

## Which part is which kind of technique
| Component | Kind |
|---|---|
| Document classification | Machine learning (ResNet18, trained here) |
| OCR | Machine learning (Tesseract, pretrained, not trained here) |
| Preprocessing | Conventional image processing |
| Field extraction, verification | Deterministic rules |
| API, database, dashboard | Conventional programming |

## Flow for one document
1. `api/main.py` checks type, size and readability, and stores the file under a random name.
2. `services/pipeline.py` renders pages (PyMuPDF at 200 DPI).
3. `classification/inference.py` predicts the category from page 1; the model is loaded once.
4. `ocr/preprocess.py` then `ocr/engine.py` produce words, lines and segments with confidences.
5. The printed title is compared with the prediction. Disagreement, low confidence or a missing title
   flags the document. A recognised title that disagrees with the model decides the category.
6. `extraction/extractor.py` finds each label and takes the value on the same line, below, or to the right.
7. `services/records.py` stores the document and entities. Verification runs on request.

## Module interfaces
- `get_classifier().predict(array) -> {category, confidence, needs_review, probabilities}`
- `run_ocr([arrays], strategy) -> OCRResult(text, confidence, segments, pages)`
- `extract(category, ocr) -> {name: ExtractedField(value, confidence, source_text, document_id, status)}`
- `verify({category: fields}) -> [CheckResult(check, field, documents, values, status, explanation, evidence)]`

## Database
`transactions 1-n documents 1-n extracted_entities`; `transactions 1-n verification_results`.
Reprocessing or a failed run removes the transaction's stored results so that no stale report remains.

## Verification decisions (simplified)
| Check | Rule |
|---|---|
| Currency | invoice equals credit |
| Amount | invoice at most credit plus the **stated** tolerance; different currencies give review |
| Quantity | invoice equals packing list; invoice at most permitted quantity plus tolerance |
| Shipment date | on-board date no later than latest shipment date |
| Goods | equal model/grade codes required; then text similarity |
| Party | exporter/beneficiary and importer/applicant; a different shipper gives review only |
| Weight | gross with gross, net with net, in KG, 0.5 KG allowance |

A mismatch resting on a field with confidence below 0.6 becomes REQUIRES_REVIEW.
The procedure is: collect both values; if either is absent, INSUFFICIENT_INFORMATION; otherwise compare;
if mismatched and poorly read, REQUIRES_REVIEW; attach values and source text as evidence.

## Design decisions
- SQLite and synchronous processing: sufficient for a single local user; no queue is needed.
- Title cross-check: a cheap safeguard for unfamiliar layouts and out-of-scope pages.
- Half-precision checkpoint: about 22 MB instead of about 45 MB.
- Docker services share one image to keep configuration short.
