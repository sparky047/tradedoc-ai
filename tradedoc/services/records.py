"""Database operations and report building, kept out of the API routes."""
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from tradedoc import config
from tradedoc.db.models import Document, ExtractedEntity, Transaction, VerificationResult
from tradedoc.extraction.extractor import ExtractedField
from tradedoc.services.pipeline import analyze, load_images
from tradedoc.verification.engine import summarize, verify, CheckResult


def process_document(session: Session, document: Document, category: str | None = None) -> Document:
    """Run the pipeline and store the outcome; a failure is recorded on the document."""
    try:
        analysis = analyze(load_images(document.path), str(document.id), category)
    except Exception as error:
        document.status, document.message = "failed", str(error)[:500]
        document.entities.clear()
        clear_results(session, document.transaction_id)
        session.commit()
        raise
    document.status = "needs_review" if analysis.review_reasons else "processed"
    document.category, document.predicted_category = analysis.category, analysis.predicted_category
    document.category_source, document.confidence = analysis.category_source, analysis.confidence
    document.ocr_text, document.ocr_confidence = analysis.ocr.text, analysis.ocr.confidence
    document.message = " ".join(analysis.review_reasons) or None
    document.entities = [ExtractedEntity(name=f.name, value=f.value, confidence=f.confidence,
                                         source_text=f.source_text, page=f.page, status=f.status)
                         for f in analysis.fields.values()]
    clear_results(session, document.transaction_id)  # an earlier report is now stale
    session.commit()
    return document


def clear_results(session: Session, transaction_id: int) -> None:
    for row in session.scalars(select(VerificationResult).filter_by(transaction_id=transaction_id)):
        session.delete(row)


def fields_by_category(transaction: Transaction) -> tuple[dict, list[str]]:
    """Latest processed document of each category, plus warnings about the selection."""
    chosen, warnings = {}, []
    for document in transaction.documents:  # ordered by id, so later uploads replace earlier ones
        if document.status in ("processed", "needs_review"):
            if document.category in chosen:
                warnings.append(f"Several {document.category} files; document {document.id} (latest) is used.")
            chosen[document.category] = document
    warnings += [f"No processed {c} is available." for c in config.CATEGORIES if c not in chosen]
    warnings += [f"Document {d.id} is flagged for review: {d.message}"
                 for d in chosen.values() if d.status == "needs_review"]
    fields = {category: {e.name: ExtractedField(e.name, e.value, e.confidence, e.source_text, str(document.id),
                                                e.page, e.status) for e in document.entities}
              for category, document in chosen.items()}
    return fields, warnings


def run_verification(session: Session, transaction: Transaction) -> None:
    fields, _ = fields_by_category(transaction)
    if not fields:
        raise ValueError("Process at least one document before verification.")
    clear_results(session, transaction.id)
    for result in verify(fields):
        session.add(VerificationResult(transaction_id=transaction.id, check=result.check, status=result.status,
                                       payload=result.to_dict()))
    session.commit()


def build_report(session: Session, transaction: Transaction) -> dict | None:
    rows = list(session.scalars(select(VerificationResult).filter_by(transaction_id=transaction.id)
                                .order_by(VerificationResult.id)))
    if not rows:
        return None
    results = [CheckResult(**row.payload) for row in rows]
    return {"transaction_id": transaction.id, "reference": transaction.reference,
            "generated_at": rows[0].created_at.isoformat(), "summary": summarize(results),
            "warnings": fields_by_category(transaction)[1], "results": [r.to_dict() for r in results],
            "disclaimer": "Simplified consistency checks for a portfolio project; not UCP 600 compliance."}


def statistics(session: Session) -> dict:
    def count(model, *where):
        return session.scalar(select(func.count()).select_from(model).where(*where))

    return {"transactions": count(Transaction), "documents": count(Document),
            "processed": count(Document, Document.status.in_(["processed", "needs_review"])),
            "needs_review": count(Document, Document.status == "needs_review"),
            "failed": count(Document, Document.status == "failed"),
            "discrepancies": count(VerificationResult, VerificationResult.status == "DISCREPANCY")}


def stored_path(transaction_id: int, name: str) -> Path:
    folder = config.STORAGE_DIR / "uploads" / str(transaction_id)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name
