"""FastAPI application. Routes validate input and delegate to the services."""
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from tradedoc import config
from tradedoc.api import schemas
from tradedoc.classification.inference import get_classifier
from tradedoc.db.models import Document, Transaction, make_session_factory
from tradedoc.services import records
from tradedoc.services.pipeline import InvalidDocument, load_images

router = APIRouter()


def get_session(request: Request):
    with request.app.state.sessions() as session:
        yield session


def find(session, model, item_id: int):
    item = session.get(model, item_id)
    if item is None:
        raise HTTPException(404, f"{model.__name__} {item_id} not found")
    return item


@router.get("/health")
def health():
    return {"status": "ok", "model_available": Path(config.MODEL_PATH).exists()}


@router.get("/stats", response_model=schemas.Stats)
def stats(session=Depends(get_session)):
    return records.statistics(session)


@router.post("/transactions", response_model=schemas.TransactionOut, status_code=201)
def create_transaction(body: schemas.TransactionCreate, session=Depends(get_session)):
    transaction = Transaction(reference=body.reference.strip())
    session.add(transaction)
    try:
        session.commit()
    except IntegrityError:
        raise HTTPException(409, "A transaction with this reference already exists")
    return transaction


@router.get("/transactions", response_model=list[schemas.TransactionOut])
def list_transactions(session=Depends(get_session)):
    return session.scalars(select(Transaction).order_by(Transaction.id.desc())).all()


@router.post("/transactions/{transaction_id}/documents", response_model=schemas.DocumentOut, status_code=201)
def upload_document(transaction_id: int, file: UploadFile, session=Depends(get_session)):
    find(session, Transaction, transaction_id)
    name = Path((file.filename or "").replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    if suffix not in config.ALLOWED_SUFFIXES:
        raise HTTPException(415, "Only PDF, PNG and JPEG files are accepted")
    content = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(content) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 10 MB")
    # The stored name is random, so a client-supplied name can never choose the path.
    path = records.stored_path(transaction_id, f"{uuid.uuid4().hex}{suffix}")
    path.write_bytes(content)
    try:
        load_images(path)
    except InvalidDocument as error:
        path.unlink()
        raise HTTPException(422, str(error))
    document = Document(transaction_id=transaction_id, filename=name[:200], path=str(path))
    session.add(document)
    session.commit()
    return document


@router.get("/transactions/{transaction_id}/documents", response_model=list[schemas.DocumentOut])
def list_documents(transaction_id: int, session=Depends(get_session)):
    return find(session, Transaction, transaction_id).documents


@router.post("/documents/{document_id}/process", response_model=schemas.DocumentOut)
def process(document_id: int, category: str | None = None, session=Depends(get_session)):
    document = find(session, Document, document_id)
    if category and category not in config.CATEGORIES:
        raise HTTPException(422, f"category must be one of {config.CATEGORIES}")
    try:
        get_classifier()
    except FileNotFoundError as error:
        raise HTTPException(503, str(error))
    try:
        return records.process_document(session, document, category)
    except InvalidDocument as error:
        raise HTTPException(422, str(error))
    except Exception as error:
        raise HTTPException(500, f"Processing failed: {type(error).__name__}")


@router.get("/documents/{document_id}", response_model=schemas.DocumentDetail)
def get_document(document_id: int, session=Depends(get_session)):
    return find(session, Document, document_id)


@router.get("/documents/{document_id}/entities", response_model=list[schemas.EntityOut])
def get_entities(document_id: int, session=Depends(get_session)):
    return find(session, Document, document_id).entities


@router.post("/transactions/{transaction_id}/verify", response_model=schemas.ReportOut)
def run_verification(transaction_id: int, session=Depends(get_session)):
    transaction = find(session, Transaction, transaction_id)
    try:
        records.run_verification(session, transaction)
    except ValueError as error:
        raise HTTPException(409, str(error))
    return records.build_report(session, transaction)


@router.get("/transactions/{transaction_id}/report", response_model=schemas.ReportOut)
def get_report(transaction_id: int, session=Depends(get_session)):
    report = records.build_report(session, find(session, Transaction, transaction_id))
    if report is None:
        raise HTTPException(404, "No report yet; run verification first")
    return report


def create_app(db_url: str | None = None) -> FastAPI:
    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="TradeDoc AI", version="1.0.0")
    app.state.sessions = make_session_factory(db_url or config.DB_URL)
    app.include_router(router)
    return app


app = create_app()
