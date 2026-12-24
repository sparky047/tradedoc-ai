"""Pydantic models that validate requests and shape responses."""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class TransactionCreate(BaseModel):
    reference: str = Field(min_length=1, max_length=60, pattern=r"^[A-Za-z0-9 _./-]+$")


class TransactionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    reference: str
    created_at: datetime


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    transaction_id: int
    filename: str
    status: str
    category: str | None
    predicted_category: str | None
    category_source: str | None
    confidence: float | None
    ocr_confidence: float | None
    message: str | None


class DocumentDetail(DocumentOut):
    ocr_text: str | None


class EntityOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    name: str
    value: str | float | int | None
    confidence: float
    source_text: str
    page: int
    status: str


class CheckOut(BaseModel):
    check: str
    field: str
    documents: list[str]
    values: dict
    status: str
    explanation: str
    evidence: dict


class ReportOut(BaseModel):
    transaction_id: int
    reference: str
    generated_at: str
    summary: dict
    warnings: list[str]
    results: list[CheckOut]
    disclaimer: str


class Stats(BaseModel):
    transactions: int
    documents: int
    processed: int
    needs_review: int
    failed: int
    discrepancies: int
