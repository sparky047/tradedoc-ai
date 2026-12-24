"""SQLite schema: transactions -> documents -> extracted entities; transactions -> verification results."""
from datetime import datetime, timezone

from sqlalchemy import JSON, ForeignKey, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker


def now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    __tablename__ = "transactions"
    id: Mapped[int] = mapped_column(primary_key=True)
    reference: Mapped[str] = mapped_column(unique=True)
    created_at: Mapped[datetime] = mapped_column(default=now)
    documents: Mapped[list["Document"]] = relationship(cascade="all, delete-orphan", order_by="Document.id")
    results: Mapped[list["VerificationResult"]] = relationship(cascade="all, delete-orphan",
                                                              order_by="VerificationResult.id")


class Document(Base):
    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(primary_key=True)
    transaction_id: Mapped[int] = mapped_column(ForeignKey("transactions.id", ondelete="CASCADE"))
    filename: Mapped[str]
    path: Mapped[str]
    status: Mapped[str] = mapped_column(default="uploaded")  # uploaded | processed | needs_review | failed
    category: Mapped[str | None]
    predicted_category: Mapped[str | None]
    category_source: Mapped[str | None]
    confidence: Mapped[float | None]
    ocr_text: Mapped[str | None]
    ocr_confidence: Mapped[float | None]
    message: Mapped[str | None]
    uploaded_at: Mapped[datetime] = mapped_column(default=now)
    entities: Mapped[list["ExtractedEntity"]] = relationship(cascade="all, delete-orphan")


class ExtractedEntity(Base):
    __tablename__ = "extracted_entities"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    name: Mapped[str]
    value: Mapped[object | None] = mapped_column(JSON)
    confidence: Mapped[float]
    source_text: Mapped[str]
    page: Mapped[int]
    status: Mapped[str]


class VerificationResult(Base):
    __tablename__ = "verification_results"
    id: Mapped[int] = mapped_column(primary_key=True)
    transaction_id: Mapped[int] = mapped_column(ForeignKey("transactions.id", ondelete="CASCADE"))
    check: Mapped[str]
    status: Mapped[str]
    payload: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=now)


def make_session_factory(url: str) -> sessionmaker:
    engine = create_engine(url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)
