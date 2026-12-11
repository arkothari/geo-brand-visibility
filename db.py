import os
from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


def _database_url() -> str:
    url = os.getenv("DATABASE_URL", "sqlite:///./geo.db")
    # Azure and most hosts hand out postgres:// or postgresql://; SQLAlchemy needs the driver named.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


DATABASE_URL = _database_url()
_is_sqlite = DATABASE_URL.startswith("sqlite")

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    connect_args={"check_same_thread": False} if _is_sqlite else {},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def utcnow() -> datetime:
    """Naive UTC, so SQLite and Postgres behave identically."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    import orm  # noqa: F401  (registers the tables on Base.metadata)
    Base.metadata.create_all(engine)
    _add_missing_columns()


# create_all only creates missing tables, so columns added later are added here.
_NEW_COLUMNS = [
    ("usage_events", "cost_usd", "FLOAT"),
    ("usage_events", "tokens_in", "INTEGER"),
    ("usage_events", "tokens_out", "INTEGER"),
    ("user_queries", "status", "VARCHAR(16)"),
    ("user_queries", "cost_usd", "FLOAT"),
]


def _add_missing_columns() -> None:
    from sqlalchemy import inspect, text
    inspector = inspect(engine)
    with engine.begin() as conn:
        for table, column, ddl in _NEW_COLUMNS:
            if table in inspector.get_table_names() and column not in {c["name"] for c in inspector.get_columns(table)}:
                conn.execute(text(f'ALTER TABLE {table} ADD COLUMN {column} {ddl}'))
