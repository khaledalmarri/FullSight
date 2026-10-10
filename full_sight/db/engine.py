"""SQLite persistence.

What belongs here and what deliberately does not:

* **In the database** — the catalogue a user browses between meetings: the
  meeting list and its scheduling metadata, the agenda and summary once drafted,
  the uploaded-document manifest, and the user directory. All of it must survive
  a restart, or the Dashboard, Calendar and Admin pages lose their point.

* **Not in the database** — live runtime state: websocket listeners, capture
  threads, the rolling ASR buffer, and the embedding matrix. None of it is
  meaningful after the process that owned it is gone — a half-finished Whisper
  stream cannot be resumed from a row — and the embeddings are already
  persisted to disk as `.npy` beside each meeting, which is the right store for
  a dense matrix.

SQLite because this is a single-host local deployment: no server to run, the
whole database is one file under `data/`, and the SQLAlchemy models move to
Postgres unchanged if it ever needs to be multi-host.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from ..config import settings


class Base(DeclarativeBase):
    pass


_engine = None
_SessionFactory = None


def _database_url() -> str:
    path = Path(settings.database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path}"


def get_engine():
    global _engine, _SessionFactory
    if _engine is None:
        _engine = create_engine(
            _database_url(),
            # The capture thread and the request handlers touch the same
            # connection pool; SQLite's default thread check would reject that.
            connect_args={"check_same_thread": False},
            future=True,
        )

        @event.listens_for(_engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _record):  # noqa: ANN001
            cursor = dbapi_connection.cursor()
            # WAL lets a reader (a page load) run while a writer (a live
            # meeting committing its summary) holds the write lock.
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        _SessionFactory = sessionmaker(bind=_engine, expire_on_commit=False, future=True)

        # Create the schema here rather than leaving it to callers. Writes are
        # deliberately best-effort (a failed save must not take a live meeting
        # down), which means a missing table would fail silently and look like
        # data loss — so no path may reach a query before the tables exist.
        from . import models  # noqa: F401  (registers the mappers)

        Base.metadata.create_all(_engine)
    return _engine


def init_db() -> None:
    """Ensure the database is ready. Idempotent; safe on every startup."""
    get_engine()


def reset_engine() -> None:
    """Drop the cached engine so a new `database_path` takes effect.

    Tests point `settings.database_path` at a temp file and call this; nothing
    in the running application needs it.
    """
    global _engine, _SessionFactory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionFactory = None


@contextmanager
def get_session() -> Iterator[Session]:
    """A transactional scope. Commits on success, rolls back on error."""
    get_engine()
    session = _SessionFactory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
