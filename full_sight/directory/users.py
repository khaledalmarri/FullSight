"""The user directory, persisted to SQLite.

Full Sight does not authenticate: the account typed into the sidebar is taken
on trust, exactly as the rest of this prototype documents (see
docs/ARCHITECTURE.md). What this module adds is a *directory* — a roster of
known accounts an admin curates — so scheduling a meeting can invite someone
already here instead of a raw typed email, and so the Admin page has something
real to manage. There is deliberately no password column.

The admin boundary works the same way the host check elsewhere does: enforced
in the route by comparing the caller's declared account against `is_admin`, not
by a secret. It keeps the admin workflow honest for a cooperative user base; it
is not access control against a malicious one. A fresh database seeds one
default admin so there is always a way in — see `DEFAULT_ADMIN_ACCOUNT`.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from sqlalchemy import select

from ..db import get_session, init_db
from ..db.models import UserRow

DEFAULT_ADMIN_ACCOUNT = "admin@fullsight.local"
DEFAULT_ADMIN_NAME = "Administrator"


def _uid() -> str:
    return f"u_{uuid.uuid4().hex[:10]}"


@dataclass
class DirectoryUser:
    id: str
    account: str
    name: str
    is_admin: bool = False
    created_at: float = field(default_factory=time.time)
    must_change_password: bool = False

    @classmethod
    def from_row(cls, row: UserRow) -> DirectoryUser:
        return cls(id=row.id, account=row.account, name=row.name,
                   is_admin=row.is_admin, created_at=row.created_at,
                   must_change_password=bool(row.must_change_password))

    def to_dict(self) -> dict:
        """Safe to send to a client: never includes the password hash."""
        return {
            "id": self.id, "account": self.account, "name": self.name,
            "is_admin": self.is_admin, "created_at": self.created_at,
            "must_change_password": self.must_change_password,
        }


class UserDirectory:
    """Database-backed roster, keyed by account (case-insensitive)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    @staticmethod
    def _key(account: str) -> str:
        return account.strip().lower()

    def seed_default_admin(self) -> DirectoryUser:
        """Guarantee one admin with a known password exists, so a fresh install
        can be signed into at all. Flagged `must_change_password` — the default
        is published in the README, which only works if it is replaced."""
        from .passwords import hash_password

        init_db()
        with self._lock:
            existing = self.get(DEFAULT_ADMIN_ACCOUNT)
            if existing:
                return existing
            from .auth import DEFAULT_ADMIN_PASSWORD

            return self.add(
                DEFAULT_ADMIN_ACCOUNT, DEFAULT_ADMIN_NAME, is_admin=True,
                password_hash=hash_password(DEFAULT_ADMIN_PASSWORD),
                must_change_password=True,
            )

    def add(
        self,
        account: str,
        name: str,
        is_admin: bool = False,
        password: str | None = None,
        password_hash: str | None = None,
        must_change_password: bool = False,
    ) -> DirectoryUser:
        """Create an account. Pass `password` for a real one; `password_hash`
        is for callers that already hashed it (seeding)."""
        from .passwords import hash_password

        account = (account or "").strip()
        if not account:
            raise ValueError("account is required")
        if password is not None:
            password_hash = hash_password(password)

        key = self._key(account)
        with self._lock, get_session() as db:
            if db.scalar(select(UserRow).where(UserRow.account_key == key)):
                raise ValueError(f"{account!r} is already in the directory")
            row = UserRow(
                id=_uid(), account=account, account_key=key,
                name=(name or "").strip() or account,
                is_admin=is_admin, created_at=time.time(),
                password_hash=password_hash,
                must_change_password=must_change_password,
            )
            db.add(row)
            db.flush()
            return DirectoryUser.from_row(row)

    def get(self, account: str) -> DirectoryUser | None:
        if not account:
            return None
        with get_session() as db:
            row = db.scalar(select(UserRow).where(UserRow.account_key == self._key(account)))
            return DirectoryUser.from_row(row) if row else None

    def is_admin(self, account: str | None) -> bool:
        if not account:
            return False
        user = self.get(account)
        return bool(user and user.is_admin)

    def remove(self, account: str) -> None:
        """Remove a user. Refuses to remove the directory's last admin —
        otherwise the install could lock itself out of its own Admin page with
        no password-reset path to recover."""
        with self._lock, get_session() as db:
            row = db.scalar(select(UserRow).where(UserRow.account_key == self._key(account)))
            if row is None:
                raise KeyError(account)
            if row.is_admin:
                admin_count = len(list(db.scalars(select(UserRow).where(UserRow.is_admin.is_(True)))))
                if admin_count <= 1:
                    raise ValueError("cannot remove the last remaining admin")
            db.delete(row)

    def list(self) -> list[DirectoryUser]:
        with get_session() as db:
            rows = db.scalars(select(UserRow).order_by(UserRow.created_at))
            return [DirectoryUser.from_row(r) for r in rows]


directory = UserDirectory()
