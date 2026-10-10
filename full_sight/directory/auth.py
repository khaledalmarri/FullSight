"""Sign-in, bearer tokens, and the admin boundary.

This replaces the earlier self-declared-account model: who you are is now
established by a password at login and carried in a token, not asserted in
every request body. Two consequences worth stating:

* The admin check is real. `require_admin` reads the token's user from the
  database and looks at `is_admin` there — a caller cannot name themselves an
  admin the way they previously could by typing an account string.

* Tokens are stored, not self-contained. Signing out, or an admin deleting an
  account, revokes access on the next request rather than leaving a valid
  signed token in circulation until it expires.

What it is still *not*: transport security. The API is loopback-only and runs
over plain HTTP, so a token is as protected as the machine it lives on.
"""

from __future__ import annotations

import secrets
import threading
import time

from sqlalchemy import delete, select

from ..db import get_session, init_db
from ..db.models import AuthTokenRow, UserRow
from .passwords import hash_password, verify_password
from .users import DirectoryUser

TOKEN_TTL_SECONDS = 12 * 60 * 60
"""A working day. Long enough not to interrupt a meeting, short enough that a
token left on a shared machine does not stay useful indefinitely."""

DEFAULT_ADMIN_PASSWORD = "fullsight-admin"
"""Seeded only on a brand-new database, and flagged `must_change_password`.
Documented in the UI and the README precisely so it is changed."""


class AuthError(Exception):
    """Raised for a bad credential or an unusable token."""


class _Auth:
    def __init__(self) -> None:
        self._lock = threading.RLock()

    # ---------------- login ----------------

    def login(self, account: str, password: str) -> tuple[str, DirectoryUser]:
        """Return (token, user) or raise AuthError.

        The failure message is deliberately the same for an unknown account and
        a wrong password: distinguishing them tells an attacker which accounts
        exist.
        """
        init_db()
        account = (account or "").strip()
        with get_session() as db:
            row = db.scalar(select(UserRow).where(UserRow.account_key == account.lower()))
            if row is None or not verify_password(password, row.password_hash):
                raise AuthError("incorrect account or password")

            token = secrets.token_urlsafe(32)
            db.add(AuthTokenRow(
                token=token, user_id=row.id,
                created_at=time.time(), expires_at=time.time() + TOKEN_TTL_SECONDS,
            ))
            return token, DirectoryUser.from_row(row)

    def logout(self, token: str) -> None:
        with get_session() as db:
            db.execute(delete(AuthTokenRow).where(AuthTokenRow.token == token))

    # ---------------- token checks ----------------

    def user_for_token(self, token: str | None) -> DirectoryUser | None:
        """Resolve a bearer token, or None if it is missing, unknown or expired."""
        if not token:
            return None
        with get_session() as db:
            row = db.get(AuthTokenRow, token)
            if row is None:
                return None
            if row.expires_at < time.time():
                db.delete(row)
                return None
            user = db.get(UserRow, row.user_id)
            return DirectoryUser.from_row(user) if user else None

    def purge_expired(self) -> int:
        with get_session() as db:
            result = db.execute(
                delete(AuthTokenRow).where(AuthTokenRow.expires_at < time.time())
            )
            return result.rowcount or 0

    # ---------------- credentials ----------------

    def set_password(self, account: str, password: str) -> None:
        """Set or replace a password, clearing the must-change flag."""
        with self._lock, get_session() as db:
            row = db.scalar(
                select(UserRow).where(UserRow.account_key == account.strip().lower())
            )
            if row is None:
                raise KeyError(account)
            row.password_hash = hash_password(password)
            row.must_change_password = False

    def change_password(self, account: str, current: str, new: str) -> None:
        with self._lock, get_session() as db:
            row = db.scalar(
                select(UserRow).where(UserRow.account_key == account.strip().lower())
            )
            if row is None or not verify_password(current, row.password_hash):
                raise AuthError("current password is incorrect")
            row.password_hash = hash_password(new)
            row.must_change_password = False

    def revoke_all_for(self, user_id: str) -> None:
        """Drop every token for a user — used when their account is removed."""
        with get_session() as db:
            db.execute(delete(AuthTokenRow).where(AuthTokenRow.user_id == user_id))


auth = _Auth()
