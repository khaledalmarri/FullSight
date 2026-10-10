"""Tables.

JSON columns hold the shapes the API already speaks (agenda items, summary,
invitee lists). They are written and read as whole documents, never queried
field-by-field, so normalising them into separate tables would buy nothing and
cost a join on every page load.
"""

from __future__ import annotations

import time

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .engine import Base


class UserRow(Base):
    """An account that can sign in. `password_hash` is a scrypt digest with its
    parameters and salt embedded — never a recoverable password."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    account: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    account_key: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    """Lower-cased `account`, so lookups are case-insensitive without scanning."""
    name: Mapped[str] = mapped_column(String(200))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    password_hash: Mapped[str | None] = mapped_column(String(300), nullable=True)
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=False)
    """Set on the seeded admin and on any account an admin creates with a
    temporary password, so the UI can prompt for a replacement."""

    teams: Mapped[list[TeamMemberRow]] = relationship(
        back_populates="user", cascade="all, delete-orphan", lazy="selectin",
    )


class AuthTokenRow(Base):
    """A bearer token issued at login.

    Stored rather than self-contained (JWT) so that signing out, or an admin
    removing an account, revokes access immediately instead of waiting for an
    expiry the server cannot withdraw.
    """

    __tablename__ = "auth_tokens"

    token: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    expires_at: Mapped[float] = mapped_column(Float, index=True)


class TeamRow(Base):
    """A named group. Scheduling a meeting for a team invites every member,
    which is the whole point of having them."""

    __tablename__ = "teams"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    description: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    created_by: Mapped[str | None] = mapped_column(String(320), nullable=True)

    members: Mapped[list[TeamMemberRow]] = relationship(
        back_populates="team", cascade="all, delete-orphan", lazy="selectin",
    )


class TeamMemberRow(Base):
    __tablename__ = "team_members"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team_id: Mapped[str] = mapped_column(ForeignKey("teams.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)

    team: Mapped[TeamRow] = relationship(back_populates="members")
    user: Mapped[UserRow] = relationship(back_populates="teams")


class MeetingRow(Base):
    __tablename__ = "meetings"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(String(500))
    created_at: Mapped[float] = mapped_column(Float, default=time.time, index=True)
    scheduled_start: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    scheduled_end: Mapped[float | None] = mapped_column(Float, nullable=True)
    organizer: Mapped[str | None] = mapped_column(String(320), nullable=True, index=True)
    place: Mapped[str | None] = mapped_column(String(500), nullable=True)
    team_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    """Set when the meeting was scheduled for a whole team; its members were
    copied into `invitees` at that moment, so later membership changes do not
    silently rewrite who was invited to a past meeting."""

    state: Mapped[str] = mapped_column(String(20), default="prepared")
    """prepared | live | paused | ended | cancelled. A row reloaded after a restart is never 'live':
    the process that was capturing is gone, so SessionManager downgrades it."""

    asr_condition: Mapped[str] = mapped_column(String(20), default="baseline")

    invitees: Mapped[list] = mapped_column(JSON, default=list)
    declined_by: Mapped[list] = mapped_column(JSON, default=list)
    agenda: Mapped[list] = mapped_column(JSON, default=list)
    summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    speakers: Mapped[dict] = mapped_column(JSON, default=dict)

    transcript_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    """The committed transcript, flattened for the record. The live segment
    objects stay in memory; this is what survives for a finished meeting."""

    documents: Mapped[list[DocumentRow]] = relationship(
        back_populates="meeting", cascade="all, delete-orphan", lazy="selectin",
    )


class DocumentRow(Base):
    """One uploaded file's extraction result. The file itself stays on disk
    under data/uploads/<meeting id>/ and the embeddings under data/index/."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    meeting_id: Mapped[str] = mapped_column(ForeignKey("meetings.id"), index=True)
    filename: Mapped[str] = mapped_column(String(500))
    path: Mapped[str] = mapped_column(String(1000))
    page_count: Mapped[int] = mapped_column(Integer, default=0)
    unit_count: Mapped[int] = mapped_column(Integer, default=0)
    chars: Mapped[int] = mapped_column(Integer, default=0)
    ocr_pages: Mapped[list] = mapped_column(JSON, default=list)
    error: Mapped[str | None] = mapped_column(String(1000), nullable=True)

    meeting: Mapped[MeetingRow] = relationship(back_populates="documents")


class MeetingRecordRow(Base):
    """Versioned durable content, added without changing existing SQLite tables."""

    __tablename__ = "meeting_records"
    meeting_id: Mapped[str] = mapped_column(
        ForeignKey("meetings.id", ondelete="CASCADE"), primary_key=True,
    )
    content: Mapped[dict] = mapped_column(JSON, default=dict)
