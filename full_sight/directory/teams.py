"""Teams.

A team is a named set of accounts. Its purpose is scheduling: picking a team
when creating a meeting invites every member at once, which is the difference
between "a session for the whole team" and ticking eight boxes by hand.

Membership is copied into the meeting's `invitees` at scheduling time rather
than resolved live. A meeting records who was invited *then*; changing a team's
membership next month must not quietly rewrite the attendance list of a meeting
that already happened.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from sqlalchemy import select

from ..db import get_session, init_db
from ..db.models import TeamMemberRow, TeamRow, UserRow


def _team_id() -> str:
    return f"t_{uuid.uuid4().hex[:10]}"


@dataclass
class Team:
    id: str
    name: str
    description: str | None
    created_at: float
    created_by: str | None
    members: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "description": self.description,
            "created_at": self.created_at, "created_by": self.created_by,
            "members": self.members,
            "member_accounts": [m["account"] for m in self.members],
        }


def _to_team(row: TeamRow) -> Team:
    return Team(
        id=row.id, name=row.name, description=row.description,
        created_at=row.created_at, created_by=row.created_by,
        members=[
            {"id": m.user.id, "account": m.user.account, "name": m.user.name,
             "is_admin": m.user.is_admin}
            for m in row.members if m.user is not None
        ],
    )


class TeamDirectory:
    def __init__(self) -> None:
        self._lock = threading.RLock()

    def create(self, name: str, description: str | None = None,
               created_by: str | None = None, member_accounts: list[str] | None = None) -> Team:
        init_db()
        name = (name or "").strip()
        if not name:
            raise ValueError("team name is required")
        with self._lock, get_session() as db:
            if db.scalar(select(TeamRow).where(TeamRow.name == name)):
                raise ValueError(f"a team named {name!r} already exists")
            row = TeamRow(
                id=_team_id(), name=name,
                description=(description or "").strip() or None,
                created_at=time.time(), created_by=created_by,
            )
            db.add(row)
            db.flush()
            for account in dict.fromkeys(member_accounts or []):
                user = db.scalar(
                    select(UserRow).where(UserRow.account_key == account.strip().lower())
                )
                # Unknown accounts are skipped rather than failing the whole
                # creation: the team is still useful without them.
                if user is not None:
                    db.add(TeamMemberRow(team_id=row.id, user_id=user.id))
            db.flush()
            db.refresh(row)
            return _to_team(row)

    def list(self) -> list[Team]:
        init_db()
        with get_session() as db:
            return [_to_team(r) for r in db.scalars(select(TeamRow).order_by(TeamRow.created_at))]

    def get(self, team_id: str) -> Team | None:
        with get_session() as db:
            row = db.get(TeamRow, team_id)
            return _to_team(row) if row else None

    def delete(self, team_id: str) -> None:
        with self._lock, get_session() as db:
            row = db.get(TeamRow, team_id)
            if row is None:
                raise KeyError(team_id)
            db.delete(row)

    def rename(self, team_id: str, name: str) -> Team:
        if not name.strip():
            raise ValueError("team name is required")
        with self._lock, get_session() as db:
            row = db.get(TeamRow, team_id)
            if row is None:
                raise KeyError(team_id)
            existing = db.scalar(select(TeamRow).where(TeamRow.name == name.strip()))
            if existing and existing.id != team_id:
                raise ValueError("team name already exists")
            row.name = name.strip()
            db.flush()
            return _to_team(row)

    def set_members(self, team_id: str, accounts: list[str]) -> Team:
        """Replace a team's membership wholesale."""
        with self._lock, get_session() as db:
            row = db.get(TeamRow, team_id)
            if row is None:
                raise KeyError(team_id)
            for existing in list(row.members):
                db.delete(existing)
            db.flush()
            for account in dict.fromkeys(accounts):
                user = db.scalar(
                    select(UserRow).where(UserRow.account_key == account.strip().lower())
                )
                if user is not None:
                    db.add(TeamMemberRow(team_id=row.id, user_id=user.id))
            db.flush()
            db.refresh(row)
            return _to_team(row)


teams = TeamDirectory()
