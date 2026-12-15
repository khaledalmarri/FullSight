"""FastAPI prototype.

Shape of the interface, following the deliverables list (§3):

  POST /api/sessions                      create a meeting
  POST /api/sessions/{id}/documents       upload .docx/.pdf/.pptx
  POST /api/sessions/{id}/agenda          draft a source-linked bilingual agenda
  PATCH /api/sessions/{id}/agenda/{item}  edit an agenda item
  POST /api/sessions/{id}/join            join; returns a participant id
  POST /api/sessions/{id}/start           host-controlled audio capture
  POST /api/sessions/{id}/stop            end capture
  POST /api/sessions/{id}/ask             evidence-linked in-meeting answer
  POST /api/sessions/{id}/diarize         speaker turns over the recording
  POST /api/sessions/{id}/speakers        map a label to an account (asserted)
  POST /api/sessions/{id}/summary         draft, edit, approve, synthesise
  WS   /ws/{id}?participant=...           captions in the chosen language

Only the host may start capture or approve a summary; those checks live in the
route rather than the UI.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
from pathlib import Path
from typing import Any

from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from ..asr.whisper_backend import resolve_backend, resolve_model_id
from ..audio.sources import list_input_devices, open_source
from ..config import settings
from ..db import init_db
from ..device import resolve_llm_backend, resolve_tts_backend, torch_device
from ..directory import directory
from ..directory.auth import AuthError, auth
from ..directory.passwords import WeakPasswordError
from ..directory.teams import teams
from ..directory.users import DEFAULT_ADMIN_ACCOUNT
from ..ingest.extract import SUPPORTED_SUFFIXES, ocr_available
from ..session.meeting import MeetingSession, manager

log = logging.getLogger(__name__)


def _asr_backend_in_use() -> str:
    """The runtime the live arm resolves to, e.g. 'cohere' for a Cohere fine-tune."""
    try:
        return resolve_backend(settings.asr_condition, settings.asr_backend)
    except (ValueError, FileNotFoundError) as exc:
        return f"misconfigured: {exc}"


def _asr_model_in_use() -> str:
    """The weights the live arm loads, e.g. a local fine-tune's folder name."""
    try:
        return resolve_model_id(settings.asr_condition, _asr_backend_in_use())
    except (ValueError, FileNotFoundError):
        return ""


def _default_admin_unchanged() -> bool:
    try:
        admin = directory.get(DEFAULT_ADMIN_ACCOUNT)
    except Exception:
        return False
    return bool(admin and admin.must_change_password)


def _as_epoch(value) -> float | None:
    """Coerce a scheduling field to epoch seconds, or None.

    The client sends `Date.getTime() / 1000`; anything unparseable is treated as
    "no fixed time" rather than a 400, since a malformed schedule should degrade
    to an ad hoc meeting, not block creating it.
    """
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def create_app() -> FastAPI:
    app = FastAPI(title="Full Sight", version="0.1.0")

    # The Next.js frontend runs as its own service on another port, so the
    # browser calls this API cross-origin. The allowed origins are localhost
    # only, matching the rest of the prototype's loopback-only posture.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def _startup() -> None:
        """Bring the stored catalogue back. Without this a restart would look
        like every meeting had been deleted."""
        init_db()
        directory.seed_default_admin()
        manager.load()

    # ------------------------------------------------------------------ #

    def get_session(session_id: str) -> MeetingSession:
        try:
            return manager.get(session_id)
        except KeyError as exc:
            raise HTTPException(404, f"no such session: {session_id}") from exc

    def run_blocking(fn, *args, **kw):
        """Run a model call off the event loop so captions keep flowing."""
        return asyncio.get_running_loop().run_in_executor(None, lambda: fn(*args, **kw))

    # ------------------------------------------------------------------ #
    # service information & environment
    # ------------------------------------------------------------------ #

    @app.get("/")
    async def index() -> dict:
        return {
            "service": "Full Sight API",
            "message": "Open the Next.js frontend to use Full Sight (default: http://localhost:3000).",
        }

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "asr_backend": _asr_backend_in_use(),
            "asr_condition": settings.asr_condition,
            "asr_model": _asr_model_in_use(),
            "asr_language": settings.asr_language or "auto",
            "device": torch_device(),
            "llm_backend": resolve_llm_backend(settings.llm_backend),
            "llm_model": settings.llm_model,
            "ocr_available": ocr_available(),
            "supported_uploads": sorted(SUPPORTED_SUFFIXES),
            "audio_devices": list_input_devices(),
            # Shown on the login page only while the seeded admin still has the
            # published default password; afterwards the hint would just
            # advertise the admin account name.
            "default_admin_account": DEFAULT_ADMIN_ACCOUNT if _default_admin_unchanged() else None,
            "tts_backend": resolve_tts_backend(settings.tts_backend),
            "embedding_model": settings.embedding_model,
        }

    # ------------------------------------------------------------------ #
    # authentication
    # ------------------------------------------------------------------ #

    def _bearer(authorization: str | None) -> str | None:
        if not authorization:
            return None
        scheme, _, token = authorization.partition(" ")
        return token.strip() if scheme.lower() == "bearer" and token.strip() else None

    def current_user(authorization: str | None = Header(default=None)):
        """Resolve the signed-in user, or 401.

        Identity comes from the token, never from a field the caller supplies —
        which is what makes the admin check below meaningful.
        """
        user = auth.user_for_token(_bearer(authorization))
        if user is None:
            raise HTTPException(401, "sign in to continue")
        return user

    def current_admin(user=Depends(current_user)):
        if not user.is_admin:
            raise HTTPException(403, "this action is restricted to admins")
        return user

    def accessible(session_id: str, user=Depends(current_user)) -> MeetingSession:
        session = get_session(session_id)
        if not session.can_access(user.account):
            raise HTTPException(403, "this meeting is available only to invited accounts")
        return session

    def organizer(session_id: str, user=Depends(current_user)) -> MeetingSession:
        session = accessible(session_id, user)
        if (session.organizer or "").lower() != user.account.lower():
            raise HTTPException(403, "only the organizer may do this")
        if session.state == "cancelled":
            raise HTTPException(409, "meeting is cancelled")
        return session

    def setup(session_id: str, user=Depends(current_user)) -> MeetingSession:
        session = organizer(session_id, user)
        if session.state != "prepared":
            raise HTTPException(409, "meeting setup can only change before capture starts")
        return session

    def require_host(session: MeetingSession, participant_id: str | None, user) -> None:
        organizer(session.id, user)
        if participant_id:
            p = session.participants.get(participant_id)
            if p is None:
                raise HTTPException(404, "unknown participant")
            if p.account != user.account or not p.is_host:
                raise HTTPException(403, "participant does not belong to the organizer")

    def document(session: MeetingSession, filename: str):
        doc = next((d for d in session.documents if d.filename == filename), None)
        if doc is None:
            raise HTTPException(404, "document not found")
        return doc

    @app.post("/api/auth/login")
    async def login(payload: dict = Body(default={})) -> dict:
        try:
            token, user = await run_blocking(
                auth.login,
                (payload.get("account") or "").strip(),
                payload.get("password") or "",
            )
        except AuthError as exc:
            raise HTTPException(401, str(exc)) from exc
        return {"token": token, "user": user.to_dict()}

    @app.post("/api/auth/logout")
    async def logout(authorization: str | None = Header(default=None)) -> dict:
        token = _bearer(authorization)
        if token:
            auth.logout(token)
        return {"ok": True}

    @app.get("/api/auth/me")
    async def whoami(user=Depends(current_user)) -> dict:
        return user.to_dict()

    @app.post("/api/auth/password")
    async def change_password(payload: dict = Body(...), user=Depends(current_user)) -> dict:
        try:
            await run_blocking(
                auth.change_password,
                user.account,
                payload.get("current_password") or "",
                payload.get("new_password") or "",
            )
        except AuthError as exc:
            raise HTTPException(400, str(exc)) from exc
        except WeakPasswordError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True}

    # ------------------------------------------------------------------ #
    # user directory (admin-managed)
    # ------------------------------------------------------------------ #

    @app.get("/api/users")
    async def list_users(invitable: bool = False, user=Depends(current_user)) -> list[dict]:
        return [u.to_dict() for u in directory.list() if not (invitable and u.is_admin)]

    @app.post("/api/users")
    async def create_user(payload: dict = Body(default={}), admin=Depends(current_admin)) -> dict:
        # An account with no password can never be signed into, so creating one
        # is always a mistake — better to refuse than to leave a dead row that
        # looks like a working account in the directory.
        if not (payload.get("password") or "").strip():
            raise HTTPException(400, "a password is required to create an account")
        try:
            created = await run_blocking(
                directory.add,
                payload.get("account") or "",
                payload.get("name") or "",
                bool(payload.get("is_admin")),
                payload.get("password") or None,
            )
        except WeakPasswordError as exc:
            raise HTTPException(400, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return created.to_dict()

    @app.delete("/api/users/{account}")
    async def delete_user(account: str, admin=Depends(current_admin)) -> dict:
        existing = directory.get(account)
        try:
            directory.remove(account)
        except KeyError as exc:
            raise HTTPException(404, f"no such user: {account}") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        # Their tokens must stop working now, not whenever they would expire.
        if existing is not None:
            auth.revoke_all_for(existing.id)
        return {"removed": account}

    @app.post("/api/users/{account}/password")
    async def admin_set_password(
        account: str, payload: dict = Body(...), admin=Depends(current_admin),
    ) -> dict:
        try:
            await run_blocking(auth.set_password, account, payload.get("password") or "")
        except KeyError as exc:
            raise HTTPException(404, f"no such user: {account}") from exc
        except WeakPasswordError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True}

    # ------------------------------------------------------------------ #
    # teams
    # ------------------------------------------------------------------ #

    def team_member_accounts(payload: dict) -> list[str]:
        members = payload.get("members")
        accounts = [str(a) for a in members] if isinstance(members, list) else []
        # Teams expand into meeting invitations, and administrators are not invitable.
        if any(directory.is_admin(a.strip()) for a in accounts):
            raise HTTPException(400, "Administrator accounts cannot be team members")
        return accounts

    @app.get("/api/teams")
    async def list_teams(user=Depends(current_user)) -> list[dict]:
        return [t.to_dict() for t in teams.list()]

    @app.post("/api/teams")
    async def create_team(payload: dict = Body(default={}), user=Depends(current_user)) -> dict:
        member_accounts = team_member_accounts(payload)
        try:
            team = teams.create(
                name=payload.get("name") or "",
                description=payload.get("description"),
                created_by=user.account,
                member_accounts=member_accounts,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return team.to_dict()

    @app.put("/api/teams/{team_id}/members")
    async def set_team_members(
        team_id: str, payload: dict = Body(...), admin=Depends(current_admin),
    ) -> dict:
        member_accounts = team_member_accounts(payload)
        try:
            team = teams.set_members(team_id, member_accounts)
        except KeyError as exc:
            raise HTTPException(404, f"no such team: {team_id}") from exc
        return team.to_dict()

    @app.patch("/api/teams/{team_id}")
    async def rename_team(team_id: str, payload: dict = Body(...), admin=Depends(current_admin)) -> dict:
        try:
            return teams.rename(team_id, str(payload.get("name", ""))).to_dict()
        except KeyError as exc:
            raise HTTPException(404, "team not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/teams/{team_id}")
    async def delete_team(team_id: str, admin=Depends(current_admin)) -> dict:
        try:
            teams.delete(team_id)
        except KeyError as exc:
            raise HTTPException(404, f"no such team: {team_id}") from exc
        return {"deleted": team_id}

    # ------------------------------------------------------------------ #
    # sessions
    # ------------------------------------------------------------------ #

    @app.post("/api/sessions")
    async def create_session(payload: dict = Body(default={}), user=Depends(current_user)) -> dict:
        invitees = payload.get("invitees")
        invitee_list = (
            [str(a).strip() for a in invitees if str(a).strip()]
            if isinstance(invitees, list) else []
        )

        if any(directory.is_admin(account) for account in invitee_list):
            raise HTTPException(400, "Administrator accounts cannot be invited to meetings")

        # Scheduling for a team is the point of having teams: its members are
        # copied in now, so later membership changes never rewrite who was
        # invited to a meeting that already happened.
        team_id = (payload.get("team_id") or "").strip() or None
        if team_id:
            team = teams.get(team_id)
            if team is None:
                raise HTTPException(404, f"no such team: {team_id}")
            invitee_list.extend(m["account"] for m in team.members if not directory.is_admin(m["account"]))

        s = manager.create(
            title=payload.get("title") or "Untitled meeting",
            scheduled_start=_as_epoch(payload.get("scheduled_start")),
            scheduled_end=_as_epoch(payload.get("scheduled_end")),
            # The organizer is whoever is signed in, not a field they can set.
            organizer=user.account,
            place=(payload.get("place") or "").strip() or None,
            invitees=invitee_list or None,
            team_id=team_id,
            # A draft stays private to the organizer until documents are added,
            # the agenda reviewed, and the meeting confirmed.
            confirmed=not payload.get("draft"),
        )
        return s.to_dict()

    @app.get("/api/sessions")
    async def list_sessions(user=Depends(current_user)) -> list[dict]:
        return [row for row in manager.list() if manager.get(row["id"]).can_access(user.account)]

    @app.get("/api/sessions/{session_id}")
    async def session_detail(s=Depends(accessible), user=Depends(current_user)) -> dict:
        return s.for_viewer(user.account)

    @app.patch("/api/sessions/{session_id}")
    async def edit_session(payload: dict = Body(...), s=Depends(setup)) -> dict:
        if "invitees" in payload and any(directory.is_admin(str(a).strip()) for a in payload["invitees"]):
            raise HTTPException(400, "Administrator accounts cannot be invited to meetings")
        for key in ("title", "place"):
            if key in payload:
                setattr(s, key, str(payload[key] or "").strip())
        for key in ("scheduled_start", "scheduled_end"):
            if key in payload:
                setattr(s, key, _as_epoch(payload[key]))
        if "invitees" in payload:
            s.invitees = list(dict.fromkeys(str(a).strip() for a in payload["invitees"]))
        s._emit({"type": "setup"})
        return s.to_dict()

    @app.post("/api/sessions/{session_id}/confirm")
    async def confirm_session(s=Depends(setup)) -> dict:
        """Publish a draft. Confirming is the organizer's approval of the agenda
        they just reviewed, so a pending agenda is approved with it."""
        if s.agenda and s.agenda_status != "approved":
            s.agenda_status = "approved"
        s.confirmed = True
        s._emit({"type": "setup"})
        return s.to_dict()

    @app.post("/api/sessions/{session_id}/cancel")
    async def cancel_session(s=Depends(organizer)) -> dict:
        if s.state not in ("prepared", "paused"):
            raise HTTPException(409, "pause capture first; ended meetings cannot be cancelled")
        s.state = "cancelled"
        s._emit({"type": "state", "state": "cancelled"})
        return {"state": s.state}

    @app.post("/api/sessions/{session_id}/join")
    async def join(payload: dict = Body(default={}), s=Depends(accessible),
                   user=Depends(current_user)) -> dict:
        if s.state == "cancelled":
            raise HTTPException(409, "meeting is cancelled")
        if not s.confirmed:
            raise HTTPException(409, "confirm the meeting before joining")
        p = s.join(account=user.account)
        return {"participant": p.to_dict(), "session": s.for_viewer(user.account)}

    @app.post("/api/sessions/{session_id}/decline")
    async def decline_session(s=Depends(accessible), user=Depends(current_user)) -> dict:
        s.decline(user.account)
        return {"declined_by": sorted(s.declined_by)}

    @app.post("/api/sessions/{session_id}/undecline")
    async def undecline_session(s=Depends(accessible), user=Depends(current_user)) -> dict:
        s.undecline(user.account)
        return {"declined_by": sorted(s.declined_by)}

    # ------------------------------------------------------------------ #
    # documents & agenda
    # ------------------------------------------------------------------ #

    @app.post("/api/sessions/{session_id}/documents")
    async def upload_documents(
        session_id: str, files: list[UploadFile] = File(...),
        role: str | None = Query(default=None), s=Depends(setup),
    ) -> dict:
        if role not in (None, "main", "supporting"):
            raise HTTPException(400, "role must be 'main' or 'supporting'")
        if role == "main" and len(files) != 1:
            raise HTTPException(400, "exactly one main document can be uploaded")
        target = settings.uploads_dir / s.id
        target.mkdir(parents=True, exist_ok=True)

        results = []
        for f in files:
            name = Path(f.filename or "upload").name
            if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
                results.append({"filename": name, "error": "unsupported file type"})
                continue
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(dir=target) as staging:
                dest = Path(staging) / name
                with dest.open("wb") as out:
                    shutil.copyfileobj(f.file, out)
                doc = await run_blocking(s.add_document, dest, role)
                if not doc.error:
                    final = target / name
                    shutil.move(str(dest), final)
                    doc.path = str(final)
                    s._emit({"type": "documents"})
            results.append({
                "filename": doc.filename, "pages": doc.page_count,
                "role": "main" if doc.filename == s.main_document else "supporting",
                "units": len(doc.units), "chars": doc.chars,
                "ocr_pages": doc.ocr_pages, "error": doc.error,
            })
        return {"documents": results, "indexed_passages": len(s.store)}

    @app.post("/api/sessions/{session_id}/agenda")
    async def build_agenda(session_id: str, payload: dict = Body(default={}), s=Depends(setup)) -> dict:
        if not any(d.units for d in s.documents):
            raise HTTPException(400, "upload at least one readable document first")
        items = await run_blocking(s.build_agenda, int(payload.get("n_items", 5)))
        return {"agenda": s.agenda_list(), "count": len(items)}

    @app.delete("/api/sessions/{session_id}/agenda/{item_id}")
    async def remove_agenda_item(item_id: str, s=Depends(setup)) -> dict:
        if not s.remove_agenda_item(item_id):
            raise HTTPException(404, "no such agenda item")
        return {"agenda": s.agenda_list()}

    @app.post("/api/sessions/{session_id}/agenda/rewrite")
    async def rewrite_agenda(payload: dict = Body(...), s=Depends(setup)) -> dict:
        instruction = str(payload.get("instruction") or "").strip()
        if not instruction:
            raise HTTPException(400, "describe how the agenda should change")
        if not any(d.units for d in s.documents):
            raise HTTPException(400, "upload documents first")
        items = await run_blocking(s.rewrite_agenda, instruction)
        if not items:
            raise HTTPException(502, "the model did not return a usable agenda; the current one is unchanged")
        return {"agenda": s.agenda_list(), "count": len(items)}

    @app.patch("/api/sessions/{session_id}/agenda/{item_id}")
    async def edit_agenda(session_id: str, item_id: str, payload: dict = Body(...), s=Depends(setup)) -> dict:
        item = s.edit_agenda_item(item_id, **payload)
        if item is None:
            raise HTTPException(404, "no such agenda item")
        return {"agenda": s.agenda_list()}

    # ------------------------------------------------------------------ #
    # capture
    # ------------------------------------------------------------------ #

    @app.post("/api/sessions/{session_id}/start")
    async def start_capture(session_id: str, payload: dict = Body(default={}), s=Depends(organizer), user=Depends(current_user)) -> dict:
        require_host(s, payload.get("participant_id"), user)

        kind = (payload.get("source") or "file").lower()
        kwargs: dict[str, Any] = {}
        if kind == "file":
            path = payload.get("path")
            if not path:
                raise HTTPException(400, "source='file' needs a path")
            p = Path(path).expanduser()
            if not p.exists():
                raise HTTPException(404, f"audio file not found: {p}")
            kwargs = {"path": str(p), "realtime": bool(payload.get("realtime", True))}
        elif kind in ("mic", "loopback"):
            kwargs = {"device": payload.get("device")}
        elif kind == "mixed":
            kwargs = {
                "mic_device": payload.get("mic_device"),
                "loopback_device": payload.get("loopback_device"),
            }
        else:
            raise HTTPException(400, f"unknown source {kind!r}")

        if payload.get("asr_condition") in ("baseline", "adapted"):
            s.asr_condition = payload["asr_condition"]

        try:
            source = await run_blocking(open_source, kind, **kwargs)
            await run_blocking(s.start, source, record=False)
        except Exception as exc:
            raise HTTPException(400, f"{type(exc).__name__}: {exc}") from exc
        return {"state": s.state, "source": kind, "asr_condition": s.asr_condition}

    @app.post("/api/sessions/{session_id}/stop")
    async def stop_capture(session_id: str, payload: dict = Body(default={}), s=Depends(organizer), user=Depends(current_user)) -> dict:
        require_host(s, payload.get("participant_id"), user)
        await run_blocking(s.stop)
        return {"state": s.state, "segments": len(s.segments), "latency": s.latency_stats()}

    # ------------------------------------------------------------------ #
    # questions
    # ------------------------------------------------------------------ #

    @app.get("/api/sessions/{session_id}/questions")
    async def history(s=Depends(accessible), user=Depends(current_user)) -> list[dict]:
        return s.private_history.get(user.account, [])

    @app.post("/api/sessions/{session_id}/ask")
    async def ask(payload: dict = Body(...), s=Depends(accessible),
                  user=Depends(current_user)) -> dict:
        question = str(payload.get("question") or "").strip()
        if not question:
            raise HTTPException(400, "question is required")
        if payload.get("web_search"):
            # Provider selection and data egress remain deployment decisions.
            raise HTTPException(409, "External search is not configured or approved for this deployment. Turn web search off to ask meeting sources.")
        await run_blocking(s.ask, question, user.account)
        return s.private_history[user.account][-1]

    # ------------------------------------------------------------------ #
    # speakers
    # ------------------------------------------------------------------ #

    @app.post("/api/sessions/{session_id}/diarize")
    async def diarize(session_id: str, payload: dict = Body(default={}), s=Depends(organizer)) -> dict:
        n = payload.get("num_speakers")
        count = await run_blocking(s.diarize, int(n) if n else None)
        return {"speakers_found": count, "transcript": s.transcript_for("original")}

    @app.post("/api/sessions/{session_id}/speakers")
    async def map_speaker(session_id: str, payload: dict = Body(...), s=Depends(organizer), user=Depends(current_user)) -> dict:
        label, account = payload.get("label"), payload.get("account")
        if not label or not account:
            raise HTTPException(400, "label and account are required")
        return s.map_speaker(label, account, by=user.account)

    # ------------------------------------------------------------------ #
    # summary
    # ------------------------------------------------------------------ #

    @app.post("/api/sessions/{session_id}/summary")
    async def build_summary(session_id: str, s=Depends(organizer)) -> dict:
        if not s.segments:
            raise HTTPException(400, "no transcript to summarise")
        await run_blocking(s.build_summary)
        return {"summary": s.summary_dict()}

    @app.patch("/api/sessions/{session_id}/summary")
    async def edit_summary(session_id: str, payload: dict = Body(...), s=Depends(organizer)) -> dict:
        s.edit_summary(payload)
        return {"summary": s.summary_dict()}

    @app.post("/api/sessions/{session_id}/summary/approve")
    async def approve_summary(session_id: str, payload: dict = Body(default={}), s=Depends(organizer), user=Depends(current_user)) -> dict:
        require_host(s, payload.get("participant_id"), user)
        try:
            s.approve_summary()
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"summary": s.summary_dict()}

    @app.post("/api/sessions/{session_id}/summary/audio")
    async def synthesise_summary(session_id: str, payload: dict = Body(default={}), s=Depends(organizer)) -> dict:
        try:
            paths = await run_blocking(s.synthesise_summary)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
        return {"audio": {k: Path(v).name for k, v in paths.items()},
                "summary": s.summary_dict()}

    @app.get("/api/audio/{filename}")
    async def get_audio(filename: str, user=Depends(current_user)) -> FileResponse:
        for row in manager.list():
            session = manager.get(row["id"])
            summary = session.summary
            if (session.can_access(user.account) and summary and summary.approved
                    and filename in [Path(p).name for p in (summary.audio_ar, summary.audio_en) if p]):
                path = settings.outputs_dir / filename
                if path.is_file():
                    return FileResponse(path, filename=filename, headers={"Cache-Control": "no-store"})
        raise HTTPException(404, "approved audio not found")

    def _minutes_meta(s) -> dict:  # noqa: ANN001
        """Header details for exported minutes: when, where, who."""
        spoken = [seg for seg in s.segments if seg.text.strip()]
        people = s.people()
        return {
            "start": s.scheduled_start or (spoken[0].created_at if spoken else s.created_at),
            "end": s.scheduled_end if s.scheduled_start else None,
            "recorded_seconds": (spoken[-1].end - spoken[0].start) if spoken else None,
            "place": s.place,
            "organizer": next((p["name"] for p in people if p["organizer"]), None),
            "attendees": [p["name"] for p in people if not p["organizer"]],
        }

    @app.get("/api/sessions/{session_id}/summary/pdf")
    async def summary_pdf(language: str = Query("en", pattern="^(en|ar)$"),
                          s=Depends(accessible)) -> Response:
        if not s.summary or not s.summary.approved:
            raise HTTPException(409, "summary must be approved before download")
        from ..web.outputs import render_summary_pdf
        data = await run_blocking(render_summary_pdf, s.title, s.summary, language,
                                  await run_blocking(_minutes_meta, s), s.highlights)
        return Response(data, media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="summary-{language}.pdf"',
            "Cache-Control": "no-store",
        })

    # ------------------------------------------------------------------ #
    # transcript & websocket
    # ------------------------------------------------------------------ #

    @app.get("/api/sessions/{session_id}/transcript")
    async def transcript(
        session_id: str, language: str = Query("original", pattern="^(original|ar|en)$"), s=Depends(accessible)
    ) -> dict:
        return {"segments": await run_blocking(s.transcript_for, language)}

    @app.post("/api/sessions/{session_id}/end")
    async def end_meeting(s=Depends(organizer)) -> dict:
        try:
            await run_blocking(s.end)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"state": s.state, "summary": s.summary_dict()}

    @app.patch("/api/sessions/{session_id}/transcript/{segment_id}")
    async def correct_transcript(segment_id: str, payload: dict = Body(...),
                                 s=Depends(organizer)) -> dict:
        text = str(payload.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "text is required")
        try:
            s.correct_segment(segment_id, text)
        except KeyError as exc:
            raise HTTPException(404, "segment not found") from exc
        return {"segments": s.transcript_for("original")}

    @app.post("/api/sessions/{session_id}/agenda/approve")
    async def approve_agenda(s=Depends(setup)) -> dict:
        if not s.agenda:
            raise HTTPException(400, "no agenda to approve")
        s.agenda_status = "approved"
        s._emit({"type": "agenda"})
        return {"agenda_status": s.agenda_status}

    @app.post("/api/sessions/{session_id}/agenda/reuse")
    async def reuse_agenda(payload: dict = Body(...), s=Depends(setup),
                           user=Depends(current_user)) -> dict:
        from dataclasses import replace

        from ..types import AgendaItem, _uid
        previous = accessible(str(payload.get("previous_id", "")), user)
        if previous.id == s.id:
            raise HTTPException(400, "choose a previous meeting")
        if payload.get("include_agenda", True) and previous.agenda_status != "approved":
            raise HTTPException(409, "previous agenda must be approved")
        actions = previous.summary.actions if previous.summary and previous.summary.approved else []
        for index in payload.get("action_indices", []):
            if not isinstance(index, int) or index < 0 or index >= len(actions):
                raise HTTPException(400, "invalid previous action")
        if payload.get("include_agenda", True):
            s.agenda = [replace(item, id=_uid("ag"), covered=False) for item in previous.agenda]
        for index in payload.get("action_indices", []):
            action = actions[index]
            s.agenda.append(AgendaItem(id=_uid("ag"), title_ar=action.description_ar,
                                      title_en=action.description_en,
                                      citations=[f"{previous.title}: action {index + 1}"]))
        s.agenda_status = "draft"
        s._emit({"type": "agenda"})
        return {"agenda": s.agenda_list()}

    @app.put("/api/sessions/{session_id}/documents/{filename}/main")
    async def main_document(filename: str, s=Depends(setup)) -> dict:
        document(s, filename)
        s.main_document = filename
        s.invalidate_agenda()
        s._emit({"type": "documents"})
        return {"documents": s.document_list()}

    @app.put("/api/sessions/{session_id}/documents/{filename}/role")
    async def document_role(filename: str, payload: dict = Body(...), s=Depends(setup)) -> dict:
        document(s, filename)
        try:
            s.set_document_role(filename, str(payload.get("role", "")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"documents": s.document_list(), "agenda_status": s.agenda_status}

    @app.delete("/api/sessions/{session_id}/documents/{filename}")
    async def remove_document(filename: str, s=Depends(setup)) -> dict:
        document(s, filename)
        s.remove_document(filename)
        return {"documents": s.document_list(), "agenda_status": s.agenda_status}

    @app.get("/api/sessions/{session_id}/documents/{filename}/file")
    async def document_file(filename: str, s=Depends(accessible)) -> FileResponse:
        doc = document(s, filename)
        if not Path(doc.path).is_file():
            raise HTTPException(404, "source file unavailable")
        return FileResponse(doc.path, filename=doc.filename, headers={"Cache-Control": "no-store"})

    @app.get("/api/sessions/{session_id}/documents/{filename}/view")
    async def document_view(filename: str, s=Depends(accessible)) -> dict:
        from ..ingest.preview import preview_info
        return await run_blocking(preview_info, document(s, filename))

    @app.get("/api/sessions/{session_id}/documents/{filename}/pages/{page}")
    async def document_page(filename: str, page: int, s=Depends(accessible)) -> Response:
        from ..ingest.preview import preview_page
        try:
            data = await run_blocking(preview_page, document(s, filename), page)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return Response(data, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.put("/api/sessions/{session_id}/presentation")
    async def presentation(payload: dict = Body(...), s=Depends(organizer)) -> dict:
        from ..ingest.preview import preview_info
        doc = document(s, str(payload.get("filename", "")))
        info = await run_blocking(preview_info, doc)
        page = payload.get("page", 1)
        if not isinstance(page, int) or not 1 <= page <= max(1, info["pages"]):
            raise HTTPException(400, "invalid page")
        s.presentation = {"filename": doc.filename, "page": page}
        s._emit({"type": "presentation", "presentation": s.presentation})
        return s.presentation

    # ------------------------------------------------------------------ #
    # cross-meeting views: search and action items
    # ------------------------------------------------------------------ #

    def _visible_sessions(user) -> list[MeetingSession]:
        return [manager.get(row["id"]) for row in manager.list()
                if manager.get(row["id"]).can_access(user.account)]

    @app.get("/api/search")
    async def search_meetings(q: str = Query("", max_length=500), user=Depends(current_user)) -> dict:
        from ..session.search import searcher
        sessions = _visible_sessions(user)
        # Drafts and unapproved summaries stay private to the organizer.
        visible = []
        for s in sessions:
            organizer_view = (s.organizer or "").lower() == user.account.lower()
            visible.append((s, organizer_view))
        results = await run_blocking(searcher.search, [s for s, _ in visible], q)
        private = {s.id for s, mine in visible if not mine}
        by_id = {s.id: s for s, _ in visible}
        filtered = []
        for r in results:
            s = by_id[r["meeting_id"]]
            if r["meeting_id"] in private:
                if r["kind"] == "agenda" and s.agenda_status != "approved":
                    continue
                if r["kind"] in ("decision", "action", "topic") and not (s.summary and s.summary.approved):
                    continue
            filtered.append(r)
        return {"query": q, "results": filtered}

    @app.get("/api/actions")
    async def list_actions(user=Depends(current_user)) -> list[dict]:
        out = []
        for s in _visible_sessions(user):
            if not (s.summary and s.summary.approved):
                continue
            for i, a in enumerate(s.summary.actions):
                out.append({
                    "meeting_id": s.id, "meeting_title": s.title,
                    "meeting_start": s.scheduled_start or s.created_at,
                    "organizer": s.organizer, "index": i,
                    "description_en": a.description_en, "description_ar": a.description_ar,
                    "owner": a.owner, "due": a.due, "done": a.done, "citations": a.citations,
                })
        return out

    @app.patch("/api/sessions/{session_id}/actions/{index}")
    async def track_action(index: int, payload: dict = Body(...), s=Depends(accessible)) -> dict:
        try:
            s.set_action_done(index, bool(payload.get("done")))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except IndexError as exc:
            raise HTTPException(404, "no such action item") from exc
        return {"summary": s.summary_dict()}

    # ------------------------------------------------------------------ #
    # live progress: agenda coverage and pinned moments
    # ------------------------------------------------------------------ #

    def _running(session_id: str, user=Depends(current_user)) -> MeetingSession:
        session = organizer(session_id, user)
        if not session.confirmed:
            raise HTTPException(409, "confirm the meeting first")
        return session

    @app.put("/api/sessions/{session_id}/agenda/{item_id}/covered")
    async def agenda_covered(item_id: str, payload: dict = Body(...), s=Depends(_running)) -> dict:
        if s.set_agenda_covered(item_id, bool(payload.get("covered"))) is None:
            raise HTTPException(404, "no such agenda item")
        return {"agenda": s.agenda_list()}

    @app.post("/api/sessions/{session_id}/highlights")
    async def add_highlight(payload: dict = Body(...), s=Depends(_running), user=Depends(current_user)) -> dict:
        try:
            s.add_highlight(str(payload.get("segment_id", "")), str(payload.get("kind", "decision")), user.account)
        except KeyError as exc:
            raise HTTPException(404, "segment not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"highlights": s.highlights}

    @app.delete("/api/sessions/{session_id}/highlights/{highlight_id}")
    async def remove_highlight(highlight_id: str, s=Depends(_running)) -> dict:
        if not s.remove_highlight(highlight_id):
            raise HTTPException(404, "no such highlight")
        return {"highlights": s.highlights}

    @app.get("/api/sessions/{session_id}/summary/docx")
    async def summary_docx(language: str = Query("en", pattern="^(en|ar)$"),
                           s=Depends(accessible)) -> Response:
        if not s.summary or not s.summary.approved:
            raise HTTPException(409, "summary must be approved before download")
        from ..web.outputs import render_summary_docx
        data = await run_blocking(render_summary_docx, s.title, s.summary, language,
                                  await run_blocking(_minutes_meta, s), s.highlights)
        return Response(data, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        headers={
                            "Content-Disposition": f'attachment; filename="minutes-{language}.docx"',
                            "Cache-Control": "no-store",
                        })

    @app.websocket("/ws/{session_id}")
    async def ws(socket: WebSocket, session_id: str,
                 participant: str | None = Query(default=None)) -> None:
        try:
            session = manager.get(session_id)
        except KeyError:
            await socket.close(code=4004)
            return

        await socket.accept()
        try:
            hello = await asyncio.wait_for(socket.receive_json(), timeout=10)
            user = auth.user_for_token(hello.get("token"))
            p = session.participants.get(participant)
            if not user or not session.can_access(user.account) or not p or p.account != user.account:
                await socket.close(code=4003)
                return
            socket_token = hello.get("token")
        except (TimeoutError, WebSocketDisconnect):
            await socket.close(code=4003)
            return
        loop = asyncio.get_running_loop()
        # The session emits from its capture thread. Hand events to the event
        # loop with call_soon_threadsafe rather than touching the socket from
        # that thread, and bound the queue so a slow client cannot grow it
        # without limit.
        outbox: asyncio.Queue[dict] = asyncio.Queue(maxsize=512)

        def listener(event: dict) -> None:
            def deliver() -> None:
                # A client too slow to drain drops events rather than growing
                # the queue without bound.
                with contextlib.suppress(asyncio.QueueFull):
                    outbox.put_nowait(event)

            with contextlib.suppress(RuntimeError):  # loop already closed
                loop.call_soon_threadsafe(deliver)

        session.add_listener(listener)

        async def pump() -> None:
            while True:
                event = await outbox.get()
                if not auth.user_for_token(socket_token) or not session.can_access(user.account):
                    await socket.close(code=4003)
                    return
                # Changes trigger a viewer-filtered refresh; drafts never leak through events.
                if event.get("type") in ("agenda", "summary", "documents", "setup", "highlights"):
                    event = {"type": event["type"]}
                if event.get("type") != "answer":
                    await socket.send_json(event)

        pump_task = asyncio.create_task(pump())

        try:
            language = (
                session.participants[participant].caption_language
                if participant in session.participants else "original"
            )
            await socket.send_json({
                "type": "hello",
                "session": session.for_viewer(user.account),
                # transcript_for may translate, which is a model call: keep it
                # off the event loop.
                "transcript": await run_blocking(session.transcript_for, language),
            })

            while True:
                msg = await socket.receive_json()
                if not auth.user_for_token(socket_token) or not session.can_access(user.account):
                    await socket.close(code=4003)
                    break
                kind = msg.get("type")

                if kind == "set_language" and participant:
                    lang = msg.get("language", "original")
                    try:
                        segments = await run_blocking(
                            session.set_caption_language, participant, lang
                        )
                    except (ValueError, KeyError) as exc:
                        await socket.send_json({"type": "error", "message": str(exc)})
                        continue
                    await socket.send_json({
                        "type": "transcript", "language": lang, "segments": segments,
                    })

                elif kind == "ask":
                    await run_blocking(session.ask, msg.get("question", ""), user.account)
                    await socket.send_json({"type": "answer", "answer": session.private_history[user.account][-1]})

                elif kind == "ping":
                    await socket.send_json({"type": "pong"})

        except WebSocketDisconnect:
            pass
        except Exception:
            log.debug("websocket closed", exc_info=True)
        finally:
            pump_task.cancel()
            session.remove_listener(listener)

    return app


app = create_app()
