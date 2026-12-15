"""Planner acceptance contracts: auth boundaries, private history, version gates.

Model inference is stubbed
these checks do not claim linguistic quality.
"""
import unicodedata

import numpy as np
import pymupdf
import pytest
from starlette.websockets import WebSocketDisconnect

from full_sight.config import settings
from full_sight.session import meeting
from full_sight.session.meeting import SessionManager
from full_sight.types import ActionItem, AgendaItem, Answer, MeetingSummary, TranscriptSegment


@pytest.fixture(autouse=True)
def no_models(monkeypatch):
    from full_sight.retrieval.store import PassageStore
    monkeypatch.setattr(PassageStore, "_encode", lambda self, texts: np.ones((len(texts), 8), dtype=np.float32))
    monkeypatch.setattr(meeting.llm_tasks, "answer_question", lambda q, store: Answer(q, False, "Not in meeting sources"))
    monkeypatch.setattr(meeting.llm_tasks, "summarise_meeting", lambda segments, **kw: MeetingSummary(
        topics_en=["Budget"], topics_ar=["الميزانية"],
        actions=[ActionItem("مراجعة", "Review")]))
    monkeypatch.setattr(meeting.llm_tasks, "generate_agenda", lambda *a, **kw: [
        AgendaItem("a1", "الميزانية", "Budget", citations=["brief.txt (¶ 1)"])])
    monkeypatch.setattr(meeting.llm_tasks, "translate_segment", lambda seg, lang, **kw: seg.translations.setdefault(lang, f"{lang}:{seg.text}"))


@pytest.fixture
def scheduled(api_client, member_client):
    data = api_client.post("/api/sessions", json={"title": "Private policy review", "invitees": ["member@example.ae"]}).json()
    return data["id"]


def upload(client, sid, text=b"The policy budget is fourteen million."):
    return client.post(f"/api/sessions/{sid}/documents", files={"files": ("brief.txt", text, "text/plain")})


def test_v01_team_creation_is_open_but_mutation_is_admin_only(api_client, member_client):
    result = member_client.post("/api/teams", json={"name": "Member-created", "members": ["member@example.ae"]})
    assert result.status_code == 200
    tid = result.json()["id"]
    assert member_client.patch(f"/api/teams/{tid}", json={"name": "Hijacked"}).status_code == 403
    assert member_client.put(f"/api/teams/{tid}/members", json={"members": []}).status_code == 403
    assert member_client.delete(f"/api/teams/{tid}").status_code == 403
    assert api_client.patch(f"/api/teams/{tid}", json={"name": "Renamed"}).status_code == 200


def test_v02_anonymous_and_uninvited_admin_cannot_read_records(api_client, member_client, anon_client):
    sid = member_client.post("/api/sessions", json={"title": "Member private"}).json()["id"]
    paths = [f"/api/sessions/{sid}", f"/api/sessions/{sid}/transcript", f"/api/sessions/{sid}/questions",
             f"/api/sessions/{sid}/documents/brief.txt/file", f"/api/sessions/{sid}/summary/pdf"]
    for path in paths:
        assert api_client.get(path).status_code == 403
        assert anon_client.get(path).status_code == 401
    assert sid not in [m["id"] for m in api_client.get("/api/sessions").json()]
    assert anon_client.get("/api/sessions").status_code == 401
    assert api_client.delete(f"/api/sessions/{sid}").status_code == 405


def test_organizer_not_first_joiner_or_spoofed_participant(api_client, member_client, scheduled):
    sid = scheduled
    member = member_client.post(f"/api/sessions/{sid}/join", json={"is_host": True}).json()["participant"]
    host = api_client.post(f"/api/sessions/{sid}/join").json()["participant"]
    assert not member["is_host"] and host["is_host"]
    for endpoint in ("start", "stop", "end", "summary", "summary/approve", "summary/audio", "speakers", "cancel"):
        assert member_client.post(f"/api/sessions/{sid}/{endpoint}", json={"participant_id": host["id"]}).status_code == 403
    assert upload(member_client, sid).status_code == 403
    assert member_client.patch(f"/api/sessions/{sid}", json={"title": "Hijacked"}).status_code == 403


def test_v03_agenda_is_private_until_approved_and_document_changes_revoke(api_client, member_client, scheduled):
    sid = scheduled
    assert upload(api_client, sid).status_code == 200
    assert api_client.post(f"/api/sessions/{sid}/agenda").status_code == 200
    assert member_client.get(f"/api/sessions/{sid}").json()["agenda"] == []
    assert api_client.post(f"/api/sessions/{sid}/agenda/approve").status_code == 200
    assert member_client.get(f"/api/sessions/{sid}").json()["agenda"]
    assert upload(api_client, sid, b"The amended policy budget is twelve million.").status_code == 200
    detail = member_client.get(f"/api/sessions/{sid}").json()
    assert detail["agenda_status"] == "needs_review" and detail["agenda"] == []
    assert len(detail["documents"]) == 1
    s = meeting.manager.get(sid)
    s.ensure_index()
    assert all("fourteen" not in p.text for p in s.store.passages)
    assert api_client.delete(f"/api/sessions/{sid}/documents/brief.txt").status_code == 200
    assert member_client.get(f"/api/sessions/{sid}/documents/brief.txt/file").status_code == 404


def test_websocket_auth_rejects_stolen_participant_id(api_client, member_client, scheduled):
    host = api_client.post(f"/api/sessions/{scheduled}/join").json()["participant"]
    with member_client.websocket_connect(f"/ws/{scheduled}?participant={host['id']}") as ws:
        ws.send_json({"token": member_client.headers["Authorization"].split()[1]})
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_v04_v05_languages_and_presentation_are_per_viewer(api_client, member_client, scheduled):
    sid = scheduled
    upload(api_client, sid)
    host = api_client.post(f"/api/sessions/{sid}/join").json()["participant"]
    participant = member_client.post(f"/api/sessions/{sid}/join").json()["participant"]
    with api_client.websocket_connect(f"/ws/{sid}?participant={host['id']}") as a, member_client.websocket_connect(f"/ws/{sid}?participant={participant['id']}") as b:
        a.send_json({"token": api_client.headers["Authorization"].split()[1]})
        b.send_json({"token": member_client.headers["Authorization"].split()[1]})
        assert a.receive_json()["type"] == "hello"
        assert b.receive_json()["type"] == "hello"
        a.send_json({"type": "set_language", "language": "ar"})
        b.send_json({"type": "set_language", "language": "en"})
        assert a.receive_json()["language"] == "ar"
        assert b.receive_json()["language"] == "en"
        assert member_client.put(f"/api/sessions/{sid}/presentation", json={"filename": "brief.txt", "page": 1}).status_code == 403
        assert api_client.put(f"/api/sessions/{sid}/presentation", json={"filename": "brief.txt", "page": 1}).status_code == 200
        assert a.receive_json()["presentation"] == b.receive_json()["presentation"] == {"filename": "brief.txt", "page": 1}


def test_v08_private_chat_does_not_broadcast_or_expose_another_users_history(api_client, member_client, scheduled):
    sid = scheduled
    s = meeting.manager.get(sid)
    events = []
    s.add_listener(events.append)
    assert api_client.post(f"/api/sessions/{sid}/ask", json={"question": "My secret question"}).status_code == 200
    assert events == []
    assert member_client.get(f"/api/sessions/{sid}/questions").json() == []
    assert len(api_client.get(f"/api/sessions/{sid}/questions").json()) == 1
    assert "secret" not in str(member_client.get(f"/api/sessions/{sid}").json())
    restored = SessionManager()
    restored.load()
    assert restored.get(sid).private_history[s.organizer][0]["question"] == "My secret question"


def test_v09_web_off_uses_only_meeting_qa_and_unconfigured_web_is_explicit(api_client, scheduled, monkeypatch):
    calls = []
    monkeypatch.setattr(meeting.llm_tasks, "answer_question", lambda q, store: calls.append(q) or Answer(q, False, "Unavailable"))
    assert api_client.post(f"/api/sessions/{scheduled}/ask", json={"question": "unsupported"}).json()["available"] is False
    response = api_client.post(f"/api/sessions/{scheduled}/ask", json={"question": "external", "web_search": True})
    assert response.status_code == 409 and calls == ["unsupported"]


def test_v07_pause_preserves_session_end_creates_draft_and_cannot_restart(api_client, scheduled):
    s = meeting.manager.get(scheduled)
    s.state = "live"
    s.segments = [TranscriptSegment("s1", 0, 3, "Discussed budget", is_final=True)]
    s._finish_capture()
    assert s.state == "paused"
    out = api_client.post(f"/api/sessions/{s.id}/end")
    assert out.status_code == 200 and out.json()["state"] == "ended"
    assert out.json()["summary"]["approved"] is False
    assert s.summary.actions[0].owner is None and s.summary.actions[0].due is None
    with pytest.raises(RuntimeError):
        s.start(None)


def test_resume_offsets_new_segments_and_pause_clears_partial():
    from full_sight.asr.streaming import CaptionUpdate
    s = meeting.MeetingSession(organizer="host")
    s._capture_offset = 7.0
    s._on_update(CaptionUpdate(final=[TranscriptSegment("s2", 0, 2, "Resumed speech", is_final=True)]))
    assert s.segments[0].start == 7 and s.segments[0].end == 9
    s.partial = "unfinished"
    s._finish_capture()
    assert s.partial == "" and s.state == "paused"


def test_v11_v15_approval_gates_pdf_and_invalidates_old_audio(api_client, member_client, scheduled, tmp_path):
    s = meeting.manager.get(scheduled)
    s.summary = MeetingSummary(topics_ar=["الميزانية"], topics_en=["Budget"], actions=[ActionItem("مراجعة", "Review")])
    assert api_client.get(f"/api/sessions/{s.id}/summary/pdf").status_code == 409
    s.approve_summary()
    audio = settings.outputs_dir / "old.mp3"
    audio.write_bytes(b"old approved audio")
    s.summary.audio_en = str(audio)
    assert member_client.get("/api/audio/old.mp3").status_code == 200
    for lang in ("ar", "en"):
        result = member_client.get(f"/api/sessions/{s.id}/summary/pdf?language={lang}")
        assert result.status_code == 200 and result.content.startswith(b"%PDF")
        with pymupdf.open(stream=result.content, filetype="pdf") as pdf:
            assert pdf.page_count >= 1
            if lang == "en":
                assert "Not specified" in unicodedata.normalize("NFKC", "".join(p.get_text() for p in pdf))
    assert api_client.patch(f"/api/sessions/{s.id}/summary", json={"topics_en": ["Corrected"]}).status_code == 200
    assert member_client.get("/api/audio/old.mp3").status_code == 404
    assert member_client.get(f"/api/sessions/{s.id}/summary/pdf").status_code == 409
    s.approve_summary()
    assert member_client.get("/api/audio/old.mp3").status_code == 404


def test_v12_full_record_restores_documents_transcript_and_retrieval(api_client, scheduled):
    upload(api_client, scheduled)
    s = meeting.manager.get(scheduled)
    s.segments = [TranscriptSegment("s1", 4, 8, "The action owner is Fatima and the deadline is next Tuesday.", is_final=True)]
    s._emit({"type": "segment"})
    registry = SessionManager()
    registry.load()
    restored = registry.get(s.id)
    assert restored.documents[0].units
    assert restored.segments[0].start == 4
    restored.ensure_index()
    assert {p.kind for p in restored.store.passages} == {"document", "transcript"}
    restored._emit({"type": "state"})
    another = SessionManager()
    another.load()
    assert another.get(s.id).segments[0].text == s.segments[0].text


def test_transcript_correction_reindexes_and_invalidates_summary(api_client, member_client, scheduled):
    s = meeting.manager.get(scheduled)
    s.segments = [TranscriptSegment("s1", 0, 2, "The budget is fourteen million dirhams.", is_final=True, translations={"ar": "old"})]
    s.summary = MeetingSummary(approved=True, audio_en="old.mp3")
    assert member_client.patch(f"/api/sessions/{s.id}/transcript/s1", json={"text": "wrong"}).status_code == 403
    assert api_client.patch(f"/api/sessions/{s.id}/transcript/s1", json={"text": "The budget is twelve million dirhams."}).status_code == 200
    s.ensure_index()
    assert s.segments[0].translations == {} and not s.summary.approved
    assert all("fourteen" not in p.text for p in s.store.passages)


def test_v13_reuse_selects_only_requested_actions(api_client, scheduled):
    previous = meeting.manager.get(scheduled)
    previous.agenda = [AgendaItem("old", "خطة", "Plan")]
    previous.agenda_status = "approved"
    previous.summary = MeetingSummary(approved=True, actions=[ActionItem("أ", "A"), ActionItem("ب", "B")])
    sid = api_client.post("/api/sessions", json={"title": "Next"}).json()["id"]
    out = api_client.post(f"/api/sessions/{sid}/agenda/reuse", json={"previous_id": scheduled, "include_agenda": True, "action_indices": [1]})
    assert out.status_code == 200
    assert [a["title_en"] for a in out.json()["agenda"]] == ["Plan", "B"]
    assert meeting.manager.get(sid).agenda_status == "draft"


def test_cancel_is_durable_and_does_not_delete_documents(api_client, scheduled):
    upload(api_client, scheduled)
    assert api_client.post(f"/api/sessions/{scheduled}/cancel").status_code == 200
    assert api_client.get(f"/api/sessions/{scheduled}/documents/brief.txt/file").status_code == 200
    assert api_client.post(f"/api/sessions/{scheduled}/join").status_code == 409
    registry = SessionManager()
    registry.load()
    assert registry.get(scheduled).state == "cancelled"


def test_edit_during_synthesis_never_publishes_stale_audio(api_client, scheduled, monkeypatch, tmp_path):
    import full_sight.tts.synth as tts
    s = meeting.manager.get(scheduled)
    s.summary = MeetingSummary(approved=True, topics_en=["Original"], topics_ar=["الأصل"])
    def fake_synth(text, language, path, **kwargs):
        s.edit_summary({"topics_en": ["Changed while generating"]})
        return path
    monkeypatch.setattr(tts, "synthesise", fake_synth)
    response = api_client.post(f"/api/sessions/{scheduled}/summary/audio")
    assert response.status_code == 400
    assert s.summary.audio_en is None and not s.summary.approved


def test_main_document_changes_require_agenda_review(api_client, scheduled):
    upload(api_client, scheduled)
    api_client.post(f"/api/sessions/{scheduled}/documents", files={"files": ("support.txt", b"Supporting source", "text/plain")})
    s = meeting.manager.get(scheduled)
    assert s.main_document == "brief.txt"
    s.agenda = [AgendaItem("a", "خطة", "Plan")]
    s.agenda_status = "approved"
    assert api_client.put(f"/api/sessions/{scheduled}/documents/support.txt/main").status_code == 200
    assert s.main_document == "support.txt" and s.agenda_status == "needs_review"


def _add(client, sid, name, role=None, text=b"Some source text for the meeting."):
    url = f"/api/sessions/{sid}/documents" + (f"?role={role}" if role else "")
    return client.post(url, files={"files": (name, text, "text/plain")})


def test_supporting_upload_never_becomes_the_shared_document(api_client, scheduled):
    # Documents meant only for the AI must not land on everyone's screen.
    res = _add(api_client, scheduled, "background.txt", role="supporting")
    assert res.status_code == 200 and res.json()["documents"][0]["role"] == "supporting"
    s = meeting.manager.get(scheduled)
    assert s.main_document is None
    _add(api_client, scheduled, "deck.txt", role="main")
    assert s.main_document == "deck.txt"
    roles = {d["filename"]: d["role"] for d in s.document_list()}
    assert roles == {"background.txt": "supporting", "deck.txt": "main"}


def test_only_one_main_document_per_upload(api_client, scheduled):
    res = api_client.post(f"/api/sessions/{scheduled}/documents?role=main", files=[
        ("files", ("a.txt", b"First document text", "text/plain")),
        ("files", ("b.txt", b"Second document text", "text/plain"))])
    assert res.status_code == 400
    assert api_client.post(f"/api/sessions/{scheduled}/documents?role=lead",
                           files={"files": ("a.txt", b"text", "text/plain")}).status_code == 400


def test_role_can_change_both_ways_and_requires_agenda_review(api_client, scheduled):
    _add(api_client, scheduled, "deck.txt", role="main")
    _add(api_client, scheduled, "notes.txt", role="supporting")
    s = meeting.manager.get(scheduled)
    s.agenda = [AgendaItem("a", "خطة", "Plan")]
    s.agenda_status = "approved"
    url = f"/api/sessions/{scheduled}/documents"
    assert api_client.put(f"{url}/notes.txt/role", json={"role": "main"}).status_code == 200
    assert s.main_document == "notes.txt" and s.agenda_status == "needs_review"
    assert api_client.put(f"{url}/notes.txt/role", json={"role": "supporting"}).status_code == 200
    assert s.main_document is None
    assert api_client.put(f"{url}/notes.txt/role", json={"role": "boss"}).status_code == 400


def test_removing_the_main_document_does_not_promote_a_supporting_one(api_client, scheduled):
    _add(api_client, scheduled, "deck.txt", role="main")
    _add(api_client, scheduled, "notes.txt", role="supporting")
    api_client.delete(f"/api/sessions/{scheduled}/documents/deck.txt")
    assert meeting.manager.get(scheduled).main_document is None


def test_participants_cannot_change_document_roles(member_client, api_client, scheduled):
    _add(api_client, scheduled, "deck.txt", role="main")
    res = member_client.put(f"/api/sessions/{scheduled}/documents/deck.txt/role", json={"role": "supporting"})
    assert res.status_code in (403, 404)


def test_no_main_document_survives_a_restart(api_client, scheduled):
    from full_sight.session import persistence

    _add(api_client, scheduled, "notes.txt", role="supporting")
    s = meeting.manager.get(scheduled)
    persistence.save_meeting(s)
    restored = next(m for m in persistence.load_meetings(lambda **kw: meeting.MeetingSession(**kw))
                    if m.id == scheduled)
    assert restored.main_document is None
