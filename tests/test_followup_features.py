"""Cross-meeting search, action tracking, live progress and Word minutes.

Models are stubbed: the embedder puts queries and passages on orthogonal axes,
so ranking here is decided by the keyword side, which is what makes exact names and amounts
findable.
"""

import io

import numpy as np
import pytest

pytest.importorskip("fastapi")

from full_sight.types import ActionItem, AgendaItem, MeetingSummary, TranscriptSegment  # noqa: E402


@pytest.fixture(autouse=True)
def _stub_embeddings(monkeypatch):
    from full_sight.retrieval.store import PassageStore

    def encode(self, texts):
        # Queries and passages land on orthogonal axes: no dense match ever
        # clears the floor, so these tests exercise the keyword side alone.
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, 0 if t.startswith("query:") else 1] = 1.0
        return out

    monkeypatch.setattr(PassageStore, "_encode", encode)


def _meeting(client, title, invitees=()):
    return client.post("/api/sessions", json={"title": title, "invitees": list(invitees)}).json()["id"]


def _session(meeting_id):
    from full_sight.session.meeting import manager
    return manager.get(meeting_id)


def _with_summary(meeting_id, approved=True):
    s = _session(meeting_id)
    s.segments = [
        TranscriptSegment(id="seg1", start=12, end=20, text="We agreed the Falcon budget is AED 14 million.",
                          speaker=None, is_final=True),
        TranscriptSegment(id="seg2", start=30, end=40, text="Mariam will send the vendor shortlist next week.",
                          speaker=None, is_final=True),
    ]
    s.summary = MeetingSummary(
        topics_en=["Falcon budget"], topics_ar=["ميزانية فالكون"],
        decisions_en=["Approve the Falcon budget of AED 14 million"], decisions_ar=["اعتماد ميزانية فالكون"],
        decision_citations=[["00:12"]],
        actions=[ActionItem(description_en="Send vendor shortlist", description_ar="إرسال قائمة الموردين",
                            owner="Mariam", due="next week")],
        approved=approved,
    )
    s._emit({"type": "summary"})
    return s


def test_actions_list_and_done_tracking_keeps_approval(member_client):
    mid = _meeting(member_client, "Falcon review")
    _with_summary(mid)
    rows = member_client.get("/api/actions").json()
    assert [r["description_en"] for r in rows] == ["Send vendor shortlist"]
    assert rows[0]["done"] is False

    res = member_client.patch(f"/api/sessions/{mid}/actions/0", json={"done": True})
    assert res.status_code == 200, res.text
    assert res.json()["summary"]["approved"] is True
    assert member_client.get("/api/actions").json()[0]["done"] is True
    assert member_client.patch(f"/api/sessions/{mid}/actions/5", json={"done": True}).status_code == 404


def test_done_state_survives_a_restart(member_client):
    mid = _meeting(member_client, "Falcon review")
    _with_summary(mid)
    member_client.patch(f"/api/sessions/{mid}/actions/0", json={"done": True})
    from full_sight.session.meeting import SessionManager
    fresh = SessionManager()
    fresh.load()
    assert fresh.get(mid).summary.actions[0].done is True


def test_unapproved_actions_are_not_tracked(member_client):
    mid = _meeting(member_client, "Draft")
    _with_summary(mid, approved=False)
    assert member_client.get("/api/actions").json() == []
    assert member_client.patch(f"/api/sessions/{mid}/actions/0", json={"done": True}).status_code == 409


def test_search_finds_exact_terms_across_meetings(member_client):
    a = _meeting(member_client, "Falcon review")
    _with_summary(a)
    _meeting(member_client, "Unrelated sync")
    res = member_client.get("/api/search", params={"q": "Falcon budget"}).json()["results"]
    kinds = {r["kind"] for r in res}
    assert {"transcript", "decision"} <= kinds
    assert all(r["meeting_id"] == a for r in res)
    transcript = next(r for r in res if r["kind"] == "transcript")
    assert transcript["locator"] == "00:12" and transcript["start"] == 12
    assert member_client.get("/api/search", params={"q": "zebra quantum"}).json()["results"] == []


def test_search_hides_an_unapproved_summary_from_invitees(api_client, member_client):
    from fastapi.testclient import TestClient

    from full_sight.web.app import app

    api_client.post("/api/users", json={"account": "guest@example.ae", "name": "Guest",
                                        "password": "guest-password-1", "is_admin": False})
    mid = _meeting(member_client, "Falcon review", invitees=["guest@example.ae"])
    _with_summary(mid, approved=False)
    with TestClient(app) as guest:
        token = guest.post("/api/auth/login", json={"account": "guest@example.ae",
                                                    "password": "guest-password-1"}).json()["token"]
        guest.headers.update({"Authorization": f"Bearer {token}"})
        kinds = {r["kind"] for r in guest.get("/api/search", params={"q": "Falcon budget"}).json()["results"]}
    assert "transcript" in kinds
    assert not kinds & {"decision", "action", "topic"}
    organizer_kinds = {r["kind"] for r in member_client.get("/api/search", params={"q": "Falcon budget"}).json()["results"]}
    assert "decision" in organizer_kinds


def test_agenda_coverage_and_highlights(member_client):
    mid = _meeting(member_client, "Live")
    s = _with_summary(mid)
    s.agenda = [AgendaItem(id="ag1", title_ar="الميزانية", title_en="Budget")]
    s.agenda_status = "approved"

    res = member_client.put(f"/api/sessions/{mid}/agenda/ag1/covered", json={"covered": True})
    assert res.status_code == 200 and res.json()["agenda"][0]["covered"] is True
    assert member_client.get(f"/api/sessions/{mid}").json()["agenda_status"] == "approved"

    res = member_client.post(f"/api/sessions/{mid}/highlights", json={"segment_id": "seg1", "kind": "decision"})
    assert res.status_code == 200, res.text
    [h] = res.json()["highlights"]
    assert h["timestamp"] == "00:12" and h["kind"] == "decision"
    # Pinning the same line again changes its kind instead of duplicating it.
    member_client.post(f"/api/sessions/{mid}/highlights", json={"segment_id": "seg1", "kind": "note"})
    assert [x["kind"] for x in member_client.get(f"/api/sessions/{mid}").json()["highlights"]] == ["note"]
    assert member_client.post(f"/api/sessions/{mid}/highlights", json={"segment_id": "nope"}).status_code == 404
    assert member_client.delete(f"/api/sessions/{mid}/highlights/{h['id']}").status_code == 200
    assert member_client.get(f"/api/sessions/{mid}").json()["highlights"] == []


def test_word_minutes_in_both_languages(member_client):
    from docx import Document

    mid = _meeting(member_client, "Falcon review")
    _with_summary(mid)
    for lang, expected in (("en", "Send vendor shortlist"), ("ar", "إرسال قائمة الموردين")):
        res = member_client.get(f"/api/sessions/{mid}/summary/docx", params={"language": lang})
        assert res.status_code == 200, res.text
        doc = Document(io.BytesIO(res.content))
        cells = [c.text for t in doc.tables for row in t.rows for c in row.cells]
        assert expected in cells
        assert doc.paragraphs[0].text == "Falcon review"


def test_word_minutes_require_approval(member_client):
    mid = _meeting(member_client, "Draft")
    _with_summary(mid, approved=False)
    assert member_client.get(f"/api/sessions/{mid}/summary/docx").status_code == 409


def test_login_hint_disappears_after_the_default_password_changes(api_client, anon_client):
    from full_sight.directory.auth import DEFAULT_ADMIN_PASSWORD

    assert anon_client.get("/api/health").json()["default_admin_account"]
    res = api_client.post("/api/auth/password", json={"current_password": DEFAULT_ADMIN_PASSWORD,
                                                      "new_password": "a-much-better-passphrase-42"})
    assert res.status_code == 200, res.text
    assert anon_client.get("/api/health").json()["default_admin_account"] is None


def test_pdf_minutes_carry_the_meeting_header(member_client):
    import pymupdf

    mid = _meeting(member_client, "Falcon review")
    _with_summary(mid)
    # Arabic comes back from PDF text extraction as shaped presentation forms,
    # so the Arabic copy is checked by its Latin-script parts only.
    for lang, label in (("en", "Organizer"), ("ar", "2026")):
        res = member_client.get(f"/api/sessions/{mid}/summary/pdf", params={"language": lang})
        assert res.status_code == 200, res.text
        text = pymupdf.open("pdf", res.content)[0].get_text()
        assert "Falcon review" in text and label in text
