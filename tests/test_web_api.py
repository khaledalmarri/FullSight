"""Web layer, driven through FastAPI's TestClient with the models stubbed out.

The routes are what a browser depends on, so the access rules and the approval
gate are tested here rather than only in the session object: a check that lives in
the UI can be bypassed, one that lives in the route cannot.

No Whisper and no LLM — capture replays a short generated wav through a stub ASR,
so the suite still runs in seconds.
"""

import numpy as np
import pytest

pytest.importorskip("fastapi")

import full_sight.session.meeting as meeting_mod  # noqa: E402
from full_sight.asr.whisper_backend import ASRResult  # noqa: E402
from full_sight.config import settings  # noqa: E402
from full_sight.directory.users import DEFAULT_ADMIN_ACCOUNT  # noqa: E402


class StubASR:
    condition = "baseline"
    backend = "stub"
    model_id = "stub"

    def load(self):
        pass

    def transcribe(self, audio, language=None, initial_prompt=None):
        words = [{"word": " the", "start": 0.0, "end": 0.4, "probability": 0.9},
                 {"word": " budget.", "start": 0.4, "end": 0.9, "probability": 0.9}]
        return ASRResult(
            text="the budget.", language="en",
            segments=[{"start": 0.0, "end": 0.9, "text": "the budget.",
                       "avg_logprob": -0.2, "no_speech_prob": 0.01, "words": words}],
        )


@pytest.fixture(autouse=True)
def _no_models(monkeypatch):
    """Replace every model call so the routes can be tested on their own."""
    monkeypatch.setattr(meeting_mod, "load_asr", lambda *a, **k: StubASR())
    monkeypatch.setattr(meeting_mod.llm_tasks, "translate_segment",
                        lambda seg, target, previous=None: seg.translations.setdefault(
                            target, f"[{target}] {seg.text}"))
    monkeypatch.setattr(meeting_mod.llm_tasks, "generate_agenda", lambda store, **k: [])
    from full_sight.retrieval.store import PassageStore
    monkeypatch.setattr(PassageStore, "_encode", lambda self, texts: np.ones((len(texts), 8), dtype=np.float32))
    yield


@pytest.fixture
def client(api_client):
    """Signed in as the seeded admin — see conftest.api_client."""
    return api_client


@pytest.fixture
def wav(tmp_path):
    sf = pytest.importorskip("soundfile")
    sr = settings.sample_rate
    rng = np.random.default_rng(3)
    path = tmp_path / "speech.wav"
    sf.write(path, (rng.standard_normal(sr * 3) * 0.2).astype(np.float32), sr)
    return path


def _session(client, with_reader=False):
    """Create a meeting and join it. The joining account comes from the token,
    so a second participant needs a second signed-in client — tests that need
    one pass `member_client` instead of using `with_reader`."""
    sid = client.post("/api/sessions", json={"title": "t", "invitees": ["member@example.ae"]}).json()["id"]
    host = client.post(f"/api/sessions/{sid}/join",
                       json={"is_host": True}).json()["participant"]
    reader = None
    if with_reader:
        reader = meeting_mod.manager.get(sid).join("member@example.ae").to_dict()
    return sid, host, reader


class TestBasics:
    def test_health_reports_the_live_configuration(self, client):
        d = client.get("/api/health").json()
        assert d["status"] == "ok"
        assert d["asr_condition"] in ("baseline", "adapted")
        assert ".pptx" in d["supported_uploads"]

    def test_index_identifies_the_api(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["service"] == "Full Sight API"

    def test_unknown_session_is_404(self, client):
        assert client.get("/api/sessions/nope").status_code == 404


class TestParticipants:
    def test_first_joiner_becomes_host(self, client):
        sid, host, _ = _session(client)
        assert host["is_host"] is True
        assert host["caption_language"] == "original"

    def test_invited_participant_is_not_host_even_when_asking(self, client, member_client):
        sid, _, _ = _session(client)
        second = member_client.post(f"/api/sessions/{sid}/join",
                             json={"account": "b@x.ae", "is_host": True}).json()["participant"]
        assert second["is_host"] is False


class TestAccessRules:
    def test_non_host_cannot_start_capture(self, client, wav):
        sid, _, reader = _session(client, with_reader=True)
        r = client.post(f"/api/sessions/{sid}/start", json={
            "participant_id": reader["id"], "source": "file", "path": str(wav)})
        assert r.status_code == 403

    def test_unknown_participant_cannot_start_capture(self, client, wav):
        sid, _, _ = _session(client)
        r = client.post(f"/api/sessions/{sid}/start", json={
            "participant_id": "p_nobody", "source": "file", "path": str(wav)})
        assert r.status_code == 404

    def test_organizer_can_start_without_runtime_participant_id(self, client, wav):
        sid, _, _ = _session(client)
        r = client.post(f"/api/sessions/{sid}/start",
                        json={"source": "file", "path": str(wav), "realtime": False})
        assert r.status_code == 200
        client.post(f"/api/sessions/{sid}/stop")

    def test_missing_audio_file_is_reported(self, client):
        sid, host, _ = _session(client)
        r = client.post(f"/api/sessions/{sid}/start", json={
            "participant_id": host["id"], "source": "file", "path": "/no/such.wav"})
        assert r.status_code == 404

    def test_unknown_source_kind_is_rejected(self, client):
        sid, host, _ = _session(client)
        r = client.post(f"/api/sessions/{sid}/start",
                        json={"participant_id": host["id"], "source": "telepathy"})
        assert r.status_code == 400


class TestDocuments:
    def test_upload_is_extracted_and_indexed(self, client):
        sid, _, _ = _session(client)
        r = client.post(f"/api/sessions/{sid}/documents",
                        files={"files": ("brief.txt", b"The allocation is fourteen million.\n",
                                         "text/plain")})
        assert r.status_code == 200
        body = r.json()
        assert body["documents"][0]["error"] is None
        assert body["documents"][0]["units"] >= 1  # indexing is lazy until the first model task

    def test_unsupported_type_is_reported_not_indexed(self, client):
        sid, _, _ = _session(client)
        body = client.post(f"/api/sessions/{sid}/documents",
                           files={"files": ("x.exe", b"MZ", "application/octet-stream")}).json()
        assert "unsupported" in body["documents"][0]["error"]
        assert body["indexed_passages"] == 0

    def test_agenda_needs_a_readable_document_first(self, client):
        sid, _, _ = _session(client)
        assert client.post(f"/api/sessions/{sid}/agenda", json={}).status_code == 400


class TestCaptureAndCaptions:
    def _capture(self, client, sid, host, wav):
        assert client.post(f"/api/sessions/{sid}/start", json={
            "participant_id": host["id"], "source": "file",
            "path": str(wav), "realtime": False}).status_code == 200
        stop = client.post(f"/api/sessions/{sid}/stop",
                           json={"participant_id": host["id"]}).json()
        assert stop["state"] == "paused"
        return stop

    def test_capture_produces_a_transcript(self, client, wav):
        sid, host, _ = _session(client)
        stop = self._capture(client, sid, host, wav)
        assert stop["segments"] >= 1
        segs = client.get(f"/api/sessions/{sid}/transcript").json()["segments"]
        assert segs and segs[0]["text"]["original"]

    def test_transcript_carries_every_language_so_clients_choose_locally(self, client, wav):
        sid, host, _ = _session(client)
        self._capture(client, sid, host, wav)
        seg = client.get(f"/api/sessions/{sid}/transcript",
                         params={"language": "ar"}).json()["segments"][0]
        assert set(seg["text"]) == {"original", "ar", "en"}
        assert seg["text"]["ar"].startswith("[ar]")

    def test_segments_record_which_experimental_arm_produced_them(self, client, wav):
        sid, host, _ = _session(client)
        self._capture(client, sid, host, wav)
        seg = client.get(f"/api/sessions/{sid}/transcript").json()["segments"][0]
        assert seg["asr_condition"] == "baseline"

    def test_websocket_streams_captions_and_accepts_a_language_change(self, client, member_client, wav):
        sid, host, reader = _session(client, with_reader=True)
        with member_client.websocket_connect(f"/ws/{sid}?participant={reader['id']}") as ws:
            ws.send_json({"token": member_client.headers["Authorization"].split()[1]})
            assert ws.receive_json()["type"] == "hello"
            ws.send_json({"type": "set_language", "language": "ar"})
            ws.send_json({"type": "ping"})
            seen = set()
            for _ in range(6):
                seen.add(ws.receive_json()["type"])
                if {"transcript", "pong"} <= seen:
                    break
            assert "transcript" in seen

    def test_websocket_rejects_an_unknown_session(self, client):
        from starlette.websockets import WebSocketDisconnect

        with pytest.raises(WebSocketDisconnect), \
                client.websocket_connect("/ws/mtg_nope") as ws:
            ws.receive_json()


class TestSummaryGate:
    def _ready(self, client, wav, monkeypatch, summary):
        monkeypatch.setattr(meeting_mod.llm_tasks, "summarise_meeting", lambda segs, **kw: summary)
        sid, host, reader = _session(client, with_reader=True)
        client.post(f"/api/sessions/{sid}/start", json={
            "participant_id": host["id"], "source": "file",
            "path": str(wav), "realtime": False})
        client.post(f"/api/sessions/{sid}/stop", json={"participant_id": host["id"]})
        return sid, host, reader

    def test_no_transcript_means_no_summary(self, client):
        sid, _, _ = _session(client)
        assert client.post(f"/api/sessions/{sid}/summary").status_code == 400

    def test_audio_is_refused_until_a_human_approves(self, client, wav, monkeypatch):
        from full_sight.types import MeetingSummary

        sid, host, reader = self._ready(
            client, wav, monkeypatch,
            MeetingSummary(topics_en=["Budget"], topics_ar=["الميزانية"]))

        assert client.post(f"/api/sessions/{sid}/summary").json()["summary"]["approved"] is False
        # Unapproved: refused at the route.
        assert client.post(f"/api/sessions/{sid}/summary/audio").status_code == 400
        # Only the host may approve.
        assert client.post(f"/api/sessions/{sid}/summary/approve",
                           json={"participant_id": reader["id"]}).status_code == 403
        out = client.post(f"/api/sessions/{sid}/summary/approve",
                          json={"participant_id": host["id"]})
        assert out.json()["summary"]["approved"] is True

    def test_editing_a_summary_withdraws_approval(self, client, wav, monkeypatch):
        from full_sight.types import MeetingSummary

        sid, host, _ = self._ready(client, wav, monkeypatch,
                                   MeetingSummary(topics_en=["Budget"]))
        client.post(f"/api/sessions/{sid}/summary")
        client.post(f"/api/sessions/{sid}/summary/approve",
                    json={"participant_id": host["id"]})
        edited = client.patch(f"/api/sessions/{sid}/summary",
                              json={"topics_en": ["Budget", "Recruitment"]}).json()
        assert edited["summary"]["approved"] is False
        assert edited["summary"]["topics_en"] == ["Budget", "Recruitment"]
        assert client.post(f"/api/sessions/{sid}/summary/audio").status_code == 400


class TestSpeakerMapping:
    def test_mapping_is_recorded_as_an_assertion(self, client):
        sid, _, _ = _session(client)
        out = client.post(f"/api/sessions/{sid}/speakers",
                          json={"label": "SPEAKER_00", "account": "a@x.ae"}).json()
        assert out["mapping"]["SPEAKER_00"] == "a@x.ae"
        assert out["basis"]["SPEAKER_00"].startswith("asserted by")
        assert "not voice verification" in out["note"]

    def test_label_and_account_are_both_required(self, client):
        sid, _, _ = _session(client)
        assert client.post(f"/api/sessions/{sid}/speakers",
                           json={"label": "SPEAKER_00"}).status_code == 400


class TestAudioServing:
    @pytest.mark.parametrize("name", [
        "../../../etc/passwd",
        "..%2F..%2Fetc%2Fpasswd",
        "absent.mp3",
    ])
    def test_nothing_escapes_the_outputs_directory(self, client, name):
        assert client.get(f"/api/audio/{name}").status_code == 404


class TestScheduling:
    """Calendar metadata: create with a time, list, status, delete."""

    def test_create_without_schedule_is_immediately_ready(self, client):
        s = client.post("/api/sessions", json={"title": "Ad hoc"}).json()
        assert s["scheduled_start"] is None
        assert s["status"] == "ready"

    def test_create_with_future_schedule_is_scheduled(self, client):
        import time

        future = time.time() + 3600
        s = client.post("/api/sessions", json={
            "title": "Planning sync", "scheduled_start": future,
            "scheduled_end": future + 1800,
        }).json()
        assert s["status"] == "scheduled"
        # The organizer is whoever is signed in — a caller cannot name someone
        # else as the organizer by putting it in the body.
        assert s["organizer"] == DEFAULT_ADMIN_ACCOUNT
        assert s["scheduled_end"] == future + 1800

    def test_past_schedule_is_ready_not_scheduled(self, client):
        import time

        s = client.post("/api/sessions", json={
            "title": "Yesterday", "scheduled_start": time.time() - 3600,
        }).json()
        assert s["status"] == "ready"

    def test_malformed_schedule_degrades_to_no_fixed_time(self, client):
        s = client.post("/api/sessions", json={
            "title": "Bad input", "scheduled_start": "not-a-number",
        }).json()
        assert s["scheduled_start"] is None
        assert s["status"] == "ready"

    def test_list_includes_calendar_fields(self, client):
        import time

        future = time.time() + 7200
        client.post("/api/sessions", json={"title": "Listed", "scheduled_start": future})
        row = next(r for r in client.get("/api/sessions").json() if r["title"] == "Listed")
        assert row["status"] == "scheduled"
        assert row["scheduled_start"] == future
        assert row["has_summary"] is False

    def test_status_tracks_state_through_the_capture_lifecycle(self, client):
        # `status` is a thin view over `state` (see MeetingSession.status); a
        # 3s clip's stub-ASR capture thread can finish before an HTTP round trip
        # completes, so the transitions are checked on the session object
        # directly rather than raced against real capture timing.
        sid, _, _ = _session(client)
        session = meeting_mod.manager.get(sid)
        assert session.status == "ready"
        session.state = "live"
        assert client.get(f"/api/sessions/{sid}").json()["status"] == "live"
        session.state = "ended"
        assert client.get(f"/api/sessions/{sid}").json()["status"] == "ended"

    def test_cancellation_preserves_a_scheduled_meeting(self, client):
        sid = client.post("/api/sessions", json={"title": "Cancel me"}).json()["id"]
        assert client.post(f"/api/sessions/{sid}/cancel").status_code == 200
        assert client.get(f"/api/sessions/{sid}").json()["state"] == "cancelled"

    def test_cancel_refuses_a_live_meeting(self, client):
        # A short clip's capture thread can finish before an HTTP round trip
        # completes, so the "live" state is set directly rather than raced for.
        sid, _, _ = _session(client)
        meeting_mod.manager.get(sid).state = "live"
        assert client.post(f"/api/sessions/{sid}/cancel").status_code == 409
        meeting_mod.manager.get(sid).state = "ended"

    def test_cancel_unknown_session_is_404(self, client):
        assert client.post("/api/sessions/mtg_nope/cancel").status_code == 404


class TestDecline:
    """Per-account decline: reversible, and invisible to everyone else."""

    def test_decline_then_list_shows_the_account(self, client):
        sid, _, _ = _session(client)
        out = client.post(f"/api/sessions/{sid}/decline").json()
        assert out["declined_by"] == [DEFAULT_ADMIN_ACCOUNT]
        row = next(r for r in client.get("/api/sessions").json() if r["id"] == sid)
        assert row["declined_by"] == [DEFAULT_ADMIN_ACCOUNT]

    def test_undecline_removes_the_account(self, client):
        sid, _, _ = _session(client)
        client.post(f"/api/sessions/{sid}/decline")
        out = client.post(f"/api/sessions/{sid}/undecline").json()
        assert out["declined_by"] == []

    def test_decline_is_per_account_not_global(self, client, member_client):
        # Two different signed-in people declining the same meeting.
        sid, _, _ = _session(client)
        client.post(f"/api/sessions/{sid}/decline")
        out = member_client.post(f"/api/sessions/{sid}/decline").json()
        assert out["declined_by"] == [DEFAULT_ADMIN_ACCOUNT, "member@example.ae"]

    def test_joining_withdraws_a_prior_decline(self, client):
        # Entering is an affirmative response; a declined meeting must not stay
        # parked in "Declined" once the same account actually joins it.
        sid, _, _ = _session(client)
        client.post(f"/api/sessions/{sid}/decline")
        client.post(f"/api/sessions/{sid}/join", json={})
        detail = client.get(f"/api/sessions/{sid}").json()
        assert DEFAULT_ADMIN_ACCOUNT not in detail["declined_by"]

    def test_decline_requires_signing_in(self, anon_client):
        assert anon_client.post("/api/sessions/mtg_any/decline").status_code == 401

    def test_decline_on_unknown_session_is_404(self, client):
        assert client.post("/api/sessions/mtg_nope/decline").status_code == 404
