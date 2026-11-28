"""The catalogue survives a restart; the machinery does not pretend to.

Each test builds a SessionManager, throws it away, and builds another against
the same database file — which is what a server restart actually does.
"""

import pytest

from full_sight.directory.users import DEFAULT_ADMIN_ACCOUNT, UserDirectory
from full_sight.session.meeting import SessionManager
from full_sight.types import ActionItem, MeetingSummary


def _restart() -> SessionManager:
    """A fresh registry over the same database — i.e. a new process."""
    m = SessionManager()
    m.load()
    return m


class TestMeetingPersistence:
    def test_a_scheduled_meeting_comes_back(self):
        before = SessionManager()
        s = before.create(title="Quarterly review", place="Room A",
                          organizer="chair@x.ae", invitees=["a@x.ae", "b@x.ae"],
                          scheduled_start=1790900000.0, scheduled_end=1790903600.0)

        after = _restart()
        row = after.get(s.id)
        assert row.title == "Quarterly review"
        assert row.place == "Room A"
        assert row.organizer == "chair@x.ae"
        assert row.invitees == ["a@x.ae", "b@x.ae"]
        assert row.scheduled_start == 1790900000.0
        assert row.scheduled_end == 1790903600.0

    def test_declines_survive(self):
        before = SessionManager()
        s = before.create(title="Optional")
        s.decline("busy@x.ae")

        assert "busy@x.ae" in _restart().get(s.id).declined_by

    def test_undecline_survives(self):
        before = SessionManager()
        s = before.create(title="Optional")
        s.decline("busy@x.ae")
        s.undecline("busy@x.ae")

        assert _restart().get(s.id).declined_by == set()

    def test_a_deleted_meeting_stays_deleted(self):
        before = SessionManager()
        s = before.create(title="Cancelled")
        before.delete(s.id)

        with pytest.raises(KeyError):
            _restart().get(s.id)

    def test_summary_and_approval_survive(self):
        before = SessionManager()
        s = before.create(title="With summary")
        s.summary = MeetingSummary(
            topics_en=["Budget"], topics_ar=["الميزانية"],
            decisions_en=["Four million"], decisions_ar=["أربعة ملايين"],
            actions=[ActionItem("إعداد", "Prepare the doc", owner="Fatima")],
            approved=True,
        )
        s._emit({"type": "summary", "summary": s.summary_dict()})

        restored = _restart().get(s.id).summary
        assert restored is not None
        assert restored.topics_en == ["Budget"]
        assert restored.decisions_ar == ["أربعة ملايين"]
        assert restored.approved is True
        assert restored.actions[0].owner == "Fatima"

    def test_a_live_meeting_is_never_restored_as_live(self):
        # The process that was capturing is gone; calling it live would promise
        # a stream that does not exist.
        before = SessionManager()
        s = before.create(title="Was live")
        s.state = "live"
        s._emit({"type": "state", "state": "live"})

        assert _restart().get(s.id).state == "paused"

    def test_loading_twice_does_not_duplicate(self):
        before = SessionManager()
        before.create(title="Only once")

        after = SessionManager()
        after.load()
        after.load()
        assert len([r for r in after.list() if r["title"] == "Only once"]) == 1

    def test_an_empty_database_loads_cleanly(self):
        assert _restart().list() == []


class TestDirectoryPersistence:
    def test_added_users_come_back(self):
        d1 = UserDirectory()
        d1.seed_default_admin()
        d1.add("ahmed@x.ae", "Ahmed")

        accounts = [u.account for u in UserDirectory().list()]
        assert accounts == [DEFAULT_ADMIN_ACCOUNT, "ahmed@x.ae"]

    def test_removed_users_stay_removed(self):
        d1 = UserDirectory()
        d1.seed_default_admin()
        d1.add("temp@x.ae", "Temp")
        d1.remove("temp@x.ae")

        assert UserDirectory().get("temp@x.ae") is None

    def test_admin_flag_survives(self):
        d1 = UserDirectory()
        d1.seed_default_admin()
        d1.add("chief@x.ae", "Chief", is_admin=True)

        assert UserDirectory().is_admin("chief@x.ae")

    def test_seeding_an_already_seeded_database_is_a_no_op(self):
        d1 = UserDirectory()
        d1.seed_default_admin()
        d2 = UserDirectory()
        d2.seed_default_admin()
        assert len(d2.list()) == 1


def test_a_meeting_without_a_record_row_still_loads():
    """Legacy meetings have no meeting_records row; restoring one must not drop
    the whole catalogue."""
    from full_sight.db import get_session
    from full_sight.db.models import MeetingRecordRow

    before = SessionManager()
    legacy = before.create(title="Legacy")
    kept = before.create(title="Current")
    with get_session() as db:
        db.delete(db.get(MeetingRecordRow, legacy.id))

    after = _restart()
    assert after.get(legacy.id).title == "Legacy"
    assert after.get(kept.id).title == "Current"
