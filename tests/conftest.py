import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    """Point every test at its own SQLite file.

    The directory and the meeting catalogue are now persisted, so without this
    one test's users would be visible to the next — and worse, a test run would
    write into the developer's real data/fullsight.db.
    """
    from full_sight.config import settings
    from full_sight.db import engine as db_engine

    monkeypatch.setattr(settings, "database_path", tmp_path / "test.db")
    for key in ("uploads_dir", "outputs_dir", "recordings_dir", "index_dir"):
        path = tmp_path / key
        path.mkdir()
        monkeypatch.setattr(settings, key, path)
    from full_sight.session import meeting
    monkeypatch.setattr(meeting, "manager", meeting.SessionManager())
    import importlib
    web_app = importlib.import_module("full_sight.web.app")
    monkeypatch.setattr(web_app, "manager", meeting.manager)
    db_engine.reset_engine()
    yield
    db_engine.reset_engine()


@pytest.fixture
def api_client():
    """A TestClient signed in as the seeded admin.

    Every API route except /api/health and login now requires a bearer token,
    so tests that exercise behaviour rather than the auth boundary itself start
    authenticated. Tests for the boundary use `anon_client` or `member_client`.
    """
    from fastapi.testclient import TestClient

    from full_sight.directory.auth import DEFAULT_ADMIN_PASSWORD
    from full_sight.directory.users import DEFAULT_ADMIN_ACCOUNT
    from full_sight.web.app import app

    with TestClient(app) as c:
        res = c.post("/api/auth/login", json={
            "account": DEFAULT_ADMIN_ACCOUNT, "password": DEFAULT_ADMIN_PASSWORD,
        })
        assert res.status_code == 200, res.text
        c.headers.update({"Authorization": f"Bearer {res.json()['token']}"})
        yield c


@pytest.fixture
def anon_client():
    """A TestClient with no credentials, for checking that routes refuse."""
    from fastapi.testclient import TestClient

    from full_sight.web.app import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def member_client(api_client):
    """A TestClient signed in as a non-admin, for checking the admin boundary."""
    from fastapi.testclient import TestClient

    from full_sight.web.app import app

    api_client.post("/api/users", json={
        "account": "member@example.ae", "name": "Member",
        "password": "member-password", "is_admin": False,
    })
    with TestClient(app) as c:
        res = c.post("/api/auth/login", json={
            "account": "member@example.ae", "password": "member-password",
        })
        assert res.status_code == 200, res.text
        c.headers.update({"Authorization": f"Bearer {res.json()['token']}"})
        yield c
