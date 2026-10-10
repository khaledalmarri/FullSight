"""The /api/users routes, and the session fields that depend on them
(`place` and `invitees`).

Isolation comes from conftest's `isolated_database`: the directory is now
persisted, so each test gets its own SQLite file rather than its own in-memory
object. The seeded admin is created by the `api_client` login fixture.
"""

import pytest

pytest.importorskip("fastapi")

from full_sight.directory.users import DEFAULT_ADMIN_ACCOUNT  # noqa: E402


@pytest.fixture
def client(api_client):
    """Signed in as the seeded admin — see conftest.api_client."""
    return api_client


class TestListUsers:
    def test_fresh_directory_lists_the_seeded_admin(self, client):
        rows = client.get("/api/users").json()
        assert len(rows) == 1
        assert rows[0]["account"] == DEFAULT_ADMIN_ACCOUNT
        assert rows[0]["is_admin"] is True

    def test_health_reports_the_default_admin_account(self, client):
        assert client.get("/api/health").json()["default_admin_account"] == DEFAULT_ADMIN_ACCOUNT


class TestCreateUser:
    def test_admin_can_add_a_user(self, client):
        r = client.post("/api/users", json={
            "account": "ahmed@x.ae", "name": "Ahmed", "password": "ahmed-password",
        })
        assert r.status_code == 200
        body = r.json()
        assert body["account"] == "ahmed@x.ae" and body["is_admin"] is False

    def test_non_admin_cannot_add_a_user(self, member_client):
        r = member_client.post("/api/users", json={
            "account": "ahmed@x.ae", "name": "Ahmed", "password": "a-password-1",
        })
        assert r.status_code == 403

    def test_signed_out_caller_cannot_add_a_user(self, anon_client):
        r = anon_client.post("/api/users", json={
            "account": "ahmed@x.ae", "name": "Ahmed", "password": "a-password-1",
        })
        assert r.status_code == 401

    def test_duplicate_account_is_rejected(self, client):
        body = {"account": "dup@x.ae", "name": "A", "password": "dup-password"}
        client.post("/api/users", json=body)
        r = client.post("/api/users", json=body)
        assert r.status_code == 400

    def test_can_create_a_second_admin(self, client):
        r = client.post("/api/users", json={
            "account": "chief@x.ae", "name": "Chief", "is_admin": True,
            "password": "chief-password",
        })
        assert r.json()["is_admin"] is True
        # That new admin can sign in and add users itself.
        token = client.post("/api/auth/login", json={
            "account": "chief@x.ae", "password": "chief-password",
        }).json()["token"]
        r2 = client.post(
            "/api/users",
            headers={"Authorization": f"Bearer {token}"},
            json={"account": "third@x.ae", "name": "Third", "password": "third-password"},
        )
        assert r2.status_code == 200


class TestDeleteUser:
    def test_admin_can_remove_a_regular_user(self, client):
        client.post("/api/users", json={
            "account": "gone@x.ae", "name": "Gone", "password": "gone-password",
        })
        r = client.delete("/api/users/gone@x.ae")
        assert r.status_code == 200
        assert "gone@x.ae" not in [u["account"] for u in client.get("/api/users").json()]

    def test_non_admin_cannot_remove_a_user(self, member_client):
        r = member_client.delete("/api/users/" + DEFAULT_ADMIN_ACCOUNT)
        assert r.status_code == 403

    def test_cannot_remove_the_last_admin(self, client):
        r = client.delete(f"/api/users/{DEFAULT_ADMIN_ACCOUNT}")
        assert r.status_code == 400

    def test_remove_unknown_user_is_404(self, client):
        r = client.delete("/api/users/nobody@x.ae")
        assert r.status_code == 404


class TestMeetingPlaceAndInvitees:
    def test_create_with_place_and_invitees(self, client):
        s = client.post("/api/sessions", json={
            "title": "Board sync", "place": "Conference Room A",
            "invitees": ["ahmed@x.ae", "sara@x.ae"],
        }).json()
        assert s["place"] == "Conference Room A"
        assert s["invitees"] == ["ahmed@x.ae", "sara@x.ae"]

    def test_invitees_are_deduplicated_preserving_order(self, client):
        s = client.post("/api/sessions", json={
            "title": "Dup check", "invitees": ["a@x.ae", "b@x.ae", "a@x.ae"],
        }).json()
        assert s["invitees"] == ["a@x.ae", "b@x.ae"]

    def test_blank_invitee_strings_are_dropped(self, client):
        s = client.post("/api/sessions", json={
            "title": "Blanks", "invitees": ["a@x.ae", "  ", ""],
        }).json()
        assert s["invitees"] == ["a@x.ae"]

    def test_no_place_or_invitees_defaults_empty(self, client):
        s = client.post("/api/sessions", json={"title": "Bare"}).json()
        assert s["place"] is None
        assert s["invitees"] == []

    def test_place_and_invitees_appear_in_the_list_endpoint(self, client):
        client.post("/api/sessions", json={
            "title": "Listed with place", "place": "Zoom", "invitees": ["x@x.ae"],
        })
        row = next(r for r in client.get("/api/sessions").json()
                  if r["title"] == "Listed with place")
        assert row["place"] == "Zoom"
        assert row["invitees"] == ["x@x.ae"]
