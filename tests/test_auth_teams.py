"""Sign-in, roles, and teams.

The point of these is the boundary: that identity comes from a token the server
issued, not from a field the caller filled in, and that the admin check cannot
be talked around.
"""

import pytest

from full_sight.directory.auth import DEFAULT_ADMIN_PASSWORD, AuthError, auth
from full_sight.directory.passwords import (
    WeakPasswordError,
    hash_password,
    verify_password,
)
from full_sight.directory.users import DEFAULT_ADMIN_ACCOUNT, UserDirectory


class TestPasswordHashing:
    def test_a_correct_password_verifies(self):
        assert verify_password("correct horse", hash_password("correct horse"))

    def test_a_wrong_password_does_not(self):
        assert not verify_password("wrong horse", hash_password("correct horse"))

    def test_the_hash_does_not_contain_the_password(self):
        assert "correct horse" not in hash_password("correct horse")

    def test_the_same_password_hashes_differently_each_time(self):
        # Per-password salt: two users with the same password must not share a
        # hash, or cracking one cracks both.
        assert hash_password("same password") != hash_password("same password")

    def test_short_passwords_are_refused(self):
        with pytest.raises(WeakPasswordError):
            hash_password("short")

    @pytest.mark.parametrize("stored", [None, "", "garbage", "scrypt$bad$format"])
    def test_unusable_stored_hashes_fail_closed(self, stored):
        assert not verify_password("anything", stored)


class TestLogin:
    def test_seeded_admin_can_sign_in(self):
        UserDirectory().seed_default_admin()
        token, user = auth.login(DEFAULT_ADMIN_ACCOUNT, DEFAULT_ADMIN_PASSWORD)
        assert user.is_admin and token

    def test_seeded_admin_is_flagged_to_change_its_password(self):
        user = UserDirectory().seed_default_admin()
        assert user.must_change_password is True

    def test_wrong_password_is_refused(self):
        UserDirectory().seed_default_admin()
        with pytest.raises(AuthError):
            auth.login(DEFAULT_ADMIN_ACCOUNT, "not the password")

    def test_unknown_account_gives_the_same_message_as_a_wrong_password(self):
        # Distinguishing them would tell an attacker which accounts exist.
        UserDirectory().seed_default_admin()
        with pytest.raises(AuthError) as unknown:
            auth.login("nobody@x.ae", "whatever123")
        with pytest.raises(AuthError) as wrong:
            auth.login(DEFAULT_ADMIN_ACCOUNT, "whatever123")
        assert str(unknown.value) == str(wrong.value)

    def test_an_account_without_a_password_cannot_sign_in(self):
        d = UserDirectory()
        d.seed_default_admin()
        d.add("nopass@x.ae", "No Password")
        with pytest.raises(AuthError):
            auth.login("nopass@x.ae", "")

    def test_a_token_resolves_to_its_user(self):
        UserDirectory().seed_default_admin()
        token, _ = auth.login(DEFAULT_ADMIN_ACCOUNT, DEFAULT_ADMIN_PASSWORD)
        assert auth.user_for_token(token).account == DEFAULT_ADMIN_ACCOUNT

    def test_logging_out_revokes_the_token_immediately(self):
        UserDirectory().seed_default_admin()
        token, _ = auth.login(DEFAULT_ADMIN_ACCOUNT, DEFAULT_ADMIN_PASSWORD)
        auth.logout(token)
        assert auth.user_for_token(token) is None

    @pytest.mark.parametrize("token", [None, "", "not-a-real-token"])
    def test_junk_tokens_resolve_to_nobody(self, token):
        assert auth.user_for_token(token) is None

    def test_changing_a_password_clears_the_must_change_flag(self):
        d = UserDirectory()
        d.seed_default_admin()
        auth.change_password(DEFAULT_ADMIN_ACCOUNT, DEFAULT_ADMIN_PASSWORD, "a-new-password")
        assert d.get(DEFAULT_ADMIN_ACCOUNT).must_change_password is False
        assert auth.login(DEFAULT_ADMIN_ACCOUNT, "a-new-password")

    def test_changing_a_password_needs_the_current_one(self):
        UserDirectory().seed_default_admin()
        with pytest.raises(AuthError):
            auth.change_password(DEFAULT_ADMIN_ACCOUNT, "wrong", "a-new-password")


class TestAuthRoutes:
    def test_login_returns_a_token_and_the_user(self, anon_client):
        r = anon_client.post("/api/auth/login", json={
            "account": DEFAULT_ADMIN_ACCOUNT, "password": DEFAULT_ADMIN_PASSWORD,
        })
        assert r.status_code == 200
        assert r.json()["token"]
        assert r.json()["user"]["is_admin"] is True

    def test_bad_credentials_are_401(self, anon_client):
        r = anon_client.post("/api/auth/login", json={
            "account": DEFAULT_ADMIN_ACCOUNT, "password": "nope",
        })
        assert r.status_code == 401

    def test_login_never_returns_a_password_hash(self, anon_client):
        r = anon_client.post("/api/auth/login", json={
            "account": DEFAULT_ADMIN_ACCOUNT, "password": DEFAULT_ADMIN_PASSWORD,
        })
        user = r.json()["user"]
        assert "password_hash" not in user
        # The scrypt prefix is what a leaked hash would look like.
        assert "scrypt$" not in str(user)

    def test_listing_users_never_returns_password_hashes(self, api_client):
        assert "scrypt$" not in str(api_client.get("/api/users").json())

    def test_me_identifies_the_signed_in_user(self, api_client):
        assert api_client.get("/api/auth/me").json()["account"] == DEFAULT_ADMIN_ACCOUNT

    def test_me_requires_a_token(self, anon_client):
        assert anon_client.get("/api/auth/me").status_code == 401

    def test_removing_a_user_revokes_their_tokens(self, api_client, anon_client):
        api_client.post("/api/users", json={
            "account": "doomed@x.ae", "name": "Doomed", "password": "doomed-password",
        })
        token = anon_client.post("/api/auth/login", json={
            "account": "doomed@x.ae", "password": "doomed-password",
        }).json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        assert anon_client.get("/api/auth/me", headers=headers).status_code == 200

        api_client.delete("/api/users/doomed@x.ae")
        # Not "when the token expires" — now.
        assert anon_client.get("/api/auth/me", headers=headers).status_code == 401


class TestTeams:
    def test_admin_creates_a_team_with_members(self, api_client):
        for acct in ("sara@x.ae", "omar@x.ae"):
            api_client.post("/api/users", json={
                "account": acct, "name": acct.split("@")[0], "password": "member-pass-1",
            })
        r = api_client.post("/api/teams", json={
            "name": "Policy Unit", "description": "Quarterly reviews",
            "members": ["sara@x.ae", "omar@x.ae"],
        })
        assert r.status_code == 200
        assert sorted(r.json()["member_accounts"]) == ["omar@x.ae", "sara@x.ae"]

    def test_a_non_admin_can_create_a_team(self, member_client):
        assert member_client.post("/api/teams", json={"name": "New team"}).status_code == 200

    def test_team_names_are_unique(self, api_client):
        api_client.post("/api/teams", json={"name": "Duplicated"})
        assert api_client.post("/api/teams", json={"name": "Duplicated"}).status_code == 400

    def test_a_team_needs_a_name(self, api_client):
        assert api_client.post("/api/teams", json={"name": "  "}).status_code == 400

    def test_unknown_member_accounts_are_skipped_not_fatal(self, api_client):
        r = api_client.post("/api/teams", json={
            "name": "Partly real", "members": ["ghost@nowhere.ae"],
        })
        assert r.status_code == 200
        assert r.json()["member_accounts"] == []

    def test_membership_can_be_replaced(self, api_client):
        api_client.post("/api/users", json={
            "account": "one@x.ae", "name": "One", "password": "member-pass-1"})
        api_client.post("/api/users", json={
            "account": "two@x.ae", "name": "Two", "password": "member-pass-2"})
        team = api_client.post("/api/teams", json={
            "name": "Shifting", "members": ["one@x.ae"]}).json()

        r = api_client.put(f"/api/teams/{team['id']}/members", json={"members": ["two@x.ae"]})
        assert r.json()["member_accounts"] == ["two@x.ae"]

    def test_a_team_can_be_deleted(self, api_client):
        team = api_client.post("/api/teams", json={"name": "Temporary"}).json()
        assert api_client.delete(f"/api/teams/{team['id']}").status_code == 200
        assert all(t["id"] != team["id"] for t in api_client.get("/api/teams").json())

    def test_teams_survive_a_restart(self, api_client):
        from full_sight.directory.teams import TeamDirectory

        api_client.post("/api/teams", json={"name": "Durable"})
        assert any(t.name == "Durable" for t in TeamDirectory().list())


class TestTeamScheduling:
    def test_scheduling_for_a_team_invites_every_member(self, api_client):
        for acct in ("a@x.ae", "b@x.ae"):
            api_client.post("/api/users", json={
                "account": acct, "name": acct, "password": "member-pass-1"})
        team = api_client.post("/api/teams", json={
            "name": "Whole team", "members": ["a@x.ae", "b@x.ae"]}).json()

        meeting = api_client.post("/api/sessions", json={
            "title": "Team sync", "team_id": team["id"]}).json()
        assert sorted(meeting["invitees"]) == ["a@x.ae", "b@x.ae"]
        assert meeting["team_id"] == team["id"]

    def test_scheduling_for_an_unknown_team_is_404(self, api_client):
        r = api_client.post("/api/sessions", json={"title": "x", "team_id": "t_nope"})
        assert r.status_code == 404

    def test_later_membership_changes_do_not_rewrite_a_past_meeting(self, api_client):
        # A meeting records who was invited *then*.
        api_client.post("/api/users", json={
            "account": "orig@x.ae", "name": "Orig", "password": "member-pass-1"})
        api_client.post("/api/users", json={
            "account": "added@x.ae", "name": "Added", "password": "member-pass-2"})
        team = api_client.post("/api/teams", json={
            "name": "Changing", "members": ["orig@x.ae"]}).json()
        meeting = api_client.post("/api/sessions", json={
            "title": "Before the change", "team_id": team["id"]}).json()

        api_client.put(f"/api/teams/{team['id']}/members",
                       json={"members": ["orig@x.ae", "added@x.ae"]})

        after = api_client.get(f"/api/sessions/{meeting['id']}").json()
        assert after["invitees"] == ["orig@x.ae"]

    def test_the_organizer_is_the_signed_in_user(self, member_client):
        meeting = member_client.post("/api/sessions", json={"title": "Mine"}).json()
        assert meeting["organizer"] == "member@example.ae"


class TestAccountCreationRequiresAPassword:
    """An account with no password can never be signed into."""

    def test_creating_an_account_without_a_password_is_refused(self, api_client):
        r = api_client.post("/api/users", json={"account": "nopass@x.ae", "name": "No Pass"})
        assert r.status_code == 400
        assert "password" in r.json()["detail"].lower()

    def test_a_blank_password_is_refused(self, api_client):
        r = api_client.post("/api/users", json={
            "account": "blank@x.ae", "name": "Blank", "password": "   ",
        })
        assert r.status_code == 400

    def test_a_too_short_password_is_refused(self, api_client):
        r = api_client.post("/api/users", json={
            "account": "short@x.ae", "name": "Short", "password": "abc",
        })
        assert r.status_code == 400

    def test_the_refused_account_was_not_created(self, api_client):
        api_client.post("/api/users", json={"account": "ghost@x.ae", "name": "Ghost"})
        accounts = [u["account"] for u in api_client.get("/api/users").json()]
        assert "ghost@x.ae" not in accounts
