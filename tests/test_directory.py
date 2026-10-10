"""The user directory: not authentication, but a curated roster an admin owns."""

import pytest

from full_sight.directory.users import DEFAULT_ADMIN_ACCOUNT, UserDirectory


@pytest.fixture
def d():
    directory = UserDirectory()
    directory.seed_default_admin()
    return directory


class TestSeeding:
    def test_fresh_directory_has_one_admin(self, d):
        admins = [u for u in d.list() if u.is_admin]
        assert len(admins) == 1
        assert admins[0].account == DEFAULT_ADMIN_ACCOUNT

    def test_seeding_twice_is_idempotent(self, d):
        before = len(d.list())
        d.seed_default_admin()
        assert len(d.list()) == before


class TestAddAndLookup:
    def test_add_returns_the_user(self, d):
        u = d.add("ahmed@x.ae", "Ahmed")
        assert u.account == "ahmed@x.ae" and u.name == "Ahmed" and not u.is_admin

    def test_lookup_is_case_insensitive(self, d):
        d.add("Ahmed@X.ae", "Ahmed")
        assert d.get("ahmed@x.ae") is not None
        assert d.get("AHMED@X.AE") is not None

    def test_duplicate_account_is_rejected(self, d):
        d.add("a@x.ae", "A")
        with pytest.raises(ValueError, match="already"):
            d.add("a@x.ae", "A again")

    def test_blank_account_is_rejected(self, d):
        with pytest.raises(ValueError, match="required"):
            d.add("  ", "No account")

    def test_blank_name_falls_back_to_account(self, d):
        u = d.add("noname@x.ae", "")
        assert u.name == "noname@x.ae"

    def test_unknown_account_lookup_returns_none(self, d):
        assert d.get("nobody@x.ae") is None


class TestAdminCheck:
    def test_default_admin_is_admin(self, d):
        assert d.is_admin(DEFAULT_ADMIN_ACCOUNT)

    def test_regular_user_is_not_admin(self, d):
        d.add("ahmed@x.ae", "Ahmed")
        assert not d.is_admin("ahmed@x.ae")

    def test_added_admin_is_admin(self, d):
        d.add("chief@x.ae", "Chief", is_admin=True)
        assert d.is_admin("chief@x.ae")

    def test_unknown_or_empty_account_is_never_admin(self, d):
        assert not d.is_admin("nobody@x.ae")
        assert not d.is_admin(None)
        assert not d.is_admin("")


class TestRemove:
    def test_remove_a_regular_user(self, d):
        d.add("gone@x.ae", "Gone")
        d.remove("gone@x.ae")
        assert d.get("gone@x.ae") is None

    def test_remove_unknown_user_raises_keyerror(self, d):
        with pytest.raises(KeyError):
            d.remove("nobody@x.ae")

    def test_cannot_remove_the_last_admin(self, d):
        # A fresh directory has exactly one admin (the seeded default).
        with pytest.raises(ValueError, match="last remaining admin"):
            d.remove(DEFAULT_ADMIN_ACCOUNT)

    def test_can_remove_an_admin_when_another_remains(self, d):
        d.add("second-admin@x.ae", "Second", is_admin=True)
        d.remove(DEFAULT_ADMIN_ACCOUNT)  # no longer the last one
        assert d.get(DEFAULT_ADMIN_ACCOUNT) is None
        assert d.is_admin("second-admin@x.ae")


def test_list_is_sorted_oldest_first(d):
    d.add("c@x.ae", "C")
    d.add("b@x.ae", "B")
    accounts = [u.account for u in d.list()]
    assert accounts == [DEFAULT_ADMIN_ACCOUNT, "c@x.ae", "b@x.ae"]
