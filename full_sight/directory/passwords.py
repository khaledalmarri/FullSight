"""Password hashing.

scrypt from the standard library: memory-hard, in CPython's `hashlib`, and
therefore no new dependency to audit. Each password gets its own 16-byte salt,
and the stored string carries the parameters so they can be raised later
without invalidating existing hashes.

Format: ``scrypt$<n>$<r>$<p>$<salt-hex>$<hash-hex>``
"""

from __future__ import annotations

import hashlib
import hmac
import os

# Deliberately slow: this is the only thing standing between a leaked database
# file and every account in it. scrypt needs 128*N*r bytes, and OpenSSL caps
# that at 32 MB unless `maxmem` says otherwise — so it is passed explicitly
# rather than silently tuning the cost down to fit the default.
_N = 2**15
_R = 8
_P = 1
_DKLEN = 32
_SALT_BYTES = 16
_MAXMEM = 128 * _N * _R * 2

MIN_PASSWORD_LENGTH = 8


class WeakPasswordError(ValueError):
    pass


def hash_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise WeakPasswordError(
            f"password must be at least {MIN_PASSWORD_LENGTH} characters"
        )
    salt = os.urandom(_SALT_BYTES)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_N, r=_R, p=_P,
        dklen=_DKLEN, maxmem=_MAXMEM,
    )
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str | None) -> bool:
    """Check a password against a stored hash.

    Returns False rather than raising for malformed or missing hashes: an
    account with no usable hash simply cannot be logged into.
    """
    if not stored or not password:
        return False
    try:
        scheme, n, r, p, salt_hex, digest_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt_hex),
            n=int(n), r=int(r), p=int(p), dklen=len(expected),
            # Sized from the stored parameters, so a hash written with higher
            # settings than today's defaults still verifies.
            maxmem=128 * int(n) * int(r) * 2,
        )
    except (ValueError, TypeError):
        return False
    # Constant time: a timing difference here leaks how much of the hash matched.
    return hmac.compare_digest(actual, expected)
