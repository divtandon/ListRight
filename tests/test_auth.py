"""Login and sessions. Pure parts always run; database parts need Postgres (skipped without it)."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from listright import auth


def test_password_hash_checks_and_never_stores_the_password():
    h = auth.hash_password("correct horse")
    assert "correct horse" not in h
    assert auth.check_password("correct horse", h) and not auth.check_password("wrong horse", h)


def test_access_token_round_trip_and_expiry():
    assert auth.user_from_access(auth.access_token(42)) == 42
    expired = auth.access_token(42, now=1_000_000)  # issued in 1970
    with pytest.raises(auth.HTTPException):
        auth.user_from_access(expired)
    with pytest.raises(auth.HTTPException):
        auth.user_from_access(auth.access_token(42) + "x")  # tampered signature


def test_login_attempts_are_limited():
    key = ("1.2.3.4", "a@b.co")
    auth._fails.pop(key, None)
    for _ in range(auth.MAX_FAILS):
        auth._fails[key].append(1000.0)
    assert auth.too_many_fails(key, now=1001.0)
    assert not auth.too_many_fails(key, now=1000.0 + auth.FAIL_WINDOW_S + 1)  # old failures expire


def test_failed_logins_are_counted_per_account_too():
    email = "limit@example.com"
    for i in range(auth.ACCOUNT_MAX_FAILS):  # each guess from a new address...
        assert auth.reserve_attempt(f"10.0.0.{i}", email)
    assert not auth.reserve_attempt("10.9.9.9", email)  # ...still hits the account cap
    auth._known.add(("192.168.1.5", email))
    assert auth.reserve_attempt("192.168.1.5", email)    # but the owner's usual address isn't locked out
    auth._known.discard(("192.168.1.5", email))
    for k in [k for k in auth._fails if k[1] == email]:
        auth._fails.pop(k)


def test_refresh_rotates_and_reuse_ends_every_session(eng):
    with eng.begin() as conn:
        uid = auth.create_user(conn, "seller@example.com", "password1")
        first = auth.new_refresh(conn, uid)
        other_device = auth.new_refresh(conn, uid)
    with eng.begin() as conn:
        same_uid, second = auth.rotate_refresh(conn, first)
    assert same_uid == uid and second != first
    with eng.begin() as conn:                # the old token was copied and replayed...
        assert auth.rotate_refresh(conn, first) is None
    for token in (second, other_device):     # ...so every session of that user is over
        with eng.begin() as conn:
            assert auth.rotate_refresh(conn, token) is None


def test_http_register_login_refresh_logout(eng):
    app = FastAPI()
    app.include_router(auth.router)
    app.dependency_overrides[auth.get_engine] = lambda: eng
    c = TestClient(app, base_url="https://testserver")  # the cookie is Secure, so use https

    r = c.post("/auth/register", json={"email": " New@Example.com ", "password": "password1"})
    assert r.status_code == 200 and auth.user_from_access(r.json()["access_token"]) > 0
    assert c.post("/auth/register", json={"email": "new@example.com", "password": "password1"}).status_code == 409

    assert c.post("/auth/login", json={"email": "new@example.com", "password": "nope-nope"}).status_code == 401
    assert c.post("/auth/login", json={"email": "new@example.com", "password": "password1"}).status_code == 200

    assert c.post("/auth/refresh").status_code == 200   # cookie from login
    assert c.post("/auth/logout").status_code == 200
    assert c.post("/auth/refresh").status_code == 401   # logged out: cookie gone and token revoked

    assert c.post("/auth/register", json={"email": "not-an-email", "password": "password1"}).status_code == 422
    assert c.post("/auth/register", json={"email": "a@b.co", "password": "short"}).status_code == 422


def test_a_made_up_forwarded_address_does_not_reset_the_attempt_count(monkeypatch):
    from starlette.requests import Request
    from listright.auth import client_ip

    def request(*lines):
        headers = [(b"x-forwarded-for", line.encode()) for line in lines]
        return Request({"type": "http", "headers": headers, "client": ("10.0.0.9", 1234)})

    assert client_ip(request("1.2.3.4")) == "10.0.0.9"         # not behind a proxy: header ignored
    monkeypatch.setenv("LISTRIGHT_BEHIND_PROXY", "1")
    assert client_ip(request("6.6.6.6, 203.0.113.7")) == "203.0.113.7"  # caller's fake left part ignored
    assert client_ip(request()) == "10.0.0.9"
    assert client_ip(request("6.6.6.6", "203.0.113.7")) == "203.0.113.7"  # caller's own extra header line ignored
    assert client_ip(request("not-an-ip")) == "10.0.0.9"
