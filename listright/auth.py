"""Accounts and sessions: bcrypt passwords, short access tokens, rotating refresh tokens.

How a session works:
- Log in -> an access token (a signed JWT, 15 min) that the page keeps in memory and
  sends as "Authorization: Bearer ...", plus a refresh token (random, 7 days) in an
  httpOnly cookie that page JavaScript can't read.
- When the access token expires, the page calls /auth/refresh. The refresh token is
  swapped for a new one (rotation). If an already-swapped token shows up again, someone
  copied it: every session of that user is ended.
- The database stores bcrypt hashes of passwords and SHA-256 hashes of refresh tokens,
  never the secrets themselves.
"""

import hashlib
import ipaddress
import logging
import os
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from functools import cache

import bcrypt
import jwt
from fastapi import APIRouter, Cookie, Depends, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError

from listright.db import RefreshToken, User, engine

ACCESS_MINUTES = 15
REFRESH_DAYS = 7
COOKIE = "lr_refresh"
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Failed logins allowed per (IP, email) per window, so passwords can't be guessed quickly.
MAX_FAILS, FAIL_WINDOW_S = 10, 15 * 60

log = logging.getLogger("listright")


@cache
def secret() -> str:
    """JWT signing key from LISTRIGHT_JWT_SECRET. Without one (local dev), a random key:
    tokens then stop working when the server restarts, which is fine on a laptop."""
    key = os.getenv("LISTRIGHT_JWT_SECRET")
    if not key:
        log.warning("LISTRIGHT_JWT_SECRET not set; using a random key for this run")
        key = secrets.token_urlsafe(32)
    return key


# ---- pure helpers -------------------------------------------------------------------

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def check_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed.encode())


# A real bcrypt hash to compare against when the email doesn't exist, so a wrong email
# takes as long as a wrong password and the response time doesn't reveal who has an account.
_DUMMY_HASH = hash_password("not-a-real-password")


def access_token(user_id: int, now: float | None = None) -> str:
    now = now or time.time()
    claims = {"sub": str(user_id), "iat": int(now), "exp": int(now + ACCESS_MINUTES * 60), "type": "access"}
    return jwt.encode(claims, secret(), algorithm="HS256")


def user_from_access(token: str) -> int:
    """Signed, unexpired access token -> user id; anything else -> 401."""
    try:
        claims = jwt.decode(token, secret(), algorithms=["HS256"], options={"require": ["exp", "sub"]})
    except jwt.PyJWTError:
        raise HTTPException(401, "please log in again")
    if claims.get("type") != "access":
        raise HTTPException(401, "please log in again")
    return int(claims["sub"])


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ---- database steps (take an open connection; the caller commits) --------------------

def create_user(conn, email: str, password: str) -> int:
    try:
        return conn.execute(insert(User).values(email=email, password_hash=hash_password(password))
                            .returning(User.id)).scalar_one()
    except IntegrityError:
        raise HTTPException(409, "an account with this email already exists")


def verify_login(conn, email: str, password: str) -> int | None:
    row = conn.execute(select(User.id, User.password_hash).where(User.email == email)).first()
    if row is None:
        check_password(password, _DUMMY_HASH)  # same work as a real check
        return None
    return row.id if check_password(password, row.password_hash) else None


def new_refresh(conn, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    conn.execute(insert(RefreshToken).values(user_id=user_id, token_hash=token_hash(token),
                                             expires_at=datetime.now(timezone.utc) + timedelta(days=REFRESH_DAYS)))
    return token


def rotate_refresh(conn, token: str) -> tuple[int, str] | None:
    """Valid refresh token -> (user id, new token); the old one stops working.
    A token that was already used means it was copied: end all of that user's sessions.
    Returns None instead of raising, so the caller's transaction commits the revocation
    (raising inside `with engine.begin()` would roll it back)."""
    now = datetime.now(timezone.utc)
    row = conn.execute(select(RefreshToken.id, RefreshToken.user_id, RefreshToken.expires_at, RefreshToken.revoked_at)
                       .where(RefreshToken.token_hash == token_hash(token))).first()
    if row is None or row.expires_at <= now:
        return None
    if row.revoked_at is not None:
        conn.execute(update(RefreshToken).where(RefreshToken.user_id == row.user_id,
                                                RefreshToken.revoked_at.is_(None)).values(revoked_at=now))
        log.warning("refresh token reused; all sessions ended", extra={"fields": {"user": row.user_id}})
        return None
    # Claim it in one statement: of two requests racing with the same token, only one gets a row back.
    claimed = conn.execute(update(RefreshToken).where(RefreshToken.id == row.id, RefreshToken.revoked_at.is_(None))
                           .values(revoked_at=now).returning(RefreshToken.id)).first()
    if claimed is None:  # lost the race: the token was used twice, treat it as copied
        conn.execute(update(RefreshToken).where(RefreshToken.user_id == row.user_id,
                                                RefreshToken.revoked_at.is_(None)).values(revoked_at=now))
        return None
    return row.user_id, new_refresh(conn, row.user_id)


def revoke_refresh(conn, token: str) -> None:
    conn.execute(update(RefreshToken).where(RefreshToken.token_hash == token_hash(token),
                                            RefreshToken.revoked_at.is_(None))
                 .values(revoked_at=datetime.now(timezone.utc)))


# ---- login attempt limit ---------------------------------------------------------------

_fails: dict[tuple[str, str], deque] = defaultdict(deque)
_fails_lock = threading.Lock()  # login runs in a thread pool: check-and-count must be one step
ACCOUNT_MAX_FAILS = 5 * MAX_FAILS  # looser per-account cap, so switching IPs doesn't reset the count
# Addresses that logged in to an account before skip its account-wide cap, so a stranger
# tripping the cap on purpose can't lock the owner out. shortcut: in-memory, like _fails.
_known: set[tuple[str, str]] = set()


def too_many_fails(key: tuple[str, str], now: float | None = None, limit: int = MAX_FAILS) -> bool:
    """shortcut: in-memory, per server process; move to Redis if there are several servers."""
    now = now or time.time()
    q = _fails[key]
    while q and q[0] < now - FAIL_WINDOW_S:
        q.popleft()
    return len(q) >= limit


def reserve_attempt(ip: str, email: str) -> bool:
    """Count the attempt before the slow password check, so parallel guesses can't all slip
    under the limit; a successful login takes it back (forget_attempt)."""
    now = time.time()
    with _fails_lock:
        if too_many_fails((ip, email), now) or (
                (ip, email) not in _known and too_many_fails(("*", email), now, ACCOUNT_MAX_FAILS)):
            return False
        _fails[(ip, email)].append(now)
        _fails[("*", email)].append(now)
        return True


def forget_attempt(ip: str, email: str) -> None:
    with _fails_lock:
        _known.add((ip, email))
        _fails.pop((ip, email), None)
        if _fails[("*", email)]:
            _fails[("*", email)].pop()


# ---- HTTP ------------------------------------------------------------------------------

@cache
def _engine():
    return engine()


def get_engine():
    return _engine()


class Credentials(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(min_length=8)


def clean(c: Credentials) -> tuple[str, str]:
    email = c.email.strip().lower()
    if not EMAIL.match(email):
        raise HTTPException(422, "that doesn't look like an email address")
    if len(c.password.encode()) > 72:  # bcrypt's limit; it refuses longer input
        raise HTTPException(422, "password must be at most 72 bytes")
    return email, c.password


def set_session(response: Response, user_id: int, refresh: str) -> dict:
    # Secure + httpOnly + SameSite=Strict, and only sent to /auth: page scripts and other sites can't use it.
    response.set_cookie(COOKIE, refresh, max_age=REFRESH_DAYS * 86400, httponly=True, secure=True,
                        samesite="strict", path="/auth")
    return {"access_token": access_token(user_id), "expires_in": ACCESS_MINUTES * 60}


router = APIRouter(prefix="/auth")


@router.post("/register")
def register(c: Credentials, response: Response, eng=Depends(get_engine)):
    email, password = clean(c)
    with eng.begin() as conn:
        user_id = create_user(conn, email, password)
        refresh = new_refresh(conn, user_id)
    log.info("registered", extra={"fields": {"user": user_id}})
    return set_session(response, user_id, refresh)


def client_ip(request: Request) -> str:
    """Behind the Space's proxy every request comes from the proxy, so the caller's address is in
    X-Forwarded-For. Only the rightmost entry is used: the proxy appends it, while anything to its
    left was sent by the caller and can be made up to get a fresh attempt count on every guess."""
    if os.getenv("LISTRIGHT_BEHIND_PROXY"):
        # All header lines, joined: a caller can send their own line, and headers.get() returns the first one
        entries = [e.strip() for e in ",".join(request.headers.getlist("x-forwarded-for")).split(",") if e.strip()]
        if entries:
            try:
                return str(ipaddress.ip_address(entries[-1]))
            except ValueError:
                pass  # not an address: fall through to the connection's own
    return request.client.host if request.client else ""


@router.post("/login")
def login(c: Credentials, request: Request, response: Response, eng=Depends(get_engine)):
    email, password = clean(c)
    ip = client_ip(request)
    if not reserve_attempt(ip, email):
        raise HTTPException(429, "too many attempts; try again in 15 minutes")
    with eng.begin() as conn:
        user_id = verify_login(conn, email, password)
        if user_id is None:
            raise HTTPException(401, "wrong email or password")
        refresh = new_refresh(conn, user_id)
    forget_attempt(ip, email)
    return set_session(response, user_id, refresh)


@router.post("/refresh")
def refresh(response: Response, lr_refresh: str | None = Cookie(default=None), eng=Depends(get_engine)):
    if not lr_refresh:
        raise HTTPException(401, "please log in")
    with eng.begin() as conn:
        rotated = rotate_refresh(conn, lr_refresh)
    if rotated is None:  # raised after the commit, so a reuse revocation sticks
        raise HTTPException(401, "please log in again")
    return set_session(response, *rotated)


@router.post("/logout")
def logout(response: Response, lr_refresh: str | None = Cookie(default=None), eng=Depends(get_engine)):
    if lr_refresh:
        with eng.begin() as conn:
            revoke_refresh(conn, lr_refresh)
    response.delete_cookie(COOKIE, path="/auth")
    return {"ok": True}


def current_user(authorization: str | None = Header(default=None)) -> int:
    """FastAPI dependency: the logged-in user's id, from "Authorization: Bearer <token>"."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "please log in")
    return user_from_access(authorization.removeprefix("Bearer "))


GUEST = 0  # no account: may try the sample photo, never upload or save (user ids start at 1)


def user_or_guest(authorization: str | None = Header(default=None)) -> int:
    """Like current_user, but no Authorization header means a guest instead of 401.
    A header that is there but invalid is still a 401, so an expired session isn't silently a guest."""
    return current_user(authorization) if authorization else GUEST
