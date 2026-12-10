"""Engineer accounts for the UI: password hashing, sessions, engine scoping and the audit log.

- Passwords: scrypt (stdlib `hashlib.scrypt`, n=2**14, r=8, p=1, 16-byte salt), compared in
  constant time. Plain passwords are never stored or logged.
- Sessions: a random 32-byte token is returned once at login; only its SHA-256 is stored, with an
  expiry (default 8 h, `SESSION_HOURS`). Logout deletes it.
- Lockout: 5 failed logins lock the account for 15 minutes.
- Scope: each user has engine-key patterns (fnmatch, e.g. ``FD001/*``); an engineer only sees
  engines matching them. ``admin`` sees everything and may manage users (CLI only).
- Every state-changing action by a person is written to ``audit_log``.
"""

from __future__ import annotations

import base64
import fnmatch
import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, insert, select, update
from sqlalchemy.engine import Engine

from industrial_pulse.storage import schema as t

_N, _R, _P, _DKLEN = 2**14, 8, 1, 32
MAX_FAILED, LOCK_MINUTES = 5, 15
ROLES = ("engineer", "admin")


def hash_password(password: str) -> str:
    if len(password) < 10:
        raise ValueError("password must have at least 10 characters")
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=_DKLEN)
    enc = base64.b64encode
    return f"scrypt${_N}${_R}${_P}${enc(salt).decode()}${enc(dk).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, dk = stored.split("$")
        if algo != "scrypt":
            return False
        want = base64.b64decode(dk)
        got = hashlib.scrypt(
            password.encode(),
            salt=base64.b64decode(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(want),
        )
        return hmac.compare_digest(got, want)
    except (ValueError, TypeError):
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(ts: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; treat them as UTC."""
    if ts is None:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


@dataclass
class Principal:
    """Who is calling: an engineer/admin session, or a machine client with the API key."""

    username: str
    role: str
    display_name: str = ""
    engines: list[str] = field(default_factory=list)
    machine: bool = False

    def can_see(self, engine_key: str) -> bool:
        if self.machine or self.role == "admin":
            return True
        return any(fnmatch.fnmatchcase(engine_key, pat) for pat in self.engines)

    def public(self) -> dict[str, Any]:
        return {
            "username": self.username,
            "display_name": self.display_name,
            "role": self.role,
            "engines": self.engines,
        }


def create_user(
    db: Engine,
    username: str,
    password: str,
    display_name: str,
    engines: list[str],
    role: str = "engineer",
) -> None:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    if not engines and role == "engineer":
        raise ValueError("an engineer needs at least one engine pattern, e.g. FD001/*")
    with db.begin() as c:
        c.execute(
            insert(t.users).values(
                username=username,
                display_name=display_name,
                password_hash=hash_password(password),
                role=role,
                engines=list(engines),
                active=True,
                failed_logins=0,
            )
        )
        audit(c, "cli", "user.create", username, {"role": role, "engines": list(engines)})


def set_password(db: Engine, username: str, password: str) -> None:
    with db.begin() as c:
        n = c.execute(
            update(t.users)
            .where(t.users.c.username == username)
            .values(password_hash=hash_password(password), failed_logins=0, locked_until=None)
        ).rowcount
        if not n:
            raise KeyError(username)
        c.execute(delete(t.sessions).where(t.sessions.c.username == username))
        audit(c, "cli", "user.password_reset", username, None)


def audit(conn, username: str, action: str, target: str | None, detail: Any) -> None:
    conn.execute(
        insert(t.audit_log).values(username=username, action=action, target=target, detail=detail)
    )


class LoginError(Exception):
    pass


def login(db: Engine, username: str, password: str, hours: float | None = None) -> dict[str, Any]:
    """Return {token, expires_at, user}; raise LoginError with a generic message otherwise.

    The failure counter, lock and audit record are committed BEFORE the error is raised (raising
    inside the transaction would roll them back and silently disable the lockout)."""
    hours = hours if hours is not None else float(os.environ.get("SESSION_HOURS", "8"))
    error: str | None = None
    with db.begin() as c:
        u = c.execute(select(t.users).where(t.users.c.username == username)).mappings().first()
        locked = _aware(u["locked_until"]) if u is not None else None
        if u is None or not u["active"]:
            hash_password("x" * 10)  # similar timing for unknown users
            audit(c, username, "login.failed", None, {"reason": "unknown_or_inactive"})
            error = "invalid username or password"
        elif locked and locked > _now():
            audit(c, username, "login.failed", None, {"reason": "locked"})
            error = "account temporarily locked; try again later"
        elif not verify_password(password, u["password_hash"]):
            failed = int(u["failed_logins"] or 0) + 1
            values: dict[str, Any] = {"failed_logins": failed}
            if failed >= MAX_FAILED:
                values = {
                    "failed_logins": 0,
                    "locked_until": _now() + timedelta(minutes=LOCK_MINUTES),
                }
            c.execute(update(t.users).where(t.users.c.username == username).values(**values))
            audit(c, username, "login.failed", None, {"reason": "bad_password"})
            error = "invalid username or password"
        else:
            token = secrets.token_urlsafe(32)
            expires = _now() + timedelta(hours=hours)
            c.execute(
                update(t.users)
                .where(t.users.c.username == username)
                .values(failed_logins=0, locked_until=None)
            )
            c.execute(
                insert(t.sessions).values(
                    token_sha256=_token_hash(token), username=username, expires_at=expires
                )
            )
            audit(c, username, "login", None, None)
    if error is not None or u is None:
        raise LoginError(error or "invalid username or password")
    user = Principal(username, u["role"], u["display_name"], list(u["engines"] or []))
    return {"token": token, "expires_at": expires.isoformat(), "user": user.public()}


def principal_for_token(db: Engine, token: str) -> Principal | None:
    with db.connect() as c:
        row = (
            c.execute(
                select(t.sessions.c.expires_at, t.users)
                .join(t.users, t.users.c.username == t.sessions.c.username)
                .where(t.sessions.c.token_sha256 == _token_hash(token))
            )
            .mappings()
            .first()
        )
    if row is None or not row["active"]:
        return None
    exp = _aware(row["expires_at"])
    if exp is None or exp <= _now():
        return None
    return Principal(row["username"], row["role"], row["display_name"], list(row["engines"] or []))


def logout(db: Engine, token: str, username: str) -> None:
    with db.begin() as c:
        c.execute(delete(t.sessions).where(t.sessions.c.token_sha256 == _token_hash(token)))
        audit(c, username, "logout", None, None)
