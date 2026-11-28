import os
import re
import secrets
import sys
from datetime import timedelta
from typing import Optional

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from db import get_db, utcnow
from orm import User

MIN_PASSWORD_LENGTH = 10
MAX_FAILED_LOGINS = 5
LOCK_MINUTES = 15

_hasher = PasswordHasher()
# Verified against when an email is unknown, so response time doesn't reveal which emails exist.
_DUMMY_HASH = _hasher.hash("not-a-real-password")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_email(email: str) -> str:
    return email.strip().lower()


def is_valid_email(email: str) -> bool:
    return len(email) <= 254 and bool(_EMAIL_RE.match(email))


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def new_temp_password() -> str:
    return secrets.token_urlsafe(9)


def password_problem(password: str, email: str = "") -> Optional[str]:
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
    if len(password) > 128:
        return "Password must be 128 characters or fewer."
    if email and password.lower() == email.lower():
        return "Password can't be the same as your email."
    return None


def authenticate(db: Session, email: str, password: str) -> Optional[User]:
    """Check credentials, with a temporary lock after repeated failures.
    Every failure looks the same to the caller (wrong password, unknown email, disabled
    account, locked account) so nothing is revealed about which accounts exist."""
    user = db.query(User).filter(User.email == normalize_email(email)).first()
    now = utcnow()
    if user is None or not user.is_active or (user.locked_until and user.locked_until > now):
        verify_password(_DUMMY_HASH, password)
        return None
    if not verify_password(user.password_hash, password):
        user.failed_logins += 1
        if user.failed_logins >= MAX_FAILED_LOGINS:
            user.locked_until = now + timedelta(minutes=LOCK_MINUTES)
            user.failed_logins = 0
        db.commit()
        return None
    user.failed_logins = 0
    user.locked_until = None
    user.last_login_at = now
    db.commit()
    return user


def start_session(request: Request, user: User) -> None:
    request.session.clear()
    request.session["uid"] = user.id
    request.session["sv"] = user.session_version


def user_from_session(request: Request, db: Session) -> Optional[User]:
    uid = request.session.get("uid")
    if not uid:
        return None
    user = db.get(User, uid)
    # Re-checked on every request, so deactivating a user or resetting their password
    # takes effect immediately instead of when their cookie expires.
    if user is None or not user.is_active or user.session_version != request.session.get("sv"):
        request.session.clear()
        return None
    return user


def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    user = user_from_session(request, db)
    if user is None:
        raise HTTPException(status_code=401, detail="Not signed in")
    return user


def active_user(user: User = Depends(current_user)) -> User:
    if user.must_change_password:
        raise HTTPException(status_code=403, detail="password_change_required")
    return user


def admin_user(user: User = Depends(active_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


def bootstrap_admin(db: Session) -> None:
    """On a brand-new database, create the first admin from ADMIN_EMAIL / ADMIN_PASSWORD."""
    if db.query(User).count() > 0:
        return
    email = normalize_email(os.getenv("ADMIN_EMAIL", ""))
    if not email:
        print("WARNING: no users exist and ADMIN_EMAIL is not set, so nobody can sign in. "
              "Set ADMIN_EMAIL (and optionally ADMIN_PASSWORD) and restart.", file=sys.stderr)
        return
    if not is_valid_email(email):
        raise RuntimeError(f"ADMIN_EMAIL '{email}' is not a valid email address.")
    password = os.getenv("ADMIN_PASSWORD", "")
    generated = not password
    if generated:
        password = new_temp_password()
    else:
        problem = password_problem(password, email)
        if problem:
            raise RuntimeError(f"ADMIN_PASSWORD rejected: {problem}")
    db.add(User(
        email=email, name="Administrator", password_hash=hash_password(password),
        role="admin", must_change_password=generated, created_by="bootstrap",
    ))
    db.commit()
    if generated:
        print(f"Created initial admin {email} with one-time password: {password} (must be changed at first sign-in)")
    else:
        print(f"Created initial admin {email} from ADMIN_PASSWORD")
