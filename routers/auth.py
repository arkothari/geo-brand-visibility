from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

import usage
from auth import (
    LOCK_MINUTES, MAX_FAILED_LOGINS, authenticate, current_user, hash_password,
    password_problem, start_session, verify_password,
)
from db import get_db
from orm import User

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginRequest(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=128)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., max_length=128)
    new_password: str = Field(..., max_length=128)


def public_user(user: User) -> dict:
    return {
        "id": user.id,
        "email": user.email,
        "name": user.name,
        "role": user.role,
        "is_active": user.is_active,
        "must_change_password": user.must_change_password,
        "last_login_at": user.last_login_at.isoformat() + "Z" if user.last_login_at else None,
        "created_at": user.created_at.isoformat() + "Z" if user.created_at else None,
    }


@router.post("/login")
def login(body: LoginRequest, request: Request, db: Session = Depends(get_db)):
    user = authenticate(db, body.email, body.password)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail=f"Incorrect email or password. After {MAX_FAILED_LOGINS} failed attempts "
                   f"an account is locked for {LOCK_MINUTES} minutes.",
        )
    start_session(request, user)
    usage._write(user.id, user.email, "login", "ok", None, 0, None)
    return {"user": public_user(user)}


@router.post("/logout")
def logout(request: Request):
    request.session.clear()
    return {"ok": True}


@router.get("/me")
def me(user: User = Depends(current_user)):
    return {"user": public_user(user)}


@router.post("/change-password")
def change_password(
    body: ChangePasswordRequest,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    if not verify_password(user.password_hash, body.current_password):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    if body.new_password == body.current_password:
        raise HTTPException(status_code=400, detail="Choose a password different from your current one.")
    problem = password_problem(body.new_password, user.email)
    if problem:
        raise HTTPException(status_code=400, detail=problem)

    user.password_hash = hash_password(body.new_password)
    user.must_change_password = False
    user.session_version += 1      # signs out every other device
    db.commit()
    start_session(request, user)   # but keep this one signed in
    return {"user": public_user(user)}
