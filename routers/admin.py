from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from auth import (
    admin_user, hash_password, is_valid_email, new_temp_password, normalize_email,
)
from db import get_db
from orm import User
from routers.auth import public_user
from usage import questions_report, usage_report

router = APIRouter(prefix="/api/admin", tags=["admin"])


class CreateUserRequest(BaseModel):
    email: str = Field(..., max_length=254)
    name: str = Field(..., min_length=1, max_length=120)
    role: Literal["admin", "user"] = "user"


class UpdateUserRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    role: Optional[Literal["admin", "user"]] = None
    is_active: Optional[bool] = None


def _get_user_or_404(db: Session, user_id: int) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.get("/users")
def list_users(_: User = Depends(admin_user), db: Session = Depends(get_db)):
    users = db.query(User).order_by(User.created_at.desc(), User.id.desc()).all()
    return {"users": [public_user(u) for u in users]}


@router.post("/users", status_code=201)
def create_user(body: CreateUserRequest, admin: User = Depends(admin_user), db: Session = Depends(get_db)):
    email = normalize_email(body.email)
    if not is_valid_email(email):
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    temp = new_temp_password()
    user = User(
        email=email, name=body.name.strip(), password_hash=hash_password(temp),
        role=body.role, must_change_password=True, created_by=admin.email,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A user with that email already exists.")
    return {"user": public_user(user), "temporary_password": temp}


@router.patch("/users/{user_id}")
def update_user(user_id: int, body: UpdateUserRequest, admin: User = Depends(admin_user),
                db: Session = Depends(get_db)):
    user = _get_user_or_404(db, user_id)
    if user.id == admin.id and (
        (body.role is not None and body.role != user.role)
        or (body.is_active is not None and body.is_active != user.is_active)
    ):
        # Stops an admin locking themselves (and possibly everyone) out.
        raise HTTPException(status_code=400, detail="You can't change your own role or deactivate yourself.")

    if body.name is not None:
        user.name = body.name.strip()
    if body.role is not None and body.role != user.role:
        user.role = body.role
        user.session_version += 1
    if body.is_active is not None and body.is_active != user.is_active:
        user.is_active = body.is_active
        user.session_version += 1
        if body.is_active:
            user.failed_logins = 0
            user.locked_until = None
    db.commit()
    return {"user": public_user(user)}


@router.post("/users/{user_id}/reset-password")
def reset_password(user_id: int, admin: User = Depends(admin_user), db: Session = Depends(get_db)):
    user = _get_user_or_404(db, user_id)
    temp = new_temp_password()
    user.password_hash = hash_password(temp)
    user.must_change_password = True
    user.session_version += 1
    user.failed_logins = 0
    user.locked_until = None
    db.commit()
    return {"user": public_user(user), "temporary_password": temp}


@router.get("/usage")
def usage(days: int = Query(30, ge=1, le=365), _: User = Depends(admin_user), db: Session = Depends(get_db)):
    return usage_report(db, days)


@router.get("/questions")
def questions(days: int = Query(30, ge=1, le=365), limit: int = Query(200, ge=1, le=1000),
              _: User = Depends(admin_user), db: Session = Depends(get_db)):
    return {"questions": questions_report(db, days, limit)}
