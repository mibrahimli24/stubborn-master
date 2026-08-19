import base64
import hashlib
import hmac
import json
import os
import time

from fastapi import Header, HTTPException

from backend.app_database import get_user_by_id


SECRET_VALUE = os.environ.get("STUBBORN_MASTER_SECRET", "local-development-secret-change-me")
if os.environ.get("STUBBORN_MASTER_ENV", "development").lower() == "production" and SECRET_VALUE == "local-development-secret-change-me":
    raise RuntimeError("STUBBORN_MASTER_SECRET must be configured in production")
SECRET = SECRET_VALUE.encode()


def hash_password(password):
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 160000)
    return base64.urlsafe_b64encode(salt + digest).decode()


def verify_password(password, encoded):
    try:
        value = base64.urlsafe_b64decode(encoded.encode())
        salt, expected = value[:16], value[16:]
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 160000)
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _encode(payload):
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
    signature = hmac.new(SECRET, body.encode(), hashlib.sha256).digest()
    return f"{body}.{base64.urlsafe_b64encode(signature).decode().rstrip('=')}"


def _decode(token):
    try:
        body, signature = token.split(".", 1)
        expected = base64.urlsafe_b64encode(hmac.new(SECRET, body.encode(), hashlib.sha256).digest()).decode().rstrip("=")
        if not hmac.compare_digest(signature, expected):
            raise ValueError
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if payload["exp"] < time.time():
            raise ValueError
        return payload
    except (ValueError, KeyError, json.JSONDecodeError, TypeError):
        raise HTTPException(status_code=401, detail="Invalid or expired token")


def create_token(user):
    return _encode({"sub": user["id"], "exp": time.time() + 604800})


def current_user(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Bearer token required")
    user = get_user_by_id(_decode(authorization[7:])["sub"])
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user