"""Signed bearer tokens for the client and admin APIs."""

from __future__ import annotations

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from .services import ApiError


class TokenSigner:
    def __init__(self, secret: bytes, salt: str, max_age: int):
        self.serializer = URLSafeTimedSerializer(secret, salt=salt)
        self.max_age = max_age

    def issue(self, subject) -> str:
        return self.serializer.dumps({"sub": subject})

    def verify(self, token: str):
        if not token:
            raise ApiError(401, "AUTH_REQUIRED", "Войдите в систему")
        try:
            data = self.serializer.loads(token, max_age=self.max_age)
        except SignatureExpired as exc:
            raise ApiError(401, "SESSION_EXPIRED", "Сессия истекла. Войдите снова") from exc
        except BadSignature as exc:
            raise ApiError(401, "INVALID_TOKEN", "Недействительная сессия. Войдите снова") from exc
        return data.get("sub")


def bearer_token(request) -> str:
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return token.strip()
