"""Ephemeral CSRF sessions. Provider secrets live only in the browser."""
import secrets
import time
from dataclasses import dataclass, field

SESSION_TTL = 8 * 60 * 60

@dataclass
class Session:
    csrf: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    expires: float = field(default_factory=lambda: time.time() + SESSION_TTL)
    user: dict[str, str] | None = None
    google: tuple[str, str, str, float] | None = None
