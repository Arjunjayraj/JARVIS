"""One-time pairing codes, SHA-256-hashed session tokens, and sliding-window rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass

from security.audit import audit_event

_PAIR_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _normalize_code(raw: str) -> str:
    return "".join(ch for ch in raw.upper() if ch.isalnum())


@dataclass(frozen=True)
class PairingCode:
    """Short-lived, single-use pairing code for onboarding an Android device."""

    code: str
    device_label: str
    expires_at: float


@dataclass(frozen=True)
class DeviceSession:
    """Authenticated Android session metadata (never stores raw bearer token)."""

    device_id: str
    device_name: str
    created_at: float
    expires_at: float


class PairingAuthManager:
    """Manages one-time pairing codes and hashed bearer session tokens."""

    def __init__(
        self,
        *,
        pairing_ttl_sec: int = 300,
        session_ttl_sec: int = 86400,
    ) -> None:
        self.pairing_ttl_sec = max(30, int(pairing_ttl_sec))
        self.session_ttl_sec = max(60, int(session_ttl_sec))
        self._lock = threading.RLock()
        self._pairing_codes: dict[str, PairingCode] = {}
        self._sessions: dict[str, DeviceSession] = {}

    def _prune_expired(self, now: float) -> None:
        expired_codes = [k for k, v in self._pairing_codes.items() if v.expires_at <= now]
        for key in expired_codes:
            self._pairing_codes.pop(key, None)
        expired_sessions = [k for k, v in self._sessions.items() if v.expires_at <= now]
        for key in expired_sessions:
            self._sessions.pop(key, None)

    def create_pairing_code(self, device_label: str = "android") -> PairingCode:
        now = time.time()
        raw = "".join(secrets.choice(_PAIR_ALPHABET) for _ in range(12))
        formatted = f"{raw[:4]}-{raw[4:8]}-{raw[8:12]}"
        record = PairingCode(
            code=formatted,
            device_label=device_label.strip() or "android",
            expires_at=now + self.pairing_ttl_sec,
        )
        with self._lock:
            self._prune_expired(now)
            self._pairing_codes[raw] = record
        return record

    def exchange_pairing_code(
        self,
        code: str,
        device_name: str = "Android",
    ) -> tuple[str, DeviceSession] | None:
        now = time.time()
        candidate = _normalize_code(code)
        if not candidate:
            return None

        with self._lock:
            self._prune_expired(now)
            matched_key: str | None = None
            for stored_key in list(self._pairing_codes.keys()):
                if hmac.compare_digest(stored_key, candidate):
                    matched_key = stored_key
                    break
            if matched_key is None:
                audit_event(
                    action="android_pair_rejected",
                    actor="android",
                    status="blocked",
                    details={"reason": "invalid_or_expired_code"},
                )
                return None

            # Strictly one-time use: consume immediately.
            self._pairing_codes.pop(matched_key, None)
            token = secrets.token_urlsafe(32)
            token_hash = _hash_token(token)
            session = DeviceSession(
                device_id=f"dev_{secrets.token_hex(6)}",
                device_name=device_name.strip()[:64] or "Android",
                created_at=now,
                expires_at=now + self.session_ttl_sec,
            )
            self._sessions[token_hash] = session

        audit_event(
            action="android_device_paired",
            actor="android",
            status="ok",
            details={"device_id": session.device_id, "device_name": session.device_name},
        )
        return token, session

    def verify_session(self, token: str) -> DeviceSession | None:
        cleaned = token.strip()
        if not cleaned:
            return None
        now = time.time()
        token_hash = _hash_token(cleaned)
        with self._lock:
            self._prune_expired(now)
            return self._sessions.get(token_hash)

    def revoke_session(self, token_or_device_id: str) -> bool:
        cleaned = token_or_device_id.strip()
        if not cleaned:
            return False
        token_hash = _hash_token(cleaned)
        revoked: DeviceSession | None = None
        with self._lock:
            if token_hash in self._sessions:
                revoked = self._sessions.pop(token_hash)
            else:
                for key, session in list(self._sessions.items()):
                    if session.device_id == cleaned:
                        revoked = self._sessions.pop(key)
                        break
        if revoked is not None:
            audit_event(
                action="android_session_revoked",
                actor="android",
                status="ok",
                details={"device_id": revoked.device_id},
            )
            return True
        return False

    def list_active_sessions(self) -> list[DeviceSession]:
        now = time.time()
        with self._lock:
            self._prune_expired(now)
            return list(self._sessions.values())


class SlidingWindowRateLimiter:
    """Thread-safe 60-second sliding-window rate limiter."""

    def __init__(self, limit_per_min: int = 30, *, window_sec: float = 60.0) -> None:
        self.limit_per_min = max(1, int(limit_per_min))
        self.window_sec = max(1.0, float(window_sec))
        self._lock = threading.RLock()
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit_per_min:
                return False, 0
            bucket.append(now)
            return True, self.limit_per_min - len(bucket)
