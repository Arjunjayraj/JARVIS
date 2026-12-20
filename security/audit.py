"""Secret-redacting logging and structured security audit trail."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterable

from config.settings import Settings

REDACTED = "[REDACTED]"

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Google / Gemini API keys
    (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), REDACTED),
    # OpenAI / Anthropic style secret keys
    (re.compile(r"sk-[A-Za-z0-9\-_]{16,}"), REDACTED),
    # Bearer authorization tokens
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"), rf"\1{REDACTED}"),
    # Inline credential assignments such as password=..., api_key: ..., token=...
    (
        re.compile(
            r"(?i)\b(api[_-]?key|password|secret|token)\s*([:=])\s*([^\s,'\";&]+)"
        ),
        rf"\1\2{REDACTED}",
    ),
)

_ACTIVE_FILTER: SecretRedactingFilter | None = None


def redact_text(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub known secret values and common credential patterns from text."""
    sanitized = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6 and secret in sanitized:
            sanitized = sanitized.replace(secret, REDACTED)
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def _sanitize_value(value: object, extra_secrets: Iterable[str]) -> object:
    if isinstance(value, str):
        return redact_text(value, extra_secrets)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v, extra_secrets) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, extra_secrets) for item in value]
    return value


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs secrets from both messages and %s args."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets: list[str] = [s for s in secrets if s and len(s) >= 6]

    def update_secrets(self, secrets: Iterable[str]) -> None:
        self._secrets = [s for s in secrets if s and len(s) >= 6]

    @property
    def secrets(self) -> tuple[str, ...]:
        return tuple(self._secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_text(rendered, self._secrets)
        record.args = ()
        return True


def _ensure_secure_file(path: Path) -> None:
    """Create file if missing and restrict permissions to owner read/write (0600)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    if not path.exists():
        fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
    os.chmod(path, 0o600)


def configure_logging(
    settings: Settings,
    log_file: Path | None = None,
    *,
    enable_console: bool = True,
) -> logging.Logger:
    """Configure the root 'jarvis' logger with 0600 log files and secret redaction."""
    global _ACTIVE_FILTER

    target_log = log_file if log_file is not None else settings.logs_dir / "jarvis.log"
    _ensure_secure_file(target_log)

    logger = logging.getLogger("jarvis")
    logger.setLevel(getattr(logging, settings.log_level, logging.INFO))
    logger.propagate = False

    # Clear previous handlers and filters so reconfiguration is idempotent.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    for existing_filter in list(logger.filters):
        logger.removeFilter(existing_filter)

    redactor = SecretRedactingFilter(settings.configured_secrets())
    _ACTIVE_FILTER = redactor

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    file_handler = RotatingFileHandler(
        filename=target_log,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    os.chmod(target_log, 0o600)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redactor)
    logger.addHandler(file_handler)

    if enable_console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.addFilter(redactor)
        logger.addHandler(console_handler)

    logger.addFilter(redactor)

    audit_logger = logging.getLogger("jarvis.audit")
    audit_logger.setLevel(logging.INFO)
    for existing_filter in list(audit_logger.filters):
        audit_logger.removeFilter(existing_filter)
    audit_logger.addFilter(redactor)

    return logger


def audit_event(
    action: str,
    actor: str,
    status: str,
    details: dict[str, object] | None = None,
) -> dict[str, object]:
    """Emit a structured JSON security audit event through the redacted logger."""
    secrets = _ACTIVE_FILTER.secrets if _ACTIVE_FILTER is not None else ()
    payload: dict[str, object] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": redact_text(action, secrets),
        "actor": redact_text(actor, secrets),
        "status": redact_text(status, secrets),
        "details": _sanitize_value(details or {}, secrets),
    }
    logging.getLogger("jarvis.audit").info(
        "AUDIT %s", json.dumps(payload, sort_keys=True, default=str)
    )
    return payload
