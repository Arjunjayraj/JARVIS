"""Sensitive-data detection to guard cloud AI calls against accidental leaks."""

from __future__ import annotations

import re

_API_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-._~+/]{12,}=*"),
)

_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_PASSWORD_RE = re.compile(r"(?i)\b(?:password|passcode|secret|pin)\s*(?:is|=|:)\s*\S{3,}")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = ord(ch) - 48
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def detect_sensitive_data(text: str) -> list[str]:
    """Return sorted unique categories of sensitive data detected in text."""
    if not text:
        return []

    found: set[str] = set()
    if any(pattern.search(text) for pattern in _API_KEY_PATTERNS):
        found.add("api_key")
    if _PRIVATE_KEY_RE.search(text):
        found.add("private_key")
    if _PASSWORD_RE.search(text):
        found.add("password_or_secret")
    if _SSN_RE.search(text):
        found.add("ssn")
    for match in _CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"[ -]", "", match.group(0))
        if _luhn_valid(digits):
            found.add("credit_card")
            break
    return sorted(found)


def is_sensitive_text(text: str) -> bool:
    """Return True if text appears to contain sensitive secrets or PII."""
    return bool(detect_sensitive_data(text))
