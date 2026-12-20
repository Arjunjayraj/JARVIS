"""Phase 7 secure Android companion bridge (private VPN + TLS)."""

from android.auth import (
    DeviceSession,
    PairingAuthManager,
    PairingCode,
    SlidingWindowRateLimiter,
)
from android.bridge import create_bridge_app
from android.tls import (
    TlsCertInfo,
    cert_fingerprint_sha256,
    ensure_tls_certificate,
    validate_private_bind_host,
)

__all__ = [
    "DeviceSession",
    "PairingAuthManager",
    "PairingCode",
    "SlidingWindowRateLimiter",
    "TlsCertInfo",
    "cert_fingerprint_sha256",
    "create_bridge_app",
    "ensure_tls_certificate",
    "validate_private_bind_host",
]
