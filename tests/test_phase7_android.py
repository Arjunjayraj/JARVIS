"""Phase 7 offline tests for the secure Android VPN/TLS companion bridge."""

from __future__ import annotations

import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from android.auth import PairingAuthManager, SlidingWindowRateLimiter
from android.bridge import create_bridge_app
from android.tls import ensure_tls_certificate, validate_private_bind_host
from config.settings import PROJECT_ROOT, Settings
from core.brain import JarvisBrain
from security.audit import configure_logging


def test_validate_private_bind_host() -> None:
    assert validate_private_bind_host("localhost") == "127.0.0.1"
    assert validate_private_bind_host("127.0.0.1") == "127.0.0.1"
    assert validate_private_bind_host("192.168.1.42") == "192.168.1.42"
    assert validate_private_bind_host("10.0.0.5") == "10.0.0.5"
    assert validate_private_bind_host("100.64.12.34") == "100.64.12.34"

    for bad_host in ("0.0.0.0", "::", "8.8.8.8", "example.com"):
        with pytest.raises(ValueError):
            validate_private_bind_host(bad_host)


def test_tls_certificate_generation_permissions_and_reuse(tmp_path: Path) -> None:
    cert_path = tmp_path / "tls" / "server.crt"
    key_path = tmp_path / "tls" / "server.key"

    info1 = ensure_tls_certificate(cert_path, key_path, bind_host="100.64.12.34")
    assert info1.created is True
    assert info1.fingerprint_sha256.startswith("sha256:")
    assert stat.S_IMODE(cert_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(cert_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600

    info2 = ensure_tls_certificate(cert_path, key_path, bind_host="100.64.12.34")
    assert info2.created is False
    assert info2.fingerprint_sha256 == info1.fingerprint_sha256


def test_pairing_code_one_time_ttl_and_session_revocation() -> None:
    auth = PairingAuthManager(pairing_ttl_sec=30, session_ttl_sec=60)
    pairing = auth.create_pairing_code("pixel")

    exchanged = auth.exchange_pairing_code(pairing.code, device_name="Pixel 9")
    assert exchanged is not None
    token, session = exchanged
    assert session.device_name == "Pixel 9"
    assert auth.verify_session(token) is not None

    # Reusing the same pairing code must fail (one-time use).
    assert auth.exchange_pairing_code(pairing.code, device_name="Attacker") is None

    # Raw token must never appear in active session listing.
    listed = auth.list_active_sessions()
    assert len(listed) == 1
    assert token not in repr(listed)

    # Revoke by device_id
    assert auth.revoke_session(session.device_id) is True
    assert auth.verify_session(token) is None

    # Expired pairing code must be rejected
    exp_pairing = auth.create_pairing_code("old")
    raw_key = exp_pairing.code.replace("-", "")
    auth._pairing_codes[raw_key] = type(exp_pairing)(
        code=exp_pairing.code,
        device_label="old",
        expires_at=time.time() - 1,
    )
    assert auth.exchange_pairing_code(exp_pairing.code) is None


def test_rate_limiter_enforces_limit() -> None:
    limiter = SlidingWindowRateLimiter(limit_per_min=3, window_sec=60.0)
    assert limiter.allow("dev1")[0] is True
    assert limiter.allow("dev1")[0] is True
    assert limiter.allow("dev1")[0] is True
    assert limiter.allow("dev1") == (False, 0)
    # Different key has its own independent bucket
    assert limiter.allow("dev2")[0] is True


def test_bridge_http_pair_ask_auth_privacy_and_rate_limit(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        JARVIS_RATE_LIMIT_PER_MIN=4,
        JARVIS_ALLOW_CLOUD_SENSITIVE_DATA=False,
    )
    configure_logging(cfg, log_file=tmp_path / "logs" / "audit.log", enable_console=False)
    brain = JarvisBrain(cfg, offline=True, auto_init_provider=False)
    auth = PairingAuthManager(pairing_ttl_sec=300, session_ttl_sec=3600)
    pairing = auth.create_pairing_code()
    app = create_bridge_app(cfg, brain=brain, auth_manager=auth, cert_fingerprint="sha256:TEST")
    client = TestClient(app)

    # Companion UI and health endpoint include security headers.
    home = client.get("/")
    assert home.status_code == 200
    assert "JARVIS" in home.text
    assert home.headers["x-content-type-options"] == "nosniff"
    assert home.headers["x-frame-options"] == "DENY"
    assert home.headers["cache-control"] == "no-store"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["tls_fingerprint"] == "sha256:TEST"

    # Unauthenticated ask rejected.
    assert client.post("/api/ask", json={"text": "What time is it?"}).status_code == 401

    # Invalid pairing code rejected.
    assert client.post("/api/pair", json={"pairing_code": "BAD0-0000-0000"}).status_code == 401

    # Valid pairing code succeeds.
    pair_res = client.post("/api/pair", json={"pairing_code": pairing.code, "device_name": "Phone"})
    assert pair_res.status_code == 200
    token = pair_res.json()["session_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Authenticated ask + status succeed.
    ask_res = client.post("/api/ask", json={"text": "What time is it?"}, headers=headers)
    assert ask_res.status_code == 200
    assert "am" in ask_res.json()["text"].lower() or "pm" in ask_res.json()["text"].lower()

    status_res = client.get("/api/status", headers=headers)
    assert status_res.status_code == 200
    assert status_res.json()["device_id"].startswith("dev_")

    # Rate limit triggers after 4 asks/min
    assert client.post("/api/ask", json={"text": "Time?"}, headers=headers).status_code == 200
    assert client.post("/api/ask", json={"text": "Time?"}, headers=headers).status_code == 200
    assert client.post("/api/ask", json={"text": "Time?"}, headers=headers).status_code == 200
    assert client.post("/api/ask", json={"text": "Time?"}, headers=headers).status_code == 429

    # Logout revokes session
    assert client.post("/api/logout", headers=headers).status_code == 200
    assert client.get("/api/status", headers=headers).status_code == 401


def test_bridge_websocket_auth_and_chat() -> None:
    cfg = Settings(_env_file=None)
    brain = JarvisBrain(cfg, offline=True, auto_init_provider=False)
    auth = PairingAuthManager()
    pairing = auth.create_pairing_code()
    token, _ = auth.exchange_pairing_code(pairing.code) or ("", None)
    app = create_bridge_app(cfg, brain=brain, auth_manager=auth)
    client = TestClient(app)

    # Invalid token rejected with close code 1008.
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws?token=invalid-token"):
            pass
    assert exc_info.value.code == 1008

    with client.websocket_connect(f"/ws?token={token}") as ws:
        ws.send_json({"text": "What time is it?", "for_voice": True})
        msg = ws.receive_json()
        assert msg["type"] == "reply"
        assert msg["provider"] == "local"
        assert "am" in msg["text"].lower() or "pm" in msg["text"].lower()


def test_cli_phase7_android_flags(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in ("--android-status", "--init-tls", "--android-bridge", "--allow-android-bridge"):
        assert flag in help_proc.stdout

    status_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--android-status"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert status_proc.returncode == 0, status_proc.stderr
    assert "Enabled         : False" in status_proc.stdout

    # Public bind host must be rejected by --init-tls
    bad_tls = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--init-tls", "--host", "0.0.0.0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_tls.returncode == 1
    assert "wildcard" in bad_tls.stderr.lower()
