"""Phase 1 foundation tests for JARVIS."""

from __future__ import annotations

import logging
import os
import platform
import stat
import subprocess
import sys
from pathlib import Path

from config.settings import PROJECT_ROOT, Settings
from security.audit import REDACTED, audit_event, configure_logging


def test_python_version_and_architecture() -> None:
    assert sys.version_info[:2] == (3, 11), f"Expected Python 3.11, got {sys.version}"
    assert platform.machine() == "x86_64", f"Expected x86_64, got {platform.machine()}"


def test_settings_secure_defaults_and_secret_masking() -> None:
    dummy_key = "AIzaSyDummySecretKey123456789012345"
    cfg = Settings(_env_file=None, GEMINI_API_KEY=dummy_key)

    assert cfg.stt_cloud_fallback is False
    assert cfg.allow_cloud_sensitive_data is False
    assert cfg.android_enabled is False
    assert cfg.android_host == "127.0.0.1"
    assert cfg.cpu_threads == 2

    # Raw secret must never leak via repr, str, or safe_summary
    assert dummy_key not in repr(cfg)
    assert dummy_key not in str(cfg)
    summary = cfg.safe_summary()
    assert dummy_key not in str(summary)
    assert summary["gemini_api_key_configured"] is True

    # configured_secrets() is strictly for feeding the redaction filter
    assert dummy_key in cfg.configured_secrets()


def test_secret_redacting_logger(tmp_path: Path) -> None:
    configured_secret = "CustomSuperSecretValue98765"
    gemini_secret = "AIzaSyFakeGeminiKeyForUnitTest123456"
    sk_secret = "sk-proj-FakeSecretTokenForUnitTest1234"
    bearer_secret = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.fake.sig"
    password_secret = "MyPlaintextPass!42"

    cfg = Settings(
        _env_file=None,
        GEMINI_API_KEY=configured_secret,
        JARVIS_LOG_LEVEL="DEBUG",
    )
    log_file = tmp_path / "logs" / "test.log"
    logger = configure_logging(cfg, log_file=log_file, enable_console=False)

    logger.info("Gemini header: %s", gemini_secret)
    logger.warning("OpenAI key=%s", sk_secret)
    logger.error("Authorization: Bearer %s", bearer_secret)
    logger.info("User login password=%s", password_secret)
    logger.info("Configured secret passed via arg: %s", configured_secret)
    audit_event(
        action="unit_test",
        actor="pytest",
        status="ok",
        details={"token": sk_secret, "note": configured_secret},
    )

    for handler in logger.handlers:
        handler.flush()

    content = log_file.read_text(encoding="utf-8")
    for leak in (configured_secret, gemini_secret, sk_secret, bearer_secret, password_secret):
        assert leak not in content, f"Secret leaked into log file: {leak}"
    assert content.count(REDACTED) >= 6


def test_log_and_data_permissions(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None)
    logs_dir, data_dir = cfg.ensure_runtime_dirs(base_dir=tmp_path)
    assert stat.S_IMODE(logs_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(data_dir.stat().st_mode) == 0o700

    log_file = logs_dir / "jarvis.log"
    logger = configure_logging(cfg, log_file=log_file, enable_console=False)
    logger.info("Permission check entry")
    for handler in logger.handlers:
        handler.flush()

    assert stat.S_IMODE(log_file.stat().st_mode) == 0o600
    assert logging.getLogger("jarvis").handlers


def test_gitignore_protects_sensitive_files() -> None:
    ignored_paths = [
        ".env",
        "data/jarvis.db",
        "data/server.key",
        "logs/jarvis.log",
    ]
    for rel_path in ignored_paths:
        proc = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "check-ignore", rel_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Expected {rel_path} to be gitignored"

    example_proc = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "check-ignore", ".env.example"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert example_proc.returncode != 0, ".env.example must NOT be gitignored"


def test_main_check_env_cli() -> None:
    dummy_key = "AIzaSyCliTestSecretKey987654321098"
    env = os.environ.copy()
    env["GEMINI_API_KEY"] = dummy_key

    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--check-env"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"main.py --check-env failed: {proc.stderr}"
    assert "JARVIS Environment Check" in proc.stdout
    assert "3.11." in proc.stdout
    assert "x86_64" in proc.stdout
    assert "key_configured=True" in proc.stdout
    assert dummy_key not in proc.stdout
    assert dummy_key not in proc.stderr
