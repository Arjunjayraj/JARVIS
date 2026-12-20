"""Phase 4 offline tests for JarvisBrain, providers, privacy guard, and CLI integration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config.settings import PROJECT_ROOT, Settings
from core.brain import (
    BaseLLMProvider,
    ChatMessage,
    GeminiProvider,
    JarvisBrain,
    OllamaProvider,
    create_llm_provider,
    sanitize_for_speech,
)
from security.audit import configure_logging
from security.privacy import detect_sensitive_data, is_sensitive_text
from voice.assistant import VoiceAssistantLoop
from voice.listener import FRAME_SAMPLES, SAMPLE_RATE, CapturedAudio
from voice.stt import TranscriptionResult
from voice.tts import SynthesizedSpeech


class _FakeProvider(BaseLLMProvider):
    def __init__(self, reply: str = "Here is a **clear** answer.", *, is_cloud: bool = True) -> None:
        self._reply = reply
        self._is_cloud = is_cloud
        self.calls: list[list[ChatMessage]] = []

    @property
    def provider_name(self) -> str:
        return "fake-cloud" if self._is_cloud else "fake-local"

    @property
    def model_name(self) -> str:
        return "fake-model-1"

    @property
    def is_cloud(self) -> bool:
        return self._is_cloud

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        system_prompt: str,
        max_output_tokens: int = 300,
    ) -> str:
        self.calls.append(list(messages))
        return self._reply


def test_sensitive_data_detector_categories() -> None:
    assert "api_key" in detect_sensitive_data("Use key AIzaSyFakeKey12345678901234567890")
    assert "private_key" in detect_sensitive_data("-----BEGIN RSA PRIVATE KEY-----\nabc")
    assert "password_or_secret" in detect_sensitive_data("my password is SuperSecretValue")
    assert "ssn" in detect_sensitive_data("My SSN is 123-45-6789.")
    # Standard Luhn-valid test card number
    assert "credit_card" in detect_sensitive_data("Card 4111 1111 1111 1111")
    # Non-Luhn sequence should not trigger credit_card
    assert "credit_card" not in detect_sensitive_data("Order 4111 1111 1111 1112")
    assert is_sensitive_text("What is the capital of France?") is False


def test_cloud_sensitive_data_blocked_by_default_and_allowed_when_opted_in(tmp_path: Path) -> None:
    secret_prompt = "Store my API key AIzaSyFakeSecretKey9876543210123456"
    cfg_blocked = Settings(_env_file=None, JARVIS_ALLOW_CLOUD_SENSITIVE_DATA=False)
    log_file = tmp_path / "logs" / "audit.log"
    logger = configure_logging(cfg_blocked, log_file=log_file, enable_console=False)

    fake_cloud = _FakeProvider("should not run", is_cloud=True)
    brain = JarvisBrain(cfg_blocked, provider=fake_cloud, auto_init_provider=False)
    res = brain.ask(secret_prompt)

    assert res.blocked_sensitive is True
    assert res.provider == "privacy-guard"
    assert len(fake_cloud.calls) == 0
    assert len(brain.history) == 0

    for handler in logger.handlers:
        handler.flush()
    log_text = log_file.read_text(encoding="utf-8")
    assert '"action": "cloud_sensitive_data_blocked"' in log_text
    assert "AIzaSyFakeSecretKey9876543210123456" not in log_text

    # Local provider is NOT blocked even when allow_cloud_sensitive_data=False
    fake_local = _FakeProvider("Stored locally.", is_cloud=False)
    local_brain = JarvisBrain(cfg_blocked, provider=fake_local, auto_init_provider=False)
    res_local = local_brain.ask(secret_prompt)
    assert res_local.blocked_sensitive is False
    assert len(fake_local.calls) == 1

    # Opt-in allows cloud call
    cfg_opt_in = Settings(_env_file=None, JARVIS_ALLOW_CLOUD_SENSITIVE_DATA=True)
    fake_cloud2 = _FakeProvider("Allowed.", is_cloud=True)
    brain_opt = JarvisBrain(cfg_opt_in, provider=fake_cloud2, auto_init_provider=False)
    res_opt = brain_opt.ask(secret_prompt)
    assert res_opt.blocked_sensitive is False
    assert res_opt.text == "Allowed."
    assert len(fake_cloud2.calls) == 1


def test_sanitize_for_speech() -> None:
    raw = (
        "# Heading\n"
        "- **Hello** from [JARVIS](https://example.com)!\n"
        "Use `python main.py`.\n"
        "```python\nprint('line1')\nprint('line2')\n```"
    )
    cleaned = sanitize_for_speech(raw)
    assert "#" not in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "https://example.com" not in cleaned
    assert "Hello from JARVIS!" in cleaned
    assert "python main.py" in cleaned
    assert "code omitted for speech" in cleaned


def test_gemini_provider_mocked_and_history_format() -> None:
    provider = GeminiProvider(api_key="dummy-test-key", model="gemini-2.5-flash")
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text="Paris is the capital of France."
    )
    provider._client = fake_client

    msgs = [
        ChatMessage(role="user", content="Hi"),
        ChatMessage(role="assistant", content="Hello!"),
        ChatMessage(role="user", content="Capital of France?"),
    ]
    out = provider.generate(msgs, system_prompt="Be concise.")
    assert out == "Paris is the capital of France."

    kwargs = fake_client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == "gemini-2.5-flash"
    assert kwargs["config"].thinking_config.thinking_budget == 0
    roles = [c.role for c in kwargs["contents"]]
    assert roles == ["user", "model", "user"]


def test_ollama_provider_mocked_and_url_guard() -> None:
    with pytest.raises(ValueError, match="insecure non-local"):
        OllamaProvider(base_url="http://example.com:11434", model="llama3.2")

    # Localhost HTTP and remote HTTPS are permitted.
    provider = OllamaProvider(base_url="http://127.0.0.1:11434", model="llama3.2")
    OllamaProvider(base_url="https://ollama.example.com", model="llama3.2")

    fake_resp = MagicMock()
    fake_resp.read.return_value = json.dumps(
        {"message": {"content": "Local model reply."}}
    ).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp

    with patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
        out = provider.generate([ChatMessage("user", "Hello")], system_prompt="Sys")
    assert out == "Local model reply."
    assert mock_open.call_count == 1


def test_brain_local_fastpath_and_offline_fallback() -> None:
    cfg = Settings(_env_file=None)
    # Placeholder key must be treated as unconfigured (returns None)
    cfg_placeholder = Settings(_env_file=None, GEMINI_API_KEY="your_gemini_api_key_here")
    assert create_llm_provider(cfg_placeholder) is None

    fake_cloud = _FakeProvider("Cloud reply.", is_cloud=True)
    brain = JarvisBrain(cfg, provider=fake_cloud, auto_init_provider=False)

    # Time/date/status hit local fast-path without calling cloud provider
    r_time = brain.ask("What time is it?")
    assert r_time.provider == "local"
    assert "am" in r_time.text.lower() or "pm" in r_time.text.lower()
    assert len(fake_cloud.calls) == 0

    r_status = brain.ask("Give me system status")
    assert r_status.provider == "local"
    assert "memory" in r_status.text.lower()
    assert len(fake_cloud.calls) == 0

    # Offline fallback on general question
    offline_brain = JarvisBrain(cfg, offline=True, auto_init_provider=False)
    r_off = offline_brain.ask("Explain relativity simply.")
    assert r_off.used_fallback is True
    assert "offline mode" in r_off.text.lower()

    # Unconfigured provider fallback hints at GEMINI_API_KEY
    unconf_brain = JarvisBrain(cfg, provider=None, offline=False, auto_init_provider=False)
    r_unconf = unconf_brain.ask("Explain relativity simply.")
    assert r_unconf.used_fallback is True
    assert "GEMINI_API_KEY" in r_unconf.text


def test_brain_history_window_and_clear() -> None:
    cfg = Settings(_env_file=None, JARVIS_AI_MAX_HISTORY_TURNS=2)
    fake = _FakeProvider("Got it.", is_cloud=False)
    brain = JarvisBrain(cfg, provider=fake, auto_init_provider=False, use_local_fastpath=False)

    brain.ask("One")
    brain.ask("Two")
    brain.ask("Three")
    assert len(brain.history) == 4  # 2 turns * 2 messages
    assert [m.content for m in brain.history] == ["Two", "Got it.", "Three", "Got it."]

    brain.clear_history()
    assert brain.history == []


def test_brain_integration_with_voice_assistant_loop() -> None:
    cfg = Settings(_env_file=None)
    fake_llm = _FakeProvider("The sky is **blue** because of Rayleigh scattering.", is_cloud=True)
    brain = JarvisBrain(cfg, provider=fake_llm, auto_init_provider=False)

    fake_stt = MagicMock()
    fake_stt.transcribe.return_value = TranscriptionResult(
        text="Why is the sky blue?",
        language="en",
        duration_sec=1.5,
        inference_ms=50.0,
        engine="fake-stt",
    )
    spoken: list[str] = []
    fake_tts = MagicMock()
    fake_tts.speak.side_effect = lambda text, **kw: (
        spoken.append(text),
        SynthesizedSpeech(np.zeros(0, dtype=np.float32), 22050, 0.5, 20.0, "fake-tts"),
    )[1]

    loop = VoiceAssistantLoop(
        cfg,
        detector=MagicMock(),
        stt=fake_stt,
        tts=fake_tts,
        responder=brain.respond_for_voice,
    )
    cap = CapturedAudio(
        samples=np.full(FRAME_SAMPLES, 0.05, dtype=np.float32),
        sample_rate=SAMPLE_RATE,
        duration_sec=0.08,
        timed_out=False,
        cancelled=False,
        speech_detected=True,
    )
    turn, ended = loop.handle_utterance(cap, wake_keyword="jarvis", is_followup=False)
    assert turn is not None
    assert ended is False
    assert "**" not in spoken[0]
    assert "Rayleigh scattering" in spoken[0]
    assert len(fake_llm.calls) == 1


def test_cli_phase4_flags_and_ask_offline() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in ("--ask", "--chat", "--provider", "--offline", "--speak-reply"):
        assert flag in help_proc.stdout

    ask_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--ask", "What time is it?", "--offline"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ask_proc.returncode == 0, ask_proc.stderr
    assert "provider=local" in ask_proc.stdout
    assert "am" in ask_proc.stdout.lower() or "pm" in ask_proc.stdout.lower()
