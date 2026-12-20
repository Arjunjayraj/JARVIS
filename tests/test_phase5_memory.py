"""Phase 5 offline tests for SQLite MemoryStore, MemoryCommandHandler, and JarvisBrain integration."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from config.settings import PROJECT_ROOT, Settings
from core.brain import BaseLLMProvider, ChatMessage, JarvisBrain
from memory.commands import MemoryCommandHandler
from memory.store import MemoryStore
from voice.assistant import VoiceAssistantLoop
from voice.listener import FRAME_SAMPLES, SAMPLE_RATE, CapturedAudio
from voice.stt import TranscriptionResult
from voice.tts import SynthesizedSpeech


class _CapturingProvider(BaseLLMProvider):
    def __init__(self, reply: str = "Noted.", *, is_cloud: bool = True) -> None:
        self._reply = reply
        self._is_cloud = is_cloud
        self.system_prompts: list[str] = []
        self.messages_seen: list[list[ChatMessage]] = []

    @property
    def provider_name(self) -> str:
        return "capture-cloud" if self._is_cloud else "capture-local"

    @property
    def model_name(self) -> str:
        return "capture-1"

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
        self.system_prompts.append(system_prompt)
        self.messages_seen.append(list(messages))
        return self._reply


def test_memory_store_permissions_and_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "jarvis.db"
    with MemoryStore(db_path) as store:
        assert stat.S_IMODE(db_path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
        assert store.stats() == {
            "messages": 0,
            "facts": 0,
            "open_reminders": 0,
            "total_reminders": 0,
        }


def test_memory_messages_persistence_and_search(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "jarvis.db"
    with MemoryStore(db_path) as store:
        store.add_message("user", "Hello 100% ready", session_id="s1", provider="local")
        store.add_message("assistant", "Hi! How can I help?", session_id="s1", provider="local")
        store.add_message("user", "Another session note", session_id="s2", provider="local")

        s1 = store.recent_messages(limit=10, session_id="s1")
        assert [m.role for m in s1] == ["user", "assistant"]
        assert s1[0].content == "Hello 100% ready"

        # LIKE wildcard escaping must match literal '%'
        pct = store.search_messages("100%")
        assert len(pct) == 1
        assert pct[0].content == "Hello 100% ready"
        assert store.search_messages("____") == []

        assert store.clear_messages(session_id="s1") == 2
        assert store.recent_messages(session_id="s1") == []
        assert len(store.recent_messages(session_id="s2")) == 1


def test_memory_facts_upsert_sensitivity_and_context_block(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "jarvis.db"
    with MemoryStore(db_path) as store:
        f1 = store.set_fact("Favorite Color", "blue", category="preference")
        assert f1.key == "favorite color"
        assert f1.is_sensitive is False

        f1_upd = store.set_fact("favorite color", "green", category="preference")
        assert f1_upd.value == "green"
        assert store.get_fact("favorite color").value == "green"  # type: ignore[union-attr]

        secret_fact = store.set_fact("backup key", "AIzaSyFakeSecretKey123456789012345")
        assert secret_fact.is_sensitive is True

        store.add_reminder("Buy milk", due_at="tomorrow")

        cloud_ctx = store.build_context_block(include_sensitive=False)
        assert "favorite color: green" in cloud_ctx
        assert "Buy milk (tomorrow)" in cloud_ctx
        assert "AIzaSyFakeSecretKey123456789012345" not in cloud_ctx

        local_ctx = store.build_context_block(include_sensitive=True)
        assert "AIzaSyFakeSecretKey123456789012345" in local_ctx

        assert store.delete_fact("favorite color") == 1
        assert store.get_fact("favorite color") is None


def test_memory_reminders_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "jarvis.db"
    with MemoryStore(db_path) as store:
        r1 = store.add_reminder("Call mom", due_at="at 5 pm")
        r2 = store.add_reminder("Submit report")
        assert len(store.list_reminders(status="open")) == 2

        done1 = store.complete_reminder(r1.id)
        assert done1 is not None and done1.status == "done" and done1.completed_at is not None

        done2 = store.complete_reminder("report")
        assert done2 is not None and done2.id == r2.id

        assert store.list_reminders(status="open") == []
        assert len(store.list_reminders(status="done")) == 2
        assert store.delete_reminder(r1.id) is True
        assert store.stats()["total_reminders"] == 1


def test_memory_command_handler_natural_voice_phrases(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "jarvis.db"
    with MemoryStore(db_path) as store:
        handler = MemoryCommandHandler(store)

        assert "favorite drink" in (handler.try_handle("Remember my favorite drink is coffee") or "").lower()
        assert "coffee" in (handler.try_handle("What is my favorite drink?") or "").lower()

        assert "live in austin" in (handler.try_handle("Remember that I live in Austin") or "").lower()
        assert "coffee" in (handler.try_handle("What do you remember about me?") or "").lower()

        assert "forgot" in (handler.try_handle("Forget my favorite drink") or "").lower()
        assert "anything saved" in (handler.try_handle("What is my favorite drink?") or "").lower()

        assert "reminder saved" in (handler.try_handle("Remind me to stretch at 4 pm") or "").lower()
        assert "stretch" in (handler.try_handle("What are my reminders?") or "").lower()
        assert "done" in (handler.try_handle("Mark reminder stretch as done") or "").lower()
        assert "no open reminders" in (handler.try_handle("List my reminders") or "").lower()

        # System queries must pass through (return None)
        assert handler.try_handle("What is my battery?") is None
        # General AI questions must pass through (return None)
        assert handler.try_handle("Explain quantum entanglement") is None


def test_brain_persists_history_and_injects_safe_memory_context(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "jarvis.db"
    cfg = Settings(_env_file=None, JARVIS_ALLOW_CLOUD_SENSITIVE_DATA=False)
    with MemoryStore(db_path) as store:
        store.set_fact("city", "Seattle", category="profile")
        store.set_fact("api token", "sk-FakeSecretToken1234567890123456")

        cloud = _CapturingProvider("Sure, I know you're in Seattle.", is_cloud=True)
        brain1 = JarvisBrain(cfg, provider=cloud, memory=store, auto_init_provider=False)
        res = brain1.ask("Where should I get coffee?")
        assert res.provider == "capture-cloud"
        assert "city: Seattle" in cloud.system_prompts[0]
        assert "sk-FakeSecretToken" not in cloud.system_prompts[0]

        # New brain instance hydrates persisted history from SQLite
        cloud2 = _CapturingProvider("You asked about coffee.", is_cloud=True)
        brain2 = JarvisBrain(cfg, provider=cloud2, memory=store, auto_init_provider=False)
        assert len(brain2.history) == 2
        assert brain2.history[0].content == "Where should I get coffee?"

        # Blocked sensitive prompt must never be persisted to conversations
        blocked = brain2.ask("My password is SuperSecretPassword99")
        assert blocked.blocked_sensitive is True
        assert store.search_messages("SuperSecretPassword99") == []

        # Local provider DOES receive sensitive fact context
        local = _CapturingProvider("Local answer.", is_cloud=False)
        local_brain = JarvisBrain(cfg, provider=local, memory=store, auto_init_provider=False)
        local_brain.ask("Check my token note")
        assert "sk-FakeSecretToken" in local.system_prompts[0]

        brain2.clear_history(persist=True)
        assert store.recent_messages() == []


def test_brain_memory_commands_work_offline_and_in_voice_loop(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "jarvis.db"
    cfg = Settings(_env_file=None)
    with MemoryStore(db_path) as store:
        brain = JarvisBrain(cfg, memory=store, offline=True, auto_init_provider=False)

        fake_stt = MagicMock()
        fake_stt.transcribe.side_effect = [
            TranscriptionResult("Remember my dog's name is Max", "en", 2.0, 40.0, "fake"),
            TranscriptionResult("What is my dog's name?", "en", 1.5, 35.0, "fake"),
        ]
        spoken: list[str] = []
        fake_tts = MagicMock()
        fake_tts.speak.side_effect = lambda text, **kw: (
            spoken.append(text),
            SynthesizedSpeech(np.zeros(0, dtype=np.float32), 22050, 0.5, 10.0, "fake"),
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
        loop.handle_utterance(cap, wake_keyword="jarvis", is_followup=False)
        loop.handle_utterance(cap, wake_keyword="jarvis", is_followup=True)
        assert "max" in spoken[0].lower()
        assert "max" in spoken[1].lower()


def test_cli_phase5_memory_flags(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "jarvis_cli.db"
    env = os.environ.copy()
    env["JARVIS_DB_PATH"] = str(db_path)

    help_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in ("--memory-status", "--remember", "--facts", "--reminders", "--search-memory"):
        assert flag in help_proc.stdout

    rem_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--remember", "project=JARVIS"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rem_proc.returncode == 0, rem_proc.stderr
    assert "project = JARVIS" in rem_proc.stdout

    facts_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--facts"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert facts_proc.returncode == 0, facts_proc.stderr
    assert "project: JARVIS" in facts_proc.stdout

    search_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--search-memory", "JARVIS"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert search_proc.returncode == 0, search_proc.stderr
    assert "project: JARVIS" in search_proc.stdout

    status_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--memory-status"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert status_proc.returncode == 0, status_proc.stderr
    assert "0o600" in status_proc.stdout
    assert "Facts           : 1" in status_proc.stdout
