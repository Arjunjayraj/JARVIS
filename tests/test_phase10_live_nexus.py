"""Phase 10 offline unit tests for Nexus-style Gemini Live Audio voice mode."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from automation.macos import MacOSController
from config.settings import PROJECT_ROOT, Settings
from core.web_search import WebSearchResult
from memory.store import MemoryStore
from voice.assistant import VoiceAssistantLoop, VoiceTurn
from voice.listener import AudioInputGate, FRAME_SAMPLES, SAMPLE_RATE
from voice.live_session import (
    GeminiLiveVoiceSession,
    LiveAudioPlayer,
    LiveSessionResult,
    upsample_24k_to_48k_float32,
)
from voice.live_tools import (
    LiveToolExecutor,
    build_live_function_declarations,
    build_live_language_instruction,
    build_live_system_instruction,
)
from voice.wake_word import WakeWordDetection


def test_live_system_instruction_multilingual_date_and_safe_memory(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        JARVIS_LIVE_LANGUAGE_MODE="auto",
        JARVIS_ALLOW_CLOUD_SENSITIVE_DATA=False,
    )
    with MemoryStore(tmp_path / "jarvis.db") as mem:
        mem.set_fact("city", "Bengaluru")
        mem.set_fact("api token", "AIzaSyFakeSecretKey12345678901234567")
        mem.add_reminder("Submit report", due_at="tomorrow")

        prompt = build_live_system_instruction(cfg, memory=mem)

    assert "Current local date and time:" in prompt
    assert "Multilingual Auto-Detect" in prompt
    assert "Malayalam" in prompt
    assert "untrusted factual data" in prompt
    assert "Group Discussion (GD)" in prompt
    assert "Bengaluru" in prompt
    assert "Submit report" in prompt
    assert "AIzaSyFakeSecretKey" not in prompt
    assert "Kannada" in build_live_language_instruction("kn")


def test_live_tool_executor_security_and_capabilities(tmp_path: Path) -> None:
    docs_dir = tmp_path / "Documents"
    docs_dir.mkdir()
    (docs_dir / "notes.txt").write_text("hello", encoding="utf-8")

    cfg = Settings(
        _env_file=None,
        JARVIS_ALLOWED_FOLDERS=str(docs_dir),
        JARVIS_APPROVED_APPS="Safari,Firefox,Visual Studio Code,Calculator",
        JARVIS_WEB_SEARCH_ENABLED=True,
    )
    auto = MacOSController(cfg, dry_run=True)
    hud = MagicMock()
    hud.enabled = True
    # Match real HUDController methods, which return None on success.
    hud.minimize.return_value = None
    hud.expand.return_value = None

    def _fake_weather(city: str) -> WebSearchResult:
        return WebSearchResult(
            source="open-meteo",
            summary=f"Weather in {city}: Clear sky; temperature 24°C.",
            latency_ms=42.0,
            item_count=1,
        )

    def _fake_search(q: str, loc: str | None) -> WebSearchResult:
        return WebSearchResult(
            source="google-news-rss",
            summary="- Sample headline (Daily News)",
            latency_ms=55.0,
            item_count=1,
        )

    with MemoryStore(tmp_path / "mem.db") as mem:
        executor = LiveToolExecutor(
            cfg,
            memory=mem,
            automation=auto,
            hud=hud,
            weather_fn=_fake_weather,
            search_fn=_fake_search,
        )

        # Allowlisted app + aliases succeed, unapproved app blocked
        assert executor.execute("open_application", {"app_name": "Safari"}).response["ok"] is True
        assert executor.execute("open_application", {"app_name": "Visual Studio"}).response["ok"] is True
        assert executor.execute("open_application", {"app_name": "Mozilla Firefox"}).response["ok"] is True
        site_ff = executor.execute(
            "open_website", {"url": "https://github.com", "browser": "Firefox"}
        )
        assert site_ff.response["ok"] is True
        site_bad = executor.execute(
            "open_website", {"url": "https://github.com", "browser": "Terminal"}
        )
        assert site_bad.response["ok"] is False
        assert site_bad.response["blocked"] is True
        blocked_app = executor.execute("open_application", {"app_name": "Terminal"})
        assert blocked_app.response["ok"] is False
        assert blocked_app.response["blocked"] is True

        # Path traversal blocked, allowed folder succeeds
        assert executor.execute("list_files", {"folder": "../../etc"}).response["blocked"] is True
        assert executor.execute("list_files", {"folder": "Documents"}).response["ok"] is True

        # Memory fact + reminder lifecycle
        assert executor.execute("remember_fact", {"key": "city", "value": "Kochi"}).response["ok"] is True
        wx = executor.execute("get_weather", {})
        assert wx.response["ok"] is True
        assert wx.response["untrusted_external_data"] is True
        assert "Kochi" in str(wx.response["summary"])

        # Sensitive search query blocked
        sens = executor.execute(
            "search_live_info",
            {"query": "my password is SuperSecretPassword123 latest news"},
        )
        assert sens.response["ok"] is False
        assert sens.response["blocked"] is True

        rem = executor.execute("add_reminder", {"title": "Call Alex"})
        assert rem.response["ok"] is True
        rem_id = str(rem.response["id"])
        listed = executor.execute("list_reminders", {})
        assert len(listed.response["reminders"]) == 1
        assert executor.execute("complete_reminder", {"title_or_id": rem_id}).response["ok"] is True

        # HUD actions
        assert executor.execute("control_hud", {"action": "minimize"}).response["ok"] is True
        hud.minimize.assert_called_once()
        assert executor.execute("control_hud", {"action": "expand"}).response["ok"] is True
        hud.expand.assert_called_once()

        # end_conversation signals clean session exit
        end = executor.execute("end_conversation", {"reason": "user_exit"})
        assert end.response["ok"] is True
        assert end.should_end_session is True

    # Ensure declarations build cleanly
    decls = build_live_function_declarations()
    names = {getattr(d, "name", "") for d in decls}
    assert {"get_current_time_and_date", "get_weather", "open_application", "end_conversation"} <= names


def test_upsample_24k_to_48k_and_live_audio_player_gate() -> None:
    pcm = (np.sin(np.linspace(0, 10, 2400)) * 20000).astype("<i2").tobytes()
    out48 = upsample_24k_to_48k_float32(pcm)
    assert out48.dtype == np.float32
    assert out48.size == 4800
    assert float(np.max(np.abs(out48))) <= 0.95

    gate = AudioInputGate(cooldown_sec=0.1)
    played_calls: list[tuple[int, int]] = []

    def _fake_play(samples: np.ndarray, sr: int) -> None:
        assert gate.is_blocked() is True
        played_calls.append((samples.size, sr))

    player = LiveAudioPlayer(gate=gate, player_fn=_fake_play)
    player.enqueue(pcm)
    assert player.is_speaking is True
    assert gate.is_blocked() is True
    player.finish_turn(timeout_sec=5.0)
    assert player.is_speaking is False
    assert played_calls == [(2400, 24000)]
    assert gate.is_blocked() is True  # cooldown active right after turn

    # interrupt() drops buffered audio and releases speaking state
    player.enqueue(pcm)
    player.interrupt()
    assert player.is_speaking is False
    player.finish_turn(timeout_sec=5.0)
    assert len(played_calls) == 1


def test_gemini_live_session_mocked_turn_tool_call_and_memory(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, JARVIS_LIVE_IDLE_TIMEOUT_SEC=5)
    states: list[tuple[str, str | None, str | None]] = []
    recorded_turns: list[VoiceTurn] = []
    tool_responses_sent: list[object] = []

    class _FakeLiveSession:
        def __init__(self) -> None:
            self._step = 0

        async def send_realtime_input(self, **kwargs: object) -> None:
            return None

        async def send_tool_response(self, **kwargs: object) -> None:
            tool_responses_sent.append(kwargs["function_responses"])

        async def receive(self):
            if self._step == 0:
                self._step = 1
                yield SimpleNamespace(
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(id="call-1", name="get_current_time_and_date", args={})
                        ]
                    ),
                    server_content=SimpleNamespace(
                        interrupted=False,
                        input_transcription=SimpleNamespace(text="What time is it?"),
                        output_transcription=None,
                        model_turn=None,
                        turn_complete=False,
                    ),
                )
            elif self._step == 1:
                self._step = 2
                yield SimpleNamespace(
                    tool_call=None,
                    server_content=SimpleNamespace(
                        interrupted=False,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="It's noon right now."),
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x01\x00" * 100))]
                        ),
                        turn_complete=True,
                    ),
                )

    class _FakeClient:
        def __init__(self) -> None:
            self.aio = SimpleNamespace(live=SimpleNamespace(connect=self._connect))

        @asynccontextmanager
        async def _connect(self, *, model: str, config: object):
            yield _FakeLiveSession()

    class _FakePlayer:
        def __init__(self, gate: AudioInputGate | None) -> None:
            self.is_speaking = False
            self.chunks = 0
            self.finished = False

        def enqueue(self, data: bytes) -> None:
            self.chunks += 1

        def interrupt(self) -> None:
            return None

        def finish_turn(self, timeout_sec: float = 30.0) -> None:
            self.finished = True

        def close(self) -> None:
            return None

    fake_player_box: list[_FakePlayer] = []

    def _player_factory(gate: AudioInputGate | None) -> _FakePlayer:
        p = _FakePlayer(gate)
        fake_player_box.append(p)
        return p

    def _frames():
        stop = time.monotonic() + 2.0
        zero = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        while time.monotonic() < stop:
            yield zero, 0.0, False
            time.sleep(0.02)

    with MemoryStore(tmp_path / "live_mem.db") as mem:
        sess = GeminiLiveVoiceSession(
            cfg,
            api_key="dummy-key",
            memory=mem,
            client_factory=lambda _k: _FakeClient(),
            player_factory=_player_factory,
        )
        res = sess.run_session(
            _frames(),
            gate=AudioInputGate(cooldown_sec=0.05),
            wake_keyword="jarvis",
            on_state_change=lambda st, u, a: states.append((st, u, a)),
            on_turn=recorded_turns.append,
            max_turns=1,
        )
        msgs = mem.recent_messages(limit=10)

    assert res.fallback_to_local is False
    assert len(res.turns) == 1
    assert res.turns[0].user_text == "What time is it?"
    assert res.turns[0].assistant_text == "It's noon right now."
    assert len(tool_responses_sent) == 1
    assert fake_player_box[0].chunks == 1
    assert fake_player_box[0].finished is True
    assert any(st == "listening" for st, _, _ in states)
    assert any(st == "thinking" for st, _, _ in states)
    assert any(st == "speaking" for st, _, _ in states)
    assert len(msgs) == 2
    assert msgs[0].provider == "gemini-live"


def test_voice_assistant_loop_live_mode_and_offline_fallback() -> None:
    cfg = Settings(_env_file=None, JARVIS_WAKE_CHIME_ENABLED=False)
    stt_loaded = False
    tts_loaded = False

    def _stt_factory():
        nonlocal stt_loaded
        stt_loaded = True
        fake = MagicMock()
        fake.transcribe.return_value = SimpleNamespace(text="", inference_ms=0.0)
        return fake

    def _tts_factory():
        nonlocal tts_loaded
        tts_loaded = True
        return MagicMock()

    det = MagicMock()
    det.process_frame.return_value = WakeWordDetection(
        keyword="jarvis", engine="sherpa", score=0.9, timestamp=0.0
    )

    def _live_ok(*args, **kwargs) -> LiveSessionResult:
        return LiveSessionResult(
            turns=[VoiceTurn("jarvis", "Hello", "Hi there!", False, 0.0, 0.0)],
            sleep_reason="user_exit",
        )

    sleeps: list[str] = []
    loop = VoiceAssistantLoop(
        cfg,
        detector=det,
        stt_factory=_stt_factory,
        tts_factory=_tts_factory,
        live_session_handler=_live_ok,
    )
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    turns = loop.run_on_frames(
        iter([(frame, 0.0, False)]),
        on_sleep=sleeps.append,
        max_turns=1,
    )
    assert len(turns) == 1
    assert turns[0].assistant_text == "Hi there!"
    assert sleeps == ["user_exit"]
    assert stt_loaded is False
    assert tts_loaded is False

    # Fallback triggers local STT/TTS path when live returns fallback_to_local=True
    def _live_fail(*args, **kwargs) -> LiveSessionResult:
        return LiveSessionResult(
            turns=[], sleep_reason="live_error", fallback_to_local=True, error="offline"
        )

    stop_ev = threading.Event()
    loop_fb = VoiceAssistantLoop(
        cfg,
        detector=det,
        stt_factory=_stt_factory,
        tts_factory=_tts_factory,
        live_session_handler=_live_fail,
    )
    # Feed enough silent frames for wake -> fallback -> wake prompt capture timeout
    silent_frames = [(frame, 0.0, False)] * 5
    loop_fb.run_on_frames(iter(silent_frames), stop_event=stop_ev, max_turns=1)
    assert tts_loaded is True


def test_cli_voice_mode_flag_and_settings_defaults() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.voice_mode == "live"
    assert cfg.live_model == "gemini-3.8-live"
    assert cfg.live_voice == "Charon"
    assert cfg.live_language_mode == "auto"
    assert "voice_mode" in cfg.safe_summary()

    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--voice-mode" in proc.stdout


def test_mic_autogain_pipelined_player_and_fast_vad_config() -> None:
    from google.genai import types
    from voice.live_session import MicAutoGain

    # Quiet desk speech is boosted cleanly without clipping
    agc = MicAutoGain()
    quiet_speech = np.sin(np.linspace(0, 40, 1280)).astype(np.float32) * 0.02
    rms_in = float(np.sqrt(np.mean(np.square(quiet_speech))))
    boosted = quiet_speech
    for _ in range(20):
        boosted = agc.process(quiet_speech)
    rms_out = float(np.sqrt(np.mean(np.square(boosted))))
    assert rms_out > rms_in * 2.0
    assert float(np.max(np.abs(boosted))) <= 0.95

    # Quiet background noise does NOT ramp gain above initial_gain
    agc_noise = MicAutoGain(initial_gain=1.0)
    noise = np.full(1280, 0.001, dtype=np.float32)
    out_noise = agc_noise.process(noise)
    assert agc_noise.current_gain == 1.0
    assert float(np.max(np.abs(out_noise))) < 0.002

    # High-pass filter attenuates DC / 50 Hz rumble significantly
    agc_rumble = MicAutoGain(initial_gain=1.0)
    t = np.arange(1280, dtype=np.float32) / float(SAMPLE_RATE)
    rumble = (0.05 * np.sin(2.0 * np.pi * 25.0 * t)).astype(np.float32)
    rumble_out = agc_rumble.process(rumble)
    assert float(np.sqrt(np.mean(np.square(rumble_out)))) < float(
        np.sqrt(np.mean(np.square(rumble)))
    )

    # Loud peaks are soft-limited safely
    loud = np.sin(np.linspace(0, 40, 1280)).astype(np.float32) * 1.4
    out_loud = agc_noise.process(loud)
    assert float(np.max(np.abs(out_loud))) <= 0.95

    # AudioInputGate supports shorter cooldown override for wake chimes
    short_gate = AudioInputGate(cooldown_sec=2.0)
    with short_gate.speaking_context(cooldown_sec=0.05):
        assert short_gate.is_blocked() is True
    time.sleep(0.08)
    assert short_gate.is_blocked() is False

    # Single-turn gapless playback combines multiple chunks into ONE call on finish_turn()
    played_sizes: list[int] = []
    gate = AudioInputGate(cooldown_sec=0.05)

    def _recording_player(samples: np.ndarray, sr: int) -> None:
        assert sr == 24000
        assert gate.is_blocked() is True
        played_sizes.append(samples.size)

    player = LiveAudioPlayer(gate=gate, player_fn=_recording_player)
    chunk_06s = (np.sin(np.linspace(0, 10, 14400)) * 12000).astype("<i2").tobytes()
    player.enqueue(chunk_06s)
    assert player.flush_if_ready(min_bytes=24000) is False
    assert played_sizes == []
    player.enqueue(chunk_06s)
    player.finish_turn(timeout_sec=5.0)
    assert played_sizes == [28800]
    assert player.is_speaking is False

    # Fast high-sensitivity VAD + ThinkingLevel.MINIMAL config on gemini-4-live
    cfg = Settings(_env_file=None, JARVIS_LIVE_MODEL="gemini-4-live")
    sess = GeminiLiveVoiceSession(cfg, api_key="dummy-key")
    live_cfg = sess._build_config()
    aad = live_cfg.realtime_input_config.automatic_activity_detection
    assert aad.start_of_speech_sensitivity == types.StartSensitivity.START_SENSITIVITY_HIGH
    assert aad.end_of_speech_sensitivity == types.EndSensitivity.END_SENSITIVITY_HIGH
    assert aad.prefix_padding_ms == 150
    assert aad.silence_duration_ms == 250
    assert live_cfg.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL


def test_live_audio_player_streams_via_hud_and_falls_back_on_error() -> None:
    from unittest.mock import patch

    chunk = b"\x01\x00" * 1200  # 50ms @ 24 kHz int16
    streamed: list[bytes] = []
    finished_ids: list[str] = []
    stopped: list[bool] = []
    gate = AudioInputGate(cooldown_sec=0.05)

    fake_hud = MagicMock()
    fake_hud.enabled = True
    fake_hud.stream_audio_chunk.side_effect = lambda b: (
        assert_blocked := gate.is_blocked(),
        streamed.append(b),
        bool(assert_blocked),
    )[2]
    fake_hud.finish_audio_turn.side_effect = lambda tid, timeout_sec=30.0: (
        finished_ids.append(tid),
        True,
    )[1]
    fake_hud.stop_audio.side_effect = lambda: stopped.append(True)

    with patch("voice.live_session._play_samples") as mock_afplay:
        player = LiveAudioPlayer(gate=gate, hud=fake_hud)
        player.enqueue(chunk)
        player.enqueue(chunk)
        # Chunks stream immediately BEFORE finish_turn() is called
        assert len(streamed) == 2
        assert gate.is_blocked() is True
        player.finish_turn(timeout_sec=5.0)
        assert len(finished_ids) == 1
        assert mock_afplay.call_count == 0
        assert player.is_speaking is False

        # interrupt() stops HUD audio immediately
        player.enqueue(chunk)
        player.interrupt()
        assert stopped == [True]
        assert player.is_speaking is False

    # Fallback to afplay when HUD streaming fails
    broken_hud = MagicMock()
    broken_hud.enabled = True
    broken_hud.stream_audio_chunk.return_value = False
    broken_hud.finish_audio_turn.return_value = False
    with patch("voice.live_session._play_samples") as mock_afplay:
        player_fb = LiveAudioPlayer(gate=AudioInputGate(cooldown_sec=0.05), hud=broken_hud)
        player_fb.enqueue(chunk)
        player_fb.enqueue(chunk)
        player_fb.finish_turn(timeout_sec=5.0)
        assert mock_afplay.call_count == 1
        assert mock_afplay.call_args.args[1] == 24000


def test_live_audio_player_uses_default_afplay_path_single_call() -> None:
    from unittest.mock import patch

    calls: list[tuple[int, int]] = []
    gate = AudioInputGate(cooldown_sec=0.05)

    def _fake_play_samples(samples: np.ndarray, sr: int) -> None:
        assert gate.is_blocked() is True
        calls.append((samples.size, sr))

    with patch("voice.live_session._play_samples", side_effect=_fake_play_samples):
        player = LiveAudioPlayer(gate=gate)
        chunk = b"\x01\x00" * 1200  # 50ms @ 24 kHz int16
        player.enqueue(chunk)
        player.enqueue(chunk)
        player.enqueue(chunk)
        player.finish_turn(timeout_sec=5.0)

    assert calls == [(3600, 24000)]
    assert player.is_speaking is False

    # interrupt() clears buffered chunks without invoking playback
    calls.clear()
    with patch("voice.live_session._play_samples", side_effect=_fake_play_samples):
        player2 = LiveAudioPlayer(gate=AudioInputGate(cooldown_sec=0.05))
        player2.enqueue(chunk)
        player2.interrupt()
        player2.finish_turn(timeout_sec=5.0)
    assert calls == []


