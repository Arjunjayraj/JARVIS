"""Phase 9 offline tests for the native floating Iron Man HUD and Siri-like orb."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import numpy as np

from config.settings import PROJECT_ROOT, Settings
from core.brain import JarvisBrain
from ui.commands import HUDCommandHandler
from ui.hud import HUDController
from voice.assistant import VoiceAssistantLoop
from voice.listener import FRAME_SAMPLES, SAMPLE_RATE, EnergyVAD
from voice.models import resolve_sherpa_model_files
from voice.stt import TranscriptionResult
from voice.tts import SynthesizedSpeech
from voice.wake_word import SherpaWakeWordDetector, load_wav_float32


def test_hud_assets_and_html_exist() -> None:
    ui_dir = PROJECT_ROOT / "ui"
    assert (ui_dir / "hud.html").is_file()
    assert (ui_dir / "JarvisHUD.swift").is_file()
    assert (ui_dir / "assets" / "jarvis_hud_bg.jpg").is_file()

    html = (ui_dir / "hud.html").read_text(encoding="utf-8")
    assert "mode-expanded" in html
    assert "mode-orb" in html
    assert "window.jarvisUpdate" in html
    assert "jarvis_hud_bg.jpg" in html


def test_hud_command_handler_voice_phrases() -> None:
    hud = MagicMock()
    handler = HUDCommandHandler(hud)

    minimize_phrases = (
        "minimize",
        "minimize screen",
        "minimize its screen",
        "siri mode",
        "orb mode",
        "turn into a small round orb",
        "make it small",
        # Real spoken Whisper transcripts from jarvis.db
        "minimize you yourself into a arc.",
        "minimize yourself into",
        "I want you to minimize into a ORD ORP.",
        "I am telling you to minimize into a or O R T.",
        "just reduce your size.",
        "Just try to minimize yourself right.",
        "Can you please minimize yourself?",
    )
    for phrase in minimize_phrases:
        reply = handler.try_handle(phrase)
        assert reply is not None and "orb" in reply.lower(), f"Failed for {phrase!r}"
    assert hud.minimize.call_count == len(minimize_phrases)

    expand_phrases = (
        "expand",
        "expand screen",
        "maximize",
        "restore screen",
        "big mode",
        "Can you expand yourself back?",
        "Make yourself bigger",
    )
    for phrase in expand_phrases:
        reply = handler.try_handle(phrase)
        assert reply is not None and "expand" in reply.lower(), f"Failed for {phrase!r}"
    assert hud.expand.call_count == len(expand_phrases)

    assert handler.try_handle("hide screen") == "HUD hidden."
    assert handler.try_handle("Can you hide the HUD?") == "HUD hidden."
    assert hud.hide.call_count == 2

    # Non-HUD informational questions and unrelated nouns must NOT trigger HUD actions.
    for unrelated in (
        "What is the weather?",
        "How do I minimize costs in my cloud project?",
        "Explain how to reduce file size in Python",
        "What does minimize mean?",
        "Minimize my expenses",
    ):
        assert handler.try_handle(unrelated) is None, f"False HUD trigger for {unrelated!r}"


def test_hud_controller_ipc_protocol_mocked() -> None:
    hud = HUDController(enabled=True, auto_build=False)
    sent: list[dict[str, object]] = []

    with patch.object(hud, "_send", side_effect=lambda payload: (sent.append(payload), True)[1]):
        hud.show_wake("hey jarvis")
        assert hud.mode == "expanded"
        assert sent[-1]["cmd"] == "show"
        assert sent[-1]["mode"] == "expanded"

        hud.set_state("thinking", user_text="What time is it?")
        assert sent[-1]["cmd"] == "state"
        assert sent[-1]["state"] == "thinking"

        hud.minimize()
        assert hud.mode == "orb"
        assert sent[-1]["cmd"] == "minimize"

        # Subsequent wake while minimized should stay in orb mode.
        hud.show_wake("hey jarvis")
        assert hud.mode == "orb"
        assert sent[-1]["mode"] == "orb"

        hud.expand()
        assert hud.mode == "expanded"
        assert sent[-1]["cmd"] == "expand"

        hud.hide()
        assert hud.mode == "hidden"
        assert sent[-1]["cmd"] == "hide"


def test_brain_hud_commands_offline() -> None:
    cfg = Settings(_env_file=None)
    fake_hud = MagicMock()
    brain = JarvisBrain(cfg, hud=fake_hud, offline=True, auto_init_provider=False)

    r_min = brain.ask("Minimize your screen")
    assert r_min.provider == "ui"
    assert "orb" in r_min.text.lower()
    fake_hud.minimize.assert_called_once()

    r_exp = brain.ask("Expand screen")
    assert r_exp.provider == "ui"
    fake_hud.expand.assert_called_once()


def test_voice_loop_triggers_hud_wake_state_and_sleep() -> None:
    cfg = Settings(
        _env_file=None,
        JARVIS_WAKE_WORD="light up",
        JARVIS_LISTEN_TIMEOUT_SEC=4,
        JARVIS_WAKE_COMMAND_WAIT_SEC=4.0,
        JARVIS_VAD_SILENCE_SEC=0.5,
        JARVIS_FOLLOWUP_WINDOW_SEC=0,
        JARVIS_IDLE_UNLOAD_SEC=0,
        JARVIS_WAKE_CHIME_ENABLED=False,
    )
    sherpa_files = resolve_sherpa_model_files()
    wav0, _sr = load_wav_float32(sherpa_files.model_dir / "test_wavs" / "0.wav")
    speech = np.full(FRAME_SAMPLES, 0.05, dtype=np.float32)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)

    frames = (
        [(wav0[i : i + FRAME_SAMPLES], EnergyVAD.compute_rms(wav0[i : i + FRAME_SAMPLES]), False)
         for i in range(0, wav0.size, FRAME_SAMPLES)]
        + [(speech, 0.05, True)] * 5
        + [(silence, 0.0, False)] * 15
    )

    fake_stt = MagicMock()
    fake_stt.transcribe.return_value = TranscriptionResult("Minimize screen", "en", 1.2, 20.0, "fake")
    fake_tts = MagicMock()
    fake_tts.speak.return_value = SynthesizedSpeech(np.zeros(0, dtype=np.float32), 22050, 0.3, 10.0, "fake")

    events: list[str] = []
    with SherpaWakeWordDetector(
        "light up",
        model_files=sherpa_files,
        threshold=0.25,
        boost=1.5,
        cpu_threads=2,
        include_hey_variant=False,
    ) as det:
        loop = VoiceAssistantLoop(
            cfg,
            detector=det,
            stt=fake_stt,
            tts=fake_tts,
            wake_phrases=["light up"],
            responder=lambda txt: "Minimized to orb mode.",
        )
        loop.run_on_frames(
            iter(frames),
            on_wake_detected=lambda d: events.append("wake"),
            on_state_change=lambda st, ut, at: events.append(f"state:{st}"),
            on_sleep=lambda r: events.append(f"sleep:{r}"),
            max_turns=1,
            enable_followup=False,
        )

    assert events[0] == "wake"
    assert "state:thinking" in events
    assert "state:speaking" in events
    assert any(e.startswith("sleep:") for e in events)
