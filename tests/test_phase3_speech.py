"""Phase 3 offline unit and integration tests for local STT, TTS, and voice replies."""

from __future__ import annotations

import math
import subprocess
import sys
from datetime import datetime
from unittest.mock import patch

import numpy as np

from config.settings import PROJECT_ROOT, Settings
from voice.assistant import WAKE_ONLY_PROMPT, LocalVoiceResponder, VoiceAssistantLoop, VoiceTurn
from voice.listener import FRAME_SAMPLES, SAMPLE_RATE, AudioInputGate, EnergyVAD
from voice.models import (
    resolve_piper_tts_model_files,
    resolve_sherpa_model_files,
    resolve_whisper_model_files,
)
from voice.stt import SherpaWhisperSTT, resample_audio, strip_wake_word_prefix
from voice.tts import PiperSherpaTTS, condition_audio
from voice.wake_word import SherpaWakeWordDetector, load_wav_float32


def _chunk_frames(samples: np.ndarray, is_speech: bool) -> list[tuple[np.ndarray, float, bool]]:
    frames: list[tuple[np.ndarray, float, bool]] = []
    for offset in range(0, samples.size, FRAME_SAMPLES):
        chunk = samples[offset : offset + FRAME_SAMPLES]
        if chunk.size < FRAME_SAMPLES:
            chunk = np.pad(chunk, (0, FRAME_SAMPLES - chunk.size))
        frames.append((chunk, EnergyVAD.compute_rms(chunk), is_speech))
    return frames


def test_resolve_installed_stt_and_tts_models() -> None:
    whisper_files = resolve_whisper_model_files()
    assert whisper_files.encoder.is_file()
    assert whisper_files.decoder.is_file()
    assert whisper_files.tokens.is_file()
    assert whisper_files.encoder.name.endswith(".int8.onnx")
    assert whisper_files.decoder.name.endswith(".int8.onnx")

    piper_files = resolve_piper_tts_model_files()
    assert piper_files.model.is_file()
    assert piper_files.tokens.is_file()
    assert piper_files.data_dir.is_dir()


def test_strip_wake_word_prefix() -> None:
    assert strip_wake_word_prefix("Hey Jarvis, what time is it?", ["jarvis", "hey jarvis"]) == "what time is it?"
    assert strip_wake_word_prefix("Jarvis.", ["jarvis", "hey jarvis"]) == ""
    assert strip_wake_word_prefix("Computer: status", ["computer"]) == "status"
    assert strip_wake_word_prefix("What is the date today?", ["jarvis", "hey jarvis"]) == "What is the date today?"


def test_sherpa_whisper_stt_real_wav() -> None:
    sherpa_files = resolve_sherpa_model_files()
    wav0, sr0 = load_wav_float32(sherpa_files.model_dir / "test_wavs" / "0.wav")
    stt = SherpaWhisperSTT(cpu_threads=2)

    result = stt.transcribe(wav0, sample_rate=sr0)
    lower = result.text.lower()
    assert "light up" in lower
    assert "yellow" in lower or "lamps" in lower
    assert result.inference_ms > 0.0

    silent_res = stt.transcribe(np.zeros(SAMPLE_RATE * 2, dtype=np.float32), sample_rate=SAMPLE_RATE)
    assert silent_res.text == ""


def test_piper_tts_synthesis_and_roundtrip_stt() -> None:
    tts = PiperSherpaTTS(cpu_threads=2)
    stt = SherpaWhisperSTT(cpu_threads=2)

    speech = tts.synthesize("Hello, I am Jarvis. The system is ready.")
    assert speech.samples.dtype == np.float32
    assert speech.samples.size > 0
    assert speech.sample_rate > SAMPLE_RATE
    rms = EnergyVAD.compute_rms(speech.samples)
    assert math.isfinite(rms) and rms > 0.01

    stt_res = stt.transcribe(speech.samples, sample_rate=speech.sample_rate)
    lower = stt_res.text.lower()
    assert "jarvis" in lower
    assert "ready" in lower


def test_tts_speak_enforces_audio_input_gate_and_chime() -> None:
    tts = PiperSherpaTTS(cpu_threads=2)
    gate = AudioInputGate(cooldown_sec=0.1)
    observed_blocked: list[bool] = []

    def _fake_play(samples: np.ndarray, sample_rate: int) -> None:
        observed_blocked.append(gate.is_blocked())

    with patch("voice.tts._play_samples", side_effect=_fake_play):
        tts.play_chime("wake", gate=gate)
        assert observed_blocked[-1] is True
        assert gate.is_blocked() is True  # cooldown active

        tts.speak("Hello there.", gate=gate)
        assert observed_blocked[-1] is True
        assert gate.is_blocked() is True  # cooldown active


def test_local_voice_responder_intents() -> None:
    responder = LocalVoiceResponder()
    fixed_now = datetime(2026, 12, 20, 9, 35)

    assert "hello" in responder.reply("Hello Jarvis", now=fixed_now).lower()
    assert "9:35 am" in responder.reply("What time is it?", now=fixed_now).lower()
    assert "december 20, 2026" in responder.reply("What is the date today?", now=fixed_now).lower()
    assert "memory" in responder.reply("Give me system status", now=fixed_now).lower()
    assert responder.is_exit_phrase("thank you") is True
    assert responder.is_exit_phrase("goodbye") is True
    assert "welcome" in responder.reply("Thanks!", now=fixed_now).lower()
    fallback = responder.reply("Tell me a quantum physics story", now=fixed_now)
    assert "quantum physics story" in fallback.lower()
    assert "phase 4" in fallback.lower()


def test_voice_assistant_loop_end_to_end_and_wake_only_prompt() -> None:
    sherpa_files = resolve_sherpa_model_files()
    wav0, _sr = load_wav_float32(sherpa_files.model_dir / "test_wavs" / "0.wav")
    stt = SherpaWhisperSTT(cpu_threads=2)
    tts = PiperSherpaTTS(cpu_threads=2)

    q_time = tts.synthesize("What time is it?")
    q_time_16k = resample_audio(q_time.samples, q_time.sample_rate, SAMPLE_RATE)

    q_who = tts.synthesize("Who are you?")
    q_who_16k = resample_audio(q_who.samples, q_who.sample_rate, SAMPLE_RATE)

    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)

    cfg = Settings(
        _env_file=None,
        JARVIS_WAKE_WORD="light up",
        JARVIS_LISTEN_TIMEOUT_SEC=5,
        JARVIS_WAKE_COMMAND_WAIT_SEC=5.0,
        JARVIS_VAD_SILENCE_SEC=0.5,
        JARVIS_PRE_ROLL_SEC=0.5,
        JARVIS_FOLLOWUP_WINDOW_SEC=0,
        JARVIS_WAKE_CHIME_ENABLED=False,
    )

    # (a) One-breath wake + spoken command
    spoken_log_a: list[str] = []
    frames_a = (
        _chunk_frames(wav0, False)
        + _chunk_frames(q_time_16k, True)
        + _chunk_frames(silence, False)
    )
    with patch("voice.tts._play_samples"), patch.object(
        tts, "speak", side_effect=lambda text, **kw: (spoken_log_a.append(text), tts.synthesize(text))[1]
    ), SherpaWakeWordDetector(
        "light up",
        model_files=sherpa_files,
        threshold=0.25,
        boost=1.5,
        cpu_threads=2,
        include_hey_variant=False,
    ) as det:
        loop = VoiceAssistantLoop(cfg, detector=det, stt=stt, tts=tts, wake_phrases=["light up"])
        turns_a = loop.run_on_frames(iter(frames_a), max_turns=1, enable_followup=False)

    assert len(turns_a) == 1
    assert isinstance(turns_a[0], VoiceTurn)
    assert "time" in turns_a[0].user_text.lower()
    assert len(spoken_log_a) == 1
    assert "am" in spoken_log_a[0].lower() or "pm" in spoken_log_a[0].lower()

    # (b) Wake-only pause -> JARVIS asks "Yes? How can I help?" -> answers identity
    cfg_pause = Settings(
        _env_file=None,
        JARVIS_WAKE_WORD="light up",
        JARVIS_LISTEN_TIMEOUT_SEC=4,
        JARVIS_WAKE_COMMAND_WAIT_SEC=4.0,
        JARVIS_VAD_SILENCE_SEC=0.5,
        JARVIS_PRE_ROLL_SEC=0.5,
        JARVIS_FOLLOWUP_WINDOW_SEC=0,
        JARVIS_WAKE_CHIME_ENABLED=False,
    )
    spoken_log_b: list[str] = []
    # Enough silence after wav0 so the first capture times out, then user speaks "Who are you?"
    frames_b = (
        _chunk_frames(wav0, False)
        + _chunk_frames(np.zeros(SAMPLE_RATE * 3, dtype=np.float32), False)
        + _chunk_frames(q_who_16k, True)
        + _chunk_frames(silence, False)
    )
    with patch("voice.tts._play_samples"), patch.object(
        tts, "speak", side_effect=lambda text, **kw: (spoken_log_b.append(text), tts.synthesize(text))[1]
    ), SherpaWakeWordDetector(
        "light up",
        model_files=sherpa_files,
        threshold=0.25,
        boost=1.5,
        cpu_threads=2,
        include_hey_variant=False,
    ) as det2:
        loop2 = VoiceAssistantLoop(cfg_pause, detector=det2, stt=stt, tts=tts, wake_phrases=["light up"])
        turns_b = loop2.run_on_frames(iter(frames_b), max_turns=1, enable_followup=False)

    assert len(turns_b) == 1
    assert spoken_log_b[0] == WAKE_ONLY_PROMPT
    assert "jarvis" in spoken_log_b[1].lower()


def test_cli_phase3_flags_and_transcribe() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in ("--voice", "--speak", "--transcribe", "--tts-engine", "--no-followup"):
        assert flag in help_proc.stdout

    wav0 = resolve_sherpa_model_files().model_dir / "test_wavs" / "0.wav"
    tr_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--transcribe", str(wav0)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tr_proc.returncode == 0, tr_proc.stderr
    assert "light up" in tr_proc.stdout.lower()


def test_tts_split_sentences_and_pipelined_speak() -> None:
    from voice.tts import split_sentences

    assert split_sentences("Hi. How are you? I am ready to help you right now!") == [
        "Hi. How are you? I am ready to help you right now!"
    ]
    parts = split_sentences(
        "The sky looks blue today because of Rayleigh scattering. "
        "Shorter blue wavelengths scatter much more than longer red ones."
    )
    assert len(parts) == 2

    tts = PiperSherpaTTS(cpu_threads=2)
    gate = AudioInputGate(cooldown_sec=0.1)
    played_during_block: list[bool] = []

    def _fake_play(samples: np.ndarray, sample_rate: int) -> None:
        played_during_block.append(gate.is_blocked())

    with patch("voice.tts._play_samples", side_effect=_fake_play):
        res = tts.speak(" ".join(parts), gate=gate)

    assert len(played_during_block) == 2
    assert all(played_during_block)
    assert res.duration_sec > 0.5


def test_condition_audio_removes_clicks_and_pads_tail() -> None:
    sr = 22050
    raw = np.full(sr // 2, 1.35, dtype=np.float32)
    raw[::2] = -0.85
    out = condition_audio(raw, sr, fade_in_ms=8.0, fade_out_ms=12.0, pad_end_ms=80.0)

    expected_pad = int(round(sr * 80.0 / 1000.0))
    assert out.dtype == np.float32
    assert out.size == raw.size + expected_pad
    assert abs(float(out[0])) == 0.0
    assert abs(float(out[-1])) == 0.0
    assert float(np.max(np.abs(out))) <= float(np.float32(0.98))


def test_tts_speak_stream_pipelines_sentences_with_gate() -> None:
    tts = PiperSherpaTTS(cpu_threads=2)
    gate = AudioInputGate(cooldown_sec=0.1)
    played_blocked: list[bool] = []
    started_texts: list[str] = []

    def _fake_play(samples: np.ndarray, sample_rate: int) -> None:
        played_blocked.append(gate.is_blocked())

    def _chunks():
        yield "First sentence ready right now."
        yield "Second sentence streamed behind it."

    with patch("voice.tts._play_samples", side_effect=_fake_play):
        full_text, res = tts.speak_stream(
            _chunks(),
            gate=gate,
            on_chunk_start=started_texts.append,
        )

    assert full_text == "First sentence ready right now. Second sentence streamed behind it."
    assert len(played_blocked) == 2
    assert all(played_blocked)
    assert started_texts[0] == "First sentence ready right now."
    assert started_texts[1] == full_text
    assert res.duration_sec > 0.5


def test_clean_whisper_transcript_filters_hallucinations_and_preserves_speech() -> None:
    from voice.stt import clean_whisper_transcript

    hallucinations = [
        "[BLANK_AUDIO]",
        "[BLANK_AUD",
        "[ Silence ]",
        "[ Pause ]",
        "(clippers buzzing)",
        "(buzzer",
        "(muffled speaking",
        "(mumbling)",
        "(speaking in foreign language)",
        "(clicking)",
        "(clapping)",
        "   ...  ",
        "Thank you for watching.",
        "Thanks for watching!",
        "Please subscribe",
    ]
    for raw in hallucinations:
        assert clean_whisper_transcript(raw) == "", f"Expected filtered empty for {raw!r}"

    # Mixed tag + real command preserves the command
    assert clean_whisper_transcript("(cough) what time is it?") == "what time is it"
    assert clean_whisper_transcript("[BLANK_AUDIO] Open Safari") == "Open Safari"

    # Legitimate short commands and exit phrases must NOT be stripped
    for valid in ("thank you", "thanks", "bye", "goodbye", "hello", "hi", "yes", "no", "stop"):
        assert clean_whisper_transcript(valid) == valid


def test_capture_utterance_ignores_single_frame_noise_spike() -> None:
    from voice.listener import MicrophoneListener

    listener = MicrophoneListener(vad=EnergyVAD(min_rms=0.0045))
    loud = np.full(FRAME_SAMPLES, 0.05, dtype=np.float32)
    quiet = np.zeros(FRAME_SAMPLES, dtype=np.float32)

    # Single isolated loud frame followed by silence -> NOT speech
    spike_only = [(quiet, 0.0, False), (loud, 0.05, True)] + [(quiet, 0.0, False)] * 12
    cap_spike = listener.capture_utterance_from_frames(
        iter(spike_only), timeout_sec=0.8, silence_duration_sec=0.4, min_speech_frames=2
    )
    assert cap_spike.speech_detected is False
    assert cap_spike.timed_out is True

    # Two consecutive loud frames -> valid speech captured with onset intact
    real_speech = [(quiet, 0.0, False), (loud, 0.05, True), (loud, 0.05, True)] + [
        (quiet, 0.0, False)
    ] * 8
    cap_real = listener.capture_utterance_from_frames(
        iter(real_speech), timeout_sec=0.8, silence_duration_sec=0.4, min_speech_frames=2
    )
    assert cap_real.speech_detected is True
    assert cap_real.duration_sec >= 0.4


def test_play_samples_retries_afplay_and_falls_back_to_sounddevice() -> None:
    from unittest.mock import MagicMock
    from voice import tts as tts_mod

    samples = np.full(2048, 0.1, dtype=np.float32)
    fail_proc = MagicMock()
    fail_proc.returncode = 1
    fail_proc.communicate.return_value = (b"", b"Error: AudioQueueStart failed (35)")

    ok_proc = MagicMock()
    ok_proc.returncode = 0
    ok_proc.communicate.return_value = (b"", b"")

    # (a) First afplay fails, retry succeeds -> sounddevice not called
    with patch("voice.tts.sys.platform", "darwin"), patch(
        "voice.tts._AFPLAY_PATH"
    ) as fake_path, patch(
        "voice.tts.subprocess.Popen", side_effect=[fail_proc, ok_proc]
    ) as mock_popen, patch("voice.tts.time.sleep") as mock_sleep, patch(
        "sounddevice.play"
    ) as mock_sd_play:
        fake_path.is_file.return_value = True
        fake_path.__str__.return_value = "/usr/bin/afplay"
        tts_mod._play_samples(samples, 22050)
        assert mock_popen.call_count == 2
        assert mock_sleep.call_count == 1
        assert mock_sd_play.call_count == 0

    # (b) Both afplay attempts fail -> falls back to sounddevice.play
    with patch("voice.tts.sys.platform", "darwin"), patch(
        "voice.tts._AFPLAY_PATH"
    ) as fake_path, patch(
        "voice.tts.subprocess.Popen", side_effect=[fail_proc, fail_proc]
    ) as mock_popen, patch("voice.tts.time.sleep"), patch(
        "sounddevice.play"
    ) as mock_sd_play:
        fake_path.is_file.return_value = True
        fake_path.__str__.return_value = "/usr/bin/afplay"
        tts_mod._play_samples(samples, 22050)
        assert mock_popen.call_count == 2
        assert mock_sd_play.call_count == 1


def test_resolve_whisper_model_unknown_raises() -> None:
    import pytest

    base_files = resolve_whisper_model_files(model_name="base.en")
    assert base_files.encoder.name.endswith(".int8.onnx")
    assert base_files.decoder.name.endswith(".int8.onnx")
    assert base_files.tokens.is_file()

    with pytest.raises(ValueError, match="Unsupported Whisper model"):
        resolve_whisper_model_files(model_name="does-not-exist")


