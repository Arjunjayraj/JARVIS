"""Phase 2 offline unit and integration tests for local mic, VAD, models, and wake word."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from config.settings import PROJECT_ROOT, Settings
from security.audit import configure_logging
from voice.listener import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioInputGate,
    EnergyVAD,
    MicrophoneListener,
    RollingAudioBuffer,
)
from voice.models import (
    _pick_onnx,
    _safe_extract_tar_bz2,
    _validate_https_url,
    resolve_openwakeword_model_files,
    resolve_sherpa_model_files,
)
from voice.wake_word import (
    HybridWakeWordDetector,
    OpenWakeWordDetector,
    SherpaWakeWordDetector,
    WakeWordDetection,
    WakeWordSession,
    benchmark_wake_word_engines,
    build_sherpa_keywords_lines,
    create_wake_word_detector,
    load_wav_float32,
)


def test_models_https_validation_and_safe_tar_extract(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-HTTPS"):
        _validate_https_url("http://example.com/model.onnx")
    _validate_https_url("https://example.com/model.onnx")

    # Path traversal archive must be blocked.
    evil_tar = tmp_path / "evil.tar.bz2"
    with tarfile.open(evil_tar, mode="w:bz2") as tf:
        payload = b"evil"
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="escapes target directory"):
        _safe_extract_tar_bz2(evil_tar, tmp_path / "extract_evil")

    # Symlink archive must be blocked.
    sym_tar = tmp_path / "sym.tar.bz2"
    with tarfile.open(sym_tar, mode="w:bz2") as tf:
        info = tarfile.TarInfo(name="link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="Unsafe link"):
        _safe_extract_tar_bz2(sym_tar, tmp_path / "extract_sym")

    # _pick_onnx must prefer int8 quantized variant.
    model_dir = tmp_path / "onnx_pick"
    model_dir.mkdir()
    (model_dir / "encoder-v1.onnx").write_bytes(b"fp32")
    int8_path = model_dir / "encoder-v1.int8.onnx"
    int8_path.write_bytes(b"int8")
    assert _pick_onnx(model_dir, "encoder") == int8_path


def test_models_resolve_installed_wakeword_models() -> None:
    sherpa_files = resolve_sherpa_model_files()
    assert sherpa_files.tokens.is_file()
    assert sherpa_files.bpe_model.is_file()
    assert sherpa_files.encoder.name.endswith(".int8.onnx")
    assert sherpa_files.decoder.name.endswith(".int8.onnx")
    assert sherpa_files.joiner.name.endswith(".int8.onnx")

    oww_files = resolve_openwakeword_model_files()
    assert oww_files.melspectrogram.is_file()
    assert oww_files.embedding.is_file()
    assert oww_files.hey_jarvis.is_file()


def test_energy_vad_speech_silence_and_hangover() -> None:
    vad = EnergyVAD(min_rms=0.012, speech_multiplier=2.8, hangover_frames=2)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    speech = np.full(FRAME_SAMPLES, 0.08, dtype=np.float32)

    is_sp, rms = vad.is_speech(silence)
    assert is_sp is False
    assert rms == pytest.approx(0.0)

    is_sp, rms = vad.is_speech(speech)
    assert is_sp is True
    assert rms > 0.05

    # Hangover holds speech=True for 2 trailing silent frames, then drops to False.
    assert vad.is_speech(silence)[0] is True
    assert vad.is_speech(silence)[0] is True
    assert vad.is_speech(silence)[0] is False


def test_energy_vad_low_gain_macbook_mic() -> None:
    vad = EnergyVAD()
    ambient = np.full(FRAME_SAMPLES, 0.0013, dtype=np.float32)
    soft_speech = np.full(FRAME_SAMPLES, 0.006, dtype=np.float32)

    assert vad.is_speech(ambient)[0] is False
    assert vad.is_speech(soft_speech)[0] is True


def test_vad_adapts_to_steady_fan_noise_and_capture_does_not_hang() -> None:
    vad = EnergyVAD()
    fan_frame = np.full(FRAME_SAMPLES, 0.005, dtype=np.float32)
    last_is_speech = True
    for _ in range(45):
        last_is_speech, _rms = vad.is_speech(fan_frame)
    assert last_is_speech is False

    listener = MicrophoneListener(sample_rate=SAMPLE_RATE, frame_samples=FRAME_SAMPLES)
    speech_frame = np.full(FRAME_SAMPLES, 0.04, dtype=np.float32)
    seq = [(speech_frame, 0.04, True)] * 6 + [(fan_frame, 0.005, True)] * 30
    cap = listener.capture_utterance_from_frames(
        iter(seq),
        timeout_sec=3.0,
        silence_duration_sec=0.5,
        max_utterance_sec=12.0,
    )
    assert cap.speech_detected is True
    assert cap.duration_sec < 2.0


def test_rolling_audio_buffer_capacity_and_snapshot() -> None:
    buf = RollingAudioBuffer(max_duration_sec=0.5, sample_rate=100)
    assert buf.max_samples == 50

    buf.append(np.arange(0, 30, dtype=np.float32))
    buf.append(np.arange(30, 75, dtype=np.float32))
    snap = buf.snapshot()
    assert snap.shape == (50,)
    assert np.array_equal(snap, np.arange(25, 75, dtype=np.float32))

    buf.clear()
    assert buf.snapshot().size == 0


def test_audio_input_gate_speaking_and_cooldown() -> None:
    gate = AudioInputGate(cooldown_sec=0.12)
    assert gate.is_blocked() is False

    with gate.speaking_context():
        assert gate.is_blocked() is True

    # Immediately after exiting speaking_context, cooldown still blocks.
    assert gate.is_blocked() is True
    time.sleep(0.16)
    assert gate.is_blocked() is False


def test_capture_utterance_speech_timeout_cancel_and_preroll() -> None:
    listener = MicrophoneListener(sample_rate=SAMPLE_RATE, frame_samples=FRAME_SAMPLES)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    speech = np.full(FRAME_SAMPLES, 0.1, dtype=np.float32)
    pre_roll = np.full(FRAME_SAMPLES * 2, 0.05, dtype=np.float32)

    # (a) Speech + trailing silence with pre-roll prepended
    seq_speech = (
        [(silence, 0.0, False)] * 3
        + [(speech, 0.1, True)] * 5
        + [(silence, 0.0, False)] * 20
    )
    cap = listener.capture_utterance_from_frames(
        iter(seq_speech),
        timeout_sec=2.0,
        silence_duration_sec=0.4,
        pre_roll=pre_roll,
    )
    assert cap.speech_detected is True
    assert cap.timed_out is False
    assert cap.cancelled is False
    assert cap.samples.size >= pre_roll.size + FRAME_SAMPLES * 10
    assert np.allclose(cap.samples[: pre_roll.size], pre_roll)

    # (b) Timeout on silence only
    seq_silence = [(silence, 0.0, False)] * 30
    cap_timeout = listener.capture_utterance_from_frames(
        iter(seq_silence),
        timeout_sec=0.4,
        silence_duration_sec=0.4,
    )
    assert cap_timeout.speech_detected is False
    assert cap_timeout.timed_out is True
    assert cap_timeout.samples.size == 0

    # (c) Cancellation via stop_event
    stop = threading.Event()
    stop.set()
    cap_cancel = listener.capture_utterance_from_frames(
        iter(seq_speech),
        timeout_sec=2.0,
        silence_duration_sec=0.4,
        stop_event=stop,
    )
    assert cap_cancel.cancelled is True


def test_sherpa_bpe_keyword_formatting_and_validation() -> None:
    sherpa_files = resolve_sherpa_model_files()
    phrases = ["jarvis", "hey jarvis", "computer", "light up"]
    lines, alias_map = build_sherpa_keywords_lines(
        phrases, sherpa_files, boost=1.5, threshold=0.25
    )
    assert len(lines) == 4
    for line in lines:
        assert ":1.50 #0.25 @" in line
        alias_part = line.split("@", 1)[1]
        assert " " not in alias_part
        assert alias_part in alias_map
    assert set(alias_map.values()) == set(phrases)

    with pytest.raises(ValueError, match="unsupported tokens|empty"):
        build_sherpa_keywords_lines(["\u2603\u2603"], sherpa_files)


def test_sherpa_detector_real_wav_and_silence() -> None:
    sherpa_files = resolve_sherpa_model_files()
    wav0, sr0 = load_wav_float32(sherpa_files.model_dir / "test_wavs" / "0.wav")
    wav1, sr1 = load_wav_float32(sherpa_files.model_dir / "test_wavs" / "1.wav")
    assert sr0 == SAMPLE_RATE and sr1 == SAMPLE_RATE

    with SherpaWakeWordDetector(
        "light up",
        model_files=sherpa_files,
        threshold=0.25,
        boost=1.5,
        cpu_threads=2,
        include_hey_variant=False,
    ) as det0:
        hits0 = [
            det0.process_frame(wav0[i : i + FRAME_SAMPLES])
            for i in range(0, wav0.size, FRAME_SAMPLES)
        ]
        found0 = [h for h in hits0 if h is not None]
        assert len(found0) >= 1
        assert found0[0].keyword == "light up"
        assert found0[0].engine == "sherpa"

        det0.reset()
        silence = np.zeros(SAMPLE_RATE * 4, dtype=np.float32)
        sil_hits = [
            det0.process_frame(silence[i : i + FRAME_SAMPLES])
            for i in range(0, silence.size, FRAME_SAMPLES)
        ]
        assert not any(h is not None for h in sil_hits)

    with SherpaWakeWordDetector(
        "lovely child",
        model_files=sherpa_files,
        threshold=0.25,
        boost=1.5,
        cpu_threads=2,
        include_hey_variant=False,
    ) as det1:
        hits1 = [
            det1.process_frame(wav1[i : i + FRAME_SAMPLES])
            for i in range(0, wav1.size, FRAME_SAMPLES)
        ]
        found1 = [h for h in hits1 if h is not None]
        assert len(found1) >= 1
        assert found1[0].keyword == "lovely child"


def test_openwakeword_detector_pipeline_and_silence() -> None:
    rng = np.random.default_rng(42)
    with OpenWakeWordDetector(threshold=0.40, cpu_threads=2) as det:
        silence = np.zeros(SAMPLE_RATE * 4, dtype=np.float32)
        for i in range(0, silence.size, FRAME_SAMPLES):
            assert det.process_frame(silence[i : i + FRAME_SAMPLES]) is None
        assert math.isfinite(det.last_score)
        assert 0.0 <= det.last_score <= 1.0

        det.reset()
        assert det.last_score == 0.0

        low_noise = (rng.normal(0.0, 0.002, size=SAMPLE_RATE * 4)).astype(np.float32)
        for i in range(0, low_noise.size, FRAME_SAMPLES):
            assert det.process_frame(low_noise[i : i + FRAME_SAMPLES]) is None
        assert math.isfinite(det.last_score)
        assert 0.0 <= det.last_score <= 1.0


def test_hybrid_detector_and_factory_fallback() -> None:
    class _FakeDetector:
        def __init__(self, engine: str, keyword: str, score: float | None = None) -> None:
            self.engine_name = engine
            self.keyword = keyword
            self.score = score
            self.reset_called = False
            self.closed = False

        def process_frame(self, frame: np.ndarray) -> WakeWordDetection | None:
            return WakeWordDetection(
                keyword=self.keyword,
                engine=self.engine_name,
                score=self.score,
                timestamp=time.time(),
            )

        def reset(self) -> None:
            self.reset_called = True

        def close(self) -> None:
            self.closed = True

    fake_s = _FakeDetector("sherpa", "hey jarvis", None)
    fake_o = _FakeDetector("openwakeword", "hey jarvis", 0.91)
    hybrid = HybridWakeWordDetector(fake_s, fake_o, cooldown_sec=1.0)  # type: ignore[arg-type]
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    first = hybrid.process_frame(frame)
    second = hybrid.process_frame(frame)
    assert first is not None
    assert first.engine == "hybrid(sherpa+openwakeword)"
    assert first.score == 0.91
    assert second is None  # deduplicated within cooldown
    hybrid.reset()
    assert fake_s.reset_called and fake_o.reset_called
    hybrid.close()
    assert fake_s.closed and fake_o.closed

    cfg = Settings(_env_file=None, JARVIS_WAKE_WORD="jarvis", JARVIS_WAKE_WORD_ENGINE="openwakeword")
    with create_wake_word_detector(cfg) as det_oww:
        assert isinstance(det_oww, OpenWakeWordDetector)

    with create_wake_word_detector(cfg, wake_word="computer", engine="openwakeword") as det_fb:
        assert isinstance(det_fb, SherpaWakeWordDetector)

    with create_wake_word_detector(cfg, wake_word="jarvis", engine="hybrid") as det_hyb:
        assert isinstance(det_hyb, HybridWakeWordDetector)


def test_wake_word_session_end_to_end_and_self_mute(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        JARVIS_WAKE_WORD="light up",
        JARVIS_LISTEN_TIMEOUT_SEC=5,
        JARVIS_VAD_SILENCE_SEC=0.5,
        JARVIS_PRE_ROLL_SEC=1.0,
    )
    log_file = tmp_path / "logs" / "jarvis.log"
    logger = configure_logging(cfg, log_file=log_file, enable_console=False)

    sherpa_files = resolve_sherpa_model_files()
    wav0, _sr = load_wav_float32(sherpa_files.model_dir / "test_wavs" / "0.wav")
    speech = np.full(FRAME_SAMPLES, 0.1, dtype=np.float32)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)

    frames: list[tuple[np.ndarray, float, bool]] = []
    for i in range(0, wav0.size, FRAME_SAMPLES):
        chunk = wav0[i : i + FRAME_SAMPLES]
        frames.append((chunk, EnergyVAD.compute_rms(chunk), False))
    for _ in range(4):
        frames.append((speech, 0.1, True))
    for _ in range(15):
        frames.append((silence, 0.0, False))

    callback_order: list[str] = []
    callback_events: list[tuple[WakeWordDetection, int]] = []
    with SherpaWakeWordDetector(
        "light up",
        model_files=sherpa_files,
        threshold=0.25,
        boost=1.5,
        cpu_threads=2,
        include_hey_variant=False,
    ) as det:
        session = WakeWordSession(cfg, det)
        results = session.run_on_frames(
            iter(frames),
            on_wake_detected=lambda d: callback_order.append("detected"),
            on_wake=lambda d, c: (
                callback_order.append("captured"),
                callback_events.append((d, c.samples.size)),
            ),
            max_triggers=1,
        )

    assert len(results) == 1
    assert len(callback_events) == 1
    assert callback_order == ["detected", "captured"]
    det_hit, captured = results[0]
    assert det_hit.keyword == "light up"
    assert captured.speech_detected is True
    assert captured.samples.size > FRAME_SAMPLES * 10

    for handler in logger.handlers:
        handler.flush()
    log_text = log_file.read_text(encoding="utf-8")
    assert '"action": "wake_word_detected"' in log_text
    assert json.loads(
        next(
            line.split("AUDIT ", 1)[1]
            for line in log_text.splitlines()
            if "wake_word_detected" in line
        )
    )["details"]["keyword"] == "light up"

    # Verify self-mute AudioInputGate suppresses detection completely.
    gate = AudioInputGate(cooldown_sec=0.5)
    gate.begin_speaking()
    with SherpaWakeWordDetector(
        "light up",
        model_files=sherpa_files,
        threshold=0.25,
        boost=1.5,
        cpu_threads=2,
        include_hey_variant=False,
    ) as det2:
        muted_session = WakeWordSession(cfg, det2, gate=gate)
        with patch.object(det2, "process_frame", wraps=det2.process_frame) as spy:
            muted_results = muted_session.run_on_frames(iter(frames))
            assert spy.call_count == 0
        assert muted_results == []


def test_cli_phase2_flags_and_benchmark() -> None:
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in ("--download-models", "--check-mic", "--listen-wake", "--benchmark-wake"):
        assert flag in proc.stdout

    cfg = Settings(_env_file=None)
    report = benchmark_wake_word_engines(cfg)
    assert report["sherpa"]["positive_detections"] >= 2  # type: ignore[index]
    assert report["sherpa"]["silence_false_positives"] == 0  # type: ignore[index]
    assert report["openwakeword"]["silence_false_positives"] == 0  # type: ignore[index]
    assert report["sherpa"]["rtf"] < 1.0  # type: ignore[index]
    assert report["openwakeword"]["rtf"] < 1.0  # type: ignore[index]
