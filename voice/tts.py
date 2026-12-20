"""100% local neural text-to-speech (Piper VITS via sherpa-onnx) and chimes."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from config.settings import Settings
from security.audit import audit_event
from voice.listener import AudioInputGate
from voice.models import PiperTtsModelFiles, resolve_piper_tts_model_files

logger = logging.getLogger("jarvis.voice.tts")

ChimeKind = Literal["wake", "done", "error"]
_AFPLAY_PATH = Path("/usr/bin/afplay")


@dataclass(frozen=True)
class SynthesizedSpeech:
    """Audio samples synthesized by a local TTS engine."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    inference_ms: float
    engine: str


def _tone_segment(freq_hz: float, duration_sec: float, sample_rate: int, amp: float = 0.22) -> np.ndarray:
    count = max(1, int(round(duration_sec * sample_rate)))
    t = np.arange(count, dtype=np.float32) / float(sample_rate)
    wave = np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)
    # Soft cosine fade-in/out to prevent clicks.
    fade = min(count // 3, int(round(0.012 * sample_rate)))
    if fade > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        wave[:fade] *= ramp
        wave[-fade:] *= ramp[::-1]
    return (wave * amp).astype(np.float32, copy=False)


def generate_chime(kind: ChimeKind = "wake", sample_rate: int = 22050) -> np.ndarray:
    """Generate a short, pleasant Siri/Alexa-style offline sine chime."""
    gap = np.zeros(max(1, int(round(0.018 * sample_rate))), dtype=np.float32)
    if kind == "wake":
        # Rising C5 -> G5
        return np.concatenate(
            [_tone_segment(523.25, 0.065, sample_rate), gap, _tone_segment(783.99, 0.085, sample_rate)]
        )
    if kind == "done":
        # Falling G5 -> C5
        return np.concatenate(
            [_tone_segment(783.99, 0.06, sample_rate), gap, _tone_segment(523.25, 0.075, sample_rate)]
        )
    # Low single A4 tone for error
    return _tone_segment(440.0, 0.14, sample_rate, amp=0.18)


def split_sentences(text: str, *, min_chunk_chars: int = 25) -> list[str]:
    """Split text into natural sentence chunks for low-latency pipelined TTS playback."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    raw_parts = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    current = ""
    for part in raw_parts:
        piece = part.strip()
        if not piece:
            continue
        if not current:
            current = piece
        elif len(current) < min_chunk_chars:
            current = f"{current} {piece}"
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def condition_audio(
    samples: np.ndarray,
    sample_rate: int,
    *,
    fade_in_ms: float = 8.0,
    fade_out_ms: float = 12.0,
    pad_end_ms: float = 80.0,
) -> np.ndarray:
    """Remove DC offset, clamp peaks, apply click-free fades, and pad trailing silence."""
    arr = np.ascontiguousarray(np.asarray(samples, dtype=np.float32).reshape(-1))
    if arr.size == 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float32)

    # Remove DC offset and safely clamp peak amplitude to prevent digital clipping.
    arr = arr - float(np.mean(arr))
    arr = np.clip(arr, -0.98, 0.98).astype(np.float32, copy=True)

    fade_in = min(arr.size // 2, max(1, int(round(sample_rate * fade_in_ms / 1000.0))))
    if fade_in > 0:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_in, dtype=np.float32)))
        arr[:fade_in] *= ramp_in

    fade_out = min(arr.size // 2, max(1, int(round(sample_rate * fade_out_ms / 1000.0))))
    if fade_out > 0:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out, dtype=np.float32)))
        arr[-fade_out:] *= ramp_out

    pad_samples = max(0, int(round(sample_rate * pad_end_ms / 1000.0)))
    if pad_samples > 0:
        arr = np.concatenate([arr, np.zeros(pad_samples, dtype=np.float32)])
    return np.ascontiguousarray(arr, dtype=np.float32)


def _play_via_afplay(samples: np.ndarray, sample_rate: int) -> None:
    """Play conditioned float32 audio through macOS native afplay via a 0600 temp WAV."""
    pcm16 = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    tmp = tempfile.NamedTemporaryFile(prefix="jarvis_tts_", suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        os.chmod(tmp_path, 0o600)
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16.tobytes())
        proc = subprocess.Popen([str(_AFPLAY_PATH), str(tmp_path)])
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _play_samples(samples: np.ndarray, sample_rate: int) -> None:
    """Condition and play mono float32 audio using afplay on macOS (avoids PortAudio conflict)."""
    conditioned = condition_audio(samples, int(sample_rate))
    if conditioned.size == 0:
        return

    if sys.platform == "darwin" and _AFPLAY_PATH.is_file():
        _play_via_afplay(conditioned, int(sample_rate))
        return

    import sounddevice as sd

    try:
        sd.play(conditioned, samplerate=int(sample_rate), blocking=True)
    except KeyboardInterrupt:
        sd.stop()
        raise


def play_audio(
    samples: np.ndarray,
    sample_rate: int,
    *,
    gate: AudioInputGate | None = None,
) -> None:
    """Play mono float32 audio through the default output device with optional echo gating."""
    arr = np.ascontiguousarray(np.asarray(samples, dtype=np.float32).reshape(-1))
    if arr.size == 0:
        return

    ctx = gate.speaking_context() if gate is not None else nullcontext()
    with ctx:
        _play_samples(arr, int(sample_rate))


class BaseTextToSpeech(ABC):
    """Common interface for local text-to-speech engines."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Short identifier for this TTS engine."""

    @abstractmethod
    def synthesize(self, text: str, *, speed: float | None = None) -> SynthesizedSpeech:
        """Synthesize text into audio samples without playing them."""

    @abstractmethod
    def speak(
        self,
        text: str,
        *,
        gate: AudioInputGate | None = None,
        speed: float | None = None,
    ) -> SynthesizedSpeech:
        """Synthesize and play text aloud with optional half-duplex echo gating."""

    def play_chime(
        self,
        kind: ChimeKind = "wake",
        *,
        gate: AudioInputGate | None = None,
    ) -> None:
        """Play a short activation, completion, or error chime."""
        chime = generate_chime(kind, sample_rate=22050)
        play_audio(chime, 22050, gate=gate)


class PiperSherpaTTS(BaseTextToSpeech):
    """Natural neural Piper VITS voice running locally via sherpa-onnx OfflineTts."""

    def __init__(
        self,
        *,
        model_files: PiperTtsModelFiles | None = None,
        models_dir: Path | None = None,
        cpu_threads: int = 2,
        speed: float = 1.0,
    ) -> None:
        import sherpa_onnx

        self.cpu_threads = max(1, int(cpu_threads))
        self.default_speed = float(speed)
        self.model_files = (
            model_files if model_files is not None else resolve_piper_tts_model_files(models_dir)
        )

        tts_config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(self.model_files.model),
                    tokens=str(self.model_files.tokens),
                    data_dir=str(self.model_files.data_dir),
                ),
                num_threads=self.cpu_threads,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        self._tts = sherpa_onnx.OfflineTts(tts_config)

    @property
    def engine_name(self) -> str:
        return "piper"

    def synthesize(self, text: str, *, speed: float | None = None) -> SynthesizedSpeech:
        cleaned = text.strip()
        if not cleaned:
            return SynthesizedSpeech(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=int(self._tts.sample_rate),
                duration_sec=0.0,
                inference_ms=0.0,
                engine=self.engine_name,
            )

        target_speed = float(speed if speed is not None else self.default_speed)
        start = time.perf_counter()
        audio = self._tts.generate(cleaned, sid=0, speed=target_speed)
        inference_ms = round((time.perf_counter() - start) * 1000.0, 2)

        samples = np.asarray(audio.samples, dtype=np.float32).reshape(-1)
        sr = int(audio.sample_rate)
        duration_sec = round(samples.size / float(sr), 3) if sr > 0 else 0.0
        return SynthesizedSpeech(
            samples=samples,
            sample_rate=sr,
            duration_sec=duration_sec,
            inference_ms=inference_ms,
            engine=self.engine_name,
        )

    def speak(
        self,
        text: str,
        *,
        gate: AudioInputGate | None = None,
        speed: float | None = None,
    ) -> SynthesizedSpeech:
        cleaned = text.strip()
        if not cleaned:
            return self.synthesize("", speed=speed)

        chunks = split_sentences(cleaned)
        if len(chunks) <= 1:
            speech = self.synthesize(cleaned, speed=speed)
            if speech.samples.size > 0:
                play_audio(speech.samples, speech.sample_rate, gate=gate)
            total_duration = speech.duration_sec
            total_inf_ms = speech.inference_ms
            sr = speech.sample_rate
        else:
            # Pipeline synthesis of the next sentence while playing the current one.
            ctx = gate.speaking_context() if gate is not None else nullcontext()
            total_duration = 0.0
            total_inf_ms = 0.0
            sr = int(self._tts.sample_rate)
            with ctx, ThreadPoolExecutor(max_workers=1) as pool:
                current_future = pool.submit(self.synthesize, chunks[0], speed=speed)
                for idx in range(len(chunks)):
                    speech = current_future.result()
                    if idx + 1 < len(chunks):
                        current_future = pool.submit(self.synthesize, chunks[idx + 1], speed=speed)
                    total_duration += speech.duration_sec
                    total_inf_ms += speech.inference_ms
                    sr = speech.sample_rate
                    if speech.samples.size > 0:
                        _play_samples(speech.samples, speech.sample_rate)
            speech = SynthesizedSpeech(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=sr,
                duration_sec=round(total_duration, 3),
                inference_ms=round(total_inf_ms, 2),
                engine=self.engine_name,
            )

        logger.info(
            "TTS spoken engine=%s duration=%.2fs inference=%.1fms chars=%d chunks=%d",
            self.engine_name,
            speech.duration_sec,
            speech.inference_ms,
            len(cleaned),
            len(chunks),
        )
        audit_event(
            action="tts_spoken",
            actor="voice",
            status="ok",
            details={
                "engine": self.engine_name,
                "duration_sec": speech.duration_sec,
                "inference_ms": speech.inference_ms,
                "char_count": len(cleaned),
            },
        )
        return speech


class MacOSSayTTS(BaseTextToSpeech):
    """Fallback TTS engine using macOS built-in /usr/bin/say."""

    def __init__(self, *, voice: str | None = None, speed: float = 1.0) -> None:
        self.voice = voice
        self.default_speed = float(speed)

    @property
    def engine_name(self) -> str:
        return "macos"

    def synthesize(self, text: str, *, speed: float | None = None) -> SynthesizedSpeech:
        return SynthesizedSpeech(
            samples=np.zeros(0, dtype=np.float32),
            sample_rate=22050,
            duration_sec=0.0,
            inference_ms=0.0,
            engine=self.engine_name,
        )

    def speak(
        self,
        text: str,
        *,
        gate: AudioInputGate | None = None,
        speed: float | None = None,
    ) -> SynthesizedSpeech:
        cleaned = text.strip()
        if not cleaned:
            return self.synthesize("")

        target_speed = float(speed if speed is not None else self.default_speed)
        rate_wpm = max(120, min(320, int(round(180 * target_speed))))
        cmd = ["/usr/bin/say", "-r", str(rate_wpm)]
        if self.voice:
            cmd.extend(["-v", self.voice])
        cmd.append(cleaned)

        start = time.perf_counter()
        ctx = gate.speaking_context() if gate is not None else nullcontext()
        with ctx:
            subprocess.run(cmd, check=False)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        audit_event(
            action="tts_spoken",
            actor="voice",
            status="ok",
            details={
                "engine": self.engine_name,
                "duration_sec": round(elapsed_ms / 1000.0, 3),
                "inference_ms": elapsed_ms,
                "char_count": len(cleaned),
            },
        )
        return SynthesizedSpeech(
            samples=np.zeros(0, dtype=np.float32),
            sample_rate=22050,
            duration_sec=round(elapsed_ms / 1000.0, 3),
            inference_ms=elapsed_ms,
            engine=self.engine_name,
        )


def create_tts_engine(
    settings: Settings,
    *,
    models_dir: Path | None = None,
    engine: str | None = None,
) -> BaseTextToSpeech:
    """Create the configured local TTS engine."""
    settings.apply_resource_limits()
    target = (engine if engine is not None else settings.tts_engine).strip().lower()
    if target == "piper":
        return PiperSherpaTTS(
            models_dir=models_dir,
            cpu_threads=settings.cpu_threads,
            speed=settings.tts_speed,
        )
    if target == "macos":
        return MacOSSayTTS(speed=settings.tts_speed)
    raise ValueError(f"Unsupported TTS engine {target!r}. Choose 'piper' or 'macos'.")
