"""100% local speech-to-text powered by sherpa-onnx Whisper ONNX models."""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config.settings import Settings
from security.audit import audit_event
from voice.listener import SAMPLE_RATE
from voice.models import WhisperModelFiles, resolve_whisper_model_files

logger = logging.getLogger("jarvis.voice.stt")

MIN_TRANSCRIBE_RMS = 1e-4

_WHISPER_HALLUCINATIONS = frozenset(
    {
        "blank audio",
        "blank_audio",
        "blank aud",
        "silence",
        "inaudible",
        "applause",
        "laughter",
        "music",
        "coughing",
        "sigh",
        "buzzing",
        "mumbling",
        "thanks for watching",
        "thank you for watching",
        "please subscribe",
        "subscribe",
        "subtitles by",
        "amara org",
    }
)


def clean_whisper_transcript(text: str) -> str:
    """Strip Whisper non-speech tags and reject silence/hallucination-only output."""
    if not text:
        return ""
    # Strip complete AND truncated bracketed/parenthesized/asterisk non-speech annotations.
    cleaned = re.sub(r"\[[^\]]*(?:\]|$)", " ", text)
    cleaned = re.sub(r"\([^)]*(?:\)|$)", " ", cleaned)
    cleaned = re.sub(r"\*[^*]*(?:\*|$)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n.,:;!?-–—\"'")
    if not cleaned:
        return ""

    norm = re.sub(r"[^a-z0-9_ ]+", " ", cleaned.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm or len(re.sub(r"[^a-z0-9]", "", norm)) < 2:
        return ""
    if norm in _WHISPER_HALLUCINATIONS:
        return ""
    return cleaned


@dataclass(frozen=True)
class TranscriptionResult:
    """Result of a local speech-to-text transcription."""

    text: str
    language: str
    duration_sec: float
    inference_ms: float
    engine: str


def resample_audio(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Linearly resample a 1D float32 audio array from orig_sr to target_sr."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or orig_sr == target_sr:
        return arr.astype(np.float32, copy=False)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got orig_sr={orig_sr}, target_sr={target_sr}")

    new_len = max(1, int(round(arr.size * (float(target_sr) / float(orig_sr)))))
    old_idx = np.linspace(0.0, 1.0, num=arr.size, endpoint=True)
    new_idx = np.linspace(0.0, 1.0, num=new_len, endpoint=True)
    return np.interp(new_idx, old_idx, arr).astype(np.float32, copy=False)


def strip_wake_word_prefix(text: str, wake_phrases: list[str]) -> str:
    """Strip a leading wake phrase (and punctuation) from a single-breath command."""
    cleaned = text.strip()
    if not cleaned or not wake_phrases:
        return cleaned

    ordered = sorted(
        {re.sub(r"\s+", " ", p.strip()) for p in wake_phrases if p and p.strip()},
        key=len,
        reverse=True,
    )
    for phrase in ordered:
        # Allow optional spaces or punctuation between words in the wake phrase
        words = [re.escape(w) for w in phrase.split()]
        pattern = r"^\s*(?:" + r"[\s,]+".join(words) + r")(?:\b|[\s,.:;!?-]+)(.*)$"
        match = re.match(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            remainder = match.group(1).lstrip(" ,.:;!?-\t\n")
            return remainder.strip()
    return cleaned


class BaseSpeechToText(ABC):
    """Common interface for local speech-to-text engines."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Short identifier for this STT engine."""

    @abstractmethod
    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
    ) -> TranscriptionResult:
        """Transcribe mono float32 audio samples into text locally."""


class SherpaWhisperSTT(BaseSpeechToText):
    """Local offline Whisper STT running on sherpa-onnx (ONNX, CPU)."""

    def __init__(
        self,
        *,
        model_files: WhisperModelFiles | None = None,
        models_dir: Path | None = None,
        model_name: str = "tiny.en",
        language: str = "en",
        cpu_threads: int = 2,
        prefer_int8: bool = True,
    ) -> None:
        import sherpa_onnx

        self.language = language
        self.cpu_threads = max(1, int(cpu_threads))
        self.model_name = model_name
        if model_files is not None:
            self.model_files = model_files
        else:
            try:
                self.model_files = resolve_whisper_model_files(
                    models_dir, model_name=model_name, prefer_int8=prefer_int8
                )
            except (FileNotFoundError, ValueError) as exc:
                if model_name.strip().lower() == "tiny.en":
                    raise
                logger.warning(
                    "Whisper model %r unavailable (%s); falling back to 'tiny.en'.",
                    model_name,
                    exc,
                )
                self.model_name = "tiny.en"
                self.model_files = resolve_whisper_model_files(
                    models_dir, model_name="tiny.en", prefer_int8=prefer_int8
                )
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(self.model_files.encoder),
            decoder=str(self.model_files.decoder),
            tokens=str(self.model_files.tokens),
            language=self.language,
            task="transcribe",
            num_threads=self.cpu_threads,
            provider="cpu",
        )

    @property
    def engine_name(self) -> str:
        return "sherpa-whisper"

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
    ) -> TranscriptionResult:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        arr = arr.reshape(-1)

        if arr.size == 0:
            return TranscriptionResult(
                text="",
                language=self.language,
                duration_sec=0.0,
                inference_ms=0.0,
                engine=self.engine_name,
            )

        audio_16k = resample_audio(arr, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
        duration_sec = round(audio_16k.size / float(SAMPLE_RATE), 3)
        rms = float(np.sqrt(np.mean(np.square(audio_16k))))
        if rms < MIN_TRANSCRIBE_RMS:
            return TranscriptionResult(
                text="",
                language=self.language,
                duration_sec=duration_sec,
                inference_ms=0.0,
                engine=self.engine_name,
            )

        audio_16k = np.ascontiguousarray(audio_16k, dtype=np.float32)
        start = time.perf_counter()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio_16k)
        self._recognizer.decode_stream(stream)
        raw_text = str(stream.result.text).strip()
        text = clean_whisper_transcript(raw_text)
        inference_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if raw_text and not text:
            logger.info("STT filtered non-speech/hallucination artifact (raw_chars=%d)", len(raw_text))

        logger.info(
            "STT transcribed duration=%.2fs inference=%.1fms chars=%d",
            duration_sec,
            inference_ms,
            len(text),
        )
        # Do not log raw spoken transcript into the audit trail for privacy.
        audit_event(
            action="stt_transcribed",
            actor="voice",
            status="ok",
            details={
                "engine": self.engine_name,
                "duration_sec": duration_sec,
                "inference_ms": inference_ms,
                "char_count": len(text),
            },
        )
        return TranscriptionResult(
            text=text,
            language=self.language,
            duration_sec=duration_sec,
            inference_ms=inference_ms,
            engine=self.engine_name,
        )


def create_stt_engine(
    settings: Settings,
    *,
    models_dir: Path | None = None,
) -> BaseSpeechToText:
    """Create the configured local STT engine."""
    settings.apply_resource_limits()
    engine = settings.stt_engine.strip().lower()
    if engine in ("sherpa-whisper", "whisper", "faster-whisper"):
        if engine == "faster-whisper":
            logger.info(
                "Using bundled local sherpa-onnx Whisper ONNX runtime for stt_engine=%r.",
                settings.stt_engine,
            )
        return SherpaWhisperSTT(
            models_dir=models_dir,
            model_name=settings.stt_model,
            language="en",
            cpu_threads=settings.cpu_threads,
        )
    raise ValueError(
        f"Unsupported STT engine {settings.stt_engine!r}. "
        "Choose 'sherpa-whisper', 'whisper', or 'faster-whisper'."
    )
