"""100% local universal wake-word detection (sherpa-onnx, openWakeWord ONNX, hybrid)."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
import time
import wave
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import psutil

from config.settings import Settings
from security.audit import audit_event
from voice.listener import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioInputGate,
    CapturedAudio,
    EnergyVAD,
    MicrophoneListener,
    RollingAudioBuffer,
)
from voice.models import (
    OpenWakeWordModelFiles,
    SherpaModelFiles,
    resolve_openwakeword_model_files,
    resolve_sherpa_model_files,
)

logger = logging.getLogger("jarvis.voice.wake_word")

OWW_CHUNK_SAMPLES = 1280  # 80 ms @ 16 kHz
OWW_OVERLAP_SAMPLES = 480  # 30 ms overlap -> 1760 samples -> 8 mel frames
OWW_MEL_FRAMES = 76
OWW_MEL_BINS = 32
OWW_EMBEDDING_DIM = 96
OWW_DEFAULT_WINDOW = 16


@dataclass(frozen=True)
class WakeWordDetection:
    """Represents a single local wake-word trigger event."""

    keyword: str
    engine: str
    score: float | None
    timestamp: float


class BaseWakeWordDetector(ABC):
    """Common interface for local streaming wake-word detectors."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Short identifier for this wake-word engine."""

    @abstractmethod
    def process_frame(self, frame_float32: np.ndarray) -> WakeWordDetection | None:
        """Process a mono float32 audio frame in [-1.0, 1.0] and return a detection if triggered."""

    @abstractmethod
    def reset(self) -> None:
        """Clear any buffered audio/decoder state."""

    def close(self) -> None:
        """Release any temporary files or native resources."""

    def __enter__(self) -> BaseWakeWordDetector:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def normalize_wake_phrases(
    raw_wake_word: str,
    *,
    include_hey_variant: bool = True,
) -> list[str]:
    """Normalize comma-separated wake phrases and optionally add a 'hey <word>' variant."""
    if not isinstance(raw_wake_word, str):
        raise ValueError("Wake word must be a string.")

    phrases: list[str] = []
    seen: set[str] = set()

    for part in raw_wake_word.split(","):
        cleaned = re.sub(r"\s+", " ", part.strip().lower())
        if not cleaned:
            continue
        if cleaned not in seen:
            phrases.append(cleaned)
            seen.add(cleaned)
        if include_hey_variant and " " not in cleaned and not cleaned.startswith("hey "):
            variant = f"hey {cleaned}"
            if variant not in seen:
                phrases.append(variant)
                seen.add(variant)

    if not phrases:
        raise ValueError("At least one non-empty wake phrase is required.")
    return phrases


def _load_token_vocab(tokens_path: Path) -> set[str]:
    vocab: set[str] = set()
    with tokens_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            vocab.add(stripped.split()[0])
    return vocab


def _phrase_to_alias(phrase: str, used_aliases: set[str]) -> str:
    """Convert a phrase to a whitespace-free alias safe for sherpa-onnx keywords.txt."""
    base = re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_")
    if not base:
        raise ValueError(f"Wake phrase cannot be converted to a safe alias: {phrase!r}")
    alias = base
    counter = 2
    while alias in used_aliases:
        alias = f"{base}_{counter}"
        counter += 1
    used_aliases.add(alias)
    return alias


def build_sherpa_keywords_lines(
    phrases: list[str],
    model_files: SherpaModelFiles,
    *,
    boost: float = 1.5,
    threshold: float = 0.25,
) -> tuple[list[str], dict[str, str]]:
    """Encode arbitrary English wake phrases into validated sherpa-onnx keyword lines."""
    if not phrases:
        raise ValueError("Cannot build sherpa-onnx keywords from an empty phrase list.")

    import sentencepiece as spm

    vocab = _load_token_vocab(model_files.tokens)
    sp = spm.SentencePieceProcessor(model_file=str(model_files.bpe_model))

    lines: list[str] = []
    alias_to_phrase: dict[str, str] = {}
    used_aliases: set[str] = set()

    for phrase in phrases:
        cleaned = re.sub(r"\s+", " ", phrase.strip().lower())
        if not cleaned:
            raise ValueError("Wake phrase must not be empty.")
        tokens = sp.encode(cleaned.upper(), out_type=str)
        if not tokens:
            raise ValueError(f"SentencePiece produced no tokens for wake phrase {phrase!r}.")
        invalid = [tok for tok in tokens if tok not in vocab or tok == "<unk>"]
        if invalid:
            raise ValueError(
                f"Wake phrase {phrase!r} contains unsupported tokens not in "
                f"{model_files.tokens.name}: {invalid}"
            )

        alias = _phrase_to_alias(cleaned, used_aliases)
        alias_to_phrase[alias] = cleaned
        # sherpa-onnx splits keywords.txt on whitespace; @alias must contain no spaces.
        lines.append(f"{' '.join(tokens)} :{boost:.2f} #{threshold:.2f} @{alias}")

    return lines, alias_to_phrase


class SherpaWakeWordDetector(BaseWakeWordDetector):
    """Universal open-vocabulary English wake-word detector powered by sherpa-onnx."""

    def __init__(
        self,
        wake_word: str = "jarvis",
        *,
        model_files: SherpaModelFiles | None = None,
        models_dir: Path | None = None,
        threshold: float = 0.25,
        boost: float = 1.5,
        cpu_threads: int = 2,
        sample_rate: int = SAMPLE_RATE,
        cooldown_sec: float = 1.2,
        include_hey_variant: bool = True,
    ) -> None:
        import sherpa_onnx

        self.sample_rate = int(sample_rate)
        self.threshold = float(threshold)
        self.boost = float(boost)
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.phrases = normalize_wake_phrases(
            wake_word, include_hey_variant=include_hey_variant
        )
        self.model_files = (
            model_files if model_files is not None else resolve_sherpa_model_files(models_dir)
        )

        lines, self._alias_to_phrase = build_sherpa_keywords_lines(
            self.phrases,
            self.model_files,
            boost=self.boost,
            threshold=self.threshold,
        )

        tmp_file = tempfile.NamedTemporaryFile(
            mode="w",
            prefix="jarvis_kws_",
            suffix=".txt",
            encoding="utf-8",
            delete=False,
        )
        self._keywords_path: Path | None = Path(tmp_file.name)
        try:
            os.chmod(self._keywords_path, 0o600)
            tmp_file.write("\n".join(lines) + "\n")
            tmp_file.close()

            self._kws = sherpa_onnx.KeywordSpotter(
                tokens=str(self.model_files.tokens),
                encoder=str(self.model_files.encoder),
                decoder=str(self.model_files.decoder),
                joiner=str(self.model_files.joiner),
                keywords_file=str(self._keywords_path),
                num_threads=max(1, int(cpu_threads)),
                sample_rate=self.sample_rate,
                keywords_score=self.boost,
                keywords_threshold=self.threshold,
                provider="cpu",
            )
            self._stream = self._kws.create_stream()
        except Exception:
            if not tmp_file.closed:
                tmp_file.close()
            self.close()
            raise

        self._last_trigger_mono = float("-inf")
        self._closed = False

    @property
    def engine_name(self) -> str:
        return "sherpa"

    def process_frame(self, frame_float32: np.ndarray) -> WakeWordDetection | None:
        if self._closed:
            return None
        arr = np.ascontiguousarray(np.asarray(frame_float32, dtype=np.float32).reshape(-1))
        if arr.size == 0:
            return None

        self._stream.accept_waveform(self.sample_rate, arr)
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)

        raw_hit = self._kws.get_result(self._stream)
        if not raw_hit:
            return None

        self._kws.reset_stream(self._stream)
        now_mono = time.monotonic()
        if now_mono - self._last_trigger_mono < self.cooldown_sec:
            return None

        self._last_trigger_mono = now_mono
        phrase = self._alias_to_phrase.get(raw_hit, raw_hit.replace("_", " "))
        return WakeWordDetection(
            keyword=phrase,
            engine=self.engine_name,
            score=None,
            timestamp=time.time(),
        )

    def reset(self) -> None:
        if not self._closed:
            self._kws.reset_stream(self._stream)

    def close(self) -> None:
        self._closed = True
        if self._keywords_path is not None and self._keywords_path.exists():
            try:
                self._keywords_path.unlink()
            except OSError:
                logger.debug("Could not remove temporary keywords file %s", self._keywords_path)
        self._keywords_path = None


class OpenWakeWordDetector(BaseWakeWordDetector):
    """Pure ONNXRuntime openWakeWord detector for 'hey jarvis'."""

    def __init__(
        self,
        *,
        model_files: OpenWakeWordModelFiles | None = None,
        models_dir: Path | None = None,
        threshold: float = 0.40,
        cpu_threads: int = 2,
        cooldown_sec: float = 1.2,
    ) -> None:
        import onnxruntime as ort

        self.threshold = float(threshold)
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.model_files = (
            model_files
            if model_files is not None
            else resolve_openwakeword_model_files(models_dir)
        )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(cpu_threads))
        sess_opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]

        self._mel_session = ort.InferenceSession(
            str(self.model_files.melspectrogram),
            sess_options=sess_opts,
            providers=providers,
        )
        self._emb_session = ort.InferenceSession(
            str(self.model_files.embedding),
            sess_options=sess_opts,
            providers=providers,
        )
        self._cls_session = ort.InferenceSession(
            str(self.model_files.hey_jarvis),
            sess_options=sess_opts,
            providers=providers,
        )

        self._mel_input = self._mel_session.get_inputs()[0].name
        self._emb_input = self._emb_session.get_inputs()[0].name
        cls_inp = self._cls_session.get_inputs()[0]
        self._cls_input = cls_inp.name
        shape_window = cls_inp.shape[1] if len(cls_inp.shape) >= 2 else None
        self._window_len = (
            int(shape_window)
            if isinstance(shape_window, int) and shape_window > 0
            else OWW_DEFAULT_WINDOW
        )

        self._pending_samples = np.zeros(0, dtype=np.float32)
        self._audio_tail = np.zeros(OWW_OVERLAP_SAMPLES, dtype=np.float32)
        self._mel_buffer = np.zeros((0, OWW_MEL_BINS), dtype=np.float32)
        self._emb_buffer: deque[np.ndarray] = deque(maxlen=self._window_len)
        self._last_trigger_mono = float("-inf")
        self.last_score: float = 0.0

    @property
    def engine_name(self) -> str:
        return "openwakeword"

    @property
    def window_len(self) -> int:
        return self._window_len

    def _process_chunk_1280(self, chunk_float32: np.ndarray) -> float | None:
        scaled = np.clip(chunk_float32, -1.0, 1.0) * 32767.0
        windowed = np.concatenate([self._audio_tail, scaled]).astype(np.float32, copy=False)
        self._audio_tail = scaled[-OWW_OVERLAP_SAMPLES:].astype(np.float32, copy=True)

        mel_raw = self._mel_session.run(
            None, {self._mel_input: windowed[np.newaxis, :]}
        )[0]
        mel_frames = (mel_raw.reshape(-1, OWW_MEL_BINS) / 10.0) + 2.0
        self._mel_buffer = np.concatenate([self._mel_buffer, mel_frames], axis=0)
        if self._mel_buffer.shape[0] > OWW_MEL_FRAMES:
            self._mel_buffer = self._mel_buffer[-OWW_MEL_FRAMES:, :]

        if self._mel_buffer.shape[0] < OWW_MEL_FRAMES:
            return None

        emb_input = self._mel_buffer[np.newaxis, :, :, np.newaxis].astype(np.float32, copy=False)
        emb_raw = self._emb_session.run(None, {self._emb_input: emb_input})[0]
        emb_vec = emb_raw.reshape(OWW_EMBEDDING_DIM).astype(np.float32, copy=False)
        self._emb_buffer.append(emb_vec)

        if len(self._emb_buffer) < self._window_len:
            return None

        cls_input = np.stack(list(self._emb_buffer), axis=0)[np.newaxis, :, :].astype(
            np.float32, copy=False
        )
        cls_out = self._cls_session.run(None, {self._cls_input: cls_input})[0]
        score = float(np.ravel(cls_out)[0])
        self.last_score = score
        return score

    def process_frame(self, frame_float32: np.ndarray) -> WakeWordDetection | None:
        arr = np.asarray(frame_float32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None

        if self._pending_samples.size > 0:
            buf = np.concatenate([self._pending_samples, arr])
        else:
            buf = arr

        detection: WakeWordDetection | None = None
        offset = 0
        while offset + OWW_CHUNK_SAMPLES <= buf.size:
            chunk = buf[offset : offset + OWW_CHUNK_SAMPLES]
            offset += OWW_CHUNK_SAMPLES
            score = self._process_chunk_1280(chunk)
            if score is not None and score >= self.threshold:
                now_mono = time.monotonic()
                if now_mono - self._last_trigger_mono >= self.cooldown_sec:
                    self._last_trigger_mono = now_mono
                    detection = WakeWordDetection(
                        keyword="hey jarvis",
                        engine=self.engine_name,
                        score=round(score, 4),
                        timestamp=time.time(),
                    )

        self._pending_samples = buf[offset:].astype(np.float32, copy=True)
        return detection

    def reset(self) -> None:
        self._pending_samples = np.zeros(0, dtype=np.float32)
        self._audio_tail = np.zeros(OWW_OVERLAP_SAMPLES, dtype=np.float32)
        self._mel_buffer = np.zeros((0, OWW_MEL_BINS), dtype=np.float32)
        self._emb_buffer.clear()
        self.last_score = 0.0


class HybridWakeWordDetector(BaseWakeWordDetector):
    """Combines universal sherpa-onnx KWS with openWakeWord (for Jarvis phrases)."""

    def __init__(
        self,
        sherpa_detector: SherpaWakeWordDetector,
        openwakeword_detector: OpenWakeWordDetector | None = None,
        *,
        cooldown_sec: float = 1.2,
    ) -> None:
        self.sherpa_detector = sherpa_detector
        self.openwakeword_detector = openwakeword_detector
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self._last_trigger_mono = float("-inf")

    @property
    def engine_name(self) -> str:
        return "hybrid"

    def process_frame(self, frame_float32: np.ndarray) -> WakeWordDetection | None:
        sherpa_hit = self.sherpa_detector.process_frame(frame_float32)
        oww_hit: WakeWordDetection | None = None
        if self.openwakeword_detector is not None:
            oww_hit = self.openwakeword_detector.process_frame(frame_float32)

        hit = sherpa_hit or oww_hit
        if hit is None:
            return None

        now_mono = time.monotonic()
        if now_mono - self._last_trigger_mono < self.cooldown_sec:
            return None

        self._last_trigger_mono = now_mono
        engine_label = (
            "hybrid(sherpa+openwakeword)"
            if sherpa_hit is not None and oww_hit is not None
            else f"hybrid({hit.engine})"
        )
        return WakeWordDetection(
            keyword=hit.keyword,
            engine=engine_label,
            score=oww_hit.score if oww_hit is not None else hit.score,
            timestamp=hit.timestamp,
        )

    def reset(self) -> None:
        self.sherpa_detector.reset()
        if self.openwakeword_detector is not None:
            self.openwakeword_detector.reset()

    def close(self) -> None:
        self.sherpa_detector.close()
        if self.openwakeword_detector is not None:
            self.openwakeword_detector.close()


def _targets_jarvis(wake_word: str) -> bool:
    return any("jarvis" in phrase for phrase in normalize_wake_phrases(wake_word))


def create_wake_word_detector(
    settings: Settings,
    *,
    models_dir: Path | None = None,
    wake_word: str | None = None,
    engine: str | None = None,
    cooldown_sec: float = 1.2,
) -> BaseWakeWordDetector:
    """Build the configured local wake-word detector from Settings."""
    settings.apply_resource_limits()
    target_wake = wake_word if wake_word is not None else settings.wake_word
    target_engine = (engine if engine is not None else settings.wake_word_engine).strip().lower()

    if target_engine == "sherpa":
        return SherpaWakeWordDetector(
            wake_word=target_wake,
            models_dir=models_dir,
            threshold=settings.wake_word_threshold,
            boost=settings.wake_word_boost,
            cpu_threads=settings.cpu_threads,
            cooldown_sec=cooldown_sec,
        )

    if target_engine == "openwakeword":
        if _targets_jarvis(target_wake):
            return OpenWakeWordDetector(
                models_dir=models_dir,
                threshold=settings.openwakeword_threshold,
                cpu_threads=settings.cpu_threads,
                cooldown_sec=cooldown_sec,
            )
        logger.warning(
            "openWakeWord only ships a pre-trained 'hey_jarvis' model; falling back to "
            "sherpa-onnx for custom wake word %r.",
            target_wake,
        )
        return SherpaWakeWordDetector(
            wake_word=target_wake,
            models_dir=models_dir,
            threshold=settings.wake_word_threshold,
            boost=settings.wake_word_boost,
            cpu_threads=settings.cpu_threads,
            cooldown_sec=cooldown_sec,
        )

    if target_engine == "hybrid":
        sherpa_det = SherpaWakeWordDetector(
            wake_word=target_wake,
            models_dir=models_dir,
            threshold=settings.wake_word_threshold,
            boost=settings.wake_word_boost,
            cpu_threads=settings.cpu_threads,
            cooldown_sec=cooldown_sec,
        )
        oww_det: OpenWakeWordDetector | None = None
        if _targets_jarvis(target_wake):
            oww_det = OpenWakeWordDetector(
                models_dir=models_dir,
                threshold=settings.openwakeword_threshold,
                cpu_threads=settings.cpu_threads,
                cooldown_sec=cooldown_sec,
            )
        else:
            logger.info(
                "Hybrid mode running sherpa-onnx only for non-Jarvis wake word %r.",
                target_wake,
            )
        return HybridWakeWordDetector(
            sherpa_detector=sherpa_det,
            openwakeword_detector=oww_det,
            cooldown_sec=cooldown_sec,
        )

    raise ValueError(
        f"Unsupported wake-word engine {target_engine!r}. Choose 'sherpa', 'openwakeword', or 'hybrid'."
    )


class WakeWordSession:
    """Coordinates wake-word detection, pre-roll buffering, self-mute gating, and VAD capture."""

    def __init__(
        self,
        settings: Settings,
        detector: BaseWakeWordDetector,
        listener: MicrophoneListener | None = None,
        gate: AudioInputGate | None = None,
    ) -> None:
        self.settings = settings
        self.detector = detector
        self.listener = (
            listener
            if listener is not None
            else MicrophoneListener(vad=EnergyVAD(min_rms=settings.vad_min_rms))
        )
        self.gate = (
            gate
            if gate is not None
            else AudioInputGate(cooldown_sec=settings.self_mute_cooldown_sec)
        )
        self.pre_roll = RollingAudioBuffer(
            max_duration_sec=settings.pre_roll_sec,
            sample_rate=self.listener.sample_rate,
        )

    def run_on_frames(
        self,
        frame_iter: Iterator[tuple[np.ndarray, float, bool]],
        *,
        on_wake: Callable[[WakeWordDetection, CapturedAudio], None] | None = None,
        on_wake_detected: Callable[[WakeWordDetection], None] | None = None,
        stop_event: threading.Event | None = None,
        max_triggers: int | None = None,
    ) -> list[tuple[WakeWordDetection, CapturedAudio]]:
        """Process a frame iterator, detecting wake words and capturing follow-up utterances."""
        results: list[tuple[WakeWordDetection, CapturedAudio]] = []

        for frame, _rms, _is_speech in frame_iter:
            if stop_event is not None and stop_event.is_set():
                break
            if self.gate.is_blocked():
                continue

            self.pre_roll.append(frame)
            detection = self.detector.process_frame(frame)
            if detection is None:
                continue

            logger.info(
                "Wake word detected: keyword=%r engine=%s score=%s",
                detection.keyword,
                detection.engine,
                detection.score,
            )
            audit_event(
                action="wake_word_detected",
                actor="voice",
                status="ok",
                details={
                    "keyword": detection.keyword,
                    "engine": detection.engine,
                    "score": detection.score,
                },
            )
            if on_wake_detected is not None:
                on_wake_detected(detection)

            pre_roll_audio = self.pre_roll.snapshot()
            captured = self.listener.capture_utterance_from_frames(
                frame_iter,
                timeout_sec=float(self.settings.listen_timeout_sec),
                silence_duration_sec=float(self.settings.vad_silence_sec),
                stop_event=stop_event,
                pre_roll=pre_roll_audio,
            )
            self.pre_roll.clear()
            self.detector.reset()

            if on_wake is not None:
                on_wake(detection, captured)
            results.append((detection, captured))

            if max_triggers is not None and len(results) >= max_triggers:
                break

        return results

    def run_live(
        self,
        *,
        on_wake: Callable[[WakeWordDetection, CapturedAudio], None] | None = None,
        on_wake_detected: Callable[[WakeWordDetection], None] | None = None,
        stop_event: threading.Event | None = None,
        max_triggers: int | None = None,
    ) -> list[tuple[WakeWordDetection, CapturedAudio]]:
        """Listen continuously to the local microphone until stopped or max_triggers reached."""
        local_stop = stop_event if stop_event is not None else threading.Event()
        frames = self.listener.stream_frames(local_stop, gate=self.gate)
        return self.run_on_frames(
            frames,
            on_wake=on_wake,
            on_wake_detected=on_wake_detected,
            stop_event=local_stop,
            max_triggers=max_triggers,
        )


def load_wav_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a mono/stereo 16-bit PCM WAV file as normalized mono float32 samples."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        if sample_width != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sample_width * 8}-bit: {wav_path}")
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, sample_rate


def _run_detector_on_audio(
    detector: BaseWakeWordDetector,
    audio: np.ndarray,
    *,
    frame_samples: int = FRAME_SAMPLES,
) -> tuple[list[WakeWordDetection], float, int]:
    detections: list[WakeWordDetection] = []
    frames = 0
    start = time.perf_counter()
    for offset in range(0, audio.size, frame_samples):
        chunk = audio[offset : offset + frame_samples]
        if chunk.size == 0:
            continue
        frames += 1
        hit = detector.process_frame(chunk)
        if hit is not None:
            detections.append(hit)
    elapsed_sec = time.perf_counter() - start
    return detections, elapsed_sec, frames


def benchmark_wake_word_engines(
    settings: Settings,
    *,
    models_dir: Path | None = None,
) -> dict[str, object]:
    """Benchmark local sherpa-onnx and openWakeWord engines on bundled test WAVs + silence."""
    settings.apply_resource_limits()
    sherpa_files = resolve_sherpa_model_files(models_dir)
    oww_files = resolve_openwakeword_model_files(models_dir)

    wav0_path = sherpa_files.model_dir / "test_wavs" / "0.wav"
    wav1_path = sherpa_files.model_dir / "test_wavs" / "1.wav"
    wav0, sr0 = load_wav_float32(wav0_path)
    wav1, sr1 = load_wav_float32(wav1_path)
    if sr0 != SAMPLE_RATE or sr1 != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz test WAVs, got {sr0} and {sr1}")

    silence = np.zeros(SAMPLE_RATE * 4, dtype=np.float32)
    proc = psutil.Process()

    # Benchmark sherpa-onnx on wav0 ("light up"), wav1 ("lovely child"), and 4s silence
    t0 = time.perf_counter()
    sherpa_det0 = SherpaWakeWordDetector(
        wake_word="light up",
        model_files=sherpa_files,
        threshold=settings.wake_word_threshold,
        boost=settings.wake_word_boost,
        cpu_threads=settings.cpu_threads,
        include_hey_variant=False,
    )
    sherpa_load_ms = (time.perf_counter() - t0) * 1000.0
    try:
        hits0, el0, fr0 = _run_detector_on_audio(sherpa_det0, wav0)
        sherpa_det0.reset()
        sil_hits_s, el_sil_s, fr_sil_s = _run_detector_on_audio(sherpa_det0, silence)
    finally:
        sherpa_det0.close()

    with SherpaWakeWordDetector(
        wake_word="lovely child",
        model_files=sherpa_files,
        threshold=settings.wake_word_threshold,
        boost=settings.wake_word_boost,
        cpu_threads=settings.cpu_threads,
        include_hey_variant=False,
    ) as sherpa_det1:
        hits1, el1, fr1 = _run_detector_on_audio(sherpa_det1, wav1)

    sherpa_total_audio = (wav0.size + wav1.size + silence.size) / float(SAMPLE_RATE)
    sherpa_total_sec = el0 + el1 + el_sil_s
    sherpa_total_frames = fr0 + fr1 + fr_sil_s
    sherpa_rss_mb = proc.memory_info().rss / (1024 * 1024)

    # Benchmark openWakeWord ONNX on wav0 and 4s silence
    t1 = time.perf_counter()
    oww_det = OpenWakeWordDetector(
        model_files=oww_files,
        threshold=settings.openwakeword_threshold,
        cpu_threads=settings.cpu_threads,
    )
    oww_load_ms = (time.perf_counter() - t1) * 1000.0
    try:
        _oww_hits0, el_o0, fr_o0 = _run_detector_on_audio(oww_det, wav0)
        oww_det.reset()
        sil_hits_o, el_sil_o, fr_sil_o = _run_detector_on_audio(oww_det, silence)
    finally:
        oww_det.close()

    oww_total_audio = (wav0.size + silence.size) / float(SAMPLE_RATE)
    oww_total_sec = el_o0 + el_sil_o
    oww_total_frames = fr_o0 + fr_sil_o
    oww_rss_mb = proc.memory_info().rss / (1024 * 1024)

    return {
        "cpu_threads": settings.cpu_threads,
        "sherpa": {
            "load_ms": round(sherpa_load_ms, 2),
            "avg_frame_ms": round((sherpa_total_sec / max(1, sherpa_total_frames)) * 1000.0, 3),
            "rtf": round(sherpa_total_sec / max(1e-6, sherpa_total_audio), 4),
            "positive_detections": len(hits0) + len(hits1),
            "expected_positives": 2,
            "silence_false_positives": len(sil_hits_s),
            "rss_mb": round(sherpa_rss_mb, 2),
        },
        "openwakeword": {
            "load_ms": round(oww_load_ms, 2),
            "avg_frame_ms": round((oww_total_sec / max(1, oww_total_frames)) * 1000.0, 3),
            "rtf": round(oww_total_sec / max(1e-6, oww_total_audio), 4),
            "positive_detections": len(_oww_hits0),
            "expected_positives": 0,
            "silence_false_positives": len(sil_hits_o),
            "rss_mb": round(oww_rss_mb, 2),
        },
    }
