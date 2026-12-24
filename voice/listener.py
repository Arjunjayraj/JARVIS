"""Local microphone input stream, adaptive energy VAD, ring buffer, and echo gate."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np

logger = logging.getLogger("jarvis.voice.listener")

SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_SAMPLES = 1280  # 80 ms per frame at 16 kHz


class MicrophoneError(RuntimeError):
    """Raised when microphone access fails, is denied, or no input device exists."""


@dataclass
class CapturedAudio:
    """Result of a VAD-bounded utterance capture."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    timed_out: bool
    cancelled: bool
    speech_detected: bool


class AudioInputGate:
    """Thread-safe half-duplex gate to prevent JARVIS from triggering on its own voice."""

    def __init__(self, cooldown_sec: float = 0.4) -> None:
        self._cooldown_sec = max(0.0, float(cooldown_sec))
        self._lock = threading.Lock()
        self._speaking = False
        self._cooldown_until = 0.0

    @property
    def cooldown_sec(self) -> float:
        return self._cooldown_sec

    def begin_speaking(self) -> None:
        with self._lock:
            self._speaking = True

    def end_speaking(self, cooldown_sec: float | None = None) -> None:
        cd = self._cooldown_sec if cooldown_sec is None else max(0.0, float(cooldown_sec))
        with self._lock:
            self._speaking = False
            self._cooldown_until = time.monotonic() + cd

    def is_blocked(self) -> bool:
        with self._lock:
            if self._speaking:
                return True
            return time.monotonic() < self._cooldown_until

    @contextmanager
    def speaking_context(self, cooldown_sec: float | None = None) -> Iterator[None]:
        self.begin_speaking()
        try:
            yield
        finally:
            self.end_speaking(cooldown_sec=cooldown_sec)


class EnergyVAD:
    """Lightweight adaptive noise-floor RMS voice activity detector (100% local, zero ML)."""

    def __init__(
        self,
        *,
        min_rms: float = 0.0045,
        speech_multiplier: float = 2.5,
        hangover_frames: int = 4,
        noise_alpha: float = 0.05,
        initial_noise_floor: float = 0.0015,
    ) -> None:
        self.min_rms = float(min_rms)
        self.speech_multiplier = float(speech_multiplier)
        self.hangover_frames = max(0, int(hangover_frames))
        self.noise_alpha = float(noise_alpha)
        self._initial_noise_floor = float(initial_noise_floor)
        self._noise_floor = float(initial_noise_floor)
        self._hangover_remaining = 0
        self._recent_rms: deque[float] = deque(maxlen=35)

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    def reset(self) -> None:
        self._noise_floor = self._initial_noise_floor
        self._hangover_remaining = 0
        self._recent_rms.clear()

    @staticmethod
    def compute_rms(frame: np.ndarray) -> float:
        if frame.size == 0:
            return 0.0
        arr = np.asarray(frame, dtype=np.float32)
        return float(np.sqrt(np.mean(np.square(arr))))

    def is_speech(self, frame_float32: np.ndarray) -> tuple[bool, float]:
        rms = self.compute_rms(frame_float32)
        self._recent_rms.append(rms)

        # Adapt floor upward when exposed to flat steady background/fan noise.
        if len(self._recent_rms) == self._recent_rms.maxlen:
            samples = np.fromiter(self._recent_rms, dtype=np.float32)
            p15 = float(np.percentile(samples, 15))
            p95 = float(np.percentile(samples, 95))
            if p15 > self._noise_floor and (p95 / max(p15, 1e-6)) < 2.2:
                self._noise_floor = max(self._noise_floor, p15)
                self._hangover_remaining = 0

        threshold = max(self.min_rms, self._noise_floor * self.speech_multiplier)
        if rms >= threshold:
            self._hangover_remaining = self.hangover_frames
            return True, rms

        # Slowly adapt noise floor only during non-speech frames.
        self._noise_floor = (
            (1.0 - self.noise_alpha) * self._noise_floor + self.noise_alpha * rms
        )
        if self._hangover_remaining > 0:
            self._hangover_remaining -= 1
            return True, rms
        return False, rms


class RollingAudioBuffer:
    """Fixed-duration ring buffer keeping recent audio for single-breath wake commands."""

    def __init__(self, max_duration_sec: float = 2.5, sample_rate: int = SAMPLE_RATE) -> None:
        self.sample_rate = int(sample_rate)
        self.max_samples = max(1, int(round(max_duration_sec * self.sample_rate)))
        self._chunks: deque[np.ndarray] = deque()
        self._total_samples = 0

    def append(self, chunk: np.ndarray) -> None:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        self._chunks.append(arr.copy())
        self._total_samples += arr.size
        while self._total_samples > self.max_samples and self._chunks:
            excess = self._total_samples - self.max_samples
            head = self._chunks[0]
            if head.size <= excess:
                self._chunks.popleft()
                self._total_samples -= head.size
            else:
                self._chunks[0] = head[excess:]
                self._total_samples -= excess

    def snapshot(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(list(self._chunks)).astype(np.float32, copy=True)

    def clear(self) -> None:
        self._chunks.clear()
        self._total_samples = 0


def _import_sounddevice():
    try:
        import sounddevice as sd
    except Exception as exc:
        raise MicrophoneError(
            "sounddevice could not be loaded. Install Phase 2 audio packages in ~/Desktop/JARVIS/.venv."
        ) from exc
    return sd


def _format_mic_error(exc: Exception) -> str:
    return (
        f"Microphone capture failed: {exc}. "
        "On macOS, grant Microphone access in System Settings -> Privacy & Security -> Microphone "
        "for Terminal / VS Code / Antigravity, then retry."
    )


class MicrophoneListener:
    """100% local microphone capture with graceful error handling and VAD framing."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        frame_samples: int = FRAME_SAMPLES,
        device: int | str | None = None,
        vad: EnergyVAD | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.frame_samples = int(frame_samples)
        self.device = device
        self.vad = vad if vad is not None else EnergyVAD()

    def list_input_devices(self) -> list[dict[str, object]]:
        sd = _import_sounddevice()
        devices = sd.query_devices()
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else None
        results: list[dict[str, object]] = []
        for idx, info in enumerate(devices):
            if info.get("max_input_channels", 0) > 0:
                results.append(
                    {
                        "index": idx,
                        "name": str(info.get("name", "unknown")),
                        "channels": int(info.get("max_input_channels", 0)),
                        "default_samplerate": float(info.get("default_samplerate", 0.0)),
                        "is_default": idx == default_in,
                    }
                )
        return results

    def check_microphone_access(self, duration_sec: float = 0.5) -> dict[str, object]:
        """Open a real microphone stream and sample brief audio to verify hardware & permission."""
        sd = _import_sounddevice()
        inputs = self.list_input_devices()
        if not inputs:
            return {
                "ok": False,
                "device_name": None,
                "frames": 0,
                "rms": 0.0,
                "peak": 0.0,
                "error": "No microphone input devices detected.",
            }

        default_device = next((d for d in inputs if d["is_default"]), inputs[0])
        collected: list[np.ndarray] = []

        def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            if frames > 0:
                collected.append(indata[:, 0].astype(np.float32, copy=True))

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                blocksize=self.frame_samples,
                device=self.device,
                callback=_callback,
            ):
                time.sleep(max(0.1, float(duration_sec)))
        except Exception as exc:
            return {
                "ok": False,
                "device_name": default_device["name"],
                "frames": 0,
                "rms": 0.0,
                "peak": 0.0,
                "error": _format_mic_error(exc),
            }

        if not collected:
            return {
                "ok": False,
                "device_name": default_device["name"],
                "frames": 0,
                "rms": 0.0,
                "peak": 0.0,
                "error": _format_mic_error(RuntimeError("stream returned 0 audio frames")),
            }

        samples = np.concatenate(collected)
        rms = EnergyVAD.compute_rms(samples)
        peak = float(np.max(np.abs(samples)))
        return {
            "ok": True,
            "device_name": default_device["name"],
            "frames": int(samples.size),
            "duration_sec": round(samples.size / self.sample_rate, 3),
            "rms": round(rms, 6),
            "peak": round(peak, 6),
            "error": None,
        }

    def stream_frames(
        self,
        stop_event: threading.Event,
        gate: AudioInputGate | None = None,
    ) -> Iterator[tuple[np.ndarray, float, bool]]:
        """Yield (frame_float32, rms, is_speech) from the microphone until stop_event is set."""
        sd = _import_sounddevice()
        frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
        stream_errors: list[str] = []

        def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            if status:
                stream_errors.append(str(status))
            if frames <= 0 or stop_event.is_set():
                return
            if gate is not None and gate.is_blocked():
                return
            mono = indata[:, 0].astype(np.float32, copy=True)
            try:
                frame_queue.put_nowait(mono)
            except queue.Full:
                # Drop oldest frame rather than growing unbounded RAM.
                try:
                    frame_queue.get_nowait()
                    frame_queue.put_nowait(mono)
                except queue.Empty:
                    pass

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                blocksize=self.frame_samples,
                device=self.device,
                callback=_callback,
            ):
                while not stop_event.is_set():
                    try:
                        frame = frame_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if gate is not None and gate.is_blocked():
                        continue
                    is_speech, rms = self.vad.is_speech(frame)
                    yield frame, rms, is_speech
        except Exception as exc:
            raise MicrophoneError(_format_mic_error(exc)) from exc
        finally:
            if stream_errors:
                logger.debug("Audio stream warnings (%d): %s", len(stream_errors), stream_errors[0])

    def capture_utterance_from_frames(
        self,
        frame_iter: Iterator[tuple[np.ndarray, float, bool]],
        *,
        timeout_sec: float = 8.0,
        silence_duration_sec: float = 0.75,
        max_utterance_sec: float = 12.0,
        min_speech_frames: int = 2,
        stop_event: threading.Event | None = None,
        pre_roll: np.ndarray | None = None,
    ) -> CapturedAudio:
        """Collect a single spoken utterance bounded by VAD silence, timeout, or cancellation."""
        frame_sec = self.frame_samples / float(self.sample_rate)
        min_frames = max(1, int(min_speech_frames))
        pending_frames: list[np.ndarray] = []
        speech_frame_count = 0
        recorded: list[np.ndarray] = []
        elapsed_wait = 0.0
        elapsed_record = 0.0
        silence_accum = 0.0
        peak_rms = 0.0
        speech_detected = False
        timed_out = False
        cancelled = False

        for frame, rms, is_speech in frame_iter:
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break

            arr = np.asarray(frame, dtype=np.float32).reshape(-1)
            if not speech_detected:
                elapsed_wait += frame_sec
                if is_speech:
                    pending_frames.append(arr.copy())
                    speech_frame_count += 1
                    peak_rms = max(peak_rms, float(rms))
                    if speech_frame_count >= min_frames:
                        speech_detected = True
                        recorded.extend(pending_frames)
                        pending_frames.clear()
                        elapsed_record = len(recorded) * frame_sec
                        silence_accum = 0.0
                else:
                    pending_frames.clear()
                    speech_frame_count = 0
                    peak_rms = 0.0
                    if elapsed_wait >= timeout_sec:
                        timed_out = True
                        break
            else:
                recorded.append(arr.copy())
                elapsed_record += frame_sec
                peak_rms = max(peak_rms, float(rms))
                active_speech = bool(is_speech) and (
                    peak_rms < 0.015 or float(rms) >= max(self.vad.min_rms, peak_rms * 0.22)
                )
                if active_speech:
                    silence_accum = 0.0
                else:
                    silence_accum += frame_sec
                    if silence_accum >= silence_duration_sec:
                        break
                if elapsed_record >= max_utterance_sec:
                    break

        if stop_event is not None and stop_event.is_set():
            cancelled = True

        parts: list[np.ndarray] = []
        if pre_roll is not None and pre_roll.size > 0 and speech_detected:
            parts.append(np.asarray(pre_roll, dtype=np.float32).reshape(-1))
        parts.extend(recorded)

        if parts:
            samples = np.concatenate(parts).astype(np.float32, copy=False)
        else:
            samples = np.zeros(0, dtype=np.float32)

        return CapturedAudio(
            samples=samples,
            sample_rate=self.sample_rate,
            duration_sec=round(samples.size / float(self.sample_rate), 3),
            timed_out=timed_out and not speech_detected and not cancelled,
            cancelled=cancelled,
            speech_detected=speech_detected,
        )

    def capture_utterance(
        self,
        *,
        timeout_sec: float = 8.0,
        silence_duration_sec: float = 1.2,
        max_utterance_sec: float = 20.0,
        stop_event: threading.Event | None = None,
        gate: AudioInputGate | None = None,
        pre_roll: np.ndarray | None = None,
    ) -> CapturedAudio:
        """Capture one spoken utterance from the live microphone."""
        local_stop = stop_event if stop_event is not None else threading.Event()
        frames = self.stream_frames(local_stop, gate=gate)
        return self.capture_utterance_from_frames(
            frames,
            timeout_sec=timeout_sec,
            silence_duration_sec=silence_duration_sec,
            max_utterance_sec=max_utterance_sec,
            stop_event=local_stop,
            pre_roll=pre_roll,
        )
