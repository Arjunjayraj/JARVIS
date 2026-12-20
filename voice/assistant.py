"""Siri/Alexa-style voice interaction loop (wake -> chime/'Yes?' -> STT -> TTS -> follow-up)."""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterator

import numpy as np
import psutil

from config.settings import Settings
from security.audit import audit_event
from voice.listener import (
    AudioInputGate,
    CapturedAudio,
    EnergyVAD,
    MicrophoneListener,
    RollingAudioBuffer,
)
from voice.stt import BaseSpeechToText, strip_wake_word_prefix
from voice.tts import BaseTextToSpeech
from voice.wake_word import (
    BaseWakeWordDetector,
    WakeWordDetection,
    normalize_wake_phrases,
)

logger = logging.getLogger("jarvis.voice.assistant")

WAKE_ONLY_PROMPT = "Yes? How can I help?"
GOODBYE_REPLY = "You're welcome. Call me anytime."

_EXIT_PHRASES = (
    "stop listening",
    "never mind",
    "that's all",
    "thats all",
    "goodbye",
    "good bye",
    "bye",
    "cancel",
    "thank you",
    "thanks",
)


@dataclass(frozen=True)
class VoiceTurn:
    """One completed user-to-JARVIS spoken exchange."""

    wake_keyword: str | None
    user_text: str
    assistant_text: str
    is_followup: bool
    stt_ms: float
    tts_ms: float


def _format_local_time(now: datetime) -> str:
    hour_12 = now.hour % 12 or 12
    am_pm = "AM" if now.hour < 12 else "PM"
    return f"It's {hour_12}:{now.minute:02d} {am_pm}."


def _format_local_date(now: datetime) -> str:
    return f"Today is {now.strftime('%A, %B')} {now.day}, {now.year}."


class LocalVoiceResponder:
    """Built-in offline Siri/Alexa-style responder until Phase 4 AI Brain connects."""

    def is_exit_phrase(self, text: str) -> bool:
        normalized = re.sub(r"[^a-z0-9' ]+", " ", text.lower())
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if not normalized:
            return False
        for phrase in _EXIT_PHRASES:
            if normalized == phrase or normalized.startswith(phrase + " ") or normalized.endswith(" " + phrase):
                return True
        return False

    def reply(self, user_text: str, *, now: datetime | None = None) -> str:
        cleaned = user_text.strip()
        lower = re.sub(r"[^a-z0-9' ]+", " ", cleaned.lower())
        lower = re.sub(r"\s+", " ", lower).strip()
        current = now if now is not None else datetime.now()

        if not lower:
            return WAKE_ONLY_PROMPT

        if self.is_exit_phrase(lower):
            return GOODBYE_REPLY

        if any(p in lower for p in ("who are you", "what are you", "your name")):
            return "I am Jarvis, your local voice assistant. My voice interface is online."

        if any(p in lower for p in ("what can you do", "help")):
            return (
                "Right now I can tell the time, the date, and your Mac's system status, "
                "all offline. Full AI answers will arrive in Phase 4."
            )

        if "how are you" in lower:
            return "Running smoothly and ready to help. What do you need?"

        if re.search(r"\b(hello|hi|hey|good morning|good afternoon|good evening)\b", lower) and len(lower.split()) <= 4:
            return "Hello! How can I help you?"

        if "time" in lower:
            return _format_local_time(current)

        if "date" in lower or "what day" in lower or "day is it" in lower:
            return _format_local_date(current)

        if any(k in lower for k in ("battery", "memory", "ram", "cpu", "system status", "status")):
            mem = psutil.virtual_memory()
            parts = [f"Memory is at {mem.percent:.0f} percent with {mem.available / (1024**3):.1f} gigabytes free."]
            cpu = psutil.cpu_percent(interval=None)
            parts.append(f"CPU load is {cpu:.0f} percent.")
            battery = psutil.sensors_battery()
            if battery is not None:
                state = "charging" if battery.power_plugged else "on battery"
                parts.append(f"Battery is at {battery.percent:.0f} percent and {state}.")
            return " ".join(parts)

        return (
            f"I heard you say: {cleaned}. "
            "My voice system is online, and full AI answers will arrive in Phase 4."
        )


class VoiceAssistantLoop:
    """Full local Siri/Alexa-style assistant loop with echo gating and follow-up window."""

    def __init__(
        self,
        settings: Settings,
        detector: BaseWakeWordDetector,
        stt: BaseSpeechToText,
        tts: BaseTextToSpeech,
        *,
        listener: MicrophoneListener | None = None,
        gate: AudioInputGate | None = None,
        responder: Callable[[str], str] | None = None,
        wake_phrases: list[str] | None = None,
    ) -> None:
        self.settings = settings
        self.detector = detector
        self.stt = stt
        self.tts = tts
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
        self._local_responder = LocalVoiceResponder()
        self.responder = responder if responder is not None else self._local_responder.reply
        self.wake_phrases = (
            wake_phrases
            if wake_phrases is not None
            else normalize_wake_phrases(settings.wake_word)
        )
        self.pre_roll = RollingAudioBuffer(
            max_duration_sec=settings.pre_roll_sec,
            sample_rate=self.listener.sample_rate,
        )

    def _process_command(
        self,
        captured: CapturedAudio,
        *,
        wake_keyword: str | None,
        is_followup: bool,
        on_turn: Callable[[VoiceTurn], None] | None,
    ) -> tuple[VoiceTurn | None, bool]:
        if not captured.speech_detected or captured.samples.size == 0:
            return None, False

        stt_res = self.stt.transcribe(captured.samples, sample_rate=captured.sample_rate)
        command_text = (
            strip_wake_word_prefix(stt_res.text, self.wake_phrases)
            if wake_keyword is not None
            else stt_res.text.strip()
        )
        if not command_text:
            return None, False

        reply_text = self.responder(command_text)
        tts_res = self.tts.speak(reply_text, gate=self.gate)
        turn = VoiceTurn(
            wake_keyword=wake_keyword,
            user_text=command_text,
            assistant_text=reply_text,
            is_followup=is_followup,
            stt_ms=stt_res.inference_ms,
            tts_ms=tts_res.inference_ms,
        )
        if on_turn is not None:
            on_turn(turn)
        return turn, self._local_responder.is_exit_phrase(command_text)

    def handle_utterance(
        self,
        captured: CapturedAudio,
        *,
        wake_keyword: str | None,
        is_followup: bool,
        on_turn: Callable[[VoiceTurn], None] | None = None,
    ) -> tuple[VoiceTurn | None, bool]:
        """Transcribe a captured utterance, compute a reply, and speak it aloud."""
        return self._process_command(
            captured,
            wake_keyword=wake_keyword,
            is_followup=is_followup,
            on_turn=on_turn,
        )

    def run_on_frames(
        self,
        frame_iter: Iterator[tuple[np.ndarray, float, bool]],
        *,
        on_wake_detected: Callable[[WakeWordDetection], None] | None = None,
        on_turn: Callable[[VoiceTurn], None] | None = None,
        stop_event: threading.Event | None = None,
        max_turns: int | None = None,
        enable_followup: bool = True,
    ) -> list[VoiceTurn]:
        """Run the Siri/Alexa voice loop over a frame iterator."""
        turns: list[VoiceTurn] = []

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

            if self.settings.wake_chime_enabled:
                self.tts.play_chime("wake", gate=self.gate)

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

            turn, ended = self._process_command(
                captured,
                wake_keyword=detection.keyword,
                is_followup=False,
                on_turn=on_turn,
            )

            # Siri/Alexa wake-only prompt: user paused right after "Hey Jarvis"
            if turn is None and (stop_event is None or not stop_event.is_set()):
                self.tts.speak(WAKE_ONLY_PROMPT, gate=self.gate)
                followup_cap = self.listener.capture_utterance_from_frames(
                    frame_iter,
                    timeout_sec=float(self.settings.listen_timeout_sec),
                    silence_duration_sec=float(self.settings.vad_silence_sec),
                    stop_event=stop_event,
                )
                turn, ended = self._process_command(
                    followup_cap,
                    wake_keyword=detection.keyword,
                    is_followup=False,
                    on_turn=on_turn,
                )

            if turn is not None:
                turns.append(turn)

            if max_turns is not None and len(turns) >= max_turns:
                break

            # Alexa-style follow-up window without repeating wake word
            if (
                enable_followup
                and not ended
                and self.settings.followup_window_sec > 0
                and (stop_event is None or not stop_event.is_set())
            ):
                while stop_event is None or not stop_event.is_set():
                    if max_turns is not None and len(turns) >= max_turns:
                        break
                    fu_cap = self.listener.capture_utterance_from_frames(
                        frame_iter,
                        timeout_sec=float(self.settings.followup_window_sec),
                        silence_duration_sec=float(self.settings.vad_silence_sec),
                        stop_event=stop_event,
                    )
                    if not fu_cap.speech_detected or fu_cap.timed_out or fu_cap.cancelled:
                        break
                    fu_turn, fu_ended = self._process_command(
                        fu_cap,
                        wake_keyword=None,
                        is_followup=True,
                        on_turn=on_turn,
                    )
                    if fu_turn is None:
                        break
                    turns.append(fu_turn)
                    if fu_ended:
                        break

            self.pre_roll.clear()
            self.detector.reset()
            if max_turns is not None and len(turns) >= max_turns:
                break

        return turns

    def run_live(
        self,
        *,
        on_wake_detected: Callable[[WakeWordDetection], None] | None = None,
        on_turn: Callable[[VoiceTurn], None] | None = None,
        stop_event: threading.Event | None = None,
        max_turns: int | None = None,
        enable_followup: bool = True,
    ) -> list[VoiceTurn]:
        """Listen continuously to the local microphone and reply in voice."""
        local_stop = stop_event if stop_event is not None else threading.Event()
        frames = self.listener.stream_frames(local_stop, gate=self.gate)
        return self.run_on_frames(
            frames,
            on_wake_detected=on_wake_detected,
            on_turn=on_turn,
            stop_event=local_stop,
            max_turns=max_turns,
            enable_followup=enable_followup,
        )
