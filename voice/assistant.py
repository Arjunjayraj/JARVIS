"""Siri/Alexa-style voice interaction loop (wake -> chime/'Yes?' -> STT -> TTS -> follow-up)."""

from __future__ import annotations

import gc
import logging
import re
import threading
import time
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
from voice.stt import BaseSpeechToText, clean_whisper_transcript, strip_wake_word_prefix
from voice.tts import BaseTextToSpeech, ChimeKind, PiperSherpaTTS, SynthesizedSpeech, generate_chime, play_audio
from voice.wake_word import (
    BaseWakeWordDetector,
    WakeWordDetection,
    normalize_wake_phrases,
)

logger = logging.getLogger("jarvis.voice.assistant")

WAKE_ONLY_PROMPT = "Yes? How can I help?"
GOODBYE_REPLY = "You're welcome. Call me anytime."

_EXIT_PHRASES = (
    "shut down listening",
    "stop listening",
    "go to sleep",
    "never mind",
    "that's all",
    "thats all",
    "turn off",
    "standby",
    "goodbye",
    "good bye",
    "sleep",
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
        stt: BaseSpeechToText | None = None,
        tts: BaseTextToSpeech | None = None,
        *,
        stt_factory: Callable[[], BaseSpeechToText] | None = None,
        tts_factory: Callable[[], BaseTextToSpeech] | None = None,
        listener: MicrophoneListener | None = None,
        gate: AudioInputGate | None = None,
        responder: Callable[[str], str] | None = None,
        stream_responder: Callable[[str], Iterator[str]] | None = None,
        live_session_handler: Callable[..., object] | None = None,
        wake_phrases: list[str] | None = None,
    ) -> None:
        if stt is None and stt_factory is None:
            raise ValueError("Provide either stt or stt_factory.")
        if tts is None and tts_factory is None:
            raise ValueError("Provide either tts or tts_factory.")

        self.settings = settings
        self.detector = detector
        self._stt = stt
        self._tts = tts
        self._stt_factory = stt_factory
        self._tts_factory = tts_factory
        self._owns_stt = stt is None
        self._owns_tts = tts is None
        self._last_active_mono: float | None = None
        self._prewarm_lock = threading.Lock()
        self._prewarm_thread: threading.Thread | None = None
        self._wake_prompt_cache: SynthesizedSpeech | None = None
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
        self.stream_responder = stream_responder
        self.live_session_handler = live_session_handler
        self.wake_phrases = (
            wake_phrases
            if wake_phrases is not None
            else normalize_wake_phrases(settings.wake_word)
        )
        self.pre_roll = RollingAudioBuffer(
            max_duration_sec=settings.pre_roll_sec,
            sample_rate=self.listener.sample_rate,
        )

    @property
    def is_speech_loaded(self) -> bool:
        return self._stt is not None or self._tts is not None

    def _get_stt(self) -> BaseSpeechToText:
        with self._prewarm_lock:
            if self._stt is None:
                assert self._stt_factory is not None
                self._stt = self._stt_factory()
            return self._stt

    def _get_tts(self) -> BaseTextToSpeech:
        with self._prewarm_lock:
            if self._tts is None:
                assert self._tts_factory is not None
                self._tts = self._tts_factory()
            return self._tts

    def _start_prewarm(self) -> None:
        if self._stt is not None and self._tts is not None:
            return
        if self._prewarm_thread is not None and self._prewarm_thread.is_alive():
            return

        def _warm() -> None:
            try:
                self._get_tts()
            except Exception as exc:
                logger.debug("TTS prewarm failed: %s", exc)
            try:
                self._get_stt()
            except Exception as exc:
                logger.debug("STT prewarm failed: %s", exc)

        self._prewarm_thread = threading.Thread(
            target=_warm, name="jarvis-speech-prewarm", daemon=True
        )
        self._prewarm_thread.start()

    def _speak_wake_prompt(self) -> None:
        tts = self._get_tts()
        # Use cached PCM for instant 0ms "Yes?" prompt on real unpatched PiperSherpaTTS.
        is_unpatched_piper = (
            isinstance(tts, PiperSherpaTTS)
            and "speak" not in getattr(tts, "__dict__", {})
        )
        if is_unpatched_piper:
            if self._wake_prompt_cache is None:
                self._wake_prompt_cache = tts.synthesize(WAKE_ONLY_PROMPT)
            cached = self._wake_prompt_cache
            if cached.samples.size > 0:
                play_audio(cached.samples, cached.sample_rate, gate=self.gate)
                return
        tts.speak(WAKE_ONLY_PROMPT, gate=self.gate)

    @property
    def stt(self) -> BaseSpeechToText:
        return self._get_stt()

    @property
    def tts(self) -> BaseTextToSpeech:
        return self._get_tts()

    def _play_chime_fast(self, kind: ChimeKind) -> None:
        if self._tts is not None:
            self._tts.play_chime(kind, gate=self.gate)
        else:
            cd = 0.15 if kind == "wake" else None
            play_audio(
                generate_chime(kind, sample_rate=22050),
                22050,
                gate=self.gate,
                cooldown_sec=cd,
            )

    def unload_speech_models(self) -> bool:
        """Unload lazily created STT/TTS models to free RAM during standby."""
        unloaded = False
        with self._prewarm_lock:
            if self._owns_stt and self._stt is not None:
                self._stt = None
                unloaded = True
            if self._owns_tts and self._tts is not None:
                self._tts = None
                unloaded = True
        if unloaded:
            gc.collect()
            logger.info("Unloaded STT/TTS models for low-power standby.")
            audit_event(action="voice_models_unloaded", actor="voice", status="ok", details={})
        return unloaded

    def _process_command(
        self,
        captured: CapturedAudio,
        *,
        wake_keyword: str | None,
        is_followup: bool,
        on_turn: Callable[[VoiceTurn], None] | None,
        on_state_change: Callable[[str, str | None, str | None], None] | None = None,
    ) -> tuple[VoiceTurn | None, bool]:
        if not captured.speech_detected or captured.samples.size == 0:
            return None, False

        stt_res = self._get_stt().transcribe(captured.samples, sample_rate=captured.sample_rate)
        command_text = (
            strip_wake_word_prefix(stt_res.text, self.wake_phrases)
            if wake_keyword is not None
            else stt_res.text.strip()
        )
        command_text = clean_whisper_transcript(command_text)
        if not command_text:
            return None, False

        if on_state_change is not None:
            on_state_change("thinking", command_text, None)

        if self.stream_responder is not None:
            def _notify_speaking(partial_text: str) -> None:
                if on_state_change is not None:
                    on_state_change("speaking", command_text, partial_text)

            reply_text, tts_res = self._get_tts().speak_stream(
                self.stream_responder(command_text),
                gate=self.gate,
                on_chunk_start=_notify_speaking,
            )
            if not reply_text:
                return None, False
        else:
            reply_text = self.responder(command_text)
            if on_state_change is not None:
                on_state_change("speaking", command_text, reply_text)
            tts_res = self._get_tts().speak(reply_text, gate=self.gate)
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
        on_state_change: Callable[[str, str | None, str | None], None] | None = None,
        on_turn: Callable[[VoiceTurn], None] | None = None,
        on_sleep: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
        max_turns: int | None = None,
        enable_followup: bool = True,
    ) -> list[VoiceTurn]:
        """Run the Siri/Alexa voice loop over a frame iterator with auto-sleep."""
        turns: list[VoiceTurn] = []

        for frame, _rms, _is_speech in frame_iter:
            if stop_event is not None and stop_event.is_set():
                break

            # Automatically unload lazily-created STT/TTS after idle standby timeout.
            if (
                self._last_active_mono is not None
                and (self._owns_stt or self._owns_tts)
                and self.is_speech_loaded
                and (time.monotonic() - self._last_active_mono) >= float(self.settings.idle_unload_sec)
            ):
                self.unload_speech_models()
                self._last_active_mono = None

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

            if self.live_session_handler is not None:
                if self.settings.wake_chime_enabled:
                    # Play wake chime asynchronously so Gemini Live connects in parallel.
                    threading.Thread(
                        target=self._play_chime_fast,
                        args=("wake",),
                        name="jarvis-wake-chime",
                        daemon=True,
                    ).start()
                pre_roll_audio = self.pre_roll.snapshot()
                self.pre_roll.clear()
                self.detector.reset()
                remaining_turns = (
                    None if max_turns is None else max(1, max_turns - len(turns))
                )
                live_res = self.live_session_handler(
                    frame_iter,
                    gate=self.gate,
                    pre_roll_audio=pre_roll_audio,
                    wake_keyword=detection.keyword,
                    on_state_change=on_state_change,
                    on_turn=on_turn,
                    stop_event=stop_event,
                    max_turns=remaining_turns,
                )
                if not getattr(live_res, "fallback_to_local", False):
                    live_turns = list(getattr(live_res, "turns", ()))
                    turns.extend(live_turns)
                    sleep_reason = str(getattr(live_res, "sleep_reason", "followup_timeout"))
                    if stop_event is None or not stop_event.is_set():
                        if self.settings.wake_chime_enabled:
                            self._play_chime_fast("done")
                        audit_event(
                            action="voice_standby_entered",
                            actor="voice",
                            status="ok",
                            details={"reason": sleep_reason, "mode": "live"},
                        )
                        if on_sleep is not None:
                            on_sleep(sleep_reason)
                    self.pre_roll.clear()
                    self.detector.reset()
                    if max_turns is not None and len(turns) >= max_turns:
                        break
                    continue
                logger.info("Live voice session unavailable; falling back to local voice pipeline.")
            elif self.settings.wake_chime_enabled:
                self._play_chime_fast("wake")

            # Pre-warm STT/TTS in the background while the user speaks or pauses.
            self._start_prewarm()

            pre_roll_audio = self.pre_roll.snapshot()
            initial_timeout = min(
                float(self.settings.listen_timeout_sec),
                float(self.settings.wake_command_wait_sec),
            )
            captured = self.listener.capture_utterance_from_frames(
                frame_iter,
                timeout_sec=initial_timeout,
                silence_duration_sec=float(self.settings.vad_silence_sec),
                stop_event=stop_event,
                pre_roll=pre_roll_audio,
            )
            self.pre_roll.clear()
            self.detector.reset()

            turn, ended = (None, False)
            if captured.speech_detected:
                turn, ended = self._process_command(
                    captured,
                    wake_keyword=detection.keyword,
                    is_followup=False,
                    on_turn=on_turn,
                    on_state_change=on_state_change,
                )

            # Siri/Alexa wake-only prompt: user paused right after "Hey Jarvis"
            if turn is None and (stop_event is None or not stop_event.is_set()):
                if on_state_change is not None:
                    on_state_change("speaking", None, WAKE_ONLY_PROMPT)
                self._speak_wake_prompt()
                if on_state_change is not None:
                    on_state_change("listening", None, None)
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
                    on_state_change=on_state_change,
                )

            sleep_reason = "no_response" if turn is None else ("user_exit" if ended else "followup_timeout")
            if turn is not None:
                turns.append(turn)

            # Alexa-style follow-up window without repeating wake word
            if (
                turn is not None
                and enable_followup
                and not ended
                and self.settings.followup_window_sec > 0
                and (max_turns is None or len(turns) < max_turns)
                and (stop_event is None or not stop_event.is_set())
            ):
                empty_noise_count = 0
                max_empty_noise = 2
                while stop_event is None or not stop_event.is_set():
                    if max_turns is not None and len(turns) >= max_turns:
                        break
                    if on_state_change is not None:
                        on_state_change("listening", None, None)
                    fu_cap = self.listener.capture_utterance_from_frames(
                        frame_iter,
                        timeout_sec=float(self.settings.followup_window_sec),
                        silence_duration_sec=float(self.settings.vad_silence_sec),
                        stop_event=stop_event,
                    )
                    if not fu_cap.speech_detected or fu_cap.timed_out or fu_cap.cancelled:
                        sleep_reason = "followup_timeout"
                        break
                    fu_turn, fu_ended = self._process_command(
                        fu_cap,
                        wake_keyword=None,
                        is_followup=True,
                        on_turn=on_turn,
                        on_state_change=on_state_change,
                    )
                    if fu_turn is None:
                        empty_noise_count += 1
                        if empty_noise_count >= max_empty_noise:
                            sleep_reason = "no_response"
                            break
                        continue
                    empty_noise_count = 0
                    turns.append(fu_turn)
                    if fu_ended:
                        sleep_reason = "user_exit"
                        break

            # Automatically return to low-power standby when session ends or gets no response.
            if stop_event is None or not stop_event.is_set():
                if self.settings.wake_chime_enabled:
                    self._play_chime_fast("done")
                audit_event(
                    action="voice_standby_entered",
                    actor="voice",
                    status="ok",
                    details={"reason": sleep_reason},
                )
                if on_sleep is not None:
                    on_sleep(sleep_reason)
                self._last_active_mono = time.monotonic()
                if self.settings.idle_unload_sec == 0:
                    self.unload_speech_models()
                    self._last_active_mono = None

            self.pre_roll.clear()
            self.detector.reset()
            if max_turns is not None and len(turns) >= max_turns:
                break

        return turns

    def run_live(
        self,
        *,
        on_wake_detected: Callable[[WakeWordDetection], None] | None = None,
        on_state_change: Callable[[str, str | None, str | None], None] | None = None,
        on_turn: Callable[[VoiceTurn], None] | None = None,
        on_sleep: Callable[[str], None] | None = None,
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
            on_state_change=on_state_change,
            on_turn=on_turn,
            on_sleep=on_sleep,
            stop_event=local_stop,
            max_turns=max_turns,
            enable_followup=enable_followup,
        )
