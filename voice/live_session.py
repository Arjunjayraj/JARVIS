"""Real-time Gemini Live Audio bidirectional voice session (Nexus AI-style)."""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from automation.macos import MacOSController
from config.settings import PROJECT_ROOT, Settings
from memory.store import MemoryStore
from security.audit import audit_event, redact_text
from security.privacy import is_sensitive_text
from ui.hud import DEFAULT_HUD_SUPPORT_DIR, HUDController
from voice.assistant import LocalVoiceResponder, VoiceTurn
from voice.listener import AudioInputGate, SAMPLE_RATE
from voice.live_tools import (
    LiveToolExecutor,
    build_live_function_declarations,
    build_live_system_instruction,
)
from voice.tts import _play_samples

logger = logging.getLogger("jarvis.voice.live_session")

LIVE_OUTPUT_RATE_HZ = 24000
MAC_PLAYBACK_RATE_HZ = 48000
_PREBUFFER_SAMPLES_48K = int(MAC_PLAYBACK_RATE_HZ * 0.12)  # 120 ms jitter buffer
_CLANG_PATH = Path("/usr/bin/clang")
_PCM_PLAYER_CACHE_LOCK = threading.Lock()
_PCM_PLAYER_CACHE: dict[tuple[Path, Path], Path | None] = {}


def ensure_pcm_player_binary(
    support_dir: Path = DEFAULT_HUD_SUPPORT_DIR,
    project_root: Path = PROJECT_ROOT,
) -> Path | None:
    """Compile the tiny native CoreAudio streaming stdin player once if missing/outdated."""
    if sys.platform != "darwin":
        return None
    root = Path(project_root).expanduser()
    target_dir = Path(support_dir).expanduser()
    src = root / "voice" / "jarvis_pcm_player.c"
    dst = target_dir / "JarvisPCMPlayer"
    cache_key = (target_dir.resolve(), root.resolve())

    with _PCM_PLAYER_CACHE_LOCK:
        cached = _PCM_PLAYER_CACHE.get(cache_key)
        if cached is not None and cached.is_file():
            if not src.is_file() or cached.stat().st_mtime >= src.stat().st_mtime:
                return cached
        if not src.is_file() or not _CLANG_PATH.is_file():
            _PCM_PLAYER_CACHE[cache_key] = None
            return None

        target_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(target_dir, 0o700)
        needs_build = not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime
        if needs_build:
            proc = subprocess.run(
                [
                    str(_CLANG_PATH),
                    "-O2",
                    str(src),
                    "-o",
                    str(dst),
                    "-framework",
                    "AudioToolbox",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0 or not dst.is_file():
                logger.warning(
                    "Failed to compile JarvisPCMPlayer: %s",
                    (proc.stderr or proc.stdout).strip(),
                )
                _PCM_PLAYER_CACHE[cache_key] = None
                return None
            os.chmod(dst, 0o755)
        _PCM_PLAYER_CACHE[cache_key] = dst
        return dst


def upsample_24k_to_48k_float32(pcm16_bytes: bytes) -> np.ndarray:
    """Convert mono int16 24 kHz PCM bytes into clean DC-removed 48 kHz float32."""
    if not pcm16_bytes:
        return np.zeros(0, dtype=np.float32)
    usable = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    pcm16 = np.frombuffer(pcm16_bytes[:usable], dtype="<i2").astype(np.float32)
    arr = pcm16 / 32768.0
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    arr = arr - float(np.mean(arr))
    arr = np.clip(arr, -0.95, 0.95).astype(np.float32, copy=False)

    # Exact 2x linear upsampling (24 kHz -> 48 kHz) matches macOS CoreAudio hardware rate.
    out = np.empty(arr.size * 2, dtype=np.float32)
    out[0::2] = arr
    if arr.size > 1:
        out[1:-1:2] = 0.5 * (arr[:-1] + arr[1:])
        out[-1] = arr[-1]
    else:
        out[1] = arr[0]
    return np.ascontiguousarray(out, dtype=np.float32)


def _pcm16_bytes_from_float32(frame: np.ndarray) -> bytes:
    arr = np.asarray(frame, dtype=np.float32).reshape(-1)
    pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    return pcm16.tobytes()


class MicAutoGain:
    """High-pass filter + adaptive gain controller for quiet laptop mics without boosting silence."""

    _HP_ALPHA = 0.961  # ~100 Hz 1-pole high-pass at 16 kHz (removes fan rumble & desk thumps)

    def __init__(
        self,
        *,
        target_rms: float = 0.14,
        min_gain: float = 1.0,
        max_gain: float = 5.0,
        initial_gain: float = 2.2,
        noise_gate_rms: float = 0.004,
        attack: float = 0.35,
        release: float = 0.25,
    ) -> None:
        self.target_rms = float(target_rms)
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)
        self.noise_gate_rms = float(noise_gate_rms)
        self.attack = float(attack)
        self.release = float(release)
        self._gain = max(self.min_gain, min(self.max_gain, float(initial_gain)))
        self._hp_prev_in = 0.0
        self._hp_prev_out = 0.0

    @property
    def current_gain(self) -> float:
        return self._gain

    def process(self, frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr
        # 1-pole high-pass filter removes DC offset, fan rumble, and low-frequency hum.
        centered = arr - float(np.mean(arr))
        alpha_hp = self._HP_ALPHA
        prev_in = self._hp_prev_in
        prev_out = self._hp_prev_out
        filtered = np.empty_like(centered)
        for idx in range(centered.size):
            x = float(centered[idx])
            y = alpha_hp * (prev_out + x - prev_in)
            filtered[idx] = y
            prev_in = x
            prev_out = y
        self._hp_prev_in = prev_in
        self._hp_prev_out = prev_out

        rms = float(np.sqrt(np.mean(np.square(filtered))))
        if rms >= self.noise_gate_rms:
            desired = self.target_rms / max(rms, 1e-6)
            desired = max(self.min_gain, min(self.max_gain, desired))
            alpha = self.attack if desired < self._gain else self.release
            self._gain = (1.0 - alpha) * self._gain + alpha * desired
        # Soft tanh limiter prevents digital clipping on sudden loud peaks.
        boosted = filtered * self._gain
        limited = 0.95 * np.tanh(boosted / 0.95)
        return np.ascontiguousarray(limited, dtype=np.float32)


class LiveAudioPlayer:
    """Real-time Gemini Live 24 kHz PCM player via JarvisHUD AVAudioEngine (afplay fallback)."""

    def __init__(
        self,
        gate: AudioInputGate | None = None,
        *,
        hud: HUDController | None = None,
        stream_factory: Callable[[], Any] | None = None,
        fallback_player: Callable[[np.ndarray, int], None] | None = None,
        player_fn: Callable[[np.ndarray, int], None] | None = None,
        pcm_binary: Path | None = None,
        popen_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.gate = gate
        self.hud = hud
        self._stream_factory = stream_factory
        self._custom_player_fn = (
            player_fn if player_fn is not None else fallback_player
        )
        self._player_fn = (
            self._custom_player_fn if self._custom_player_fn is not None else _play_samples
        )
        self._explicit_pcm_binary = pcm_binary
        self._popen_factory = popen_factory
        self._lock = threading.Lock()
        self._chunks: list[bytes] = []
        self._turn_seq = 0
        self._use_hud_stream = False
        self._hud_stream_failed = False
        self._speaking = False
        self._interrupted = False
        self._closed = False

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def enqueue(self, pcm16_24k_bytes: bytes) -> None:
        if not pcm16_24k_bytes or self._closed:
            return
        send_to_hud = False
        with self._lock:
            if not self._speaking:
                self._speaking = True
                self._interrupted = False
                self._hud_stream_failed = False
                self._turn_seq += 1
                self._use_hud_stream = (
                    self._custom_player_fn is None
                    and self.hud is not None
                    and self.hud.enabled
                )
                if self.gate is not None:
                    self.gate.begin_speaking()
            if self._interrupted:
                return
            self._chunks.append(pcm16_24k_bytes)
            if self._use_hud_stream and not self._hud_stream_failed:
                send_to_hud = True

        if send_to_hud and self.hud is not None:
            ok = self.hud.stream_audio_chunk(pcm16_24k_bytes)
            if not ok:
                with self._lock:
                    self._hud_stream_failed = True

    def flush_if_ready(self, *, min_bytes: int = 24_000) -> bool:
        """No-op: AVAudioEngine streams chunks immediately; fallback plays one gapless WAV."""
        return False

    def interrupt(self) -> None:
        stop_hud = False
        with self._lock:
            self._interrupted = True
            self._chunks.clear()
            if self._use_hud_stream:
                stop_hud = True
            if self._speaking:
                self._speaking = False
                if self.gate is not None:
                    self.gate.end_speaking()
        if stop_hud and self.hud is not None:
            self.hud.stop_audio()

    def finish_turn(self, timeout_sec: float = 30.0) -> None:
        with self._lock:
            if not self._speaking:
                return
            chunks = self._chunks
            self._chunks = []
            interrupted = self._interrupted
            use_hud = self._use_hud_stream
            hud_failed = self._hud_stream_failed
            turn_id = f"turn-{self._turn_seq}"

        try:
            if not interrupted and chunks:
                raw_bytes = b"".join(chunks)
                usable = len(raw_bytes) - (len(raw_bytes) % 2)
                if usable > 0:
                    arr24 = np.frombuffer(raw_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
                    duration_sec = arr24.size / float(LIVE_OUTPUT_RATE_HZ)
                    rms = float(np.sqrt(np.mean(np.square(arr24)))) if arr24.size else 0.0

                    if use_hud and not hud_failed and self.hud is not None:
                        if self.hud.finish_audio_turn(turn_id, timeout_sec=timeout_sec):
                            logger.info(
                                "Live audio streamed (hud-avengine) duration=%.2fs bytes=%d rms=%.4f",
                                duration_sec,
                                usable,
                                rms,
                            )
                            return
                        logger.warning(
                            "HUD AVAudioEngine playback failed; falling back to afplay."
                        )

                    try:
                        self._player_fn(arr24, LIVE_OUTPUT_RATE_HZ)
                        logger.info(
                            "Live audio played (afplay) duration=%.2fs bytes=%d rms=%.4f",
                            duration_sec,
                            usable,
                            rms,
                        )
                    except Exception as exc:
                        logger.warning("Live audio playback failed: %s", exc)
        finally:
            with self._lock:
                self._speaking = False
                self._interrupted = False
                self._use_hud_stream = False
                self._hud_stream_failed = False
                self._chunks.clear()
                if self.gate is not None:
                    self.gate.end_speaking()

    def close(self) -> None:
        stop_hud = False
        with self._lock:
            self._closed = True
            self._interrupted = True
            self._chunks.clear()
            if self._use_hud_stream:
                stop_hud = True
            was_speaking = self._speaking
            self._speaking = False
            if was_speaking and self.gate is not None:
                self.gate.end_speaking()
        if stop_hud and self.hud is not None:
            self.hud.stop_audio()


@dataclass(frozen=True)
class LiveSessionResult:
    """Summary returned when a Gemini Live voice session finishes or falls back."""

    turns: list[VoiceTurn] = field(default_factory=list)
    sleep_reason: str = "followup_timeout"
    fallback_to_local: bool = False
    error: str | None = None


class GeminiLiveVoiceSession:
    """Runs a real-time bidirectional Gemini Live Audio session after local wake word."""

    def __init__(
        self,
        settings: Settings,
        *,
        api_key: str,
        memory: MemoryStore | None = None,
        automation: MacOSController | None = None,
        hud: HUDController | None = None,
        tool_executor: LiveToolExecutor | None = None,
        client_factory: Callable[[str], Any] | None = None,
        player_factory: Callable[[AudioInputGate | None], LiveAudioPlayer] | None = None,
    ) -> None:
        self.settings = settings
        self._api_key = api_key
        self.memory = memory
        self.automation = automation
        self.hud = hud
        self.tool_executor = (
            tool_executor
            if tool_executor is not None
            else LiveToolExecutor(
                settings,
                memory=memory,
                automation=automation,
                hud=hud,
            )
        )
        self._client_factory = client_factory
        self._player_factory = player_factory
        self._local_responder = LocalVoiceResponder()

    def _create_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(self._api_key)
        from google import genai

        return genai.Client(
            api_key=self._api_key,
            http_options={"api_version": "v1beta"},
        )

    def _create_player(self, gate: AudioInputGate | None) -> LiveAudioPlayer:
        if self._player_factory is not None:
            return self._player_factory(gate)
        return LiveAudioPlayer(gate=gate, hud=self.hud)

    def _build_config(self) -> Any:
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {
            "response_modalities": [types.Modality.AUDIO],
            "speech_config": types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.settings.live_voice,
                    )
                )
            ),
            "input_audio_transcription": types.AudioTranscriptionConfig(),
            "output_audio_transcription": types.AudioTranscriptionConfig(),
            "realtime_input_config": types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=False,
                    start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
                    end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                    prefix_padding_ms=150,
                    silence_duration_ms=250,
                )
            ),
            "tools": [types.Tool(function_declarations=build_live_function_declarations())],
            "system_instruction": build_live_system_instruction(
                self.settings, memory=self.memory
            ),
        }
        if self.settings.live_model.strip().lower().startswith("gemini-4"):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            )
        return types.LiveConnectConfig(**cfg_kwargs)

    def run_session(
        self,
        frame_iter: Iterator[tuple[np.ndarray, float, bool]],
        *,
        gate: AudioInputGate | None = None,
        pre_roll_audio: np.ndarray | None = None,
        wake_keyword: str | None = "jarvis",
        on_state_change: Callable[[str, str | None, str | None], None] | None = None,
        on_turn: Callable[[VoiceTurn], None] | None = None,
        stop_event: threading.Event | None = None,
        max_turns: int | None = None,
    ) -> LiveSessionResult:
        """Bridge local mic frames to Gemini Live Audio until exit, idle timeout, or error."""
        return asyncio.run(
            self._run_async(
                frame_iter,
                gate=gate,
                pre_roll_audio=pre_roll_audio,
                wake_keyword=wake_keyword,
                on_state_change=on_state_change,
                on_turn=on_turn,
                stop_event=stop_event,
                max_turns=max_turns,
            )
        )

    async def _run_async(
        self,
        frame_iter: Iterator[tuple[np.ndarray, float, bool]],
        *,
        gate: AudioInputGate | None,
        pre_roll_audio: np.ndarray | None,
        wake_keyword: str | None,
        on_state_change: Callable[[str, str | None, str | None], None] | None,
        on_turn: Callable[[VoiceTurn], None] | None,
        stop_event: threading.Event | None,
        max_turns: int | None,
    ) -> LiveSessionResult:
        from google.genai import types

        loop = asyncio.get_running_loop()
        mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=120)
        done_event = threading.Event()
        turns: list[VoiceTurn] = []
        sleep_reason = "followup_timeout"
        session_start = time.monotonic()
        last_activity_mono = session_start
        player = self._create_player(gate)
        auto_gain = MicAutoGain()

        def _enqueue_pcm(pcm_bytes: bytes) -> None:
            if not pcm_bytes:
                return
            if mic_queue.full():
                try:
                    mic_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                mic_queue.put_nowait(pcm_bytes)
            except asyncio.QueueFull:
                pass

        def _reader() -> None:
            nonlocal last_activity_mono
            min_rms = float(self.settings.vad_min_rms)
            for frame, rms, is_speech in frame_iter:
                if done_event.is_set() or (stop_event is not None and stop_event.is_set()):
                    break
                if gate is not None and gate.is_blocked():
                    continue
                if is_speech or float(rms) >= min_rms:
                    last_activity_mono = time.monotonic()
                boosted = auto_gain.process(frame)
                pcm_bytes = _pcm16_bytes_from_float32(boosted)
                loop.call_soon_threadsafe(_enqueue_pcm, pcm_bytes)

        reader_thread = threading.Thread(
            target=_reader, name="jarvis-live-mic-reader", daemon=True
        )
        reader_thread.start()

        try:
            client = self._create_client()
            config = self._build_config()
            async with client.aio.live.connect(
                model=self.settings.live_model, config=config
            ) as session:
                audit_event(
                    action="live_session_started",
                    actor="voice_live",
                    status="ok",
                    details={
                        "model": self.settings.live_model,
                        "voice": self.settings.live_voice,
                        "language_mode": self.settings.live_language_mode,
                    },
                )
                last_activity_mono = time.monotonic()
                if on_state_change is not None:
                    on_state_change("listening", None, None)

                # Forward recent voiced pre-roll so single-breath commands aren't clipped.
                if pre_roll_audio is not None and pre_roll_audio.size > 0:
                    pre_rms = float(np.sqrt(np.mean(np.square(pre_roll_audio.astype(np.float32)))))
                    if pre_rms >= float(self.settings.vad_min_rms):
                        boosted_pre = auto_gain.process(pre_roll_audio)
                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=_pcm16_bytes_from_float32(boosted_pre),
                                mime_type=f"audio/pcm;rate={SAMPLE_RATE}",
                            )
                        )

                current_user_parts: list[str] = []
                current_assistant_parts: list[str] = []
                awaiting_tool_reply = False
                turn_had_audio = False
                end_requested = False
                first_turn = True

                async def _sender() -> None:
                    nonlocal last_activity_mono
                    while not done_event.is_set():
                        if stop_event is not None and stop_event.is_set():
                            done_event.set()
                            break
                        try:
                            pcm_bytes = await asyncio.wait_for(mic_queue.get(), timeout=0.1)
                        except asyncio.TimeoutError:
                            continue
                        if done_event.is_set():
                            break
                        if gate is not None and gate.is_blocked():
                            continue
                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=pcm_bytes,
                                mime_type=f"audio/pcm;rate={SAMPLE_RATE}",
                            )
                        )

                async def _receiver() -> None:
                    nonlocal sleep_reason, last_activity_mono, end_requested, first_turn
                    nonlocal awaiting_tool_reply, turn_had_audio
                    while not done_event.is_set():
                        async for msg in session.receive():
                            if done_event.is_set():
                                break

                            tool_call = getattr(msg, "tool_call", None)
                            calls = getattr(tool_call, "function_calls", None) if tool_call else None
                            if calls:
                                awaiting_tool_reply = True
                                last_activity_mono = time.monotonic()
                                if on_state_change is not None:
                                    u_so_far = "".join(current_user_parts).strip() or None
                                    on_state_change("thinking", u_so_far, None)
                                function_responses: list[Any] = []
                                for fc in calls:
                                    tool_name = str(getattr(fc, "name", "") or "")
                                    tool_args = getattr(fc, "args", None)
                                    args_dict = dict(tool_args) if isinstance(tool_args, dict) else {}
                                    outcome = await asyncio.to_thread(
                                        self.tool_executor.execute, tool_name, args_dict
                                    )
                                    if outcome.should_end_session:
                                        end_requested = True
                                    function_responses.append(
                                        types.FunctionResponse(
                                            id=getattr(fc, "id", None),
                                            name=tool_name,
                                            response=outcome.response,
                                        )
                                    )
                                await session.send_tool_response(
                                    function_responses=function_responses
                                )

                            sc = getattr(msg, "server_content", None)
                            if sc is None:
                                continue

                            if getattr(sc, "interrupted", False):
                                player.interrupt()

                            in_tr = getattr(sc, "input_transcription", None)
                            if in_tr and getattr(in_tr, "text", None):
                                current_user_parts.append(str(in_tr.text))
                                last_activity_mono = time.monotonic()
                                if on_state_change is not None:
                                    on_state_change(
                                        "listening",
                                        "".join(current_user_parts).strip() or None,
                                        None,
                                    )

                            out_tr = getattr(sc, "output_transcription", None)
                            if out_tr and getattr(out_tr, "text", None):
                                awaiting_tool_reply = False
                                out_chunk = str(out_tr.text)
                                current_assistant_parts.append(out_chunk)
                                last_activity_mono = time.monotonic()
                                if any(p in out_chunk for p in (".", "!", "?", "\n")):
                                    flush_fn = getattr(player, "flush_if_ready", None)
                                    if callable(flush_fn):
                                        flush_fn(min_bytes=24_000)
                                if on_state_change is not None:
                                    on_state_change(
                                        "speaking",
                                        "".join(current_user_parts).strip() or None,
                                        "".join(current_assistant_parts).strip() or None,
                                    )

                            model_turn = getattr(sc, "model_turn", None)
                            if model_turn is not None:
                                for part in getattr(model_turn, "parts", None) or []:
                                    inline = getattr(part, "inline_data", None)
                                    data = getattr(inline, "data", None) if inline else None
                                    if data:
                                        awaiting_tool_reply = False
                                        turn_had_audio = True
                                        last_activity_mono = time.monotonic()
                                        player.enqueue(bytes(data))

                            if getattr(sc, "turn_complete", False):
                                # Gemini Live emits an empty turn_complete right after a tool call
                                # before sending the spoken answer; keep waiting for the real reply.
                                if awaiting_tool_reply and not current_assistant_parts and not turn_had_audio:
                                    last_activity_mono = time.monotonic()
                                    continue

                                user_text = "".join(current_user_parts).strip()
                                assistant_text = "".join(current_assistant_parts).strip()
                                current_user_parts.clear()
                                current_assistant_parts.clear()
                                awaiting_tool_reply = False
                                turn_had_audio = False

                                await asyncio.to_thread(player.finish_turn)
                                while not mic_queue.empty():
                                    try:
                                        mic_queue.get_nowait()
                                    except asyncio.QueueEmpty:
                                        break
                                last_activity_mono = time.monotonic()

                                if user_text or assistant_text:
                                    turn = VoiceTurn(
                                        wake_keyword=wake_keyword if first_turn else None,
                                        user_text=user_text,
                                        assistant_text=assistant_text,
                                        is_followup=not first_turn,
                                        stt_ms=0.0,
                                        tts_ms=0.0,
                                    )
                                    first_turn = False
                                    turns.append(turn)
                                    if self.memory is not None and user_text and assistant_text:
                                        if not is_sensitive_text(user_text) and not is_sensitive_text(assistant_text):
                                            self.memory.add_message(
                                                "user", user_text, provider="gemini-live"
                                            )
                                            self.memory.add_message(
                                                "assistant", assistant_text, provider="gemini-live"
                                            )
                                    if on_turn is not None:
                                        on_turn(turn)

                                if end_requested or (
                                    user_text and self._local_responder.is_exit_phrase(user_text)
                                ):
                                    sleep_reason = "user_exit"
                                    done_event.set()
                                    break
                                if max_turns is not None and len(turns) >= max_turns:
                                    sleep_reason = "max_turns"
                                    done_event.set()
                                    break
                                if on_state_change is not None:
                                    on_state_change("listening", None, None)

                async def _watchdog() -> None:
                    nonlocal sleep_reason
                    idle_limit = float(self.settings.live_idle_timeout_sec)
                    while not done_event.is_set():
                        await asyncio.sleep(0.25)
                        if stop_event is not None and stop_event.is_set():
                            sleep_reason = "stopped"
                            done_event.set()
                            break
                        if player.is_speaking:
                            continue
                        if (time.monotonic() - last_activity_mono) >= idle_limit:
                            sleep_reason = "followup_timeout"
                            done_event.set()
                            break

                sender_task = asyncio.create_task(_sender())
                receiver_task = asyncio.create_task(_receiver())
                watchdog_task = asyncio.create_task(_watchdog())
                tasks = [sender_task, receiver_task, watchdog_task]
                _done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                done_event.set()
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

            duration_sec = round(time.monotonic() - session_start, 2)
            audit_event(
                action="live_session_ended",
                actor="voice_live",
                status="ok",
                details={
                    "turns": len(turns),
                    "sleep_reason": sleep_reason,
                    "duration_sec": duration_sec,
                },
            )
            return LiveSessionResult(turns=turns, sleep_reason=sleep_reason)

        except Exception as exc:
            safe_err = redact_text(str(exc), self.settings.configured_secrets())
            logger.warning("Gemini Live session error (%s); falling back to local.", safe_err)
            audit_event(
                action="live_session_error",
                actor="voice_live",
                status="error",
                details={"error": safe_err},
            )
            return LiveSessionResult(
                turns=turns,
                sleep_reason="live_error",
                fallback_to_local=len(turns) == 0,
                error=safe_err,
            )
        finally:
            done_event.set()
            player.close()
            reader_thread.join(timeout=1.0)
