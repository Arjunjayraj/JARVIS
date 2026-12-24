# JARVIS Changelog

Complete record of changes made to **JARVIS** (`~/Desktop/JARVIS`) from the initial build (`16fc15d`) through the current working tree.

---

## Unreleased (Current Working Tree — Since `8376c16`)

**16 modified files, 7 new files** (`+1,386 / -80` lines in tracked files before the final speed/accuracy pass, plus new modules, tests, and docs).

### 1. Nexus-Style Real-Time Gemini Live Audio Mode

- **New — `voice/live_session.py`:**
  - Added `GeminiLiveVoiceSession` for bidirectional speech-to-speech conversations over `v1beta` (`gemini-4-live` / `gemini-3.8-live`, default voice `Charon`, `16 kHz` PCM input / `24 kHz` PCM output) triggered after 100% local `"Jarvis"` wake-word detection.
  - Added `MicAutoGain` (adaptive DC-removed gain boost up to `4.5×` above `noise_gate_rms=0.004` with soft `tanh` limiter `<= 0.95`) so quiet desk speech is heard clearly without amplifying background silence.
  - Configured high-sensitivity Gemini Live VAD (`START_SENSITIVITY_HIGH`, `END_SENSITIVITY_HIGH`, `prefix_padding_ms=200`, `silence_duration_ms=350`).
  - Handled Gemini Live's empty post-`tool_call` `turn_complete` so spoken tool answers finish properly.
  - Drained stale frames from `mic_queue` after `finish_turn()` to prevent speaker tail audio from looping back into Gemini Live.
  - Added a `100 Hz` 1-pole high-pass filter to `MicAutoGain` (stripping desk thumps, fan rumble, and hum), raised `initial_gain=2.2`, `target_rms=0.14`, `max_gain=5.0`, and sped up `release=0.25`.
  - Enabled `ThinkingLevel.MINIMAL` on `gemini-4-live` and tightened Gemini Live VAD to `prefix_padding_ms=150`, `silence_duration_ms=250`.
  - Automatically falls back to the classic local Whisper `base.en` + Piper pipeline when offline or unreachable.
- **New — `voice/live_tools.py`:**
  - Added `build_live_function_declarations()` and `LiveToolExecutor` with **17 allowlisted tools** routed strictly through existing security boundaries:
    - `get_current_time_and_date`, `get_system_status`, `get_weather`, `search_live_info`
    - `open_application`, `open_website` (HTTPS only, optional approved `browser`), `set_volume`, `set_mute`, `list_files`, `find_files`
    - `remember_fact`, `recall_memory`, `add_reminder`, `list_reminders`, `complete_reminder`
    - `control_hud` (fixed to return `ok: true` since `HUDController` methods return `None`), `end_conversation`
  - Added Nexus-style **multilingual auto-detect** (`auto` supports English, Indian English, Hindi, Malayalam, Kannada, Tamil, Telugu, Marathi, Gujarati, Bengali, Punjabi, Odia, Hinglish, and more).
  - Injects live local date, day, time, and timezone plus safe non-sensitive SQLite memory.
  - Added prompt-injection defense marking external lookup results as `untrusted_external_data: true`.
  - Added objective answering guidance so benign general knowledge, history, news, politics, law, science, and **Group Discussion (GD)** prep questions are answered factually and neutrally without needless refusals (still declining actionable harm and enforcing MacBook allowlists).
  - Sharpened accuracy & zero-filler guidance: listens carefully for Indian English pronunciations, technical terms, proper nouns, and `"Jervis"` as `"Jarvis"`; drops repetitive filler closings; replies in 2–4 words to brief acknowledgments; asks `"Sorry, say that again?"` on garbled audio instead of guessing off-topic.
- **Modified — `ui/JarvisHUD.swift` & `ui/hud.py`:**
  - Added `HUDAudioStreamer` (`AVAudioEngine` + `AVAudioPlayerNode` at `24 kHz`, linked with `-framework AVFoundation`) directly inside the foreground GUI `JarvisHUD` app for real-time, gapless, low-latency streaming playback (`~60 ms` / `1440`-sample pre-buffer lowered from `120 ms`, `.dataPlayedBack` completion sync, `AVAudioEngineConfigurationChange` handling).
  - Added `audio_chunk`, `audio_end`, and `audio_stop` JSON IPC commands dispatched off the main UI thread, with automatic fallback to `/usr/bin/afplay` if the HUD is disabled or reports an error.
  - Added `stream_audio_chunk()`, `finish_audio_turn()`, and `stop_audio()` on `HUDController`.
- **New — `voice/jarvis_pcm_player.c`:**
  - Standalone CoreAudio `AudioQueue` C streaming player compiled during earlier debugging (retained in repo; active playback now runs through `JarvisHUD` `AVAudioEngine` with `/usr/bin/afplay` fallback).
- **Modified — `voice/assistant.py`, `core/service.py`, `main.py`, `config/settings.py`, `.env.example`:**
  - Wired `live_session_handler` into `VoiceAssistantLoop`, `--voice-mode {live,classic}` into `main.py`, and typed settings: `JARVIS_VOICE_MODE`, `JARVIS_LIVE_MODEL`, `JARVIS_LIVE_VOICE`, `JARVIS_LIVE_LANGUAGE_MODE`, and `JARVIS_LIVE_IDLE_TIMEOUT_SEC`.
  - Pre-warmed hidden `JarvisHUD` at daemon boot in `core/service.py` to remove first-wake cold-start delay.
  - Played the wake chime asynchronously in `voice/assistant.py` so the Gemini Live WebSocket connects in parallel.

### 2. Live Web, Weather & News Search + Streaming Classic Brain

- **New — `core/web_search.py`:**
  - Free, stdlib-only, HTTPS-only, privacy-checked lookup (`4 s` timeout, `256 KB` cap, skips sensitive queries) using **Open-Meteo** weather, **Google News RSS**, and **Wikipedia API** fallback (`needs_live_web_info`, `extract_weather_location`, `fetch_weather`, `fetch_google_news`, `fetch_wikipedia_summary`, `lookup_live_info`).
- **Modified — `core/brain.py`:**
  - Added `BaseLLMProvider.generate_stream()`, `GeminiProvider.generate_stream()`, and `JarvisBrain.respond_for_voice_stream()`.
  - Always injects the current local date, day, time, and timezone into the system prompt.
  - Wraps live web results inside `<untrusted_web_results>` with prompt-injection rules.
  - Added objective GD/history/news/current-events answering guidance to `DEFAULT_SYSTEM_PROMPT`.
  - Removed `_EXACT_LOCAL_GREETINGS` so greetings receive natural AI replies instead of static canned text (time, date, system status, and exit phrases stay instant local fast-paths).
- **Modified — `voice/tts.py`:**
  - Added `BaseTextToSpeech.speak_stream()` and `PiperSherpaTTS.speak_stream()` to overlap LLM streaming with Piper synthesis and playback.
  - Hardened `_play_via_afplay()` to check exit code, capture stderr, retry once after `0.15 s`, and fall back to `sounddevice.play` on failure.
  - Reduced `condition_audio()` default trailing silence pad from `80 ms` to `40 ms`.

### 3. Hearing, Hallucination Filtering & Offline STT Upgrade

- **Modified — `voice/stt.py` & `voice/models.py`:**
  - Added `clean_whisper_transcript()` to strip complete and truncated `[...`, `(...`, and `*...` Whisper non-speech tags and reject silence/hallucination-only outputs (`[BLANK_AUDIO]`, `[ Silence ]`, `(clippers buzzing)`, `(mumbling)`, `(speaking in foreign language)`, etc.) while preserving valid short commands and exit phrases (`thank you`, `bye`, `hello`, `yes`, `no`, `stop`).
  - Added `WHISPER_MODELS` (`tiny.en`, `base.en`, `base`) and wired `settings.stt_model` into `SherpaWhisperSTT` / `create_stt_engine()` with automatic fallback to `tiny.en`.
- **Modified — `voice/listener.py`:**
  - Added `min_speech_frames: int = 2` in `MicrophoneListener.capture_utterance_from_frames()` to ignore isolated 1-frame noise spikes while keeping full word onset.
  - Added optional `cooldown_sec` override on `AudioInputGate.end_speaking()`, `AudioInputGate.speaking_context()`, and `play_audio()` so the `"wake"` chime uses a short `0.15 s` cooldown while spoken replies retain `0.55 s` echo rejection.
- **Modified — `voice/assistant.py`:**
  - Added `clean_whisper_transcript()` post-check and allowed up to 2 filtered noise bursts in follow-up mode before returning to standby.

### 4. Expanded App Access (Firefox & Visual Studio Code)

- **Modified — `automation/macos.py`:**
  - Added `"visual studio"` → `"Visual Studio Code"` and `"mozilla firefox"` → `"Firefox"` aliases to `_APP_ALIASES`.
  - Added allowlist-enforced optional `app_name` parameter on `MacOSController.open_url()` so HTTPS links can open directly in Firefox or Safari while still blocking unapproved apps and non-HTTPS schemes.

### 5. Tests & Documentation

- **New — `tests/test_phase10_live_nexus.py`:**
  - 9 offline unit tests covering live system prompt (multilingual, date, safe memory, GD guidance), 17 allowlisted tools & aliases, `MicAutoGain`, fast VAD config, `JarvisHUD` `AVAudioEngine` streaming + `afplay` fallback, single-turn `afplay`, mocked Live session tool call/memory persistence, `VoiceAssistantLoop` live mode + offline fallback, and `--voice-mode` CLI flag.
- **Modified — `tests/test_phase3_speech.py`:**
  - Added tests for `speak_stream()`, `clean_whisper_transcript()`, 1-frame noise-spike rejection, `afplay` retry/fallback, and `base.en` model resolution.
- **Modified — `tests/test_phase4_brain.py`:**
  - Updated fast-path/streaming test so greetings go to the LLM; added tests for live date injection, `<untrusted_web_results>` wrapping, and mocked `core/web_search.py` privacy guards.
- **Modified — `tests/test_phase6_automation.py`:**
  - Added tests for `"Visual Studio"` and `"Mozilla Firefox"` aliases plus browser-targeted `open_url()` (and blocking unapproved browsers like `Terminal`).
- **New — `UNINSTALL.md`:**
  - Step-by-step guide to completely remove JARVIS, LaunchAgent service, compiled helpers, local models, SQLite DB, logs, and macOS permissions.
- **New — `CHANGELOG.md`:**
  - This file.

### 6. Local Runtime Maintenance (Gitignored — Not Committed)

- Downloaded `sherpa-onnx-whisper-base.en` (`int8`) into `models/` (benchmarked at `1,800 ms` on a 3.94 s clip, `438.8 MB` RSS).
- Cleaned **126** corrupted Whisper hallucination rows from `data/jarvis.db` `conversations` table.
- Updated local `.env` (`0o600`, no secret values stored here):
  - `JARVIS_VOICE_MODE=live`, `JARVIS_LIVE_MODEL=gemini-4-live`, `JARVIS_LIVE_VOICE=Charon`, `JARVIS_LIVE_LANGUAGE_MODE=auto`, `JARVIS_LIVE_IDLE_TIMEOUT_SEC=15`
  - `GEMINI_MODEL=gemini-2.5-flash`, `JARVIS_STT_MODEL=base.en`, `JARVIS_WEB_SEARCH_ENABLED=true`
  - `JARVIS_WAKE_WORD_THRESHOLD=0.20`, `JARVIS_OPENWAKEWORD_THRESHOLD=0.35`, `JARVIS_VAD_MIN_RMS=0.005`, `JARVIS_VAD_SILENCE_SEC=0.95`, `JARVIS_WAKE_COMMAND_WAIT_SEC=1.35`, `JARVIS_PRE_ROLL_SEC=1.2`, `JARVIS_SELF_MUTE_COOLDOWN_SEC=0.55`

---

## Committed Git History (`main` / `origin/main`)

| Commit | Summary |
|---|---|
| `8376c16` | Fix audio playback (`condition_audio()` + native `/usr/bin/afplay`) and natural HUD minimize/expand/hide commands; add `PRD.md`, `TRD.md`, and `.vscode/` gitignore hygiene. |
| `c56f476` | Complete Phases 9–10: floating Swift/WebKit HUD (`JarvisHUD.swift`, `hud.html`, `hud.py`, `commands.py`), security hardening, acceptance tests (`test_phase9_security_acceptance.py`), `SECURITY.md`, and full `README.md`. |
| `81235e9` | Fix 20 s recording hang via adaptive flat-noise VAD and peak-relative silence detection. |
| `0c1b753` | Optimize wake-to-response latency (background speech prewarm, pipelined sentence TTS, Gemini `thinking_budget=0`). |
| `e0a7493` | Fix macOS LaunchAgent `EX_CONFIG 78` using `~/Applications/JARVIS.app` wrapper outside Desktop. |
| `d1ec6e9` | Add on-demand lazy speech loading and auto-sleep standby. |
| `002c912` | Merge remote initial commit from `origin/main`. |
| `190445b` | Initial remote repository commit. |
| `16fc15d` | Initial JARVIS assistant implementation (Phases 1–8: foundation, universal wake word, local STT/TTS, AI brain, SQLite memory, allowlisted macOS automation, private-VPN TLS Android bridge, LaunchAgent service). |
