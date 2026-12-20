# TRD.md — JARVIS Technical Requirements & Architecture Design

**System:** JARVIS Personal AI Operating Assistant  
**Runtime:** CPython `3.11.18` (`x86_64` macOS 15.8.4) inside `.venv/` (managed by `uv`)  
**Related Docs:** [README.md](README.md) · [PRD.md](PRD.md) · [SECURITY.md](SECURITY.md)

---

## 1. High-Level Architecture

```text
                       ┌──────────────────────────────────┐
                       │     MacBook Air Mic (16 kHz)     │
                       └────────────────┬─────────────────┘
                                        ▼
                       ┌──────────────────────────────────┐
                       │      voice/listener.py           │
                       │  AudioInputGate · EnergyVAD      │
                       │  RollingAudioBuffer (pre-roll)   │
                       └────────────────┬─────────────────┘
                                        ▼
                       ┌──────────────────────────────────┐
                       │      voice/wake_word.py          │
                       │  sherpa-onnx Zipformer KWS int8  │
                       │  (+ optional openWakeWord ONNX)  │
                       └────────────────┬─────────────────┘
                                        ▼ (wake trigger)
     ┌──────────────────────────────────┴──────────────────────────────────┐
     ▼                                                                     ▼
┌───────────────────────────┐                                 ┌─────────────────────────┐
│ voice/stt.py              │                                 │ ui/hud.py               │
│ sherpa-onnx Whisper       │                                 │ Swift NSPanel+WKWebView │
│ tiny.en int8 (lazy load)  │                                 │ JSON-lines stdin/stdout │
└────────────┬──────────────┘                                 └────────────▲────────────┘
             ▼ text (untrusted)                                            │
┌──────────────────────────────────────────────────────────────────────────┴────────────┐
│                                 core/brain.py                                         │
│  1. MemoryCommandHandler (memory/commands.py -> memory/store.py SQLite 0600)          │
│  2. HUDCommandHandler    (ui/commands.py -> minimize / orb / expand / hide)           │
│  3. AutomationHandler    (automation/commands.py -> automation/macos.py allowlists)   │
│  4. Local Fast-Path      (time, date, battery/RAM/CPU via psutil)                     │
│  5. Privacy Guard        (security/privacy.py -> blocks keys/PII/Luhn cards)          │
│  6. BaseLLMProvider      (Gemini / Ollama / OpenAI / Anthropic)                       │
└────────────┬──────────────────────────────────────────────────────────────────────────┘
             ▼ reply (sanitized for speech)
┌───────────────────────────┐              ┌────────────────────────────────────────────┐
│ voice/tts.py              │              │ android/bridge.py (optional, private VPN)  │
│ Piper VITS (22.05 kHz)    │              │ FastAPI HTTPS + WSS · android/auth.py      │
│ condition_audio()         │              │ RSA-2048 TLS (0600) · android/tls.py       │
│ -> native /usr/bin/afplay │              └────────────────────────────────────────────┘
└───────────────────────────┘
```

---

## 2. Module Contracts & Data Schemas

### 2.1 Configuration & Logging (`config/settings.py`, `security/audit.py`)
- `Settings(BaseSettings)` loads `.env` (`extra="ignore"`, `case_sensitive=False`).
- Credentials (`gemini_api_key`, `openai_api_key`, `anthropic_api_key`) use `pydantic.SecretStr` so raw values never appear in `repr()`, `str()`, or `safe_summary()`.
- `apply_resource_limits()` caps `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` to `JARVIS_CPU_THREADS` (default `2`).
- `SecretRedactingFilter` intercepts log records after `%s` interpolation (`record.getMessage()`), scrubbing exact configured secrets plus regexes for `AIza...`, `sk-...`, `Bearer ...`, and inline credential assignments.
- Audit events write structured JSON lines (`AUDIT {...}`) to `logs/jarvis.log` (`0600` in `0700` dir, `RotatingFileHandler` 5 MB × 3 backups).

### 2.2 Local SQLite Memory Schema (`memory/store.py`)
Database file: `data/jarvis.db` (`0600`, `PRAGMA journal_mode=DELETE`, `PRAGMA foreign_keys=ON`, guarded by `threading.RLock()`).

| Table | Key Columns | Purpose |
|---|---|---|
| `conversations` | `id`, `session_id`, `role` (`user`\|`assistant`), `content`, `provider`, `created_at` | Multi-turn conversation history indexed by `(session_id, id DESC)` |
| `facts` | `id`, `key` (UNIQUE), `value`, `category`, `is_sensitive`, `created_at`, `updated_at` | User facts/preferences; rows with `is_sensitive=1` are excluded from cloud LLM context |
| `reminders` | `id`, `title`, `due_at`, `status` (`open`\|`done`), `created_at`, `completed_at` | Persistent open/completed reminders |

All queries use parameterized SQLite placeholders (`?`) and escaped `LIKE` wildcards (`_escape_like`).

### 2.3 Controlled macOS Automation (`automation/macos.py`, `automation/commands.py`)
- Every subprocess call passes an explicit `argv` list without `shell=True`.
- `open_app()`: checks normalized alias + `JARVIS_APPROVED_APPS` allowlist → `/usr/bin/open -a <Canonical>`.
- `open_url()`: enforces `urlparse(url).scheme.lower() == "https"` and non-empty `netloc` before `/usr/bin/open <url>`.
- `list_files()`, `find_files()`, `create_note_file()`: canonicalizes paths with `Path.resolve()` and verifies `relative_to(allowed_root)` against `JARVIS_ALLOWED_FOLDERS`; rejects symlink escapes; writes sanitized `.txt` files (`O_CREAT | O_WRONLY | O_EXCL`, `0600`).
- `get_volume()`, `set_volume()`, `set_mute()`, `send_notification()`: fixed `/usr/bin/osascript` expressions with bounded integer levels (`0–100`) and notification text passed strictly via `argv`.

### 2.4 Android Private-VPN Bridge (`android/auth.py`, `android/tls.py`, `android/bridge.py`)
- `validate_private_bind_host()`: allows loopback (`127.0.0.1`, `::1`), RFC1918/ULA private IPs, and Tailscale/WireGuard CGNAT (`100.64.0.0/10`); rejects `0.0.0.0`, `::`, and public IPs.
- `ensure_tls_certificate()`: generates/reuses a `0600` RSA-2048 self-signed PEM cert/key with SAN entries and returns formatted SHA-256 fingerprint.
- `PairingAuthManager`: 12-character one-time pairing codes (`hmac.compare_digest`, TTL `300s`), exchanged for `secrets.token_urlsafe(32)` bearer tokens stored solely as SHA-256 hex digests (TTL `86400s`), revocable via `/api/logout`.
- `SlidingWindowRateLimiter`: thread-safe 60-second sliding window (`30 req/min` default) applied to `/api/pair`, `/api/ask`, and `/ws`.
- Endpoints (Swagger/OpenAPI disabled via `docs_url=None, redoc_url=None, openapi_url=None`):
  - `GET /` — lightweight companion HTML/JS UI (`.textContent` rendering)
  - `GET /health` — liveness + TLS SHA-256 fingerprint
  - `POST /api/pair` — `{pairing_code, device_name}` → `{session_token, device_id, expires_at}`
  - `POST /api/ask` — bearer auth; `{text (1..4000), for_voice}` → `{text, provider, model, latency_ms, blocked_sensitive, used_fallback}`
  - `GET /api/status` — bearer auth; provider, memory stats, automation status
  - `POST /api/logout` — bearer auth; immediate token revocation
  - `WS /ws` — bearer auth (`Authorization` header preferred; `?token=` browser fallback), JSON-validated, 4,000-char limit, rate-limited

### 2.5 Native Floating HUD IPC (`ui/hud.py`, `ui/JarvisHUD.swift`, `ui/hud.html`, `ui/commands.py`)
- `JarvisHUD.swift` compiles via `/usr/bin/swiftc -O` (Cocoa + WebKit) into `~/Library/Application Support/JARVIS/JarvisHUD` (`0755` inside `0700` dir).
- Renders a borderless, non-activating, floating `NSPanel` (`level = .floating`, `canJoinAllSpaces`, `fullScreenAuxiliary`, `isMovableByWindowBackground`).
- Python → Swift commands over **newline-delimited JSON on `stdin`**:
  - `{"cmd": "show", "mode": "expanded"|"orb", "state": "listening", "user_text": "..."}`
  - `{"cmd": "state", "state": "listening"|"thinking"|"speaking"|"standby", "user_text": "...", "assistant_text": "..."}`
  - `{"cmd": "minimize" | "expand" | "hide" | "quit"}`
- Swift → Python events over `stdout` JSON lines (`{"action": "minimize"|"expand"|"hide"}`).
- `hud.html` validates `payload.state` against `["listening", "thinking", "speaking", "standby"]` and updates transcript elements via `.textContent` only.
- `HUDCommandHandler` parses natural conversational requests (including Whisper transcription variants such as `"reduce your size"`, `"minimize you yourself into a arc"`, `"minimize into a ORD ORP"`) while ignoring informational questions (`what`, `how`, `why`, `explain`, `define`) and unrelated nouns.

### 2.6 macOS Background Service (`core/service.py`)
- Uses a per-user `LaunchAgent` (`com.jarvis.assistant`) stored at `~/Library/LaunchAgents/com.jarvis.assistant.plist` (`0600`) with **zero secrets** inside the plist (runtime loads `.env`).
- Wraps execution in `~/Applications/JARVIS.app` (small C `fork`/`execv` signal-forwarding launcher built via `/usr/bin/clang -O2` and ad-hoc signed) with `WorkingDirectory` set to `~/Library/Application Support/JARVIS` and logs at `~/Library/Logs/JARVIS/service.{out,err}.log` (`0600`). This resolves macOS `EX_CONFIG 78` TCC restrictions when launching background services pointing into `~/Desktop`.
- Includes `MemoryWatchdog` monitoring RSS against `JARVIS_MAX_RAM_MB` (default `1500 MB`).

---

## 3. Audio Pipeline & Latency Engineering

| Stage | Sample Rate | Key Technique |
|---|---|---|
| Capture (`voice/listener.py`) | 16,000 Hz mono `float32`, 80 ms frames (1280 samples) | Adaptive flat-noise `EnergyVAD` + peak-relative silence stop + `RollingAudioBuffer` pre-roll |
| Wake Word (`voice/wake_word.py`) | 16,000 Hz | `sherpa-onnx` Zipformer KWS int8 (default) or `hybrid` (`sherpa` + `openWakeWord` ONNX); `AudioInputGate` blocks self-triggers during speech + cooldown |
| STT (`voice/stt.py`) | 16,000 Hz | `sherpa-onnx` Whisper `tiny.en` int8, lazy-loaded on wake and unloaded after `JARVIS_IDLE_UNLOAD_SEC=180` |
| LLM (`core/brain.py`) | Text | Gemini 2.5 Flash configured with `thinking_budget=0` for fast voice turnaround; local fast-paths answer time/date/status in < 1 ms |
| TTS (`voice/tts.py`) | 22,050 Hz mono → 48,000 Hz CoreAudio | Piper VITS `en_US-lessac-medium` with sentence-chunked pipelining, `condition_audio()` (DC removal, `[-0.98, 0.98]` clamp, `8 ms`/`12 ms` cosine fades, `80 ms` tail pad), and out-of-process `/usr/bin/afplay` (via `0600` temp WAV) to avoid PortAudio duplex buffer conflicts with the active mic stream |

---

## 4. Verified Dependency & Model Footprint

### Python Packages (`requirements.txt`, Python `3.11.18` `x86_64`)
- Core: `pydantic>=2.9,<3.0`, `pydantic-settings>=2.5,<3.0`, `python-dotenv>=1.0.1,<2.0`, `psutil>=6.0,<7.0`, `pytest>=8.3,<9.0`
- Voice / ML (CPU-only ONNX, no PyTorch): `numpy>=1.26,<3.0`, `sounddevice>=0.5,<1.0`, `onnxruntime>=1.19,<2.0`, `sherpa-onnx>=1.10,<2.0`, `sentencepiece>=0.2,<0.2.3` *(pinned to prebuilt macOS `x86_64` wheel)*
- AI & Security: `cryptography>=42,<49` *(prebuilt wheel pin)*, `google-genai>=1.0,<2.0`
- Android Bridge: `fastapi>=0.115,<1.0`, `uvicorn>=0.32,<1.0`

### Local Models (`models/`, gitignored)
- `sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01` (int8 encoder/decoder/joiner ~5.2 MB)
- `openwakeword/` (`melspectrogram.onnx`, `embedding_model.onnx`, `hey_jarvis_v0.1.onnx` ~3.7 MB total)
- `sherpa-onnx-whisper-tiny.en` (int8 encoder/decoder)
- `vits-piper-en_US-lessac-medium` (`en_US-lessac-medium.onnx` + espeak-ng data)

---

## 5. Test Suite & Empirical Benchmarks

Ten `pytest` modules covering **83 tests** verify the system end-to-end:
- `test_phase1_foundation.py` (6): Python/arch, secret masking, log redaction, `0700`/`0600` perms, `.gitignore`, `--check-env`
- `test_phase2_voice.py` (14): HTTPS/tar-traversal safety, VAD, flat-noise adaptation, ring buffer, echo gate, `sherpa-onnx` + `openWakeWord` + `hybrid`, CLI benchmark
- `test_phase3_speech.py` (10): Whisper STT, Piper TTS round-trip, echo gate, sentence pipelining, `condition_audio()` click-free fades/padding, voice loop
- `test_phase4_brain.py` (9): sensitive-data detection/blocking, speech sanitization, Gemini/Ollama providers, offline fallback, history window
- `test_phase5_memory.py` (8): SQLite `0600` schema, messages/facts/reminders CRUD, sensitivity cloud exclusion, natural voice commands
- `test_phase6_automation.py` (7): app allowlist, HTTPS-only URLs, path traversal & symlink blocking, safe `osascript`, natural commands
- `test_phase7_android.py` (7): private-IP bind guard, TLS cert perms/reuse, one-time pairing & revocation, rate limiter, HTTP/WS bridge
- `test_phase8_service.py` (9): secret-free plist, LaunchAgent lifecycle, RAM watchdog, PID file, auto-sleep lazy unload, `JARVIS.app` bundle
- `test_phase9_hud.py` (5): HUD assets, real-transcript natural voice commands & negative guards, IPC protocol, brain integration, voice loop hooks
- `test_phase9_security_acceptance.py` (8): Swift compile, HUD DOM allowlist, prompt-injection rejection, restart memory persistence, Android auth/WS validation, offline suite, repo/log secret hygiene, multi-voice wake-word benchmark (`13/14` true positives across `Samantha` 7/7 & `Daniel` 6/7, `0/6` false positives)
