# JARVIS — Personal AI Operating Assistant

[![Architecture diagram of arjunjayraj/jarvis](https://gitdiagram.com/arjunjayraj/jarvis/diagram.png)](https://gitdiagram.com/arjunjayraj/jarvis?utm_source=readme&utm_medium=picture)

A modular, privacy-first, voice-controlled AI operating assistant running locally on macOS (optimized for **Intel `x86_64` / 8 GB RAM**), featuring a universal local **"Jarvis"** wake word, offline Whisper speech-to-text, offline Piper neural text-to-speech, hybrid cloud/local AI reasoning, owner-only SQLite memory, allowlisted macOS automation, a private-VPN + TLS Android companion bridge, a macOS LaunchAgent background service, and a floating Iron Man HUD / Siri-like orb.

For full specifications and security design, see **[PRD.md](PRD.md)**, **[TRD.md](TRD.md)**, and **[SECURITY.md](SECURITY.md)**.

---

## Verified Target Environment

- **OS:** macOS 15 (Sequoia, `x86_64`)
- **CPU / RAM:** Intel Core i3 (`x86_64`, 2C/4T) with **8 GB RAM**
- **Python:** CPython **3.11** (isolated via `uv` in `.venv/`)
- **Resource optimizations:** `cpu_threads=2`, int8 quantized ONNX models, lazy on-demand STT/TTS loading, auto-sleep standby (`JARVIS_IDLE_UNLOAD_SEC=180`), and RAM watchdog.

---

## Key Capabilities

- **Universal Local Wake Word (`voice/wake_word.py`):** Open-vocabulary `sherpa-onnx` Zipformer KWS (int8, ~5.2 MB) detecting `"Jarvis"`, `"Hey Jarvis"`, `"Hello Jarvis"`, `"Hi Jarvis"`, `"Okay Jarvis"`, and embedded phrases 100% locally, with optional `openWakeWord` comparison/hybrid mode and half-duplex self-trigger protection.
- **Offline Speech Pipeline (`voice/stt.py`, `voice/tts.py`, `voice/listener.py`):** Adaptive flat-noise VAD + rolling pre-roll buffer + offline `sherpa-onnx` Whisper (`tiny.en` int8) + offline Piper TTS (`en_US-lessac-medium`) with `condition_audio()` click-free fades, native macOS `/usr/bin/afplay` playback (avoiding PortAudio duplex contention), macOS `say` fallback, and pipelined sentence playback.
- **Modular AI Brain (`core/brain.py`):** Primary **Google Gemini API** provider behind a swappable `BaseLLMProvider` abstraction supporting **Ollama**, **OpenAI**, and **Anthropic**, local fast-paths (time/date/system status), offline fallback, and `security/privacy.py` sensitive-data blocking before cloud calls.
- **Persistent Local Memory (`memory/store.py`, `memory/commands.py`):** Owner-only (`0600`) SQLite database storing conversation history, facts/preferences (sensitive facts excluded from cloud context), and reminders.
- **Controlled macOS Automation (`automation/macos.py`, `automation/commands.py`):** Strict app allowlist, HTTPS-only URL policy, canonical folder sandbox (`~/Documents`, `~/Desktop`), safe `osascript` volume/notifications, and `--dry-run` mode. Zero arbitrary shell execution, zero `sudo`.
- **Android Companion Bridge (`android/bridge.py`, `android/auth.py`, `android/tls.py`):** FastAPI **HTTPS + WebSocket** bridge restricted to loopback / private LAN / private VPN (`100.64.0.0/10`) IPs with RSA-2048 TLS (`0600`), one-time pairing codes, SHA-256-hashed bearer tokens, rate limiting, and session revocation.
- **Background Service (`core/service.py`):** macOS user-level `LaunchAgent` using a `JARVIS.app` wrapper in `~/Library/Application Support/JARVIS` so JARVIS stays running after closing VS Code/Terminal.
- **Floating HUD / Orb (`ui/hud.py`, `ui/JarvisHUD.swift`, `ui/hud.html`):** Native Cocoa + WebKit floating panel with expanded Iron Man HUD mode and minimized Siri-like glowing orb mode.

---

## Project Structure

```text
JARVIS/
├── main.py                         # Unified CLI & daemon entrypoint
├── config/settings.py              # Typed, secret-safe Settings (pydantic-settings)
├── core/
│   ├── brain.py                    # Modular AI brain, routing, privacy guard
│   └── service.py                  # LaunchAgent manager, daemon lifecycle, RAM watchdog
├── voice/
│   ├── models.py                   # Safe HTTPS downloader for local ONNX models
│   ├── listener.py                 # Mic capture, adaptive VAD, ring buffer, echo gate
│   ├── wake_word.py                # Universal sherpa-onnx KWS & openWakeWord detectors
│   ├── stt.py                      # Offline Whisper int8 STT
│   ├── tts.py                      # Offline Piper neural TTS & macOS say fallback
│   └── assistant.py                # Wake -> capture -> STT -> AI -> TTS voice loop
├── memory/
│   ├── store.py                    # Owner-only (0600) SQLite store
│   └── commands.py                 # Natural-language memory/reminder parser
├── automation/
│   ├── macos.py                    # Allowlisted, sandboxed macOS controller
│   └── commands.py                 # Natural-language desktop command parser
├── android/
│   ├── auth.py                     # One-time pairing, hashed sessions, rate limiter
│   ├── tls.py                      # Private-VPN bind guard & RSA-2048 TLS certs
│   └── bridge.py                   # FastAPI HTTPS/WSS bridge & companion web UI
├── ui/
│   ├── JarvisHUD.swift             # Native macOS floating borderless WebKit panel
│   ├── hud.html                    # Expanded HUD & minimized orb interface
│   ├── hud.py                      # HUD compiler/IPC controller
│   └── commands.py                 # Voice/text HUD mode parser
├── security/
│   ├── audit.py                    # Secret-redacting logger & JSON audit trail
│   └── privacy.py                  # Sensitive-data detector (keys, PII, Luhn cards)
├── models/                         # Downloaded local models (gitignored)
├── data/                           # SQLite DB, PID, TLS certs (0700, gitignored)
├── logs/                           # Secret-redacted rotating logs (0700, gitignored)
├── tests/                          # Phase 1–9 pytest & security acceptance suites
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── SECURITY.md
```

---

## Quickstart

```bash
cd ~/Desktop/JARVIS

# 1. Create Python 3.11 venv (using uv) and install dependencies
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --only-binary sentencepiece -r requirements.txt

# 2. Create local .env from placeholder template (never commit .env!)
cp .env.example .env
chmod 600 .env
# Edit .env to add your GEMINI_API_KEY (optional for offline mode)

# 3. Download local wake-word, Whisper STT, and Piper TTS models
.venv/bin/python main.py --download-models

# 4. Verify environment, permissions, hardware, and safe config
.venv/bin/python main.py --check-env
```

---

## CLI Command Reference

### Diagnostics & Setup
| Command | Purpose |
|---|---|
| `main.py --check-env` | Show Python, CPU/RAM/disk, `0700`/`0600` permissions, and safe config summary |
| `main.py --download-models` | Download local `sherpa-onnx` KWS, `openWakeWord`, Whisper STT, and Piper TTS models |
| `main.py --check-mic` | List input devices and test live microphone capture & macOS TCC permission |
| `main.py --benchmark-wake` | Benchmark `sherpa-onnx` vs. `openWakeWord` on local WAVs and silence |

### Voice Assistant & HUD
| Command | Purpose |
|---|---|
| `main.py --voice` | Start full voice loop (wake word → STT → AI brain → TTS + floating HUD) |
| `main.py --voice --no-hud` | Run voice assistant headless without the floating HUD |
| `main.py --voice --offline` | Run voice assistant using local fast-paths, memory, and automation only |
| `main.py --listen-wake` | Test continuous wake-word detection only |
| `main.py --speak "Hello"` | Synthesize and speak text via local TTS (`--tts-engine piper\|macos`) |
| `main.py --transcribe path.wav` | Transcribe a 16-bit PCM WAV file offline |
| `main.py --hud-demo` | Preview the floating Iron Man HUD and Siri-like orb animation |

### AI Chat, Memory & Automation
| Command | Purpose |
|---|---|
| `main.py --ask "Question"` | Ask a single question (add `--offline` or `--speak-reply` or `--provider gemini\|ollama\|openai\|anthropic`) |
| `main.py --chat` | Start interactive multi-turn CLI chat |
| `main.py --memory-status` | Show SQLite DB path, `0600` permissions, and record counts |
| `main.py --remember "KEY=VALUE"` | Save a fact into local SQLite memory |
| `main.py --facts` / `--reminders` | List saved facts or open reminders |
| `main.py --search-memory "query"` | Search saved facts and conversation history |
| `main.py --automation-status` | Show approved apps, allowed folders, and sandbox policy |
| `main.py --run-action "Open VS Code" --dry-run` | Test a controlled macOS action safely |

### Android Bridge & Background Service
| Command | Purpose |
|---|---|
| `main.py --android-status` | Inspect bridge config, private-IP policy, and TLS certificate status |
| `main.py --init-tls` | Generate/verify the `0600` RSA-2048 self-signed TLS certificate |
| `main.py --android-bridge --allow-android-bridge` | Start HTTPS + WSS bridge on loopback or private VPN IP (`--host`, `--port`) |
| `main.py --service-install` | Install macOS user-level LaunchAgent (`--no-load` to skip immediate start) |
| `main.py --service-start` / `--service-stop` | Start or stop the background LaunchAgent |
| `main.py --service-status` / `--service-uninstall` | Inspect PID/RAM/logs or remove the LaunchAgent |

---

## Voice Commands Quick Reference

- **Wake:** *"Jarvis"*, *"Hey Jarvis"*, *"Hello Jarvis"*, *"Hi Jarvis"*, *"Okay Jarvis"* (single-breath commands like *"Jarvis, what time is it?"* work directly).
- **Sleep / Stop:** *"Go to sleep"*, *"Stop listening"*, *"Goodbye"*.
- **HUD Layout:** *"Minimize"*, *"Minimize yourself"*, *"Reduce your size"*, *"Minimize into an orb"*, *"Orb mode"*, *"Siri mode"*, *"Expand yourself back"*, *"Maximize"*, *"Hide screen"*.
- **Automation (allowlisted):** *"Open Visual Studio Code"*, *"Open website example.com"*, *"Set volume to 50%"*, *"Mute"*, *"List files in Documents"*, *"Create note summary saying Hello"*.
- **Memory:** *"Remember that my project is called Jarvis"*, *"What is my project?"*, *"Remind me to finish my cloud project"*.

---

## Android Companion Setup (Private VPN + TLS)

> **Important OS Restriction:** Android 12+ blocks background apps from continuously listening for custom wake words due to `FOREGROUND_SERVICE_MICROPHONE`, Doze mode, and battery policies. Use a push-to-talk shortcut or the paired companion interface over a **private VPN** (Tailscale, WireGuard, or OpenVPN) — never expose port `8443` publicly.

1. Connect both your MacBook and Android phone to the same private VPN (e.g., Tailscale `100.x.y.z`).
2. Generate TLS certs for your VPN IP:
   ```bash
   .venv/bin/python main.py --init-tls --host 100.x.y.z
   ```
3. Start the bridge (prints a one-time 12-character pairing code and SHA-256 certificate fingerprint):
   ```bash
   .venv/bin/python main.py --android-bridge --allow-android-bridge --host 100.x.y.z --port 8443
   ```
4. Open `https://100.x.y.z:8443/` on Android, verify the fingerprint, and enter the one-time pairing code.

---

## Testing

Run the full Phase 1–9 and security acceptance suite:

```bash
cd ~/Desktop/JARVIS
.venv/bin/pytest -v
```

Run just the Phase 9 security & acceptance suite:

```bash
.venv/bin/pytest -v tests/test_phase9_security_acceptance.py
```

---

## Known Limitations

- **Empirical wake-word benchmark (`sherpa-onnx` default `threshold=0.25`, `boost=1.5`):** **13/14 (92.9%)** true positives across `Samantha` (`en_US`, **7/7**) and `Daniel` (`en_GB`, **6/7**, missing only `"Daniel:Okay Jarvis"`), with **0/6 (0.0%)** false positives on negative control sentences. Tested variations: `"Jarvis"`, `"Hey Jarvis"`, `"Hello Jarvis"`, `"Hi Jarvis"`, `"Okay Jarvis"`, `"Jarvis, what time is it?"`, and `"What time is it, Jarvis?"`.
- Human-voice wake-word accuracy varies with microphone gain, room acoustics, and accents; run `.venv/bin/python main.py --listen-wake` to verify with your own voice.
- Destructive macOS operations (file deletion, package installs, `sudo`, system settings) are intentionally omitted to fail closed.
- Live Android testing requires a paired phone connected over your private VPN or local network.
