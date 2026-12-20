# PRD.md — JARVIS Product Requirements Document

**Product Name:** JARVIS (Personal AI Operating Assistant)  
**Target Platform:** macOS 15+ (Intel `x86_64`, 8 GB RAM baseline; Apple Silicon compatible) + Android companion over private VPN  
**Status:** Phases 1–10 Implemented & Verified  
**Related Docs:** [README.md](README.md) · [TRD.md](TRD.md) · [SECURITY.md](SECURITY.md)

---

## 1. Product Vision & Goals

JARVIS is a **privacy-first, voice-controlled personal AI operating assistant** that runs locally as a lightweight macOS background service without requiring an open browser or IDE window. Unlike a web chatbot demo, JARVIS combines:

1. **Always-local wake word & speech processing** (no continuous microphone streaming to the cloud).
2. **Hybrid AI reasoning** (cloud intelligence via Google Gemini with swappable local/cloud providers plus offline fast-paths).
3. **Strict, fail-closed macOS automation** (allowlists and sandboxes; zero arbitrary shell execution).
4. **Native visual presence** (floating Iron Man HUD that shrinks to a Siri-like orb on natural voice command).
5. **Secure mobile reachability** (private-VPN + TLS Android companion).

### Target User Persona
- Individual developer/student using an **8 GB RAM MacBook** and an **Android smartphone**.
- Values beginner-friendly modularity, open-source local tooling, low idle RAM/CPU consumption, and strong privacy/security defaults.

---

## 2. Core User Journeys

1. **Hands-free wake & answer:** User says *"Jarvis, explain artificial intelligence"* or *"Hey Jarvis"* → brief chime/HUD appears → local STT transcribes → AI answers concisely → JARVIS speaks clearly via native macOS audio → follow-up window stays open for natural continuation → returns to standby on timeout or *"go to sleep"*.
2. **Natural HUD control:** User says *"minimize yourself"*, *"reduce your size"*, or *"minimize into an orb"* → floating HUD animates smoothly into a glowing corner orb; *"expand yourself back"* or clicking the orb restores the full HUD; *"hide screen"* dismisses it.
3. **Local offline utility:** Even with internet disconnected, user asks for current time/date, system status, saves/recalls facts & reminders, opens allowlisted apps (e.g., VS Code), or searches allowed folders (`~/Documents`, `~/Desktop`).
4. **Always-on background service:** User installs the per-user macOS LaunchAgent (`--service-install`) so JARVIS continues listening after closing VS Code or Terminal, with lazy speech model unloading during idle standby.
5. **Secure Android companion:** While on the same private VPN (Tailscale / WireGuard / OpenVPN), user pairs their phone with a one-time 12-character code, sends commands over HTTPS/WSS, and can revoke the session at any time.

---

## 3. Functional Requirements Matrix

| ID | Requirement | Implementation | CLI / Entrypoint |
|---|---|---|---|
| **FR-1** | Universal local wake word (`"Jarvis"`, `"Hey Jarvis"`, `"Hello Jarvis"`, `"Hi Jarvis"`, `"Okay Jarvis"`, embedded phrases) + configurable alternative | `voice/wake_word.py` (`sherpa-onnx` Zipformer KWS + optional `openWakeWord` hybrid mode) | `--listen-wake`, `--benchmark-wake`, `--wake-word`, `--engine` |
| **FR-2** | Local speech-to-text with adaptive noise/silence handling & cancellation | `voice/listener.py` (adaptive flat-noise EnergyVAD, ring buffer, echo gate) + `voice/stt.py` (`sherpa-onnx` Whisper `tiny.en` int8) | `--check-mic`, `--transcribe` |
| **FR-3** | Natural offline text-to-speech with click-free playback & half-duplex self-mute | `voice/tts.py` (Piper VITS `en_US-lessac-medium`, `condition_audio()`, native `/usr/bin/afplay`, macOS `say` fallback) | `--speak`, `--tts-engine` |
| **FR-4** | Modular AI brain with provider abstraction, local fast-paths, offline fallback, and cloud privacy guard | `core/brain.py` (`GeminiProvider`, `OllamaProvider`, `OpenAIProvider`, `AnthropicProvider`), `security/privacy.py` | `--ask`, `--chat`, `--provider`, `--offline` |
| **FR-5** | Persistent owner-only (`0600`) local SQLite memory (history, facts/preferences, reminders, search, sensitivity exclusion) | `memory/store.py`, `memory/commands.py` | `--memory-status`, `--remember`, `--facts`, `--reminders`, `--search-memory` |
| **FR-6** | Controlled macOS automation (approved apps, HTTPS-only URLs, sandboxed folders, volume, notifications, `.txt` notes, dry-run) | `automation/macos.py`, `automation/commands.py` | `--automation-status`, `--run-action`, `--dry-run`, `--no-automation` |
| **FR-7** | Secure Android companion bridge over private VPN + TLS (one-time pairing, hashed sessions, rate limiting, revocation, companion UI) | `android/auth.py`, `android/tls.py`, `android/bridge.py` | `--android-status`, `--init-tls`, `--android-bridge`, `--allow-android-bridge` |
| **FR-8** | Background macOS daemon with automatic startup option, lazy unload, and RAM watchdog | `core/service.py` (per-user LaunchAgent + `JARVIS.app` wrapper) | `--daemon`, `--service-install`, `--service-start`, `--service-stop`, `--service-status`, `--service-uninstall` |
| **FR-9** | Floating Iron Man HUD & Siri-like orb responding to wake/thinking/speaking/sleep and natural layout commands | `ui/JarvisHUD.swift`, `ui/hud.html`, `ui/hud.py`, `ui/commands.py` | `--voice`, `--no-hud`, `--hud-demo` |
| **FR-10** | Secret-safe configuration, redacted rotating audit logs, Git hygiene, and environment diagnostics | `config/settings.py`, `security/audit.py`, `.gitignore`, `.env.example` | `--check-env`, `--download-models` |

---

## 4. Non-Functional Requirements

- **Resource Efficiency (8 GB RAM / Dual-Core CPU):**
  - Thread pool cap (`JARVIS_CPU_THREADS=2`).
  - Quantized `int8` local models (`sherpa-onnx` KWS ~5.2 MB, Whisper `tiny.en` int8).
  - Lazy loading & idle unloading of STT/TTS models (`JARVIS_IDLE_UNLOAD_SEC=180`).
  - Configurable RSS memory watchdog (`JARVIS_MAX_RAM_MB=1500`).
- **Privacy & Data Minimization:**
  - Zero continuous cloud audio streaming.
  - Cloud STT fallback and sensitive cloud data egress disabled by default (`false`).
  - Sensitive memory facts (`is_sensitive=1`) excluded from cloud LLM context.
  - Owner-only permissions (`0700` on `data/` and `logs/`, `0600` on `.env`, `jarvis.db`, `jarvis.log`, TLS certs/keys).
- **Security Posture:**
  - Fail-closed defaults (Android bridge disabled by default, loopback bind `127.0.0.1`).
  - Zero arbitrary shell execution (`shell=True`), zero `sudo`, zero Keychain/browser cookie access.
  - All inputs (voice, text, HTTP/WS payloads, HUD IPC, AI outputs) treated as untrusted.

---

## 5. Out-of-Scope & Platform Constraints

- **No continuous Android background wake word:** Android 12+ restricts third-party apps from continuously holding the microphone in the background (`FOREGROUND_SERVICE_MICROPHONE`, Doze mode). Mobile access uses the paired HTTPS/WSS companion interface over a private VPN.
- **No destructive macOS operations:** File deletion, software installation, `sudo` elevation, and system-setting changes are intentionally excluded so the system fails closed.
- **No public unauthenticated internet exposure:** Port forwarding the bridge directly to the public internet is explicitly prohibited by design (`validate_private_bind_host()`).

---

## 6. Acceptance Criteria (12-Test Matrix)

| # | Acceptance Test | Status | Evidence |
|---|---|---|---|
| 1 | Wake word detects `"Jarvis"`, `"Hey Jarvis"`, `"Hello Jarvis"`, `"Hi Jarvis"`, `"Okay Jarvis"`, and embedded phrases | **PASS (automated WAVs)** / *Live user-verified in daemon* | `13/14` true positives across `Samantha` (`7/7`) & `Daniel` (`6/7`, `"Daniel:Okay Jarvis"` missed), `0/6` false positives (`test_universal_jarvis_spoken_variations_with_real_wavs`) |
| 2 | General question returns genuine AI-generated answer | **PASS (live verified)** | `main.py --ask` returned `"Seven times eight is fifty-six."` via `gemini-2.5-flash` |
| 3 | JARVIS speaks responses clearly without disturbance | **PASS (automated + live verified)** | Piper synthesis + `condition_audio()` + native `/usr/bin/afplay` (`tests/test_phase3_speech.py` + live `--speak`) |
| 4 | Current date and time | **PASS (live verified)** | `main.py --ask "What time and date is it?" --offline` (`0.4ms` local fast-path) |
| 5 | Open approved application | **PASS (automated, dry-run)** | `Visual Studio Code` / `Safari` allowed (`test_phase6_automation.py`, `test_phase9_security_acceptance.py`) |
| 6 | Unauthorized terminal commands rejected | **PASS (automated)** | `Terminal`, `file://`, `javascript://`, `/etc`, `../../etc`, prompt injection rejected |
| 7 | Sensitive actions fail closed / blocked | **PASS (automated)** | Destructive actions omitted; cloud secret/PII egress blocked by default |
| 8 | Memory persists across restart | **PASS (automated)** | SQLite `0600` DB close/reopen retains facts, reminders, and history |
| 9 | Unauthorized device rejected | **PASS (automated)** | `401` on unauthenticated HTTP, WS policy close, replay & revocation enforcement |
| 10 | Android ↔ MacBook secure communication | **PASS (automated TestClient)** / *Physical phone pending* | Pairing, TLS (`0600`), private-IP guard, `/api/ask`, `/ws` validated locally |
| 11 | Offline local functions work without internet | **PASS (automated + live CLI)** | Time/date, status, memory, allowlisted apps, and HUD commands verified offline |
| 12 | No API keys or secrets in logs or Git | **PASS (live verified)** | Clean `git log --all -p` scan, ignored `.env`/`data/`/`logs/`/`models/`, redacted `0600` log |
