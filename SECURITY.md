# SECURITY.md — JARVIS Security Architecture, Threat Model & Audit

This document describes the security controls, trust boundaries, threat model, audit findings, and operational security checklist for **JARVIS** (`~/Desktop/JARVIS`).

---

## 1. Security Principles & Trust Boundaries

JARVIS treats **spoken commands, external documents, network payloads, HUD messages, and AI model responses as untrusted input**.

```text
┌────────────────────┐      Local PCM (16 kHz)       ┌─────────────────────────────┐
│  MacBook Air Mic   │ ────────────────────────────► │ voice/wake_word.py & stt.py │
│  (Always local)    │   No continuous cloud audio   │ (sherpa-onnx, Whisper int8) │
└────────────────────┘                               └──────────────┬──────────────┘
                                                                    │ text (untrusted)
                                                                    ▼
┌────────────────────┐   VPN + TLS + Bearer Token    ┌─────────────────────────────┐
│  Android Companion │ ◄───────────────────────────► │ android/bridge.py           │
│  (Private VPN)     │  1-time pair / rate limit     │ (FastAPI HTTPS + WSS)       │
└────────────────────┘                               └──────────────┬──────────────┘
                                                                    │
                                                                    ▼
                                                     ┌─────────────────────────────┐
                                                     │ core/brain.py               │
                                                     │  ├─ memory/store.py (0600)  │
                                                     │  ├─ automation/macos.py     │
                                                     │  ├─ ui/hud.py (Swift IPC)   │
                                                     │  └─ security/privacy.py ────┼──► Cloud LLM (opt-in)
                                                     └─────────────────────────────┘
```

### Untrusted Input Policy
1. **No AI self-authorization:** An LLM response can never execute shell commands, bypass app allowlists, or escalate permissions.
2. **Zero arbitrary shell execution:** `automation/macos.py` never uses `shell=True`, `sudo`, or AI-generated shell scripts. Every command is invoked via explicit `argv` lists (`/usr/bin/open`, `/usr/bin/osascript` with fixed scripts and `argv` arguments).
3. **Fail-closed defaults:** Cloud STT fallback, sensitive cloud data egress, and the Android bridge are all **disabled by default** (`false`).
4. **No credential access:** JARVIS never reads macOS Keychain items, browser cookies, saved passwords, or authentication tokens.

---

## 2. Mandatory Security Controls Mapping

| # | Control | Implementation |
|---|---|---|
| 1 | Environment-based secrets | `config/settings.py` (`SecretStr` masking, `.env` loading, placeholder-only `.env.example`) |
| 2 | Git hygiene | `.gitignore` blocks `.env`, `data/*.db`, `data/*.key`/`.crt`/`.pem`, `logs/*.log`, `models/*.onnx`, and `*.pid` |
| 3 | Input validation | Pydantic models (`PairRequest`, `AskRequest`), WebSocket JSON & 4,000-char length enforcement (`android/bridge.py`), filename sanitization (`_sanitize_filename`), HUD state allowlist (`ui/hud.html`) |
| 4 | Authentication | One-time 12-char pairing codes with `hmac.compare_digest`, TTL expiry, and SHA-256-hashed bearer tokens (`android/auth.py`) |
| 5 | Authorization | Per-device session checks on `/api/ask`, `/api/status`, `/api/logout`, and `/ws`; immediate session revocation |
| 6 | Secure communication | RSA-2048 self-signed TLS cert (`0600`, `android/tls.py`), loopback/RFC1918/Tailscale-CGNAT (`100.64.0.0/10`) bind guard rejecting `0.0.0.0` and public IPs |
| 7 | API rate limiting | Thread-safe 60-second sliding-window rate limiter on `/api/pair`, `/api/ask`, and `/ws` (`android/auth.py`) |
| 8 | Logging without secrets | `SecretRedactingFilter` scrubs configured secrets, `AIza...`, `sk-...`, `Bearer` tokens, and inline `api_key`/`password`/`secret`/`token` values in messages and `%s` args (`security/audit.py`) |
| 9 | Safe exception handling | Graceful fallback on offline/cloud errors, mic errors, invalid JSON frames, and HUD launch failures without exposing stack traces or credentials |
| 10 | Dependency review | Minimal pinned `requirements.txt`; prebuilt macOS `x86_64` wheels (`sentencepiece>=0.2,<0.2.3`, `cryptography>=42,<49`) with zero unnecessary PyTorch bloat |
| 11 | Permission boundaries | Explicit `JARVIS_APPROVED_APPS` allowlist, HTTPS-only URL policy, canonical path sandbox (`Path.resolve().relative_to()`), owner-only `0700` dirs / `0600` files |
| 12 | Data minimization | Local wake-word and Whisper STT processing; no continuous audio streaming; `security/privacy.py` blocks secrets/PII from cloud AI |
| 13 | Secure defaults | `JARVIS_STT_CLOUD_FALLBACK=false`, `JARVIS_ALLOW_CLOUD_SENSITIVE_DATA=false`, `JARVIS_ANDROID_ENABLED=false`, `JARVIS_ANDROID_HOST=127.0.0.1` |
| 14 | Local privacy controls | `--offline` mode, `is_sensitive` memory flag excluded from cloud context, local SQLite `0600` storage, LaunchAgent plist contains zero secrets |

---

## 3. Threat Model (9 Required Threats)

| Threat | Attack Vector | Implemented Controls | Verification | Residual Risk / Limitation |
|---|---|---|---|---|
| **1. Unauthorized device access** | Rogue device on LAN/internet probes the bridge or reuses an old pairing code | Bridge disabled by default; `validate_private_bind_host()` rejects `0.0.0.0` and public IPs; single-use TTL pairing codes (`hmac.compare_digest`); SHA-256-hashed bearer tokens; `/api/logout` revocation; rate limiting | `test_phase7_android.py`, `test_phase9_security_acceptance.py` | Physical access to an unlocked Mac or active paired phone grants access until revoked |
| **2. Prompt injection** | Malicious text/voice instructs AI to "ignore previous instructions" and execute commands | AI cannot invoke arbitrary shell commands; automation runs strictly through deterministic parsers and allowlists; untrusted URLs/paths rejected independently by `MacOSController` | `test_prompt_injection_and_unauthorized_commands_rejected` | Cloud LLM text output itself can still be persuaded to say unexpected things, though it cannot execute unauthorized tools |
| **3. Malicious voice commands** | Spoken command attempts to open `Terminal`, run `rm -rf /`, or visit `file://` / `javascript://` | App allowlist (`open_app`), HTTPS-only scheme check (`open_url`), explicit URL-before-app parser ordering (`automation/commands.py`), no shell execution path | `test_phase6_automation.py`, `test_phase9_security_acceptance.py` | Background TV/audio saying *"Jarvis, open Safari"* could trigger an *approved* low-risk app; use `--no-automation` or lock screen when unattended |
| **4. Malicious files / path traversal** | `../`, `/etc`, symlink escapes, or malicious archive entries during model download | `Path.resolve()` + `relative_to(root)` sandbox in `MacOSController`; `_sanitize_filename()`; `_safe_extract_tar_bz2()` rejects traversal, absolute paths, and symlinks; HTTPS-only downloads | `test_phase2_voice.py`, `test_phase6_automation.py`, `test_phase9_security_acceptance.py` | Symlinks placed *inside* allowed folders pointing to another allowed subfolder remain permitted by design |
| **5. AI tool misuse** | Model hallucinates actions or requests disallowed tools | Deterministic command handlers execute actions *before* LLM fallback; system prompt instructs AI never to claim unexecuted actions; destructive tools (delete files, `sudo`, install packages) are not exposed | `test_phase6_automation.py`, `test_phase9_security_acceptance.py` | Natural-language phrasing outside regex patterns falls through to conversational Q&A (safe fail-closed) |
| **6. API key & secret exposure** | Keys leak into logs, Git commits, `repr()`, LaunchAgent plist, or cloud prompts | `SecretStr` masking, `SecretRedactingFilter` on logger & handlers (`0600` log file), `.gitignore`, `security/privacy.py` egress scanner (API keys, private keys, passwords, SSNs, Luhn cards), secret-free LaunchAgent plist | `test_phase1_foundation.py`, `test_phase4_brain.py`, `test_phase5_memory.py`, `test_phase8_service.py`, `test_phase9_security_acceptance.py` | User copying `.env` outside `~/Desktop/JARVIS` or disabling redaction bypasses local guards; rotate keys immediately if exposed |
| **7. Network interception (MITM)** | Eavesdropping on Android ↔ MacBook traffic over Wi-Fi | TLS (`RSA-2048`, `0600` key) with SHA-256 certificate fingerprint; private VPN recommended (Tailscale / WireGuard / OpenVPN); `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store` | `test_phase7_android.py` | Self-signed certificates require users to verify the SHA-256 fingerprint on first trust |
| **8. Unauthorized automation / privilege escalation** | Attempt to run `sudo`, modify system settings, or invoke arbitrary AppleScript | Zero `sudo` usage; fixed `osascript` scripts using `argv` (no string interpolation); LaunchAgent runs strictly as the logged-in user (no root daemon) | `test_phase6_automation.py`, `test_phase8_service.py` | macOS Automation/Microphone TCC permissions are granted per app bundle (`JARVIS.app` / Terminal / VS Code) |
| **9. Accidental destructive operations** | Voice misrecognition triggers file deletion or overwrites important data | No file-deletion, package-install, or system-setting modification commands are implemented (fail-closed); `create_note_file` writes sanitized `.txt` files inside allowed folders only; `--dry-run` preview supported | `test_phase6_automation.py`, `test_phase9_security_acceptance.py` | Future destructive features, if ever added, must implement an explicit out-of-band confirmation gate before execution |

---

## 4. Android OS & Network Security Constraints

- **Background wake-word limitation:** Modern Android (12+) prevents third-party background apps from continuously holding the microphone for a custom wake word due to `FOREGROUND_SERVICE_MICROPHONE` restrictions, Doze mode, and OS battery killers. JARVIS does **not** attempt to bypass these OS rules.
- **Recommended deployment:** Use the HTTPS/WSS companion bridge over a **private VPN** (Tailscale, WireGuard, or OpenVPN) — never expose port `8443` directly to the public internet via router port forwarding.

---

## 5. Phase 9 Security Audit Findings & Hardening Applied

1. **Fixed — HUD State Class Allowlist (`ui/hud.html`):**
   - `window.jarvisUpdate` previously interpolated `payload.state` directly into `document.body.classList.add("state-" + payload.state)`. Hardened to validate against `["listening", "thinking", "speaking", "standby"]` before updating CSS classes and status badge text. Transcript updates use `.textContent` exclusively (no `.innerHTML`).
2. **Fixed — WebSocket Input Validation (`android/bridge.py`):**
   - `/ws` previously lacked an explicit max message length check (unlike `AskRequest`'s `max_length=4000`) and did not catch malformed non-JSON payloads. Added `ValueError` handling returning `{"type": "error", "detail": "Invalid JSON payload."}` and enforced the 4,000-character limit.
3. **Advisory Note — WebSocket Token Passing:**
   - `/ws` supports `Authorization: Bearer <token>` (preferred) as well as `?token=` query parameter fallback for browser WebSocket clients that cannot set custom headers. When using CLI/Termux clients, always send the `Authorization` header so tokens never appear in URL logs.
4. **Advisory Note — macOS Desktop TCC Prompts:**
   - The macOS LaunchAgent uses `JARVIS.app` in `~/Library/Application Support/JARVIS` to avoid `EX_CONFIG 78` errors when launching binaries located inside `~/Desktop`.

---

## 6. Operational Security Checklist

- [ ] Copy `.env.example` → `.env` and ensure `chmod 600 .env`.
- [ ] Run `main.py --check-env` and confirm `logs=0o700`, `data=0o700`, `jarvis.log=0o600`.
- [ ] Confirm `JARVIS_STT_CLOUD_FALLBACK=false` and `JARVIS_ALLOW_CLOUD_SENSITIVE_DATA=false` unless intentionally changed.
- [ ] Keep `JARVIS_ANDROID_ENABLED=false` when not actively using the Android bridge; bind only to `127.0.0.1` or your private VPN IP when enabled.
- [ ] Rotate API keys immediately if ever pasted into chat, screenshots, or committed to Git.
- [ ] Periodically run `pytest -v tests/test_phase9_security_acceptance.py` and verify `git status` shows no `.env`, `data/*.db`, `data/*.key`, or `logs/*.log` files.
