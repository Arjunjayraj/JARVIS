"""JARVIS personal AI operating assistant entrypoint (Phases 1-8)."""

from __future__ import annotations

import argparse
import platform
import stat
import sys
from pathlib import Path

import psutil

from config.settings import PROJECT_ROOT, Settings, get_settings
from security.audit import audit_event, configure_logging


def _format_mode(path: Path) -> str:
    if not path.exists():
        return "missing"
    return oct(stat.S_IMODE(path.stat().st_mode))


def run_env_check(settings: Settings | None = None) -> int:
    """Validate runtime environment, permissions, resource limits, and safe config."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    logs_dir, data_dir = cfg.ensure_runtime_dirs()

    configure_logging(cfg, enable_console=False)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(str(PROJECT_ROOT))
    log_file = logs_dir / "jarvis.log"

    audit_event(
        action="env_check",
        actor="cli",
        status="ok",
        details={
            "python": platform.python_version(),
            "arch": platform.machine(),
            "ram_total_gb": round(mem.total / (1024**3), 2),
        },
    )

    summary = cfg.safe_summary()
    lines = [
        "JARVIS Environment Check (Phase 1: Foundation)",
        "=" * 48,
        f"Project Root     : {PROJECT_ROOT}",
        f"Python Version   : {platform.python_version()} ({sys.executable})",
        f"OS / Arch        : {platform.system()} {platform.mac_ver()[0]} ({platform.machine()})",
        f"CPU Cores        : {psutil.cpu_count(logical=False)} physical / {psutil.cpu_count(logical=True)} logical",
        f"CPU Thread Cap   : {cfg.cpu_threads}",
        f"Memory (RAM)     : {mem.available / (1024**3):.2f} GiB free / {mem.total / (1024**3):.2f} GiB total",
        f"Disk Free        : {disk.free / (1024**3):.1f} GiB",
        f"Permissions      : logs={_format_mode(logs_dir)} data={_format_mode(data_dir)} jarvis.log={_format_mode(log_file)}",
        f"AI Provider      : {summary['ai_provider']} (model={summary['gemini_model']}, key_configured={summary['gemini_api_key_configured']})",
        f"Cloud Fallbacks  : stt_cloud_fallback={summary['stt_cloud_fallback']}, allow_cloud_sensitive_data={summary['allow_cloud_sensitive_data']}",
        f"Android Bridge   : enabled={summary['android_enabled']} host={summary['android_host']}:{summary['android_port']}",
    ]
    print("\n".join(lines))
    return 0


def run_download_models(settings: Settings | None = None) -> int:
    """Download and verify local wake-word, Whisper STT, and Piper TTS models."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from voice.models import ensure_all_voice_models

    sherpa_files, oww_files, whisper_files, piper_files = ensure_all_voice_models(
        progress_cb=print
    )
    print("\nResolved local voice models:")
    print(f"  sherpa-onnx KWS dir : {sherpa_files.model_dir}")
    print(f"  sherpa-onnx encoder : {sherpa_files.encoder.name}")
    print(f"  sherpa-onnx decoder : {sherpa_files.decoder.name}")
    print(f"  sherpa-onnx joiner  : {sherpa_files.joiner.name}")
    print(f"  openWakeWord dir    : {oww_files.model_dir}")
    print(f"  openWakeWord model  : {oww_files.hey_jarvis.name}")
    print(f"  Whisper STT dir     : {whisper_files.model_dir}")
    print(f"  Whisper encoder     : {whisper_files.encoder.name}")
    print(f"  Whisper decoder     : {whisper_files.decoder.name}")
    print(f"  Piper TTS dir       : {piper_files.model_dir}")
    print(f"  Piper TTS voice     : {piper_files.model.name}")
    return 0


def run_check_mic(settings: Settings | None = None) -> int:
    """List microphone input devices and sample brief live audio."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from voice.listener import MicrophoneError, MicrophoneListener

    listener = MicrophoneListener()
    try:
        devices = listener.list_input_devices()
    except MicrophoneError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print("Available Microphone Input Devices")
    print("=" * 34)
    if not devices:
        print("  (none detected)")
    for dev in devices:
        marker = " [default]" if dev["is_default"] else ""
        print(
            f"  [{dev['index']}] {dev['name']}{marker} "
            f"(channels={dev['channels']}, rate={dev['default_samplerate']:.0f} Hz)"
        )

    result = listener.check_microphone_access()
    print("\nLive Capture Probe")
    print("-" * 18)
    if not result["ok"]:
        print(f"Status : FAILED ({result['error']})", file=sys.stderr)
        return 1

    print(f"Status : OK")
    print(f"Device : {result['device_name']}")
    print(f"Frames : {result['frames']} ({result['duration_sec']}s)")
    print(f"RMS    : {result['rms']}")
    print(f"Peak   : {result['peak']}")
    return 0


def run_listen_wake(
    settings: Settings | None = None,
    *,
    wake_word: str | None = None,
    engine: str | None = None,
    once: bool = False,
) -> int:
    """Start local microphone wake-word listening loop."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from voice.listener import CapturedAudio, MicrophoneError
    from voice.wake_word import (
        WakeWordDetection,
        WakeWordSession,
        create_wake_word_detector,
    )

    target_wake = wake_word if wake_word is not None else cfg.wake_word
    target_engine = engine if engine is not None else cfg.wake_word_engine

    def _on_wake_detected(det: WakeWordDetection) -> None:
        score_str = f"{det.score:.4f}" if det.score is not None else "n/a"
        print(
            f"[WAKE] Heard {det.keyword!r} ({det.engine}, score={score_str}) — "
            "listening for your command...",
            flush=True,
        )

    def _on_wake(det: WakeWordDetection, captured: CapturedAudio) -> None:
        print(
            f"[CAPTURED] duration={captured.duration_sec:.2f}s "
            f"speech={captured.speech_detected} timed_out={captured.timed_out} "
            "(Phase 3 STT/TTS not enabled yet)",
            flush=True,
        )

    print(
        f"Listening locally for wake word {target_wake!r} (engine={target_engine}, "
        f"once={once}). Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        with create_wake_word_detector(
            cfg, wake_word=target_wake, engine=target_engine
        ) as detector:
            session = WakeWordSession(cfg, detector)
            session.run_live(
                on_wake=_on_wake,
                on_wake_detected=_on_wake_detected,
                max_triggers=1 if once else None,
            )
    except KeyboardInterrupt:
        print("\nStopped listening.")
        return 0
    except MicrophoneError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def run_benchmark_wake(settings: Settings | None = None) -> int:
    """Benchmark local sherpa-onnx and openWakeWord engines on bundled WAVs + silence."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from voice.wake_word import benchmark_wake_word_engines

    report = benchmark_wake_word_engines(cfg)
    print(f"JARVIS Wake-Word Benchmark (cpu_threads={report['cpu_threads']})")
    print("=" * 72)
    print(
        f"{'Engine':<14} {'Load(ms)':>9} {'Frame(ms)':>10} {'RTF':>8} "
        f"{'Positives':>10} {'Sil. FP':>8} {'RSS(MB)':>9}"
    )
    print("-" * 72)
    for name in ("sherpa", "openwakeword"):
        stats = report[name]
        assert isinstance(stats, dict)
        pos = f"{stats['positive_detections']}/{stats['expected_positives']}"
        print(
            f"{name:<14} {stats['load_ms']:>9.2f} {stats['avg_frame_ms']:>10.3f} "
            f"{stats['rtf']:>8.4f} {pos:>10} {stats['silence_false_positives']:>8d} "
            f"{stats['rss_mb']:>9.2f}"
        )
    return 0


def run_speak(
    text: str,
    settings: Settings | None = None,
    *,
    tts_engine: str | None = None,
) -> int:
    """Synthesize and speak text aloud via the local TTS engine."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from voice.tts import create_tts_engine

    tts = create_tts_engine(cfg, engine=tts_engine)
    speech = tts.speak(text)
    print(
        f"[TTS] engine={speech.engine} duration={speech.duration_sec:.2f}s "
        f"inference={speech.inference_ms:.1f}ms | {text}"
    )
    return 0


def run_transcribe(
    wav_path: str,
    settings: Settings | None = None,
) -> int:
    """Transcribe a local 16-bit PCM WAV file using the offline Whisper STT model."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    target = Path(wav_path).expanduser()
    if not target.is_file():
        print(f"WAV file not found: {target}", file=sys.stderr)
        return 1

    from voice.stt import create_stt_engine
    from voice.wake_word import load_wav_float32

    audio, sample_rate = load_wav_float32(target)
    stt = create_stt_engine(cfg)
    result = stt.transcribe(audio, sample_rate=sample_rate)
    print(
        f"[STT] engine={result.engine} duration={result.duration_sec:.2f}s "
        f"inference={result.inference_ms:.1f}ms"
    )
    print(result.text)
    return 0


def run_memory_status(settings: Settings | None = None) -> int:
    """Display local SQLite memory DB path, permissions, and record counts."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from memory.store import MemoryStore

    db_path = cfg.resolve_path(cfg.db_path)
    with MemoryStore(db_path) as store:
        counts = store.stats()
    print("JARVIS Local SQLite Memory Status")
    print("=" * 34)
    print(f"DB Path         : {db_path}")
    print(f"Permissions     : {_format_mode(db_path)}")
    print(f"Messages        : {counts['messages']}")
    print(f"Facts           : {counts['facts']}")
    print(f"Open Reminders  : {counts['open_reminders']} (total={counts['total_reminders']})")
    return 0


def run_remember(raw_entry: str, settings: Settings | None = None) -> int:
    """Save a fact into local SQLite memory (KEY=VALUE or freeform note)."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from memory.store import MemoryStore

    if "=" in raw_entry:
        key, value = raw_entry.split("=", 1)
        category = "preference"
    else:
        words = raw_entry.strip().split()
        key = "note " + " ".join(words[:3]).lower()
        value = raw_entry.strip()
        category = "note"

    with MemoryStore(cfg.resolve_path(cfg.db_path)) as store:
        fact = store.set_fact(key, value, category=category)
    if fact.is_sensitive:
        print(f"Saved sensitive fact '{fact.key}' privately in local SQLite memory.")
    else:
        print(f"Saved: {fact.key} = {fact.value} (category={fact.category})")
    return 0


def run_list_facts(settings: Settings | None = None) -> int:
    """List saved personal facts from local SQLite memory."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from memory.store import MemoryStore

    with MemoryStore(cfg.resolve_path(cfg.db_path)) as store:
        facts = store.list_facts(include_sensitive=True)
    if not facts:
        print("No saved facts yet.")
        return 0
    print(f"Saved Facts ({len(facts)})")
    print("=" * 34)
    for fact in facts:
        display_val = "[SENSITIVE - stored privately]" if fact.is_sensitive else fact.value
        print(f"  - {fact.key}: {display_val} [{fact.category}]")
    return 0


def run_list_reminders(settings: Settings | None = None) -> int:
    """List open reminders from local SQLite memory."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from memory.store import MemoryStore

    with MemoryStore(cfg.resolve_path(cfg.db_path)) as store:
        reminders = store.list_reminders(status="open")
    if not reminders:
        print("No open reminders.")
        return 0
    print(f"Open Reminders ({len(reminders)})")
    print("=" * 34)
    for rem in reminders:
        due = f" ({rem.due_at})" if rem.due_at else ""
        print(f"  [#{rem.id}] {rem.title}{due}")
    return 0


def run_search_memory(query: str, settings: Settings | None = None) -> int:
    """Search saved facts and conversation history in local SQLite memory."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from memory.store import MemoryStore

    with MemoryStore(cfg.resolve_path(cfg.db_path)) as store:
        facts = store.search_facts(query, include_sensitive=True, limit=10)
        messages = store.search_messages(query, limit=10)
    print(f"Memory Search: {query!r}")
    print("=" * 34)
    print(f"Facts ({len(facts)}):")
    for fact in facts:
        display_val = "[SENSITIVE - stored privately]" if fact.is_sensitive else fact.value
        print(f"  - {fact.key}: {display_val}")
    print(f"Messages ({len(messages)}):")
    for msg in messages:
        print(f"  [{msg.created_at[:19]}] {msg.role}: {msg.content}")
    return 0


def run_automation_status(settings: Settings | None = None) -> int:
    """Display approved apps, allowed folders, and macOS automation security policy."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from automation.macos import MacOSController

    ctrl = MacOSController(cfg)
    print("JARVIS macOS Automation Status")
    print("=" * 34)
    print("Approved Apps:")
    for app in ctrl.approved_apps:
        print(f"  - {app}")
    print("Allowed Folders:")
    for folder in ctrl.allowed_roots:
        try:
            exists_label = "exists" if folder.exists() else "missing"
        except PermissionError:
            exists_label = "permission denied"
        print(f"  - {folder} ({exists_label})")
    print("Security Policy:")
    print("  - shell=True execution : disabled")
    print("  - URL scheme policy    : https:// only")
    print("  - Destructive deletes  : disabled")
    print("  - Audit logging        : enabled")
    return 0


def run_action(
    command_text: str,
    settings: Settings | None = None,
    *,
    dry_run: bool = False,
) -> int:
    """Execute one controlled macOS automation command from the CLI."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from automation.commands import AutomationCommandHandler
    from automation.macos import MacOSController

    ctrl = MacOSController(cfg, dry_run=dry_run)
    handler = AutomationCommandHandler(ctrl)
    reply = handler.try_handle(command_text)
    if reply is None:
        print(f"Unrecognized automation command: {command_text!r}", file=sys.stderr)
        return 1
    print(reply)
    return 0


def run_service_status(settings: Settings | None = None) -> int:
    """Print current status of the macOS LaunchAgent background service."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from core.service import LaunchAgentManager

    st = LaunchAgentManager(cfg).status()
    print("JARVIS Background Service Status")
    print("=" * 34)
    print(f"Label       : {st.label}")
    print(f"Installed   : {st.installed}")
    print(f"Loaded      : {st.loaded}")
    print(f"Running     : {st.running}")
    print(f"PID         : {st.pid if st.pid is not None else 'none'}")
    print(f"Memory RSS  : {f'{st.rss_mb:.2f} MB' if st.rss_mb is not None else 'n/a'}")
    if st.last_exit_code is not None:
        print(f"Last Exit   : {st.last_exit_code}")
    if st.app_bundle_path is not None:
        print(f"App Bundle  : {st.app_bundle_path}")
    print(f"Plist Path  : {st.plist_path}")
    print(f"Stdout Log  : {st.stdout_log}")
    print(f"Stderr Log  : {st.stderr_log}")
    return 0


def run_service_install(
    settings: Settings | None = None,
    *,
    engine: str | None = None,
    wake_word: str | None = None,
    tts_engine: str | None = None,
    offline: bool = False,
    load: bool = True,
) -> int:
    """Install JARVIS as a per-user macOS LaunchAgent background service."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from core.service import LaunchAgentManager

    mgr = LaunchAgentManager(cfg)
    res = mgr.install(
        engine=engine,
        wake_word=wake_word,
        tts_engine=tts_engine,
        offline=offline,
        load=load,
    )
    print(res.message, file=sys.stdout if res.ok else sys.stderr)
    if res.ok:
        print(f"Plist  : {res.plist_path}")
        print(f"Logs   : {mgr.stdout_log} | {mgr.stderr_log}")
        print(
            "Tip    : On first background run, grant Microphone access to Python in "
            "System Settings -> Privacy & Security -> Microphone if prompted."
        )
    return 0 if res.ok else 1


def run_service_action(action: str, settings: Settings | None = None) -> int:
    """Start, stop, or uninstall the JARVIS macOS LaunchAgent."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from core.service import LaunchAgentManager

    mgr = LaunchAgentManager(cfg)
    if action == "start":
        res = mgr.start()
    elif action == "stop":
        res = mgr.stop()
    elif action == "uninstall":
        res = mgr.uninstall()
    else:
        raise ValueError(f"Unknown service action: {action!r}")
    print(res.message, file=sys.stdout if res.ok else sys.stderr)
    return 0 if res.ok else 1


def run_daemon_mode(
    settings: Settings | None = None,
    *,
    engine: str | None = None,
    wake_word: str | None = None,
    tts_engine: str | None = None,
    voice_mode: str | None = None,
    provider: str | None = None,
    offline: bool = False,
    dry_run: bool = False,
    enable_automation: bool = True,
) -> int:
    """Run JARVIS as a persistent background daemon."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from core.service import run_daemon

    return run_daemon(
        cfg,
        engine=engine,
        wake_word=wake_word,
        tts_engine=tts_engine,
        voice_mode=voice_mode,
        provider=provider,
        offline=offline,
        dry_run=dry_run,
        enable_automation=enable_automation,
    )


def run_android_status(settings: Settings | None = None) -> int:
    """Display Android companion bridge configuration, bind check, and TLS cert status."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from android.tls import cert_fingerprint_sha256, validate_private_bind_host

    cert_path = cfg.resolve_path(cfg.tls_cert_path)
    key_path = cfg.resolve_path(cfg.tls_key_path)
    try:
        bind_status = f"valid ({validate_private_bind_host(cfg.android_host)})"
    except ValueError as exc:
        bind_status = f"REJECTED ({exc})"

    fp = cert_fingerprint_sha256(cert_path) if cert_path.is_file() else "not generated"
    print("JARVIS Secure Android Bridge Status")
    print("=" * 36)
    print(f"Enabled         : {cfg.android_enabled}")
    print(f"Bind Host       : {cfg.android_host}:{cfg.android_port} [{bind_status}]")
    print(f"TLS Cert        : {cert_path} ({_format_mode(cert_path)})")
    print(f"TLS Key         : {key_path} ({_format_mode(key_path)})")
    print(f"Fingerprint     : {fp}")
    print(f"Pairing TTL     : {cfg.pairing_ttl_sec}s")
    print(f"Session TTL     : {cfg.session_ttl_sec}s")
    print(f"Rate Limit      : {cfg.rate_limit_per_min}/min")
    return 0


def run_init_tls(
    settings: Settings | None = None,
    *,
    host: str | None = None,
) -> int:
    """Generate or verify the 0600 self-signed TLS certificate for the Android bridge."""
    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from android.tls import ensure_tls_certificate, validate_private_bind_host

    target_host = host if host is not None else cfg.android_host
    try:
        safe_host = validate_private_bind_host(target_host)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    info = ensure_tls_certificate(
        cfg.resolve_path(cfg.tls_cert_path),
        cfg.resolve_path(cfg.tls_key_path),
        bind_host=safe_host,
    )
    action = "Generated" if info.created else "Verified existing"
    print(f"{action} TLS certificate:")
    print(f"  Cert        : {info.cert_path} ({_format_mode(info.cert_path)})")
    print(f"  Key         : {info.key_path} ({_format_mode(info.key_path)})")
    print(f"  Fingerprint : {info.fingerprint_sha256}")
    return 0


def run_android_bridge(
    settings: Settings | None = None,
    *,
    allow_bridge: bool = False,
    host: str | None = None,
    port: int | None = None,
    provider: str | None = None,
    offline: bool = False,
    dry_run: bool = False,
    enable_automation: bool = True,
) -> int:
    """Start the private-VPN HTTPS + WebSocket Android companion bridge."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    if not cfg.android_enabled and not allow_bridge:
        print(
            "Android bridge is disabled by default (JARVIS_ANDROID_ENABLED=false).\n"
            "Set JARVIS_ANDROID_ENABLED=true in .env or pass --allow-android-bridge.",
            file=sys.stderr,
        )
        return 1

    from android.auth import PairingAuthManager
    from android.bridge import create_bridge_app
    from android.tls import ensure_tls_certificate, validate_private_bind_host
    from automation.macos import MacOSController
    from core.brain import JarvisBrain, create_llm_provider
    from memory.store import MemoryStore

    target_host = host if host is not None else cfg.android_host
    target_port = int(port if port is not None else cfg.android_port)
    try:
        safe_host = validate_private_bind_host(target_host)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    cert_info = ensure_tls_certificate(
        cfg.resolve_path(cfg.tls_cert_path),
        cfg.resolve_path(cfg.tls_key_path),
        bind_host=safe_host,
    )
    auth = PairingAuthManager(
        pairing_ttl_sec=cfg.pairing_ttl_sec,
        session_ttl_sec=cfg.session_ttl_sec,
    )
    pairing = auth.create_pairing_code()
    llm = None if offline else create_llm_provider(cfg, provider_override=provider)
    auto = MacOSController(cfg, dry_run=dry_run) if enable_automation else None

    print("JARVIS Secure Android Bridge Starting")
    print("=" * 38)
    print(f"URL             : https://{safe_host}:{target_port}")
    print(f"TLS Fingerprint : {cert_info.fingerprint_sha256}")
    print(f"Pairing Code    : {pairing.code} (valid {cfg.pairing_ttl_sec}s, one-time use)")
    print("Press Ctrl+C to stop.", flush=True)

    import uvicorn

    with MemoryStore(cfg.resolve_path(cfg.db_path)) as memory:
        brain = JarvisBrain(
            cfg,
            provider=llm,
            memory=memory,
            automation=auto,
            offline=offline,
            auto_init_provider=False,
        )
        app = create_bridge_app(
            cfg,
            brain=brain,
            auth_manager=auth,
            cert_fingerprint=cert_info.fingerprint_sha256,
        )
        uvicorn.run(
            app,
            host=safe_host,
            port=target_port,
            ssl_certfile=str(cert_info.cert_path),
            ssl_keyfile=str(cert_info.key_path),
            log_level="warning",
        )
    return 0


def run_ask(
    prompt: str,
    settings: Settings | None = None,
    *,
    provider: str | None = None,
    offline: bool = False,
    speak_reply: bool = False,
    tts_engine: str | None = None,
    dry_run: bool = False,
    enable_automation: bool = True,
) -> int:
    """Send a single text prompt to JarvisBrain and optionally speak the reply."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from automation.macos import MacOSController
    from core.brain import JarvisBrain, create_llm_provider
    from memory.store import MemoryStore

    llm = None if offline else create_llm_provider(cfg, provider_override=provider)
    auto = MacOSController(cfg, dry_run=dry_run) if enable_automation else None
    with MemoryStore(cfg.resolve_path(cfg.db_path)) as memory:
        brain = JarvisBrain(
            cfg,
            provider=llm,
            memory=memory,
            automation=auto,
            offline=offline,
            auto_init_provider=False,
        )
        res = brain.ask(prompt, for_voice=speak_reply)
    print(f"[AI] provider={res.provider} model={res.model} latency={res.latency_ms:.1f}ms")
    print(res.text)

    if speak_reply and res.text:
        from voice.tts import create_tts_engine

        tts = create_tts_engine(cfg, engine=tts_engine)
        tts.speak(res.text)
    return 0


def run_chat(
    settings: Settings | None = None,
    *,
    provider: str | None = None,
    offline: bool = False,
    speak_reply: bool = False,
    tts_engine: str | None = None,
    dry_run: bool = False,
    enable_automation: bool = True,
) -> int:
    """Start an interactive multi-turn text chat session with JarvisBrain."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from automation.macos import MacOSController
    from core.brain import JarvisBrain, create_llm_provider
    from memory.store import MemoryStore

    llm = None if offline else create_llm_provider(cfg, provider_override=provider)
    auto = MacOSController(cfg, dry_run=dry_run) if enable_automation else None
    tts = None
    if speak_reply:
        from voice.tts import create_tts_engine

        tts = create_tts_engine(cfg, engine=tts_engine)

    mode = (
        f"{llm.provider_name} ({llm.model_name})"
        if llm is not None
        else ("local-offline" if offline else "local-fallback (set GEMINI_API_KEY in .env for Gemini AI)")
    )
    print(f"JARVIS chat ready [ai={mode}, memory=sqlite]. Commands: /facts, /reminders, /clear, /exit")
    with MemoryStore(cfg.resolve_path(cfg.db_path)) as memory:
        brain = JarvisBrain(
            cfg,
            provider=llm,
            memory=memory,
            automation=auto,
            offline=offline,
            auto_init_provider=False,
        )
        try:
            while True:
                try:
                    user_line = input("You > ").strip()
                except EOFError:
                    print()
                    break
                if not user_line:
                    continue
                if user_line.lower() in ("/exit", "/quit", "exit", "quit"):
                    print("Goodbye!")
                    break
                if user_line.lower() == "/clear":
                    brain.clear_history(persist=True)
                    print("Conversation history cleared.")
                    continue
                if user_line.lower() == "/facts":
                    facts = memory.list_facts(include_sensitive=True)
                    if not facts:
                        print("No saved facts yet.")
                    for f in facts:
                        val = "[SENSITIVE]" if f.is_sensitive else f.value
                        print(f"  - {f.key}: {val}")
                    continue
                if user_line.lower() == "/reminders":
                    rems = memory.list_reminders(status="open")
                    if not rems:
                        print("No open reminders.")
                    for r in rems:
                        due = f" ({r.due_at})" if r.due_at else ""
                        print(f"  [#{r.id}] {r.title}{due}")
                    continue

                res = brain.ask(user_line, for_voice=speak_reply)
                print(f"JARVIS [{res.provider}, {res.latency_ms:.0f}ms] > {res.text}", flush=True)
                if tts is not None and res.text:
                    tts.speak(res.text)
        except KeyboardInterrupt:
            print("\nChat ended.")
    return 0


def run_hud_demo(settings: Settings | None = None) -> int:
    """Preview the Iron Man floating HUD and Siri-like minimized circular orb."""
    import time

    from ui.hud import HUDController

    cfg = settings if settings is not None else get_settings()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    print("Launching J.A.R.V.I.S. HUD demo (expanded -> orb -> expanded)...", flush=True)
    with HUDController(enabled=True) as hud:
        if not hud.start():
            print("Failed to launch HUD helper.", file=sys.stderr)
            return 1
        hud.show_wake("hey jarvis")
        hud.set_state("listening", user_text="Hey Jarvis", assistant_text="Yes? How can I help?")
        time.sleep(3.5)
        hud.set_state("thinking", user_text="Minimize your screen", assistant_text="Switching to orb mode…")
        time.sleep(1.0)
        hud.minimize()
        hud.set_state("speaking", assistant_text="Minimized to orb mode.")
        time.sleep(4.0)
        hud.expand()
        hud.set_state("listening", user_text="Expand screen", assistant_text="HUD restored.")
        time.sleep(2.5)
        hud.hide()
    print("HUD demo complete.")
    return 0


def run_voice_assistant(
    settings: Settings | None = None,
    *,
    wake_word: str | None = None,
    engine: str | None = None,
    tts_engine: str | None = None,
    voice_mode: str | None = None,
    provider: str | None = None,
    offline: bool = False,
    once: bool = False,
    enable_followup: bool = True,
    dry_run: bool = False,
    enable_automation: bool = True,
    enable_hud: bool | None = None,
) -> int:
    """Start the full local Siri/Alexa-style voice assistant loop."""
    cfg = settings if settings is not None else get_settings()
    cfg.apply_resource_limits()
    cfg.ensure_runtime_dirs()
    configure_logging(cfg, enable_console=False)

    from automation.macos import MacOSController
    from core.brain import JarvisBrain, _extract_real_key, create_llm_provider
    from memory.store import MemoryStore
    from ui.hud import HUDController
    from voice.assistant import VoiceAssistantLoop, VoiceTurn
    from voice.listener import MicrophoneError
    from voice.live_session import GeminiLiveVoiceSession
    from voice.stt import create_stt_engine
    from voice.tts import create_tts_engine
    from voice.wake_word import (
        WakeWordDetection,
        create_wake_word_detector,
        normalize_wake_phrases,
    )

    target_wake = wake_word if wake_word is not None else cfg.wake_word
    target_engine = engine if engine is not None else cfg.wake_word_engine
    target_tts = tts_engine if tts_engine is not None else cfg.tts_engine
    target_voice_mode = (
        voice_mode if voice_mode is not None else cfg.voice_mode
    ).strip().lower()
    use_hud = cfg.hud_enabled if enable_hud is None else bool(enable_hud)
    llm = None if offline else create_llm_provider(cfg, provider_override=provider)
    gemini_key = None if offline else _extract_real_key(cfg.gemini_api_key)
    use_live = target_voice_mode == "live" and gemini_key is not None
    auto = MacOSController(cfg, dry_run=dry_run) if enable_automation else None
    hud = HUDController(enabled=use_hud)
    ai_label = (
        f"gemini-live ({cfg.live_model}, voice={cfg.live_voice}, lang={cfg.live_language_mode})"
        if use_live
        else (
            f"{llm.provider_name} ({llm.model_name})"
            if llm is not None
            else ("local-offline" if offline else "local-offline (set GEMINI_API_KEY in .env for Gemini AI)")
        )
    )

    def _on_wake_detected(det: WakeWordDetection) -> None:
        hud.show_wake(det.keyword)
        score_str = f"{det.score:.4f}" if det.score is not None else "n/a"
        print(
            f"\n[WAKE] Heard {det.keyword!r} ({det.engine}, score={score_str})",
            flush=True,
        )

    def _on_turn(turn: VoiceTurn) -> None:
        tag = "FOLLOW-UP" if turn.is_followup else "TURN"
        print(f"  You    : {turn.user_text}", flush=True)
        print(
            f"  JARVIS : {turn.assistant_text} "
            f"[{tag} stt={turn.stt_ms:.0f}ms tts={turn.tts_ms:.0f}ms]",
            flush=True,
        )

    def _on_sleep(reason: str) -> None:
        hud.hide()
        print(
            f"[SLEEP] Returning to low-power standby (reason={reason}) — say {target_wake!r} anytime.",
            flush=True,
        )

    print(
        f"Starting JARVIS in low-power standby (wake={target_wake!r}, kws={target_engine}, "
        f"stt={cfg.stt_engine} [on-demand], tts={target_tts} [on-demand], "
        f"idle_unload={cfg.idle_unload_sec}s, hud={'on' if use_hud else 'off'}, "
        f"ai={ai_label}, memory=sqlite)...",
        flush=True,
    )
    wake_phrases = normalize_wake_phrases(target_wake)

    print(
        f"JARVIS ready. Say {target_wake!r} to wake "
        f"(auto-sleep on silence, followup={'on' if enable_followup else 'off'}, once={once}). "
        "Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        with hud, MemoryStore(cfg.resolve_path(cfg.db_path)) as memory, create_wake_word_detector(
            cfg, wake_word=target_wake, engine=target_engine
        ) as detector:
            brain = JarvisBrain(
                cfg,
                provider=llm,
                memory=memory,
                automation=auto,
                hud=hud,
                offline=offline,
                auto_init_provider=False,
            )
            live_session = (
                GeminiLiveVoiceSession(
                    cfg,
                    api_key=gemini_key,
                    memory=memory,
                    automation=auto,
                    hud=hud,
                )
                if use_live and gemini_key is not None
                else None
            )
            loop = VoiceAssistantLoop(
                cfg,
                detector=detector,
                stt_factory=lambda: create_stt_engine(cfg),
                tts_factory=lambda: create_tts_engine(cfg, engine=target_tts),
                responder=brain.respond_for_voice,
                stream_responder=brain.respond_for_voice_stream,
                live_session_handler=live_session.run_session if live_session is not None else None,
                wake_phrases=wake_phrases,
            )
            loop.run_live(
                on_wake_detected=_on_wake_detected,
                on_state_change=lambda st, ut, at: hud.set_state(
                    st, user_text=ut, assistant_text=at
                ),
                on_turn=_on_turn,
                on_sleep=_on_sleep,
                max_turns=1 if once else None,
                enable_followup=enable_followup and not once,
            )
    except KeyboardInterrupt:
        print("\nVoice assistant stopped.")
        return 0
    except MicrophoneError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jarvis",
        description=(
            "JARVIS Personal AI Operating Assistant (all Phases 1-8 complete)."
        ),
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Verify Python environment, hardware resources, directory permissions, and safe config.",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download local wake-word, Whisper STT, and Piper TTS models.",
    )
    parser.add_argument(
        "--check-mic",
        action="store_true",
        help="List microphone input devices and verify live local audio capture access.",
    )
    parser.add_argument(
        "--listen-wake",
        action="store_true",
        help="Start continuous local microphone listening for the configured wake word.",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Start Siri/Alexa-style voice assistant (wake word -> STT -> AI brain -> spoken TTS reply).",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        metavar="TEXT",
        help="Ask JarvisBrain a single question from the command line.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive multi-turn text chat with JarvisBrain.",
    )
    parser.add_argument(
        "--memory-status",
        action="store_true",
        help="Show local SQLite memory DB path, permissions, and record counts.",
    )
    parser.add_argument(
        "--remember",
        type=str,
        default=None,
        metavar="KEY=VALUE",
        help="Save a fact or note into local SQLite memory.",
    )
    parser.add_argument(
        "--facts",
        action="store_true",
        help="List saved personal facts from local SQLite memory.",
    )
    parser.add_argument(
        "--reminders",
        action="store_true",
        help="List open reminders from local SQLite memory.",
    )
    parser.add_argument(
        "--search-memory",
        type=str,
        default=None,
        metavar="QUERY",
        help="Search saved facts and conversation history in local SQLite memory.",
    )
    parser.add_argument(
        "--automation-status",
        action="store_true",
        help="Show approved apps, allowed folders, and macOS automation security policy.",
    )
    parser.add_argument(
        "--run-action",
        type=str,
        default=None,
        metavar="TEXT",
        help="Run a single controlled macOS automation command.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview macOS automation actions without executing them.",
    )
    parser.add_argument(
        "--no-automation",
        action="store_true",
        help="Disable macOS automation commands during --voice / --ask / --chat.",
    )
    parser.add_argument(
        "--android-status",
        action="store_true",
        help="Show Android companion bridge configuration, private-IP check, and TLS status.",
    )
    parser.add_argument(
        "--init-tls",
        action="store_true",
        help="Generate or verify the 0600 self-signed TLS certificate for the Android bridge.",
    )
    parser.add_argument(
        "--android-bridge",
        action="store_true",
        help="Start the HTTPS + WebSocket Android companion bridge on a private/VPN IP.",
    )
    parser.add_argument(
        "--allow-android-bridge",
        action="store_true",
        help="Temporarily allow --android-bridge when JARVIS_ANDROID_ENABLED=false.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Override bind host (must be loopback, private LAN, or private VPN IP).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override bind port for --android-bridge.",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run JARVIS persistently as a background daemon (used by LaunchAgent).",
    )
    parser.add_argument(
        "--service-install",
        action="store_true",
        help="Install JARVIS as a macOS LaunchAgent so it runs even after closing VS Code.",
    )
    parser.add_argument(
        "--no-load",
        action="store_true",
        help="Write the LaunchAgent plist without starting it immediately (used with --service-install).",
    )
    parser.add_argument(
        "--service-start",
        action="store_true",
        help="Start the installed JARVIS macOS LaunchAgent.",
    )
    parser.add_argument(
        "--service-stop",
        action="store_true",
        help="Stop the running JARVIS macOS LaunchAgent.",
    )
    parser.add_argument(
        "--service-status",
        action="store_true",
        help="Show status, PID, RAM usage, and log paths for the macOS LaunchAgent.",
    )
    parser.add_argument(
        "--service-uninstall",
        action="store_true",
        help="Stop and remove the JARVIS macOS LaunchAgent plist.",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Disable the floating Iron Man / J.A.R.V.I.S. HUD during --voice.",
    )
    parser.add_argument(
        "--hud-demo",
        action="store_true",
        help="Preview the floating Iron Man HUD and Siri-like circular orb animation.",
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "openai", "anthropic", "ollama"),
        default=None,
        help="Override configured AI provider (used with --voice / --ask / --chat).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable cloud AI calls and answer using local fast-paths only.",
    )
    parser.add_argument(
        "--speak-reply",
        action="store_true",
        help="Speak the AI reply aloud via TTS (used with --ask / --chat).",
    )
    parser.add_argument(
        "--speak",
        type=str,
        default=None,
        metavar="TEXT",
        help="Synthesize and speak TEXT aloud via the local TTS engine.",
    )
    parser.add_argument(
        "--transcribe",
        type=str,
        default=None,
        metavar="WAV_PATH",
        help="Transcribe a local 16-bit PCM WAV file using offline Whisper STT.",
    )
    parser.add_argument(
        "--wake-word",
        type=str,
        default=None,
        help="Override configured wake word phrase(s), comma-separated (used with --listen-wake / --voice).",
    )
    parser.add_argument(
        "--engine",
        choices=("sherpa", "openwakeword", "hybrid"),
        default=None,
        help="Override wake-word engine (used with --listen-wake / --voice).",
    )
    parser.add_argument(
        "--tts-engine",
        choices=("piper", "macos"),
        default=None,
        help="Override text-to-speech engine (used with --voice / --speak / --ask / --chat).",
    )
    parser.add_argument(
        "--voice-mode",
        choices=("live", "classic"),
        default=None,
        help="Voice conversation engine: 'live' (Gemini Live Audio like Nexus AI) or 'classic' (local Whisper + Piper).",
    )
    parser.add_argument(
        "--no-followup",
        action="store_true",
        help="Disable Alexa-style follow-up listening window after a spoken reply.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Stop after the first wake-word trigger or voice turn.",
    )
    parser.add_argument(
        "--benchmark-wake",
        action="store_true",
        help="Benchmark local sherpa-onnx and openWakeWord engines on test WAVs and silence.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check_env:
        return run_env_check()
    if args.download_models:
        return run_download_models()
    if args.check_mic:
        return run_check_mic()
    if args.memory_status:
        return run_memory_status()
    if args.remember is not None:
        return run_remember(args.remember)
    if args.facts:
        return run_list_facts()
    if args.reminders:
        return run_list_reminders()
    if args.search_memory is not None:
        return run_search_memory(args.search_memory)
    if args.automation_status:
        return run_automation_status()
    if args.run_action is not None:
        return run_action(args.run_action, dry_run=args.dry_run)
    if args.android_status:
        return run_android_status()
    if args.init_tls:
        return run_init_tls(host=args.host)
    if args.android_bridge:
        return run_android_bridge(
            allow_bridge=args.allow_android_bridge,
            host=args.host,
            port=args.port,
            provider=args.provider,
            offline=args.offline,
            dry_run=args.dry_run,
            enable_automation=not args.no_automation,
        )
    if args.daemon:
        return run_daemon_mode(
            engine=args.engine,
            wake_word=args.wake_word,
            tts_engine=args.tts_engine,
            voice_mode=args.voice_mode,
            provider=args.provider,
            offline=args.offline,
            dry_run=args.dry_run,
            enable_automation=not args.no_automation,
        )
    if args.service_install:
        return run_service_install(
            engine=args.engine,
            wake_word=args.wake_word,
            tts_engine=args.tts_engine,
            offline=args.offline,
            load=not args.no_load,
        )
    if args.service_start:
        return run_service_action("start")
    if args.service_stop:
        return run_service_action("stop")
    if args.service_status:
        return run_service_status()
    if args.service_uninstall:
        return run_service_action("uninstall")
    if args.hud_demo:
        return run_hud_demo()
    if args.ask is not None:
        return run_ask(
            args.ask,
            provider=args.provider,
            offline=args.offline,
            speak_reply=args.speak_reply,
            tts_engine=args.tts_engine,
            dry_run=args.dry_run,
            enable_automation=not args.no_automation,
        )
    if args.chat:
        return run_chat(
            provider=args.provider,
            offline=args.offline,
            speak_reply=args.speak_reply,
            tts_engine=args.tts_engine,
            dry_run=args.dry_run,
            enable_automation=not args.no_automation,
        )
    if args.speak is not None:
        return run_speak(args.speak, tts_engine=args.tts_engine)
    if args.transcribe is not None:
        return run_transcribe(args.transcribe)
    if args.voice:
        return run_voice_assistant(
            wake_word=args.wake_word,
            engine=args.engine,
            tts_engine=args.tts_engine,
            voice_mode=args.voice_mode,
            provider=args.provider,
            offline=args.offline,
            once=args.once,
            enable_followup=not args.no_followup,
            dry_run=args.dry_run,
            enable_automation=not args.no_automation,
            enable_hud=False if args.no_hud else None,
        )
    if args.listen_wake:
        return run_listen_wake(
            wake_word=args.wake_word,
            engine=args.engine,
            once=args.once,
        )
    if args.benchmark_wake:
        return run_benchmark_wake()

    parser.print_help()
    print(
        "\nStatus: All Phases 1-8 (Foundation, Wake Word & Mic, STT/TTS, AI Brain, SQLite Memory, "
        "macOS Automation, Android Bridge, Background LaunchAgent Service) are installed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
