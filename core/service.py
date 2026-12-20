"""Phase 8 macOS LaunchAgent background service, RAM watchdog, and resilient daemon."""

from __future__ import annotations

import gc
import logging
import os
import plistlib
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import psutil

from config.settings import PROJECT_ROOT, Settings
from security.audit import audit_event

logger = logging.getLogger("jarvis.core.service")

SERVICE_LABEL = "com.jarvis.assistant"
DEFAULT_PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{SERVICE_LABEL}.plist"
_PID_RE = re.compile(r"\bpid\s*=\s*(\d+)")


@dataclass(frozen=True)
class ServiceActionResult:
    """Result of a LaunchAgent install/start/stop/uninstall action."""

    ok: bool
    action: str
    message: str
    plist_path: Path | None = None


@dataclass(frozen=True)
class ServiceStatus:
    """Current installation and runtime status of the macOS LaunchAgent."""

    label: str
    installed: bool
    loaded: bool
    running: bool
    pid: int | None
    rss_mb: float | None
    plist_path: Path
    stdout_log: Path
    stderr_log: Path


def _ensure_private_log_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    if not path.exists():
        fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
    os.chmod(path, 0o600)


def build_launchagent_plist(
    settings: Settings,
    *,
    python_executable: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    engine: str | None = None,
    wake_word: str | None = None,
    tts_engine: str | None = None,
    offline: bool = False,
) -> dict[str, object]:
    """Build a secret-free macOS LaunchAgent plist dictionary."""
    py_exe = Path(python_executable) if python_executable is not None else Path(sys.executable)
    args = [str(py_exe), str(project_root / "main.py"), "--daemon"]
    if engine:
        args.extend(["--engine", engine])
    if wake_word:
        args.extend(["--wake-word", wake_word])
    if tts_engine:
        args.extend(["--tts-engine", tts_engine])
    if offline:
        args.append("--offline")

    threads = str(settings.cpu_threads)
    logs_dir = project_root / "logs"
    # Never place API keys or secrets inside the plist; daemon loads .env at runtime.
    return {
        "Label": SERVICE_LABEL,
        "ProgramArguments": args,
        "WorkingDirectory": str(project_root),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 10,
        "ProcessType": "Interactive",
        "EnvironmentVariables": {
            "OMP_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "PYTHONUNBUFFERED": "1",
        },
        "StandardOutPath": str(logs_dir / "service.out.log"),
        "StandardErrorPath": str(logs_dir / "service.err.log"),
    }


class LaunchAgentManager:
    """Manages installation and lifecycle of JARVIS as a per-user macOS LaunchAgent."""

    def __init__(
        self,
        settings: Settings,
        *,
        plist_path: Path = DEFAULT_PLIST_PATH,
        project_root: Path = PROJECT_ROOT,
        python_executable: Path | None = None,
    ) -> None:
        self.settings = settings
        self.plist_path = Path(plist_path).expanduser()
        self.project_root = Path(project_root).expanduser()
        self.python_executable = (
            Path(python_executable) if python_executable is not None else Path(sys.executable)
        )
        self.stdout_log = self.project_root / "logs" / "service.out.log"
        self.stderr_log = self.project_root / "logs" / "service.err.log"
        self.pid_file = self.project_root / "data" / "jarvis.pid"

    @staticmethod
    def _gui_domain() -> str:
        return f"gui/{os.getuid()}"

    def _run_launchctl(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        cmd = ["/bin/launchctl", *args]
        try:
            return subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (PermissionError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=1,
                stdout="",
                stderr=str(exc),
            )

    def install(
        self,
        *,
        engine: str | None = None,
        wake_word: str | None = None,
        tts_engine: str | None = None,
        offline: bool = False,
        load: bool = True,
    ) -> ServiceActionResult:
        _ensure_private_log_file(self.stdout_log)
        _ensure_private_log_file(self.stderr_log)

        payload = build_launchagent_plist(
            self.settings,
            python_executable=self.python_executable,
            project_root=self.project_root,
            engine=engine,
            wake_word=wake_word,
            tts_engine=tts_engine,
            offline=offline,
        )
        xml_bytes = plistlib.dumps(payload, fmt=plistlib.FMT_XML)

        self.plist_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.plist_path.with_suffix(".plist.tmp")
        fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(xml_bytes)
        os.chmod(tmp_path, 0o600)
        tmp_path.replace(self.plist_path)

        audit_event(
            action="service_installed",
            actor="service",
            status="ok",
            details={"label": SERVICE_LABEL, "load": load},
        )
        if not load:
            return ServiceActionResult(
                ok=True,
                action="install",
                message=f"Installed LaunchAgent plist at {self.plist_path} (not loaded).",
                plist_path=self.plist_path,
            )

        # Unload any stale registration before starting cleanly.
        self._run_launchctl(["bootout", f"{self._gui_domain()}/{SERVICE_LABEL}"])
        start_res = self.start()
        if not start_res.ok:
            return ServiceActionResult(
                ok=False,
                action="install",
                message=f"Plist written to {self.plist_path}, but failed to start: {start_res.message}",
                plist_path=self.plist_path,
            )
        return ServiceActionResult(
            ok=True,
            action="install",
            message=f"Installed and started {SERVICE_LABEL}. JARVIS will keep running after closing VS Code.",
            plist_path=self.plist_path,
        )

    def start(self) -> ServiceActionResult:
        try:
            exists = self.plist_path.is_file()
        except PermissionError as exc:
            return ServiceActionResult(
                ok=False,
                action="start",
                message=f"Permission denied accessing {self.plist_path}: {exc}",
                plist_path=self.plist_path,
            )
        if not exists:
            return ServiceActionResult(
                ok=False,
                action="start",
                message=f"LaunchAgent not installed ({self.plist_path} missing). Run --service-install first.",
                plist_path=self.plist_path,
            )

        domain = self._gui_domain()
        proc = self._run_launchctl(["bootstrap", domain, str(self.plist_path)])
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            # Already loaded -> kickstart cleanly
            kick = self._run_launchctl(["kickstart", "-k", f"{domain}/{SERVICE_LABEL}"])
            if kick.returncode != 0:
                kick_err = (kick.stderr or kick.stdout or err or f"exit {proc.returncode}").strip()
                return ServiceActionResult(
                    ok=False,
                    action="start",
                    message=f"Failed to start {SERVICE_LABEL}: {kick_err}",
                    plist_path=self.plist_path,
                )

        audit_event(action="service_started", actor="service", status="ok", details={"label": SERVICE_LABEL})
        return ServiceActionResult(
            ok=True,
            action="start",
            message=f"Started {SERVICE_LABEL}.",
            plist_path=self.plist_path,
        )

    def stop(self) -> ServiceActionResult:
        domain = self._gui_domain()
        proc = self._run_launchctl(["bootout", f"{domain}/{SERVICE_LABEL}"])
        if proc.returncode != 0 and self.plist_path.is_file():
            proc = self._run_launchctl(["bootout", domain, str(self.plist_path)])

        audit_event(action="service_stopped", actor="service", status="ok", details={"label": SERVICE_LABEL})
        return ServiceActionResult(
            ok=True,
            action="stop",
            message=f"Stopped {SERVICE_LABEL}.",
            plist_path=self.plist_path,
        )

    def uninstall(self) -> ServiceActionResult:
        self.stop()
        removed = False
        if self.plist_path.exists():
            self.plist_path.unlink()
            removed = True
        audit_event(
            action="service_uninstalled",
            actor="service",
            status="ok",
            details={"label": SERVICE_LABEL, "removed": removed},
        )
        msg = (
            f"Uninstalled {SERVICE_LABEL} and removed {self.plist_path}."
            if removed
            else f"{SERVICE_LABEL} was not installed."
        )
        return ServiceActionResult(
            ok=True,
            action="uninstall",
            message=msg,
            plist_path=self.plist_path,
        )

    def status(self) -> ServiceStatus:
        try:
            installed = self.plist_path.is_file()
        except PermissionError:
            installed = False

        loaded = False
        pid: int | None = None
        proc = self._run_launchctl(["print", f"{self._gui_domain()}/{SERVICE_LABEL}"])
        if proc.returncode == 0:
            loaded = True
            match = _PID_RE.search(proc.stdout or "")
            if match:
                pid = int(match.group(1))

        if pid is None and self.pid_file.is_file():
            try:
                raw_pid = self.pid_file.read_text(encoding="utf-8").strip()
                if raw_pid.isdigit():
                    candidate = int(raw_pid)
                    if psutil.pid_exists(candidate):
                        pid = candidate
            except OSError:
                pass

        running = False
        rss_mb: float | None = None
        if pid is not None:
            try:
                p = psutil.Process(pid)
                if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                    running = True
                    rss_mb = round(p.memory_info().rss / (1024 * 1024), 2)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                running = False
                pid = None

        return ServiceStatus(
            label=SERVICE_LABEL,
            installed=installed,
            loaded=loaded,
            running=running,
            pid=pid,
            rss_mb=rss_mb,
            plist_path=self.plist_path,
            stdout_log=self.stdout_log,
            stderr_log=self.stderr_log,
        )


class MemoryWatchdog:
    """Monitors daemon RSS memory and triggers a clean restart if limit is exceeded."""

    def __init__(
        self,
        *,
        max_ram_mb: int,
        stop_event: threading.Event,
        check_interval_sec: float = 15.0,
        consecutive_breaches: int = 2,
        rss_provider: Callable[[], float] | None = None,
    ) -> None:
        self.max_ram_mb = float(max_ram_mb)
        self.stop_event = stop_event
        self.check_interval_sec = max(0.05, float(check_interval_sec))
        self.consecutive_breaches = max(1, int(consecutive_breaches))
        self._rss_provider = rss_provider if rss_provider is not None else self._default_rss_mb
        self._internal_stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._breaches = 0
        self.triggered = False

    @staticmethod
    def _default_rss_mb() -> float:
        return psutil.Process().memory_info().rss / (1024 * 1024)

    def check_once(self) -> float:
        rss_mb = float(self._rss_provider())
        if rss_mb >= self.max_ram_mb * 0.90:
            logger.warning("Daemon RAM high (%.1f / %.1f MB); running gc.collect().", rss_mb, self.max_ram_mb)
            gc.collect()
        if rss_mb >= self.max_ram_mb:
            self._breaches += 1
            if self._breaches >= self.consecutive_breaches:
                self.triggered = True
                audit_event(
                    action="daemon_ram_limit_exceeded",
                    actor="daemon",
                    status="warning",
                    details={"rss_mb": round(rss_mb, 2), "max_ram_mb": self.max_ram_mb},
                )
                self.stop_event.set()
        else:
            self._breaches = 0
        return rss_mb

    def _loop(self) -> None:
        while not self._internal_stop.is_set() and not self.stop_event.is_set():
            self.check_once()
            self._internal_stop.wait(timeout=self.check_interval_sec)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="jarvis-ram-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._internal_stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _write_pid_file(pid_file: Path) -> None:
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(pid_file.parent, 0o700)
    fd = os.open(pid_file, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(f"{os.getpid()}\n")
    os.chmod(pid_file, 0o600)


def run_daemon(
    settings: Settings,
    *,
    engine: str | None = None,
    wake_word: str | None = None,
    tts_engine: str | None = None,
    provider: str | None = None,
    offline: bool = False,
    dry_run: bool = False,
    enable_automation: bool = True,
    stop_event: threading.Event | None = None,
    pid_file: Path | None = None,
    voice_runner: Callable[[threading.Event], None] | None = None,
) -> int:
    """Run JARVIS persistently in the background with signal handling and RAM watchdog."""
    settings.apply_resource_limits()
    settings.ensure_runtime_dirs()
    local_stop = stop_event if stop_event is not None else threading.Event()
    target_pid = Path(pid_file) if pid_file is not None else settings.data_dir / "jarvis.pid"

    def _handle_signal(signum: int, frame: object) -> None:
        logger.info("Daemon received signal %s; shutting down cleanly.", signum)
        local_stop.set()

    prev_term = None
    prev_int = None
    if threading.current_thread() is threading.main_thread():
        prev_term = signal.signal(signal.SIGTERM, _handle_signal)
        prev_int = signal.signal(signal.SIGINT, _handle_signal)

    _write_pid_file(target_pid)
    watchdog = MemoryWatchdog(max_ram_mb=settings.max_ram_mb, stop_event=local_stop)
    watchdog.start()
    audit_event(
        action="daemon_started",
        actor="daemon",
        status="ok",
        details={"pid": os.getpid(), "max_ram_mb": settings.max_ram_mb},
    )

    bridge_server = None
    bridge_thread: threading.Thread | None = None
    try:
        if voice_runner is not None:
            voice_runner(local_stop)
            return 0

        from automation.macos import MacOSController
        from core.brain import JarvisBrain, create_llm_provider
        from memory.store import MemoryStore
        from voice.assistant import VoiceAssistantLoop
        from voice.listener import MicrophoneError
        from voice.stt import create_stt_engine
        from voice.tts import create_tts_engine
        from voice.wake_word import create_wake_word_detector, normalize_wake_phrases

        target_wake = wake_word if wake_word is not None else settings.wake_word
        target_engine = engine if engine is not None else settings.wake_word_engine
        target_tts = tts_engine if tts_engine is not None else settings.tts_engine
        llm = None if offline else create_llm_provider(settings, provider_override=provider)
        auto = MacOSController(settings, dry_run=dry_run) if enable_automation else None

        wake_phrases = normalize_wake_phrases(target_wake)

        with MemoryStore(settings.resolve_path(settings.db_path)) as memory, create_wake_word_detector(
            settings, wake_word=target_wake, engine=target_engine
        ) as detector:
            brain = JarvisBrain(
                settings,
                provider=llm,
                memory=memory,
                automation=auto,
                offline=offline,
                auto_init_provider=False,
            )

            if settings.android_enabled:
                import uvicorn

                from android.auth import PairingAuthManager
                from android.bridge import create_bridge_app
                from android.tls import ensure_tls_certificate, validate_private_bind_host

                safe_host = validate_private_bind_host(settings.android_host)
                cert_info = ensure_tls_certificate(
                    settings.resolve_path(settings.tls_cert_path),
                    settings.resolve_path(settings.tls_key_path),
                    bind_host=safe_host,
                )
                auth = PairingAuthManager(
                    pairing_ttl_sec=settings.pairing_ttl_sec,
                    session_ttl_sec=settings.session_ttl_sec,
                )
                pairing = auth.create_pairing_code()
                print(
                    f"[DAEMON] Android bridge active at https://{safe_host}:{settings.android_port} "
                    f"| pairing={pairing.code} | fp={cert_info.fingerprint_sha256}",
                    flush=True,
                )
                app = create_bridge_app(
                    settings,
                    brain=brain,
                    auth_manager=auth,
                    cert_fingerprint=cert_info.fingerprint_sha256,
                )
                uv_config = uvicorn.Config(
                    app,
                    host=safe_host,
                    port=settings.android_port,
                    ssl_certfile=str(cert_info.cert_path),
                    ssl_keyfile=str(cert_info.key_path),
                    log_level="warning",
                )
                bridge_server = uvicorn.Server(uv_config)
                bridge_thread = threading.Thread(
                    target=bridge_server.run,
                    name="jarvis-android-bridge",
                    daemon=True,
                )
                bridge_thread.start()

            loop = VoiceAssistantLoop(
                settings,
                detector=detector,
                stt_factory=lambda: create_stt_engine(settings),
                tts_factory=lambda: create_tts_engine(settings, engine=target_tts),
                responder=brain.respond_for_voice,
                wake_phrases=wake_phrases,
            )
            print(
                f"[DAEMON] JARVIS standby ready (pid={os.getpid()}, wake={target_wake!r}, "
                f"engine={target_engine}, tts={target_tts}, idle_unload={settings.idle_unload_sec}s).",
                flush=True,
            )
            while not local_stop.is_set():
                try:
                    loop.run_live(
                        on_sleep=lambda reason: print(
                            f"[DAEMON] Standby ({reason}); waiting for wake word.",
                            flush=True,
                        ),
                        stop_event=local_stop,
                        enable_followup=True,
                    )
                except MicrophoneError as exc:
                    logger.warning("Microphone unavailable in daemon; retrying in 5s: %s", exc)
                    local_stop.wait(timeout=5.0)
        return 0
    finally:
        if bridge_server is not None:
            bridge_server.should_exit = True
        if bridge_thread is not None:
            bridge_thread.join(timeout=3.0)
        watchdog.stop()
        if target_pid.exists():
            try:
                target_pid.unlink()
            except OSError:
                pass
        if prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)
        if prev_int is not None:
            signal.signal(signal.SIGINT, prev_int)
        audit_event(
            action="daemon_stopped",
            actor="daemon",
            status="ok",
            details={"pid": os.getpid(), "watchdog_triggered": watchdog.triggered},
        )
