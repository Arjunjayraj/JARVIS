"""Phase 8 offline tests for macOS LaunchAgent service, RAM watchdog, and daemon lifecycle."""

from __future__ import annotations

import os
import plistlib
import stat
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

from config.settings import PROJECT_ROOT, Settings
from core.service import (
    SERVICE_LABEL,
    LaunchAgentManager,
    MemoryWatchdog,
    build_launchagent_plist,
    run_daemon,
)
from security.audit import configure_logging


def _ok_proc(stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def test_build_launchagent_plist_structure_and_no_secrets() -> None:
    secret_key = "AIzaSySecretMustNeverEnterPlist123456"
    cfg = Settings(_env_file=None, GEMINI_API_KEY=secret_key, JARVIS_CPU_THREADS=2)
    plist_dict = build_launchagent_plist(
        cfg,
        python_executable=Path("/opt/venv/bin/python"),
        project_root=Path("/tmp/JARVIS"),
        engine="hybrid",
        wake_word="jarvis",
        tts_engine="piper",
        offline=False,
    )
    assert plist_dict["Label"] == SERVICE_LABEL
    assert plist_dict["RunAtLoad"] is True
    assert plist_dict["KeepAlive"] == {"SuccessfulExit": False}
    args = plist_dict["ProgramArguments"]
    assert args == [
        "/opt/venv/bin/python",
        "/tmp/JARVIS/main.py",
        "--daemon",
        "--engine",
        "hybrid",
        "--wake-word",
        "jarvis",
        "--tts-engine",
        "piper",
    ]
    env_vars = plist_dict["EnvironmentVariables"]
    assert env_vars["OMP_NUM_THREADS"] == "2"  # type: ignore[index]
    # Secrets must never be embedded in LaunchAgent XML.
    assert secret_key not in str(plist_dict)


def test_launchagent_manager_install_status_start_stop_uninstall(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None)
    plist_path = tmp_path / "LaunchAgents" / f"{SERVICE_LABEL}.plist"
    mgr = LaunchAgentManager(cfg, plist_path=plist_path, project_root=tmp_path)

    with patch.object(
        mgr,
        "_run_launchctl",
        side_effect=[
            _ok_proc(),  # bootout stale during install
            _ok_proc(),  # bootstrap
            _ok_proc(f"state = running\npid = {os.getpid()}\n"),  # status print
            _ok_proc(),  # stop bootout
            _ok_proc(),  # uninstall bootout
        ],
    ):
        res_install = mgr.install(engine="hybrid", load=True)
        assert res_install.ok is True
        assert plist_path.is_file()
        assert stat.S_IMODE(plist_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(mgr.stdout_log.stat().st_mode) == 0o600
        assert stat.S_IMODE(mgr.stderr_log.stat().st_mode) == 0o600

        parsed = plistlib.loads(plist_path.read_bytes())
        assert parsed["Label"] == SERVICE_LABEL
        assert "--daemon" in parsed["ProgramArguments"]
        assert "hybrid" in parsed["ProgramArguments"]

        st = mgr.status()
        assert st.installed is True
        assert st.loaded is True
        assert st.running is True
        assert st.pid == os.getpid()
        assert st.rss_mb is not None and st.rss_mb > 0.0

        assert mgr.stop().ok is True
        assert mgr.uninstall().ok is True
        assert not plist_path.exists()


def test_memory_watchdog_triggers_stop_on_limit() -> None:
    stop = threading.Event()
    readings = iter([500.0, 1600.0, 1650.0])
    wd = MemoryWatchdog(
        max_ram_mb=1500,
        stop_event=stop,
        consecutive_breaches=2,
        rss_provider=lambda: next(readings),
    )

    wd.check_once()
    assert stop.is_set() is False
    wd.check_once()
    assert stop.is_set() is False  # first breach
    wd.check_once()
    assert stop.is_set() is True  # second consecutive breach
    assert wd.triggered is True


def test_daemon_lifecycle_pid_file_and_graceful_stop(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None)
    log_file = tmp_path / "logs" / "audit.log"
    logger = configure_logging(cfg, log_file=log_file, enable_console=False)
    pid_file = tmp_path / "data" / "jarvis.pid"
    observed_pid: list[str] = []

    def _fake_runner(stop_evt: threading.Event) -> None:
        assert pid_file.is_file()
        assert stat.S_IMODE(pid_file.stat().st_mode) == 0o600
        observed_pid.append(pid_file.read_text(encoding="utf-8").strip())
        stop_evt.set()

    rc = run_daemon(cfg, pid_file=pid_file, voice_runner=_fake_runner)
    assert rc == 0
    assert observed_pid == [str(os.getpid())]
    assert not pid_file.exists()  # cleaned up on exit

    for handler in logger.handlers:
        handler.flush()
    log_text = log_file.read_text(encoding="utf-8")
    assert '"action": "daemon_started"' in log_text
    assert '"action": "daemon_stopped"' in log_text


def test_gitignore_protects_pid_file() -> None:
    for rel_path in ("data/jarvis.pid", "logs/service.out.log", "logs/service.err.log"):
        proc = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "check-ignore", rel_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Expected {rel_path} to be gitignored"


def test_cli_phase8_service_flags() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in (
        "--daemon",
        "--service-install",
        "--service-start",
        "--service-stop",
        "--service-status",
        "--service-uninstall",
        "--no-load",
    ):
        assert flag in help_proc.stdout

    status_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--service-status"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert status_proc.returncode == 0, status_proc.stderr
    assert SERVICE_LABEL in status_proc.stdout


def test_voice_auto_sleep_on_no_response_and_lazy_unload() -> None:
    import numpy as np
    from unittest.mock import MagicMock

    from voice.assistant import LocalVoiceResponder, VoiceAssistantLoop
    from voice.listener import FRAME_SAMPLES, SAMPLE_RATE, EnergyVAD
    from voice.models import resolve_sherpa_model_files
    from voice.stt import TranscriptionResult
    from voice.tts import SynthesizedSpeech
    from voice.wake_word import SherpaWakeWordDetector, load_wav_float32

    cfg = Settings(
        _env_file=None,
        JARVIS_WAKE_WORD="light up",
        JARVIS_LISTEN_TIMEOUT_SEC=2,
        JARVIS_VAD_SILENCE_SEC=0.5,
        JARVIS_FOLLOWUP_WINDOW_SEC=1,
        JARVIS_IDLE_UNLOAD_SEC=0,
        JARVIS_WAKE_CHIME_ENABLED=True,
    )

    fake_stt = MagicMock()
    fake_stt.transcribe.return_value = TranscriptionResult("", "en", 0.5, 5.0, "fake")
    fake_tts = MagicMock()
    fake_tts.speak.return_value = SynthesizedSpeech(
        np.zeros(0, dtype=np.float32), 22050, 0.2, 5.0, "fake"
    )
    stt_loads = 0
    tts_loads = 0

    def _make_stt():
        nonlocal stt_loads
        stt_loads += 1
        return fake_stt

    def _make_tts():
        nonlocal tts_loads
        tts_loads += 1
        return fake_tts

    sherpa_files = resolve_sherpa_model_files()
    wav0, _sr = load_wav_float32(sherpa_files.model_dir / "test_wavs" / "0.wav")
    silence = np.zeros(SAMPLE_RATE * 6, dtype=np.float32)

    frames: list[tuple[np.ndarray, float, bool]] = []
    for offset in range(0, wav0.size, FRAME_SAMPLES):
        chunk = wav0[offset : offset + FRAME_SAMPLES]
        frames.append((chunk, EnergyVAD.compute_rms(chunk), False))
    for offset in range(0, silence.size, FRAME_SAMPLES):
        chunk = silence[offset : offset + FRAME_SAMPLES]
        frames.append((chunk, 0.0, False))

    sleep_reasons: list[str] = []
    with patch("sounddevice.play"), SherpaWakeWordDetector(
        "light up",
        model_files=sherpa_files,
        threshold=0.25,
        boost=1.5,
        cpu_threads=2,
        include_hey_variant=False,
    ) as det:
        loop = VoiceAssistantLoop(
            cfg,
            detector=det,
            stt_factory=_make_stt,
            tts_factory=_make_tts,
            wake_phrases=["light up"],
        )
        # Before wake word: speech models must NOT be loaded yet.
        assert loop.is_speech_loaded is False
        assert stt_loads == 0 and tts_loads == 0

        turns = loop.run_on_frames(iter(frames), on_sleep=sleep_reasons.append)

    assert turns == []
    assert sleep_reasons == ["no_response"]
    assert tts_loads == 1
    assert fake_tts.play_chime.call_args.args[0] == "done"
    # After no response with idle_unload_sec=0: speech models unloaded automatically.
    assert loop.is_speech_loaded is False


def test_voice_sleep_exit_phrases() -> None:
    from voice.assistant import LocalVoiceResponder

    responder = LocalVoiceResponder()
    for phrase in ("go to sleep", "turn off", "standby", "stop listening", "sleep"):
        assert responder.is_exit_phrase(phrase) is True, f"Expected exit phrase: {phrase}"


def test_build_app_bundle_and_non_desktop_plist(tmp_path: Path) -> None:
    from core.service import build_app_bundle

    bundle = tmp_path / "JARVIS.app"
    launcher = build_app_bundle(bundle)
    assert launcher.is_file()
    assert os.access(launcher, os.X_OK)

    info = plistlib.loads((bundle / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleIdentifier"] == SERVICE_LABEL
    assert info["LSUIElement"] is True
    assert "NSMicrophoneUsageDescription" in info
    assert "NSDesktopFolderUsageDescription" in info

    cfg = Settings(_env_file=None)
    support_dir = tmp_path / "support"
    logs_dir = tmp_path / "logs"
    plist_dict = build_launchagent_plist(
        cfg,
        python_executable=Path("/opt/venv/bin/python"),
        project_root=Path("/tmp/JARVIS"),
        working_dir=support_dir,
        logs_dir=logs_dir,
        launcher_executable=launcher,
    )
    assert plist_dict["ProgramArguments"][0] == str(launcher)  # type: ignore[index]
    assert plist_dict["WorkingDirectory"] == str(support_dir)
    assert plist_dict["StandardOutPath"] == str(logs_dir / "service.out.log")
    assert plist_dict["StandardErrorPath"] == str(logs_dir / "service.err.log")


