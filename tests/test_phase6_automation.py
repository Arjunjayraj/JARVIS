"""Phase 6 offline tests for controlled macOS automation (mocked subprocess calls)."""

from __future__ import annotations

import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from automation.commands import AutomationCommandHandler
from automation.macos import MacOSController
from config.settings import PROJECT_ROOT, Settings
from core.brain import JarvisBrain
from security.audit import configure_logging
from voice.assistant import VoiceAssistantLoop
from voice.listener import FRAME_SAMPLES, SAMPLE_RATE, CapturedAudio
from voice.stt import TranscriptionResult
from voice.tts import SynthesizedSpeech


def _ok_proc(stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def test_app_allowlist_enforcement_and_aliases(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        JARVIS_APPROVED_APPS="Visual Studio Code,Safari,Firefox,Calculator",
    )
    log_file = tmp_path / "logs" / "audit.log"
    logger = configure_logging(cfg, log_file=log_file, enable_console=False)
    ctrl = MacOSController(cfg)

    with patch("subprocess.run", return_value=_ok_proc()) as mock_run:
        res_alias = ctrl.open_app("vscode")
        assert res_alias.ok is True
        assert "Visual Studio Code" in res_alias.message
        assert mock_run.call_args.args[0] == ["/usr/bin/open", "-a", "Visual Studio Code"]

        res_vs = ctrl.open_app("Visual Studio")
        assert res_vs.ok is True
        assert "Visual Studio Code" in res_vs.message
        assert mock_run.call_args.args[0] == ["/usr/bin/open", "-a", "Visual Studio Code"]

        res_ff = ctrl.open_app("Mozilla Firefox")
        assert res_ff.ok is True
        assert "Firefox" in res_ff.message
        assert mock_run.call_args.args[0] == ["/usr/bin/open", "-a", "Firefox"]

        res_blocked = ctrl.open_app("Terminal")
        assert res_blocked.ok is False
        assert res_blocked.blocked is True
        assert mock_run.call_count == 3  # unapproved app never executed

    for handler in logger.handlers:
        handler.flush()
    log_text = log_file.read_text(encoding="utf-8")
    assert '"action": "macos_action_blocked"' in log_text
    assert '"action": "macos_action_executed"' in log_text


def test_url_policy_https_only() -> None:
    cfg = Settings(_env_file=None)
    ctrl = MacOSController(cfg)

    with patch("subprocess.run", return_value=_ok_proc()) as mock_run:
        ok_res = ctrl.open_url("https://example.com/docs")
        assert ok_res.ok is True
        assert mock_run.call_args.args[0] == ["/usr/bin/open", "https://example.com/docs"]

        ff_res = ctrl.open_url("https://github.com", app_name="Firefox")
        assert ff_res.ok is True
        assert "Firefox" in ff_res.message
        assert mock_run.call_args.args[0] == ["/usr/bin/open", "-a", "Firefox", "https://github.com"]

        blocked_browser = ctrl.open_url("https://github.com", app_name="Terminal")
        assert blocked_browser.ok is False
        assert blocked_browser.blocked is True

        for bad_url in ("http://example.com", "file:///etc/passwd", "javascript:alert(1)"):
            bad_res = ctrl.open_url(bad_url)
            assert bad_res.ok is False
            assert bad_res.blocked is True
        assert mock_run.call_count == 2


def test_folder_sandbox_blocks_path_traversal_and_symlinks(tmp_path: Path) -> None:
    docs = tmp_path / "Documents"
    outside = tmp_path / "Outside"
    docs.mkdir()
    outside.mkdir()
    (docs / "hello.txt").write_text("hi", encoding="utf-8")
    (outside / "secret.txt").write_text("nope", encoding="utf-8")
    escape_link = docs / "escape.txt"
    escape_link.symlink_to(outside / "secret.txt")

    cfg = Settings(_env_file=None, JARVIS_ALLOWED_FOLDERS=str(docs))
    ctrl = MacOSController(cfg)

    listed = ctrl.list_files("Documents")
    assert listed.ok is True
    assert "hello.txt" in listed.details["entries"]  # type: ignore[operator]
    assert "escape.txt" not in listed.details["entries"]  # type: ignore[operator]

    blocked_trav = ctrl.list_files("../Outside")
    assert blocked_trav.ok is False
    assert blocked_trav.blocked is True

    found = ctrl.find_files("secret")
    assert found.ok is True
    assert found.details["matches"] == []

    note = ctrl.create_note_file("Meeting Notes!", "Discuss Phase 6", folder_hint="Documents")
    assert note.ok is True
    note_path = Path(str(note.details["path"]))
    assert note_path.is_file()
    assert stat.S_IMODE(note_path.stat().st_mode) == 0o600
    assert note_path.read_text(encoding="utf-8").strip() == "Discuss Phase 6"

    # Creating a second note with the same title must not overwrite the first.
    note2 = ctrl.create_note_file("Meeting Notes!", "Second note", folder_hint="Documents")
    assert note2.ok is True
    assert Path(str(note2.details["path"])) != note_path


def test_volume_and_notification_safe_osascript() -> None:
    cfg = Settings(_env_file=None)
    ctrl = MacOSController(cfg)

    with patch("subprocess.run", side_effect=[_ok_proc("40\n"), _ok_proc(), _ok_proc(), _ok_proc()]) as mock_run:
        assert ctrl.adjust_volume(15).ok is True
        # First call reads volume, second sets to 55
        assert mock_run.call_args_list[1].args[0] == [
            "/usr/bin/osascript",
            "-e",
            "set volume output volume 55",
        ]

        assert ctrl.set_mute(True).ok is True
        evil_msg = 'Done" & do shell script "whoami"'
        assert ctrl.send_notification("JARVIS", evil_msg).ok is True
        notif_argv = mock_run.call_args_list[3].args[0]
        # Message must appear strictly as a trailing argv item, never inside script body.
        assert evil_msg not in notif_argv[2]
        assert notif_argv[-1] == evil_msg

    # Out-of-range volume rejected
    assert ctrl.set_volume(150).blocked is True


def test_automation_command_handler_natural_phrases(tmp_path: Path) -> None:
    docs = tmp_path / "Documents"
    docs.mkdir()
    cfg = Settings(
        _env_file=None,
        JARVIS_ALLOWED_FOLDERS=str(docs),
        JARVIS_APPROVED_APPS="Safari,Calculator",
    )
    ctrl = MacOSController(cfg, dry_run=True)
    handler = AutomationCommandHandler(ctrl)

    assert "safari" in (handler.try_handle("Open Safari") or "").lower()
    assert "blocked" in (handler.try_handle("Open Terminal") or "").lower()
    assert "https" in (handler.try_handle("Open http://example.com") or "").lower()
    assert "70 percent" in (handler.try_handle("Set volume to 70%") or "").lower()
    assert "mute" in (handler.try_handle("Mute audio") or "").lower()
    assert "notify" in (handler.try_handle("Notify me break time") or "").lower()
    assert "demo.txt" in (handler.try_handle("Create a note named demo saying hello world") or "").lower()
    assert handler.try_handle("Tell me a joke") is None


def test_brain_automation_integration_and_voice_loop() -> None:
    cfg = Settings(_env_file=None, JARVIS_APPROVED_APPS="Safari,Calculator")
    ctrl = MacOSController(cfg, dry_run=True)
    brain = JarvisBrain(cfg, automation=ctrl, offline=True, auto_init_provider=False)

    res = brain.ask("Open Calculator")
    assert res.provider == "automation"
    assert "calculator" in res.text.lower()

    fake_stt = MagicMock()
    fake_stt.transcribe.return_value = TranscriptionResult(
        "Turn volume up", "en", 1.2, 30.0, "fake"
    )
    spoken: list[str] = []
    fake_tts = MagicMock()
    fake_tts.speak.side_effect = lambda text, **kw: (
        spoken.append(text),
        SynthesizedSpeech(np.zeros(0, dtype=np.float32), 22050, 0.5, 10.0, "fake"),
    )[1]

    loop = VoiceAssistantLoop(
        cfg,
        detector=MagicMock(),
        stt=fake_stt,
        tts=fake_tts,
        responder=brain.respond_for_voice,
    )
    cap = CapturedAudio(
        samples=np.full(FRAME_SAMPLES, 0.05, dtype=np.float32),
        sample_rate=SAMPLE_RATE,
        duration_sec=0.08,
        timed_out=False,
        cancelled=False,
        speech_detected=True,
    )
    loop.handle_utterance(cap, wake_keyword="jarvis", is_followup=False)
    assert "volume" in spoken[0].lower()


def test_cli_phase6_automation_flags() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in ("--automation-status", "--run-action", "--dry-run", "--no-automation"):
        assert flag in help_proc.stdout

    status_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--automation-status"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert status_proc.returncode == 0, status_proc.stderr
    assert "shell=True execution : disabled" in status_proc.stdout

    safari_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--run-action", "Open Safari", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert safari_proc.returncode == 0
    assert "[dry-run] Would open Safari." in safari_proc.stdout

    term_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--run-action", "Open Terminal", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert term_proc.returncode == 0
    assert "blocked" in term_proc.stdout.lower()
