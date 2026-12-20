"""Native macOS floating Iron Man / J.A.R.V.I.S. HUD controller (Swift Cocoa + WebKit)."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
from pathlib import Path

from config.settings import PROJECT_ROOT
from security.audit import audit_event

logger = logging.getLogger("jarvis.ui.hud")

DEFAULT_HUD_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "JARVIS"


def ensure_hud_bundle(
    support_dir: Path = DEFAULT_HUD_SUPPORT_DIR,
    project_root: Path = PROJECT_ROOT,
) -> tuple[Path, Path]:
    """Copy HUD assets into support_dir and compile JarvisHUD.swift if missing/outdated."""
    root = Path(project_root).expanduser()
    target_dir = Path(support_dir).expanduser()
    target_ui = target_dir / "ui"
    target_assets = target_ui / "assets"
    target_assets.mkdir(parents=True, exist_ok=True)
    os.chmod(target_dir, 0o700)

    src_html = root / "ui" / "hud.html"
    src_bg = root / "ui" / "assets" / "jarvis_hud_bg.jpg"
    src_swift = root / "ui" / "JarvisHUD.swift"

    dst_html = target_ui / "hud.html"
    dst_bg = target_assets / "jarvis_hud_bg.jpg"
    dst_bin = target_dir / "JarvisHUD"

    if src_html.is_file():
        shutil.copy2(src_html, dst_html)
    if src_bg.is_file():
        shutil.copy2(src_bg, dst_bg)

    needs_build = src_swift.is_file() and (
        not dst_bin.is_file()
        or dst_bin.stat().st_mtime < src_swift.stat().st_mtime
    )
    if needs_build:
        swiftc = Path("/usr/bin/swiftc")
        if not swiftc.is_file():
            raise FileNotFoundError("swiftc not found at /usr/bin/swiftc")
        proc = subprocess.run(
            [
                str(swiftc),
                "-O",
                str(src_swift),
                "-o",
                str(dst_bin),
                "-framework",
                "Cocoa",
                "-framework",
                "WebKit",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0 or not dst_bin.is_file():
            raise RuntimeError(f"Failed to compile JarvisHUD.swift: {proc.stderr.strip()}")
        os.chmod(dst_bin, 0o755)

    return dst_bin, dst_html


class HUDController:
    """Thread-safe controller for the floating J.A.R.V.I.S. HUD helper process."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        support_dir: Path = DEFAULT_HUD_SUPPORT_DIR,
        project_root: Path = PROJECT_ROOT,
        binary_path: Path | None = None,
        html_path: Path | None = None,
        auto_build: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.support_dir = Path(support_dir).expanduser()
        self.project_root = Path(project_root).expanduser()
        self._binary_path = binary_path
        self._html_path = html_path
        self._auto_build = bool(auto_build)
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._mode: str = "hidden"

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    def _read_stdout(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                action = data.get("action")
                with self._lock:
                    if action == "minimize":
                        self._mode = "orb"
                    elif action == "expand":
                        self._mode = "expanded"
                    elif action == "hide":
                        self._mode = "hidden"
        except Exception:
            pass

    def start(self) -> bool:
        if not self.enabled:
            return False
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True

            bin_path = self._binary_path
            html_path = self._html_path
            if (bin_path is None or html_path is None) and self._auto_build:
                try:
                    bin_path, html_path = ensure_hud_bundle(self.support_dir, self.project_root)
                except Exception as exc:
                    logger.warning("HUD build unavailable; continuing headless: %s", exc)
                    return False

            if bin_path is None or html_path is None or not bin_path.is_file() or not html_path.is_file():
                logger.warning("HUD binary or HTML missing; continuing headless.")
                return False

            try:
                proc = subprocess.Popen(
                    [str(bin_path), str(html_path)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
            except Exception as exc:
                logger.warning("Could not start HUD helper: %s", exc)
                return False

            self._proc = proc
            self._reader_thread = threading.Thread(
                target=self._read_stdout,
                args=(proc,),
                name="jarvis-hud-reader",
                daemon=True,
            )
            self._reader_thread.start()
            audit_event(action="hud_started", actor="ui", status="ok", details={})
            return True

    def _send(self, payload: dict[str, object]) -> bool:
        if not self.enabled:
            return False
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                if not self.start():
                    return False
            assert self._proc is not None
            if self._proc.stdin is None:
                return False
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
                return True
            except (BrokenPipeError, OSError):
                self._proc = None
                return False

    def show_wake(self, keyword: str = "jarvis") -> None:
        with self._lock:
            target_mode = "orb" if self._mode == "orb" else "expanded"
            self._mode = target_mode
        self._send(
            {
                "cmd": "show",
                "mode": target_mode,
                "state": "listening",
                "user_text": f"Heard '{keyword}' — listening…",
            }
        )

    def set_state(
        self,
        state: str,
        *,
        user_text: str | None = None,
        assistant_text: str | None = None,
    ) -> None:
        payload: dict[str, object] = {"cmd": "state", "state": state}
        if user_text is not None:
            payload["user_text"] = user_text
        if assistant_text is not None:
            payload["assistant_text"] = assistant_text
        self._send(payload)

    def minimize(self) -> None:
        with self._lock:
            self._mode = "orb"
        self._send({"cmd": "minimize"})
        audit_event(action="hud_mode_changed", actor="ui", status="ok", details={"mode": "orb"})

    def expand(self) -> None:
        with self._lock:
            self._mode = "expanded"
        self._send({"cmd": "expand"})
        audit_event(action="hud_mode_changed", actor="ui", status="ok", details={"mode": "expanded"})

    def hide(self) -> None:
        with self._lock:
            self._mode = "hidden"
        self._send({"cmd": "hide"})

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._mode = "hidden"
        if proc is None:
            return
        try:
            if proc.stdin is not None and proc.poll() is None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.terminate()
            except OSError:
                pass

    def __enter__(self) -> HUDController:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
