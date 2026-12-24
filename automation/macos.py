"""Security-enforced macOS automation controller (allowlists, sandbox, zero shell=True)."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from config.settings import Settings
from security.audit import audit_event

logger = logging.getLogger("jarvis.automation.macos")

_APP_ALIASES: dict[str, str] = {
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "visual studio": "Visual Studio Code",
    "code": "Visual Studio Code",
    "mozilla firefox": "Firefox",
    "browser": "Safari",
    "calc": "Calculator",
}

_NOTIFICATION_SCRIPT = (
    "on run argv\n"
    "display notification (item 2 of argv) with title (item 1 of argv)\n"
    "end run"
)


@dataclass(frozen=True)
class ActionResult:
    """Outcome of a single macOS automation request."""

    ok: bool
    action: str
    message: str
    blocked: bool = False
    dry_run: bool = False
    details: dict[str, object] = field(default_factory=dict)


def _sanitize_filename(title: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", title.strip()).strip("._-")
    if not cleaned:
        cleaned = "jarvis_note"
    if not cleaned.lower().endswith(".txt"):
        cleaned = f"{cleaned}.txt"
    return cleaned[:100]


class MacOSController:
    """Controlled macOS actions restricted by app allowlist, HTTPS policy, and folder sandbox."""

    def __init__(self, settings: Settings, *, dry_run: bool = False) -> None:
        self.settings = settings
        self.dry_run = bool(dry_run)
        self._approved_apps: dict[str, str] = {
            app.lower(): app for app in settings.parsed_approved_apps()
        }
        self._allowed_roots: list[Path] = [
            p.expanduser().resolve() for p in settings.parsed_allowed_folders()
        ]

    @property
    def approved_apps(self) -> list[str]:
        return list(self._approved_apps.values())

    @property
    def allowed_roots(self) -> list[Path]:
        return list(self._allowed_roots)

    def _audit(
        self,
        action: str,
        status: str,
        details: dict[str, object] | None = None,
    ) -> None:
        event_name = "macos_action_blocked" if status == "blocked" else "macos_action_executed"
        payload = {"macos_action": action, "dry_run": self.dry_run}
        if details:
            payload.update(details)
        audit_event(action=event_name, actor="automation", status=status, details=payload)

    def _is_within_allowed_roots(self, candidate: Path) -> bool:
        try:
            resolved = candidate.resolve(strict=False)
        except OSError:
            return False
        for root in self._allowed_roots:
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def _resolve_allowed_path(self, raw_path: Path) -> Path:
        resolved = raw_path.expanduser().resolve(strict=False)
        if not self._is_within_allowed_roots(resolved):
            raise PermissionError(
                f"Access denied outside allowed folders: {resolved}"
            )
        return resolved

    def _match_folder_hint(self, folder_hint: str | None) -> Path:
        if not self._allowed_roots:
            raise PermissionError("No allowed folders are configured.")
        if folder_hint is None or not folder_hint.strip():
            return self._allowed_roots[0]

        hint = folder_hint.strip().rstrip(".!?")
        lower = hint.lower()

        # Check explicit path first (so traversal like ../etc is rejected immediately).
        if hint.startswith(("/", "~", "./", "../")) or ".." in Path(hint).parts:
            return self._resolve_allowed_path(Path(hint))

        for root in self._allowed_roots:
            if root.name.lower() == lower:
                return root

        # Check direct subfolder inside any allowed root.
        for root in self._allowed_roots:
            sub = root / hint
            if sub.exists():
                return self._resolve_allowed_path(sub)

        raise PermissionError(
            f"Folder {folder_hint!r} is not in your allowed folders."
        )

    def _run_cmd(self, argv: list[str], *, timeout_sec: int = 10) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )

    # ------------------------------------------------------------------
    # Apps & URLs
    # ------------------------------------------------------------------

    def open_app(self, app_name: str) -> ActionResult:
        raw = app_name.strip().rstrip(".!?")
        if not raw:
            return ActionResult(
                ok=False,
                action="open_app",
                message="Please tell me which app to open.",
            )

        lookup = raw.lower()
        canonical_alias = _APP_ALIASES.get(lookup, raw)
        canonical = self._approved_apps.get(canonical_alias.lower())

        if canonical is None:
            self._audit("open_app", "blocked", {"requested_app": raw})
            return ActionResult(
                ok=False,
                action="open_app",
                message=(
                    f"I blocked opening {raw} because it is not on your approved apps list."
                ),
                blocked=True,
                details={"requested_app": raw},
            )

        if self.dry_run:
            self._audit("open_app", "ok", {"app": canonical})
            return ActionResult(
                ok=True,
                action="open_app",
                message=f"[dry-run] Would open {canonical}.",
                dry_run=True,
                details={"app": canonical},
            )

        proc = self._run_cmd(["/usr/bin/open", "-a", canonical])
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            self._audit("open_app", "error", {"app": canonical, "error": err})
            return ActionResult(
                ok=False,
                action="open_app",
                message=f"I couldn't open {canonical}.",
                details={"app": canonical, "error": err},
            )

        self._audit("open_app", "ok", {"app": canonical})
        return ActionResult(
            ok=True,
            action="open_app",
            message=f"Opening {canonical}.",
            details={"app": canonical},
        )

    def open_url(self, url: str, *, app_name: str | None = None) -> ActionResult:
        cleaned = url.strip().rstrip(".,;!?")
        if not cleaned:
            return ActionResult(ok=False, action="open_url", message="Please provide a URL.")

        parsed = urlparse(cleaned)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            self._audit("open_url", "blocked", {"scheme": parsed.scheme or "none"})
            return ActionResult(
                ok=False,
                action="open_url",
                message="I only open HTTPS websites for security.",
                blocked=True,
                details={"url": cleaned},
            )

        canonical_browser: str | None = None
        if app_name is not None and app_name.strip():
            raw_browser = app_name.strip().rstrip(".!?")
            alias_browser = _APP_ALIASES.get(raw_browser.lower(), raw_browser)
            canonical_browser = self._approved_apps.get(alias_browser.lower())
            if canonical_browser is None:
                self._audit(
                    "open_url",
                    "blocked",
                    {"host": parsed.netloc, "requested_app": raw_browser},
                )
                return ActionResult(
                    ok=False,
                    action="open_url",
                    message=(
                        f"I blocked opening {parsed.netloc} in {raw_browser} because "
                        "it is not on your approved apps list."
                    ),
                    blocked=True,
                    details={"url": cleaned, "requested_app": raw_browser},
                )

        if self.dry_run:
            details: dict[str, object] = {"url": cleaned}
            if canonical_browser is not None:
                details["app"] = canonical_browser
                self._audit("open_url", "ok", {"host": parsed.netloc, "app": canonical_browser})
                return ActionResult(
                    ok=True,
                    action="open_url",
                    message=f"[dry-run] Would open {cleaned} in {canonical_browser}.",
                    dry_run=True,
                    details=details,
                )
            self._audit("open_url", "ok", {"host": parsed.netloc})
            return ActionResult(
                ok=True,
                action="open_url",
                message=f"[dry-run] Would open {cleaned}.",
                dry_run=True,
                details=details,
            )

        cmd = (
            ["/usr/bin/open", "-a", canonical_browser, cleaned]
            if canonical_browser is not None
            else ["/usr/bin/open", cleaned]
        )
        proc = self._run_cmd(cmd)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            self._audit("open_url", "error", {"host": parsed.netloc, "error": err})
            return ActionResult(
                ok=False,
                action="open_url",
                message=f"I couldn't open {parsed.netloc}.",
                details={"url": cleaned, "error": err},
            )

        ok_details: dict[str, object] = {"url": cleaned}
        if canonical_browser is not None:
            ok_details["app"] = canonical_browser
            self._audit("open_url", "ok", {"host": parsed.netloc, "app": canonical_browser})
            return ActionResult(
                ok=True,
                action="open_url",
                message=f"Opening {parsed.netloc} in {canonical_browser}.",
                details=ok_details,
            )
        self._audit("open_url", "ok", {"host": parsed.netloc})
        return ActionResult(
            ok=True,
            action="open_url",
            message=f"Opening {parsed.netloc}.",
            details=ok_details,
        )

    # ------------------------------------------------------------------
    # Volume & Notifications
    # ------------------------------------------------------------------

    def get_volume(self) -> ActionResult:
        if self.dry_run:
            return ActionResult(
                ok=True,
                action="get_volume",
                message="[dry-run] Current volume is 50 percent.",
                dry_run=True,
                details={"volume": 50},
            )

        proc = self._run_cmd(
            ["/usr/bin/osascript", "-e", "output volume of (get volume settings)"]
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            self._audit("get_volume", "error", {"error": err})
            return ActionResult(
                ok=False,
                action="get_volume",
                message="I couldn't read the current volume.",
                details={"error": err},
            )

        raw = proc.stdout.strip()
        try:
            level = int(float(raw))
        except ValueError:
            return ActionResult(
                ok=False,
                action="get_volume",
                message="I received an unexpected volume value.",
                details={"raw": raw},
            )
        self._audit("get_volume", "ok", {"volume": level})
        return ActionResult(
            ok=True,
            action="get_volume",
            message=f"Volume is at {level} percent.",
            details={"volume": level},
        )

    def set_volume(self, percent: int) -> ActionResult:
        level = int(percent)
        if not (0 <= level <= 100):
            return ActionResult(
                ok=False,
                action="set_volume",
                message="Volume must be between 0 and 100 percent.",
                blocked=True,
            )

        if self.dry_run:
            self._audit("set_volume", "ok", {"volume": level})
            return ActionResult(
                ok=True,
                action="set_volume",
                message=f"[dry-run] Would set volume to {level} percent.",
                dry_run=True,
                details={"volume": level},
            )

        proc = self._run_cmd(
            ["/usr/bin/osascript", "-e", f"set volume output volume {level}"]
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            self._audit("set_volume", "error", {"volume": level, "error": err})
            return ActionResult(
                ok=False,
                action="set_volume",
                message="I couldn't change the volume.",
                details={"volume": level, "error": err},
            )

        self._audit("set_volume", "ok", {"volume": level})
        return ActionResult(
            ok=True,
            action="set_volume",
            message=f"Volume set to {level} percent.",
            details={"volume": level},
        )

    def adjust_volume(self, delta: int) -> ActionResult:
        current = self.get_volume()
        if not current.ok:
            return current
        level = int(current.details.get("volume", 50))
        target = max(0, min(100, level + int(delta)))
        return self.set_volume(target)

    def set_mute(self, muted: bool) -> ActionResult:
        flag = "with" if muted else "without"
        label = "Muted audio." if muted else "Unmuted audio."
        if self.dry_run:
            self._audit("set_mute", "ok", {"muted": bool(muted)})
            return ActionResult(
                ok=True,
                action="set_mute",
                message=f"[dry-run] Would {'mute' if muted else 'unmute'} audio.",
                dry_run=True,
                details={"muted": bool(muted)},
            )

        proc = self._run_cmd(
            ["/usr/bin/osascript", "-e", f"set volume {flag} output muted"]
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            self._audit("set_mute", "error", {"muted": bool(muted), "error": err})
            return ActionResult(
                ok=False,
                action="set_mute",
                message="I couldn't change the mute setting.",
                details={"muted": bool(muted), "error": err},
            )

        self._audit("set_mute", "ok", {"muted": bool(muted)})
        return ActionResult(
            ok=True,
            action="set_mute",
            message=label,
            details={"muted": bool(muted)},
        )

    def send_notification(self, title: str, message: str) -> ActionResult:
        clean_title = title.strip() or "JARVIS"
        clean_msg = message.strip()
        if not clean_msg:
            return ActionResult(
                ok=False,
                action="send_notification",
                message="Please tell me what the notification should say.",
            )

        if self.dry_run:
            self._audit("send_notification", "ok", {"title": clean_title})
            return ActionResult(
                ok=True,
                action="send_notification",
                message=f"[dry-run] Would notify: {clean_msg}",
                dry_run=True,
                details={"title": clean_title, "message": clean_msg},
            )

        # Pass title and message strictly via argv parameters (no AppleScript injection).
        proc = self._run_cmd(
            ["/usr/bin/osascript", "-e", _NOTIFICATION_SCRIPT, "--", clean_title, clean_msg]
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            self._audit("send_notification", "error", {"error": err})
            return ActionResult(
                ok=False,
                action="send_notification",
                message="I couldn't send that notification.",
                details={"error": err},
            )

        self._audit("send_notification", "ok", {"title": clean_title})
        return ActionResult(
            ok=True,
            action="send_notification",
            message=f"Notification sent: {clean_msg}",
            details={"title": clean_title, "message": clean_msg},
        )

    # ------------------------------------------------------------------
    # Sandboxed File Access
    # ------------------------------------------------------------------

    def list_files(self, folder_hint: str | None = None, *, limit: int = 15) -> ActionResult:
        try:
            target = self._match_folder_hint(folder_hint)
        except PermissionError as exc:
            self._audit("list_files", "blocked", {"folder_hint": folder_hint or ""})
            return ActionResult(
                ok=False,
                action="list_files",
                message=str(exc),
                blocked=True,
            )

        if not target.is_dir():
            return ActionResult(
                ok=False,
                action="list_files",
                message=f"Folder {target.name} does not exist.",
                details={"folder": str(target)},
            )

        entries: list[str] = []
        for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith("."):
                continue
            if entry.is_symlink() and not self._is_within_allowed_roots(entry):
                continue
            entries.append(f"{entry.name}/" if entry.is_dir() else entry.name)
            if len(entries) >= limit:
                break

        self._audit("list_files", "ok", {"folder": target.name, "count": len(entries)})
        if not entries:
            return ActionResult(
                ok=True,
                action="list_files",
                message=f"No visible files found in {target.name}.",
                details={"folder": str(target), "entries": []},
            )
        return ActionResult(
            ok=True,
            action="list_files",
            message=f"Files in {target.name}: " + ", ".join(entries) + ".",
            details={"folder": str(target), "entries": entries},
        )

    def find_files(self, query: str, *, limit: int = 10, max_depth: int = 3) -> ActionResult:
        cleaned = query.strip().rstrip(".!?")
        if not cleaned:
            return ActionResult(
                ok=False,
                action="find_files",
                message="Please tell me what filename to search for.",
            )

        needle = cleaned.lower()
        matches: list[Path] = []

        def _walk(directory: Path, depth: int) -> None:
            if depth > max_depth or len(matches) >= limit or not directory.is_dir():
                return
            try:
                children = sorted(directory.iterdir(), key=lambda p: p.name.lower())
            except PermissionError:
                return
            for child in children:
                if child.name.startswith("."):
                    continue
                if child.is_symlink() and not self._is_within_allowed_roots(child):
                    continue
                if needle in child.name.lower():
                    matches.append(child)
                    if len(matches) >= limit:
                        return
                if child.is_dir() and not child.is_symlink():
                    _walk(child, depth + 1)

        for root in self._allowed_roots:
            _walk(root, 0)

        self._audit("find_files", "ok", {"count": len(matches)})
        if not matches:
            return ActionResult(
                ok=True,
                action="find_files",
                message=f"I didn't find any files matching {cleaned} in your allowed folders.",
                details={"matches": []},
            )
        names = [p.name for p in matches]
        return ActionResult(
            ok=True,
            action="find_files",
            message="Found: " + ", ".join(names) + ".",
            details={"matches": [str(p) for p in matches]},
        )

    def create_note_file(
        self,
        title: str,
        content: str,
        *,
        folder_hint: str = "documents",
    ) -> ActionResult:
        try:
            target_dir = self._match_folder_hint(folder_hint)
        except PermissionError as exc:
            self._audit("create_note_file", "blocked", {"folder_hint": folder_hint})
            return ActionResult(
                ok=False,
                action="create_note_file",
                message=str(exc),
                blocked=True,
            )

        filename = _sanitize_filename(title)
        stem = filename[:-4]
        dest = target_dir / filename
        counter = 2
        while dest.exists():
            dest = target_dir / f"{stem}_{counter}.txt"
            counter += 1

        try:
            dest = self._resolve_allowed_path(dest)
        except PermissionError as exc:
            self._audit("create_note_file", "blocked", {"filename": filename})
            return ActionResult(
                ok=False,
                action="create_note_file",
                message=str(exc),
                blocked=True,
            )

        if self.dry_run:
            self._audit("create_note_file", "ok", {"filename": dest.name})
            return ActionResult(
                ok=True,
                action="create_note_file",
                message=f"[dry-run] Would create note {dest.name} in {target_dir.name}.",
                dry_run=True,
                details={"path": str(dest)},
            )

        target_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(dest, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content.strip() + "\n")
        os.chmod(dest, 0o600)

        self._audit("create_note_file", "ok", {"filename": dest.name})
        return ActionResult(
            ok=True,
            action="create_note_file",
            message=f"Created note {dest.name} in {target_dir.name}.",
            details={"path": str(dest)},
        )
