"""Natural voice/chat command parser for controlled macOS automation."""

from __future__ import annotations

import re

from automation.macos import MacOSController

_RE_OPEN_URL = re.compile(
    r"^(?:please\s+)?(?:open|launch|go\s+to|visit)\s+((?:https?|file|javascript|ftp)://\S+)[\s.!?]*$",
    re.IGNORECASE,
)
_RE_OPEN_WEBSITE = re.compile(
    r"^(?:please\s+)?open\s+(?:the\s+)?website\s+(\S+)[\s.!?]*$",
    re.IGNORECASE,
)
_RE_OPEN_APP = re.compile(
    r"^(?:please\s+)?(?:open|launch|start)\s+(?:the\s+)?(?:app\s+)?(.+?)[\s.!?]*$",
    re.IGNORECASE,
)

_RE_GET_VOLUME = re.compile(
    r"^(?:what(?:'s|\s+is)\s+the\s+volume|current\s+volume|check\s+(?:the\s+)?volume)[\s?.!]*$",
    re.IGNORECASE,
)
_RE_SET_VOLUME = re.compile(
    r"^(?:please\s+)?(?:set\s+(?:the\s+)?volume\s+(?:to\s+)?|volume\s+)(\d{1,3})\s*(?:%|percent)?[\s.!?]*$",
    re.IGNORECASE,
)
_RE_VOLUME_UP = re.compile(
    r"^(?:please\s+)?(?:turn\s+(?:the\s+)?volume\s+up|increase\s+(?:the\s+)?volume|volume\s+up)[\s.!?]*$",
    re.IGNORECASE,
)
_RE_VOLUME_DOWN = re.compile(
    r"^(?:please\s+)?(?:turn\s+(?:the\s+)?volume\s+down|decrease\s+(?:the\s+)?volume|volume\s+down)[\s.!?]*$",
    re.IGNORECASE,
)
_RE_MUTE = re.compile(
    r"^(?:please\s+)?mute(?:\s+(?:the\s+)?(?:volume|audio|sound))?[\s.!?]*$",
    re.IGNORECASE,
)
_RE_UNMUTE = re.compile(
    r"^(?:please\s+)?unmute(?:\s+(?:the\s+)?(?:volume|audio|sound))?[\s.!?]*$",
    re.IGNORECASE,
)

_RE_NOTIFY = re.compile(
    r"^(?:please\s+)?(?:notify\s+me(?:\s+that|\s+to)?|send\s+(?:a\s+)?notification(?:\s+saying|\s+with)?)\s+(.+?)[\s.!?]*$",
    re.IGNORECASE,
)

_RE_LIST_FILES = re.compile(
    r"^(?:please\s+)?(?:list|show)(?:\s+me)?\s+(?:the\s+)?files(?:\s+(?:in|on)(?:\s+my)?\s+(.+?))?[\s?.!]*$",
    re.IGNORECASE,
)
_RE_FIND_FILES = re.compile(
    r"^(?:please\s+)?(?:find|search)\s+(?:for\s+)?files?(?:\s+(?:for|named|matching))?\s+(.+?)[\s?.!]*$",
    re.IGNORECASE,
)
_RE_CREATE_NOTE = re.compile(
    r"^(?:please\s+)?create\s+(?:a\s+)?note(?:\s+(?:called|named))?\s+(.+?)\s+(?:saying|with)\s+(.+?)[\s.!?]*$",
    re.IGNORECASE,
)


class AutomationCommandHandler:
    """Routes natural spoken/typed desktop commands to MacOSController."""

    def __init__(self, controller: MacOSController) -> None:
        self.controller = controller

    def try_handle(self, user_text: str) -> str | None:
        cleaned = user_text.strip()
        if not cleaned:
            return None

        # Volume & audio controls
        if _RE_GET_VOLUME.match(cleaned):
            return self.controller.get_volume().message
        m_vol = _RE_SET_VOLUME.match(cleaned)
        if m_vol:
            return self.controller.set_volume(int(m_vol.group(1))).message
        if _RE_VOLUME_UP.match(cleaned):
            return self.controller.adjust_volume(15).message
        if _RE_VOLUME_DOWN.match(cleaned):
            return self.controller.adjust_volume(-15).message
        if _RE_MUTE.match(cleaned):
            return self.controller.set_mute(True).message
        if _RE_UNMUTE.match(cleaned):
            return self.controller.set_mute(False).message

        # Notifications
        m_notify = _RE_NOTIFY.match(cleaned)
        if m_notify:
            return self.controller.send_notification("JARVIS", m_notify.group(1)).message

        # File operations (sandboxed)
        m_note = _RE_CREATE_NOTE.match(cleaned)
        if m_note:
            return self.controller.create_note_file(m_note.group(1), m_note.group(2)).message
        m_list = _RE_LIST_FILES.match(cleaned)
        if m_list:
            return self.controller.list_files(m_list.group(1)).message
        m_find = _RE_FIND_FILES.match(cleaned)
        if m_find:
            return self.controller.find_files(m_find.group(1)).message

        # URLs (check explicit schemes BEFORE generic open_app so http:// / file:// are blocked)
        m_url = _RE_OPEN_URL.match(cleaned)
        if m_url:
            return self.controller.open_url(m_url.group(1)).message
        m_site = _RE_OPEN_WEBSITE.match(cleaned)
        if m_site:
            target = m_site.group(1).strip()
            if "://" not in target:
                target = f"https://{target}"
            return self.controller.open_url(target).message

        # Apps (allowlisted)
        m_app = _RE_OPEN_APP.match(cleaned)
        if m_app:
            return self.controller.open_app(m_app.group(1)).message

        return None
