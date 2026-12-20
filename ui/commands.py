"""Natural voice/chat commands to minimize, expand, or hide the J.A.R.V.I.S. HUD."""

from __future__ import annotations

import re

from ui.hud import HUDController

_RE_MINIMIZE = re.compile(
    r"^(?:please\s+)?(?:"
    r"minimi[sz]e(?:\s+(?:the|its|your|this))?(?:\s+(?:screen|window|hud|view|yourself|it))?"
    r"|shrink(?:\s+(?:the|its|your|this))?(?:\s+(?:screen|window|hud|it))?"
    r"|make\s+(?:it|the\s+screen|your\s+screen|hud)\s+(?:small|smaller|round|an?\s+orb|tiny)"
    r"|turn\s+(?:into|it\s+into)\s+(?:a\s+|an\s+)?(?:small\s+)?(?:round\s+)?(?:orb|circle|ball)"
    r"|(?:go\s+to\s+|switch\s+to\s+)?(?:siri|orb|round|small|mini)\s+mode"
    r")[\s.!?]*$",
    re.IGNORECASE,
)

_RE_EXPAND = re.compile(
    r"^(?:please\s+)?(?:"
    r"expand(?:\s+(?:the|its|your|this))?(?:\s+(?:screen|window|hud|view|it))?"
    r"|maximi[sz]e(?:\s+(?:the|its|your|this))?(?:\s+(?:screen|window|hud|view|it))?"
    r"|restore(?:\s+(?:the|its|your|this))?(?:\s+(?:screen|window|hud|view|it))?"
    r"|(?:show|open)\s+(?:the\s+|your\s+)?(?:screen|hud|window|interface|frontend)"
    r"|make\s+(?:it|the\s+screen|your\s+screen|hud)\s+(?:big|bigger|full)"
    r"|(?:go\s+to\s+|switch\s+to\s+)?(?:full|big|expanded)\s+(?:mode|view|screen)"
    r")[\s.!?]*$",
    re.IGNORECASE,
)

_RE_HIDE = re.compile(
    r"^(?:please\s+)?(?:hide|close)\s+(?:the\s+|its\s+|your\s+)?(?:screen|window|hud|interface|frontend)[\s.!?]*$",
    re.IGNORECASE,
)


class HUDCommandHandler:
    """Routes spoken/typed HUD layout commands to HUDController."""

    def __init__(self, hud: HUDController) -> None:
        self.hud = hud

    def try_handle(self, user_text: str) -> str | None:
        cleaned = user_text.strip()
        if not cleaned:
            return None

        if _RE_MINIMIZE.match(cleaned):
            self.hud.minimize()
            return "Minimized to orb mode."

        if _RE_EXPAND.match(cleaned):
            self.hud.expand()
            return "Expanded the HUD."

        if _RE_HIDE.match(cleaned):
            self.hud.hide()
            return "HUD hidden."

        return None
