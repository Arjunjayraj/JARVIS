"""Natural voice/chat commands to minimize, expand, or hide the J.A.R.V.I.S. HUD."""

from __future__ import annotations

import re

from ui.hud import HUDController

# Skip informational questions about the word/concept rather than HUD commands.
_RE_INFO_QUESTION = re.compile(
    r"^(?:what|why|how|when|where|who|explain|define)\b",
    re.IGNORECASE,
)

# Common HUD / self target words for conversational matching.
_OPT_DET = r"(?:the|its|your|this|my)\s+"
_OPT_TRAIL = r"(?:\s+(?:right(?:\s+now)?|now|please|back|already|again|for\s+me))*"

_RE_MINIMIZE = re.compile(
    r"(?:"
    # "minimize" / "minimise" / "shrink" with optional self/HUD target or "into ..."
    r"\b(?:minimi[sz]e|shrink)\b"
    r"(?:\s+(?:you\s+)?(?:yourself|your\s+self|you|it|this|size|into\b|(?:the|its|your|this)\s+(?:screen|window|hud|view|interface|frontend|size)\b|screen\b|window\b|hud\b|view\b|interface\b|frontend\b|to\s+(?:a|an|the|small|tiny|round|orb|arc|orp|ort|circle|ball|dot|bubble)\b)"
    r"|" + _OPT_TRAIL + r"[\s.!?]*$)"
    # "reduce / decrease / lower your|the|its size"
    r"|\b(?:reduce|decrease|lower)\s+" + _OPT_DET + r"size\b"
    # "make yourself / it / the screen small|smaller|tiny|round|an orb|an arc"
    r"|\bmake\s+(?:yourself|your\s+self|it|" + _OPT_DET + r"(?:screen|window|hud|view|interface|frontend))\s+(?:small|smaller|round|tiny|compact|mini|an?\s+(?:orb|arc|orp|ort|circle|ball|dot|bubble))\b"
    # "turn/switch/change/go/collapse/fold (yourself/it) into (a) (small/round) orb|arc|orp|ort|circle|ball"
    r"|\b(?:turn|switch|change|go|collapse|fold)(?:\s+(?:yourself|your\s+self|it))?\s+(?:into|to)\s+(?:(?:a|an|the)\s+)?(?:(?:small|round|tiny|mini)\s+)*(?:orb|arc|orp|ort|o\s+r\s+t|circle|ball|dot|bubble)\b"
    # "(siri|orb|round|small|mini) mode"
    r"|\b(?:siri|orb|round|small|mini)\s+mode\b"
    r")",
    re.IGNORECASE,
)

_RE_EXPAND = re.compile(
    r"(?:"
    r"\b(?:expand|maximi[sz]e|enlarge|restore)\b"
    r"(?:\s+(?:you\s+)?(?:yourself|your\s+self|you|it|this|back|size|into\b|(?:the|its|your|this)\s+(?:screen|window|hud|view|interface|frontend|size)\b|screen\b|window\b|hud\b|view\b|interface\b|frontend\b|to\s+(?:full|big|large|expanded|normal)\b)"
    r"|" + _OPT_TRAIL + r"[\s.!?]*$)"
    r"|\b(?:increase|grow)\s+" + _OPT_DET + r"size\b"
    r"|\b(?:show|open|bring\s+back)\s+(?:" + _OPT_DET + r")?(?:screen|hud|window|interface|frontend)\b"
    r"|\bmake\s+(?:yourself|your\s+self|it|" + _OPT_DET + r"(?:screen|window|hud|view|interface|frontend))\s+(?:big|bigger|large|larger|full|normal)\b"
    r"|\b(?:full|big|expanded|normal)\s+(?:mode|view|screen)\b"
    r")",
    re.IGNORECASE,
)

_RE_HIDE = re.compile(
    r"\b(?:hide|close|dismiss)\s+(?:yourself|your\s+self|(?:" + _OPT_DET + r")?(?:screen|window|hud|interface|frontend|orb))\b",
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

        if _RE_INFO_QUESTION.match(cleaned):
            return None

        if _RE_MINIMIZE.search(cleaned):
            self.hud.minimize()
            return "Minimized to orb mode."

        if _RE_EXPAND.search(cleaned):
            self.hud.expand()
            return "Expanded the HUD."

        if _RE_HIDE.search(cleaned):
            self.hud.hide()
            return "HUD hidden."

        return None
