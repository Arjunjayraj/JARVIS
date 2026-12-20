"""Natural voice/chat command handler for persistent SQLite facts and reminders."""

from __future__ import annotations

import re

from memory.store import MemoryStore

_PROFILE_HINTS = ("name", "live", "work", "birthday", "city", "country", "email", "age")

_RE_REMEMBER_MY = re.compile(
    r"^(?:please\s+)?remember\s+(?:that\s+)?my\s+(.+?)\s+(?:is|are)\s+(.+)$",
    re.IGNORECASE,
)
_RE_REMEMBER_I = re.compile(
    r"^(?:please\s+)?remember\s+(?:that\s+)?i\s+(.+)$",
    re.IGNORECASE,
)
_RE_REMEMBER_GENERIC = re.compile(
    r"^(?:please\s+)?(?:remember|note)\s+(?:that\s+)?(.+)$",
    re.IGNORECASE,
)

_RE_FORGET = re.compile(
    r"^(?:please\s+)?forget\s+(?:about\s+)?(?:my\s+)?(.+)$",
    re.IGNORECASE,
)

_RE_LIST_ALL_FACTS = re.compile(
    r"^(?:what\s+do\s+you\s+remember(?:\s+about\s+me)?|list\s+my\s+(?:memories|facts)|show\s+(?:me\s+)?my\s+(?:memories|facts))[\s?.!]*$",
    re.IGNORECASE,
)
_RE_RECALL_ABOUT = re.compile(
    r"^what\s+do\s+you\s+remember\s+about\s+(.+?)[\s?.!]*$",
    re.IGNORECASE,
)
_RE_WHAT_IS_MY = re.compile(
    r"^what(?:'s|\s+is)\s+my\s+(.+?)[\s?.!]*$",
    re.IGNORECASE,
)

_RE_REMIND_ADD = re.compile(
    r"^(?:please\s+)?(?:remind\s+me\s+to|add\s+(?:a\s+)?reminder(?:\s+to)?)\s+(.+)$",
    re.IGNORECASE,
)
_RE_REMIND_DUE = re.compile(
    r"^(.+?)\s+((?:at|on|in|by)\s+.+|tomorrow(?:\s+.+)?|tonight(?:\s+.+)?)$",
    re.IGNORECASE,
)
_RE_REMIND_LIST = re.compile(
    r"^(?:what\s+are\s+my\s+reminders|list\s+(?:my\s+)?reminders|show\s+(?:me\s+)?(?:my\s+)?reminders|do\s+i\s+have\s+any\s+reminders)[\s?.!]*$",
    re.IGNORECASE,
)
_RE_REMIND_DONE = re.compile(
    r"^(?:please\s+)?(?:(?:complete|finish|close)\s+reminder\s+(.+?)|mark\s+(?:reminder\s+)?(.+?)(?:\s+as)?\s+done)[\s?.!]*$",
    re.IGNORECASE,
)


def _strip_end_punct(text: str) -> str:
    return text.strip().rstrip(".!?").strip()


def _infer_category(key: str) -> str:
    lower = key.lower()
    if any(hint in lower for hint in _PROFILE_HINTS):
        return "profile"
    return "preference"


class MemoryCommandHandler:
    """Interprets natural spoken or typed memory and reminder commands."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def try_handle(self, user_text: str) -> str | None:
        cleaned = user_text.strip()
        if not cleaned:
            return None

        # 1. List reminders
        if _RE_REMIND_LIST.match(cleaned):
            reminders = self.store.list_reminders(status="open")
            if not reminders:
                return "You have no open reminders."
            parts = []
            for rem in reminders[:10]:
                due = f" ({rem.due_at})" if rem.due_at else ""
                parts.append(f"number {rem.id}: {rem.title}{due}")
            return "Your open reminders are: " + "; ".join(parts) + "."

        # 2. Complete reminder
        m_done = _RE_REMIND_DONE.match(cleaned)
        if m_done:
            target = (m_done.group(1) or m_done.group(2) or "").strip()
            item = self.store.complete_reminder(target)
            if item is None:
                return f"I couldn't find an open reminder matching {target}."
            return f"Marked reminder number {item.id} done: {item.title}."

        # 3. Add reminder
        m_rem = _RE_REMIND_ADD.match(cleaned)
        if m_rem:
            body = _strip_end_punct(m_rem.group(1))
            due_at: str | None = None
            title = body
            m_due = _RE_REMIND_DUE.match(body)
            if m_due:
                title = m_due.group(1).strip()
                due_at = m_due.group(2).strip()
            item = self.store.add_reminder(title, due_at=due_at)
            if item.due_at:
                return f"Reminder saved: {item.title} ({item.due_at})."
            return f"Reminder saved: {item.title}."

        # 4. Forget fact
        m_forget = _RE_FORGET.match(cleaned)
        if m_forget:
            topic = _strip_end_punct(m_forget.group(1))
            deleted = self.store.delete_fact(topic)
            if deleted == 0:
                return f"I didn't find anything saved about {topic}."
            noun = "memory" if deleted == 1 else "memories"
            return f"Okay, I forgot {deleted} {noun} matching {topic}."

        # 5. List all saved facts
        if _RE_LIST_ALL_FACTS.match(cleaned):
            all_facts = self.store.list_facts(include_sensitive=True)
            if not all_facts:
                return "I don't have any saved memories yet."
            safe_facts = [f for f in all_facts if not f.is_sensitive]
            sensitive_count = len(all_facts) - len(safe_facts)
            pieces = [f"{f.key} is {f.value}" for f in safe_facts[:8]]
            reply = ""
            if pieces:
                reply = "Here is what I remember: " + "; ".join(pieces) + "."
            if sensitive_count > 0:
                note = (
                    f" I also have {sensitive_count} sensitive item"
                    f"{'s' if sensitive_count != 1 else ''} stored privately."
                )
                reply = (reply + note).strip()
            return reply or "I don't have any non-sensitive memories to read aloud."

        # 6. Recall specific topic / "what is my <key>"
        m_about = _RE_RECALL_ABOUT.match(cleaned)
        if m_about:
            topic = _strip_end_punct(m_about.group(1))
            matches = self.store.search_facts(topic, include_sensitive=True, limit=5)
            if not matches:
                return f"I don't have anything saved about {topic} yet."
            safe = [f for f in matches if not f.is_sensitive]
            if not safe:
                return f"I have a sensitive item saved about {topic}, which I won't read aloud."
            return "; ".join(f"{f.key} is {f.value}" for f in safe) + "."

        m_what = _RE_WHAT_IS_MY.match(cleaned)
        if m_what:
            key = _strip_end_punct(m_what.group(1))
            # Skip non-memory system questions like "what is my battery"
            if key.lower() in ("battery", "cpu", "ram", "memory", "status", "ip", "ip address"):
                return None
            fact = self.store.get_fact(key)
            if fact is None:
                matches = self.store.search_facts(key, include_sensitive=True, limit=3)
                fact = matches[0] if matches else None
            if fact is None:
                return f"I don't have anything saved about {key} yet."
            if fact.is_sensitive:
                return f"Your {fact.key} is stored privately, so I won't read it aloud."
            return f"Your {fact.key} is {fact.value}."

        # 7. Save fact: "remember my <key> is <value>"
        m_my = _RE_REMEMBER_MY.match(cleaned)
        if m_my:
            key = _strip_end_punct(m_my.group(1))
            value = _strip_end_punct(m_my.group(2))
            fact = self.store.set_fact(key, value, category=_infer_category(key))
            if fact.is_sensitive:
                return f"Got it, I saved your {fact.key} privately on this Mac."
            return f"Got it, I'll remember that your {fact.key} is {fact.value}."

        # 8. Save fact: "remember that I ..."
        m_i = _RE_REMEMBER_I.match(cleaned)
        if m_i:
            stmt = _strip_end_punct(m_i.group(1))
            words = stmt.split()
            key = " ".join(words[:3]).lower() if len(words) > 3 else stmt.lower()
            fact = self.store.set_fact(key, f"I {stmt}", category=_infer_category(stmt))
            if fact.is_sensitive:
                return "Got it, I saved that privately on this Mac."
            return f"Got it, I'll remember that you {stmt}."

        # 9. Save generic note: "remember <statement>" / "note <statement>"
        m_gen = _RE_REMEMBER_GENERIC.match(cleaned)
        if m_gen:
            stmt = _strip_end_punct(m_gen.group(1))
            words = stmt.split()
            key = "note " + " ".join(words[:3]).lower()
            fact = self.store.set_fact(key, stmt, category="note")
            if fact.is_sensitive:
                return "Got it, I saved that note privately on this Mac."
            return f"Got it, I'll remember: {stmt}."

        return None
