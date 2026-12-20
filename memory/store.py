"""Thread-safe, owner-only (0600) local SQLite memory store for JARVIS."""

from __future__ import annotations

import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from security.audit import audit_event
from security.privacy import is_sensitive_text


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_key(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip().lower()).strip(" .,:;!?")


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@dataclass(frozen=True)
class StoredMessage:
    """One persisted conversation turn message."""

    id: int
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    provider: str
    created_at: str


@dataclass(frozen=True)
class MemoryFact:
    """One persisted personal fact or user preference."""

    id: int
    key: str
    value: str
    category: str
    is_sensitive: bool
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ReminderItem:
    """One persisted reminder."""

    id: int
    title: str
    due_at: str | None
    status: str
    created_at: str
    completed_at: str | None


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conversations_session_id
    ON conversations(session_id, id DESC);

CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    value TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    is_sensitive INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_facts_category
    ON facts(category);

CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    due_at TEXT,
    status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open', 'done')),
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_reminders_status
    ON reminders(status, id ASC);
"""


class MemoryStore:
    """Local SQLite store for conversations, facts, and reminders with 0600 permissions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.db_path.parent, 0o700)

        self._lock = threading.RLock()
        if not self.db_path.exists():
            fd = os.open(self.db_path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        os.chmod(self.db_path, 0o600)

        with self._lock:
            self._conn.execute("PRAGMA journal_mode=DELETE")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()
        os.chmod(self.db_path, 0o600)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    def add_message(
        self,
        role: Literal["user", "assistant"],
        content: str,
        *,
        session_id: str = "default",
        provider: str = "",
    ) -> int:
        if role not in ("user", "assistant"):
            raise ValueError(f"Invalid message role: {role!r}")
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO conversations (session_id, role, content, provider, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, provider, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def recent_messages(
        self,
        limit: int = 20,
        *,
        session_id: str | None = "default",
    ) -> list[StoredMessage]:
        if limit <= 0:
            return []
        with self._lock:
            if session_id is None:
                rows = self._conn.execute(
                    "SELECT id, session_id, role, content, provider, created_at "
                    "FROM conversations ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, session_id, role, content, provider, created_at "
                    "FROM conversations WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, int(limit)),
                ).fetchall()
        rows = list(reversed(rows))
        return [
            StoredMessage(
                id=int(r["id"]),
                session_id=str(r["session_id"]),
                role=r["role"],
                content=str(r["content"]),
                provider=str(r["provider"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def search_messages(self, query: str, *, limit: int = 10) -> list[StoredMessage]:
        cleaned = query.strip()
        if not cleaned or limit <= 0:
            return []
        pattern = f"%{_escape_like(cleaned)}%"
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, session_id, role, content, provider, created_at "
                "FROM conversations WHERE content LIKE ? ESCAPE '\\' "
                "ORDER BY id DESC LIMIT ?",
                (pattern, int(limit)),
            ).fetchall()
        return [
            StoredMessage(
                id=int(r["id"]),
                session_id=str(r["session_id"]),
                role=r["role"],
                content=str(r["content"]),
                provider=str(r["provider"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def clear_messages(self, *, session_id: str | None = None) -> int:
        with self._lock:
            if session_id is None:
                cur = self._conn.execute("DELETE FROM conversations")
            else:
                cur = self._conn.execute(
                    "DELETE FROM conversations WHERE session_id = ?", (session_id,)
                )
            self._conn.commit()
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Facts & Preferences
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> MemoryFact:
        return MemoryFact(
            id=int(row["id"]),
            key=str(row["key"]),
            value=str(row["value"]),
            category=str(row["category"]),
            is_sensitive=bool(row["is_sensitive"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def set_fact(
        self,
        key: str,
        value: str,
        *,
        category: str = "general",
    ) -> MemoryFact:
        norm_key = _normalize_key(key)
        clean_value = value.strip()
        if not norm_key or not clean_value:
            raise ValueError("Fact key and value must not be empty.")
        sensitive = is_sensitive_text(f"{norm_key}: {clean_value}")
        now = _utc_now_iso()

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO facts (key, value, category, is_sensitive, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    is_sensitive = excluded.is_sensitive,
                    updated_at = excluded.updated_at
                """,
                (norm_key, clean_value, category.strip() or "general", int(sensitive), now, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM facts WHERE key = ?", (norm_key,)
            ).fetchone()

        audit_event(
            action="memory_fact_saved",
            actor="memory",
            status="ok",
            details={"category": category.strip() or "general", "is_sensitive": sensitive},
        )
        return self._row_to_fact(row)

    def get_fact(self, key: str) -> MemoryFact | None:
        norm_key = _normalize_key(key)
        if not norm_key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM facts WHERE key = ?", (norm_key,)
            ).fetchone()
        return self._row_to_fact(row) if row is not None else None

    def list_facts(
        self,
        *,
        include_sensitive: bool = True,
        category: str | None = None,
    ) -> list[MemoryFact]:
        clauses: list[str] = []
        params: list[object] = []
        if not include_sensitive:
            clauses.append("is_sensitive = 0")
        if category is not None:
            clauses.append("category = ?")
            params.append(category.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM facts {where} ORDER BY updated_at DESC, id DESC",
                params,
            ).fetchall()
        return [self._row_to_fact(r) for r in rows]

    def search_facts(
        self,
        query: str,
        *,
        include_sensitive: bool = True,
        limit: int = 10,
    ) -> list[MemoryFact]:
        cleaned = query.strip()
        if not cleaned or limit <= 0:
            return []
        pattern = f"%{_escape_like(cleaned)}%"
        sensitive_clause = "" if include_sensitive else "AND is_sensitive = 0"
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM facts
                WHERE (key LIKE ? ESCAPE '\\' OR value LIKE ? ESCAPE '\\')
                {sensitive_clause}
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (pattern, pattern, int(limit)),
            ).fetchall()
        return [self._row_to_fact(r) for r in rows]

    def delete_fact(self, key_or_query: str) -> int:
        norm = _normalize_key(key_or_query)
        if not norm:
            return 0
        with self._lock:
            cur = self._conn.execute("DELETE FROM facts WHERE key = ?", (norm,))
            deleted = int(cur.rowcount)
            if deleted == 0:
                pattern = f"%{_escape_like(norm)}%"
                cur = self._conn.execute(
                    "DELETE FROM facts WHERE key LIKE ? ESCAPE '\\'", (pattern,)
                )
                deleted = int(cur.rowcount)
            self._conn.commit()
        if deleted > 0:
            audit_event(
                action="memory_fact_deleted",
                actor="memory",
                status="ok",
                details={"deleted_count": deleted},
            )
        return deleted

    # ------------------------------------------------------------------
    # Reminders
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_reminder(row: sqlite3.Row) -> ReminderItem:
        return ReminderItem(
            id=int(row["id"]),
            title=str(row["title"]),
            due_at=str(row["due_at"]) if row["due_at"] is not None else None,
            status=str(row["status"]),
            created_at=str(row["created_at"]),
            completed_at=str(row["completed_at"]) if row["completed_at"] is not None else None,
        )

    def add_reminder(
        self,
        title: str,
        *,
        due_at: str | None = None,
    ) -> ReminderItem:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Reminder title must not be empty.")
        clean_due = due_at.strip() if due_at and due_at.strip() else None
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO reminders (title, due_at, status, created_at) VALUES (?, ?, 'open', ?)",
                (clean_title, clean_due, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM reminders WHERE id = ?", (int(cur.lastrowid),)
            ).fetchone()
        audit_event(
            action="memory_reminder_added",
            actor="memory",
            status="ok",
            details={"has_due_at": clean_due is not None},
        )
        return self._row_to_reminder(row)

    def list_reminders(self, *, status: str | None = "open") -> list[ReminderItem]:
        with self._lock:
            if status is None:
                rows = self._conn.execute(
                    "SELECT * FROM reminders ORDER BY status ASC, id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE status = ? ORDER BY id ASC",
                    (status,),
                ).fetchall()
        return [self._row_to_reminder(r) for r in rows]

    def complete_reminder(self, identifier: int | str) -> ReminderItem | None:
        now = _utc_now_iso()
        with self._lock:
            row: sqlite3.Row | None = None
            target_id: int | None = None
            if isinstance(identifier, int):
                target_id = identifier
            elif isinstance(identifier, str) and identifier.strip().isdigit():
                target_id = int(identifier.strip())

            if target_id is not None:
                row = self._conn.execute(
                    "SELECT * FROM reminders WHERE id = ? AND status = 'open'",
                    (target_id,),
                ).fetchone()
            elif isinstance(identifier, str) and identifier.strip():
                pattern = f"%{_escape_like(identifier.strip())}%"
                row = self._conn.execute(
                    "SELECT * FROM reminders WHERE status = 'open' "
                    "AND title LIKE ? ESCAPE '\\' ORDER BY id ASC LIMIT 1",
                    (pattern,),
                ).fetchone()

            if row is None:
                return None

            rem_id = int(row["id"])
            self._conn.execute(
                "UPDATE reminders SET status = 'done', completed_at = ? WHERE id = ?",
                (now, rem_id),
            )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM reminders WHERE id = ?", (rem_id,)
            ).fetchone()

        audit_event(
            action="memory_reminder_completed",
            actor="memory",
            status="ok",
            details={"reminder_id": int(updated["id"])},
        )
        return self._row_to_reminder(updated)

    def delete_reminder(self, reminder_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM reminders WHERE id = ?", (int(reminder_id),)
            )
            self._conn.commit()
            return int(cur.rowcount) > 0

    # ------------------------------------------------------------------
    # Context & Stats
    # ------------------------------------------------------------------

    def build_context_block(
        self,
        *,
        include_sensitive: bool = False,
        max_facts: int = 12,
        max_reminders: int = 8,
    ) -> str:
        """Build a concise prompt context block of known facts and open reminders."""
        facts = self.list_facts(include_sensitive=include_sensitive)[:max_facts]
        reminders = self.list_reminders(status="open")[:max_reminders]
        if not facts and not reminders:
            return ""

        lines: list[str] = ["Local user memory (use naturally when relevant):"]
        if facts:
            lines.append("Facts:")
            for fact in facts:
                lines.append(f"- {fact.key}: {fact.value}")
        if reminders:
            lines.append("Open reminders:")
            for rem in reminders:
                suffix = f" ({rem.due_at})" if rem.due_at else ""
                lines.append(f"- #{rem.id}: {rem.title}{suffix}")
        return "\n".join(lines)

    def stats(self) -> dict[str, int]:
        with self._lock:
            msg_count = int(self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0])
            fact_count = int(self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0])
            open_rem = int(
                self._conn.execute("SELECT COUNT(*) FROM reminders WHERE status = 'open'").fetchone()[0]
            )
            total_rem = int(self._conn.execute("SELECT COUNT(*) FROM reminders").fetchone()[0])
        return {
            "messages": msg_count,
            "facts": fact_count,
            "open_reminders": open_rem,
            "total_reminders": total_rem,
        }
