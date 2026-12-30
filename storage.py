from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import secrets
import sqlite3
import time


STAT_AUDIO_KEY = "stats_audio_count"
STAT_VIDEO_KEY = "stats_video_count"
VOCAB_SEEDED_KEY = "vocab_seeded_v1"
USER_STATS_SEEDED_KEY = "user_stats_seeded_v1"
ENGINE_MIGRATED_TINYASR_KEY = "engine_migrated_tinyasr_hybrid_v1"
MAX_VOCABULARY_TERMS = 1000


def _ru_lower(value: str | None) -> str | None:
    if not isinstance(value, str):
        return value
    return value.lower().replace("ё", "е")


@dataclass(frozen=True)
class UserPrefs:
    user_id: int
    engine: str
    flash_model: str
    ui_lang: str = "ru"
    translate_lang: str = "ru"


@dataclass(frozen=True)
class AudioJob:
    job_id: str
    user_id: int
    file_id: str
    mime_type: str
    is_video_note: bool
    duration_sec: int | None
    last_text: str | None
    file_size: int = 0
    chat_id: int | None = None
    message_id: int | None = None
    source_title: str | None = None


@dataclass(frozen=True)
class TranscriptionStats:
    audio_count: int
    video_count: int

    @property
    def total_count(self) -> int:
        return self.audio_count + self.video_count


@dataclass(frozen=True)
class UserTranscriptionStat:
    user_id: int
    display_name: str
    audio_count: int
    video_count: int

    @property
    def total_count(self) -> int:
        return self.audio_count + self.video_count


@dataclass(frozen=True)
class DynamicUser:
    user_id: int
    note: str
    added_by: int | None
    created_at: str


@dataclass(frozen=True)
class DeletedUserUndo:
    undo_id: str
    user_id: int
    note: str
    added_by: int | None
    original_created_at: str
    deleted_at: float


@dataclass(frozen=True)
class AccessRequest:
    user_id: int
    display_name: str
    username: str
    status: str
    last_notified_at: float

    def format_note(self) -> str:
        name = self.display_name.strip()
        uname = self.username.strip().lstrip("@")
        if name and uname:
            return f"{name} (@{uname})"[:100]
        if name:
            return name[:100]
        if uname:
            return f"@{uname}"[:100]
        return ""



class Storage:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.create_function("LOWER", 1, _ru_lower)
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_prefs (
                    user_id INTEGER PRIMARY KEY,
                    engine TEXT NOT NULL,
                    flash_model TEXT NOT NULL,
                    ui_lang TEXT NOT NULL DEFAULT 'ru',
                    translate_lang TEXT NOT NULL DEFAULT 'ru',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audio_jobs (
                    job_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    file_id TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    is_video_note INTEGER NOT NULL,
                    duration_sec INTEGER,
                    last_text TEXT,
                    file_size INTEGER NOT NULL DEFAULT 0,
                    chat_id INTEGER,
                    message_id INTEGER,
                    source_title TEXT,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audio_jobs_created_at
                    ON audio_jobs(created_at);

                CREATE TABLE IF NOT EXISTS allowed_users (
                    user_id INTEGER PRIMARY KEY,
                    note TEXT NOT NULL DEFAULT '',
                    added_by INTEGER,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vocabulary (
                    term_norm TEXT PRIMARY KEY,
                    term TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS access_requests (
                    user_id INTEGER PRIMARY KEY,
                    display_name TEXT NOT NULL DEFAULT '',
                    username TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    last_notified_at REAL NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS deleted_users_undo (
                    undo_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    added_by INTEGER,
                    original_created_at TEXT NOT NULL,
                    deleted_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_stats (
                    user_id INTEGER PRIMARY KEY,
                    display_name TEXT NOT NULL DEFAULT '',
                    audio_count INTEGER NOT NULL DEFAULT 0,
                    video_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Безопасная миграция существующих таблиц user_prefs на новые колонки языков
            pref_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(user_prefs)").fetchall()
            }
            if "ui_lang" not in pref_cols:
                conn.execute(
                    "ALTER TABLE user_prefs ADD COLUMN ui_lang TEXT NOT NULL DEFAULT 'ru'"
                )
            if "translate_lang" not in pref_cols:
                conn.execute(
                    "ALTER TABLE user_prefs ADD COLUMN translate_lang TEXT NOT NULL DEFAULT 'ru'"
                )

            # Безопасная миграция audio_jobs для хранения метаданных больших файлов (MTProto)
            job_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(audio_jobs)").fetchall()
            }
            if "file_size" not in job_cols:
                conn.execute(
                    "ALTER TABLE audio_jobs ADD COLUMN file_size INTEGER NOT NULL DEFAULT 0"
                )
            if "chat_id" not in job_cols:
                conn.execute("ALTER TABLE audio_jobs ADD COLUMN chat_id INTEGER")
            if "message_id" not in job_cols:
                conn.execute("ALTER TABLE audio_jobs ADD COLUMN message_id INTEGER")
            if "source_title" not in job_cols:
                conn.execute("ALTER TABLE audio_jobs ADD COLUMN source_title TEXT")

            # Первичная инициализация счётчиков из уже существующих записей audio_jobs
            existing_audio = conn.execute(
                "SELECT value FROM meta WHERE key = ?", (STAT_AUDIO_KEY,)
            ).fetchone()
            if existing_audio is None:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM audio_jobs WHERE is_video_note = 0"
                ).fetchone()
                cnt = int(row["cnt"]) if row else 0
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    (STAT_AUDIO_KEY, str(cnt)),
                )

            existing_video = conn.execute(
                "SELECT value FROM meta WHERE key = ?", (STAT_VIDEO_KEY,)
            ).fetchone()
            if existing_video is None:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM audio_jobs WHERE is_video_note = 1"
                ).fetchone()
                cnt = int(row["cnt"]) if row else 0
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    (STAT_VIDEO_KEY, str(cnt)),
                )

            # Первичная инициализация по-пользовательской статистики из существующих audio_jobs
            seeded_user_stats = conn.execute(
                "SELECT value FROM meta WHERE key = ?", (USER_STATS_SEEDED_KEY,)
            ).fetchone()
            if seeded_user_stats is None:
                now_iso = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    """
                    INSERT OR IGNORE INTO user_stats (user_id, display_name, audio_count, video_count, updated_at)
                    SELECT
                        j.user_id,
                        COALESCE(a.note, ''),
                        SUM(CASE WHEN j.is_video_note = 0 THEN 1 ELSE 0 END),
                        SUM(CASE WHEN j.is_video_note = 1 THEN 1 ELSE 0 END),
                        ?
                    FROM audio_jobs j
                    LEFT JOIN allowed_users a ON a.user_id = j.user_id
                    GROUP BY j.user_id
                    """,
                    (now_iso,),
                )
                conn.execute(
                    """
                    INSERT INTO meta (key, value) VALUES (?, '1')
                    ON CONFLICT(key) DO UPDATE SET value = '1'
                    """,
                    (USER_STATS_SEEDED_KEY,),
                )

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def increment_transcription_stat(
        self,
        is_video_note: bool,
        user_id: int | None = None,
        display_name: str = "",
    ) -> None:
        key = STAT_VIDEO_KEY if is_video_note else STAT_AUDIO_KEY
        cleaned_name = " ".join(display_name.strip().split())[:100]
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO meta (key, value) VALUES (?, '1')
                ON CONFLICT(key) DO UPDATE
                    SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
                """,
                (key,),
            )
            if user_id is not None:
                audio_inc = 0 if is_video_note else 1
                video_inc = 1 if is_video_note else 0
                conn.execute(
                    """
                    INSERT INTO user_stats (user_id, display_name, audio_count, video_count, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        display_name = CASE
                            WHEN excluded.display_name != '' THEN excluded.display_name
                            ELSE user_stats.display_name
                        END,
                        audio_count = user_stats.audio_count + excluded.audio_count,
                        video_count = user_stats.video_count + excluded.video_count,
                        updated_at = excluded.updated_at
                    """,
                    (user_id, cleaned_name, audio_inc, video_inc, now),
                )

    def upsert_user_display_name(self, user_id: int, display_name: str) -> None:
        """Сохраняет отображаемое имя пользователя в user_stats без изменения счётчиков."""
        cleaned_name = " ".join(display_name.strip().split())[:100]
        if not cleaned_name:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_stats (user_id, display_name, audio_count, video_count, updated_at)
                VALUES (?, ?, 0, 0, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    updated_at = excluded.updated_at
                """,
                (user_id, cleaned_name, now),
            )

    def get_transcription_stats(self) -> TranscriptionStats:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value FROM meta WHERE key IN (?, ?)",
                (STAT_AUDIO_KEY, STAT_VIDEO_KEY),
            ).fetchall()
        data = {str(r["key"]): int(r["value"]) for r in rows}
        return TranscriptionStats(
            audio_count=data.get(STAT_AUDIO_KEY, 0),
            video_count=data.get(STAT_VIDEO_KEY, 0),
        )

    def list_user_transcription_stats(self) -> list[UserTranscriptionStat]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT user_id, display_name, audio_count, video_count
                FROM user_stats
                ORDER BY (audio_count + video_count) DESC, audio_count DESC, video_count DESC, user_id ASC
                """
            ).fetchall()
        return [
            UserTranscriptionStat(
                user_id=int(r["user_id"]),
                display_name=str(r["display_name"] or ""),
                audio_count=int(r["audio_count"] or 0),
                video_count=int(r["video_count"] or 0),
            )
            for r in rows
        ]

    # --- Динамически добавляемые пользователи ---

    def is_dynamic_user(self, user_id: int) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM allowed_users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return row is not None

    def add_dynamic_user(
        self,
        user_id: int,
        note: str = "",
        added_by: int | None = None,
    ) -> bool:
        """Добавляет пользователя в БД. Возвращает True, если создан новый, False если обновлён."""
        cleaned_note = note.strip()[:100]
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existed = (
                conn.execute(
                    "SELECT 1 FROM allowed_users WHERE user_id = ?",
                    (user_id,),
                ).fetchone()
                is not None
            )
            if existed:
                if cleaned_note:
                    conn.execute(
                        "UPDATE allowed_users SET note = ? WHERE user_id = ?",
                        (cleaned_note, user_id),
                    )
                return False
            conn.execute(
                """
                INSERT INTO allowed_users (user_id, note, added_by, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, cleaned_note, added_by, now),
            )
            return True

    def remove_dynamic_user(self, user_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM allowed_users WHERE user_id = ?",
                (user_id,),
            )
            conn.execute("DELETE FROM access_requests WHERE user_id = ?", (user_id,))
            return cur.rowcount > 0

    def remove_dynamic_user_with_undo(self, user_id: int) -> DeletedUserUndo | None:
        """Удаляет пользователя из allowed_users и сохраняет снимок для отмены удаления."""
        now = time.time()
        cutoff = now - 86400.0  # храним историю отмены 24 часа
        undo_id = secrets.token_urlsafe(6)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT user_id, note, added_by, created_at
                FROM allowed_users
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
            if not row:
                return None

            note = str(row["note"] or "")
            added_by = int(row["added_by"]) if row["added_by"] is not None else None
            original_created_at = str(row["created_at"])

            conn.execute("DELETE FROM allowed_users WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM access_requests WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM deleted_users_undo WHERE deleted_at < ?", (cutoff,))
            conn.execute(
                """
                INSERT INTO deleted_users_undo
                    (undo_id, user_id, note, added_by, original_created_at, deleted_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (undo_id, user_id, note, added_by, original_created_at, now),
            )
        return DeletedUserUndo(
            undo_id=undo_id,
            user_id=user_id,
            note=note,
            added_by=added_by,
            original_created_at=original_created_at,
            deleted_at=now,
        )

    def get_latest_deleted_user_undo(self, max_age_seconds: float = 86400.0) -> DeletedUserUndo | None:
        """Возвращает последнее доступное для восстановления удаление пользователя."""
        cutoff = time.time() - max_age_seconds
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.undo_id, u.user_id, u.note, u.added_by, u.original_created_at, u.deleted_at
                FROM deleted_users_undo u
                LEFT JOIN allowed_users a ON a.user_id = u.user_id
                WHERE u.deleted_at >= ? AND a.user_id IS NULL
                ORDER BY u.deleted_at DESC
                LIMIT 1
                """,
                (cutoff,),
            ).fetchone()
        if not row:
            return None
        return DeletedUserUndo(
            undo_id=str(row["undo_id"]),
            user_id=int(row["user_id"]),
            note=str(row["note"] or ""),
            added_by=int(row["added_by"]) if row["added_by"] is not None else None,
            original_created_at=str(row["original_created_at"]),
            deleted_at=float(row["deleted_at"]),
        )

    def restore_deleted_user(self, undo_id: str) -> DynamicUser | None:
        """Восстанавливает ранее удалённого пользователя с его исходной позицией и именем."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT undo_id, user_id, note, added_by, original_created_at
                FROM deleted_users_undo
                WHERE undo_id = ?
                """,
                (undo_id,),
            ).fetchone()
            if not row:
                return None

            user_id = int(row["user_id"])
            note = str(row["note"] or "")
            added_by = int(row["added_by"]) if row["added_by"] is not None else None
            original_created_at = str(row["original_created_at"])

            conn.execute(
                """
                INSERT INTO allowed_users (user_id, note, added_by, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO NOTHING
                """,
                (user_id, note, added_by, original_created_at),
            )
            conn.execute("DELETE FROM deleted_users_undo WHERE user_id = ?", (user_id,))
        return DynamicUser(
            user_id=user_id,
            note=note,
            added_by=added_by,
            created_at=original_created_at,
        )

    def list_dynamic_users(self) -> list[DynamicUser]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT user_id, note, added_by, created_at
                FROM allowed_users
                ORDER BY created_at ASC, user_id ASC
                """
            ).fetchall()
        return [
            DynamicUser(
                user_id=int(r["user_id"]),
                note=str(r["note"] or ""),
                added_by=int(r["added_by"]) if r["added_by"] is not None else None,
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    # --- Заявки на доступ от неавторизованных пользователей ---

    def register_access_request(
        self,
        user_id: int,
        display_name: str = "",
        username: str = "",
        cooldown_seconds: float = 3600.0,
    ) -> bool:
        """
        Регистрирует попытку входа неавторизованного пользователя.
        Возвращает True, если нужно уведомить админов (первая попытка или истёк cooldown).
        """
        cleaned_name = " ".join(display_name.strip().split())[:100]
        cleaned_username = username.strip().lstrip("@")[:64]
        now = time.time()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT display_name, username, status, last_notified_at FROM access_requests WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            # Cooldown защищает от спама только по активной/отклонённой заявке;
            # если ранее доступ уже одобрялся (approved), но пользователя удалили — уведомляем админа сразу.
            if (
                row is not None
                and str(row["status"] or "") in ("pending", "denied")
                and (now - float(row["last_notified_at"])) < cooldown_seconds
            ):
                new_name = cleaned_name or str(row["display_name"] or "")
                new_uname = cleaned_username or str(row["username"] or "")
                conn.execute(
                    "UPDATE access_requests SET display_name = ?, username = ? WHERE user_id = ?",
                    (new_name, new_uname, user_id),
                )
                return False

            conn.execute(
                """
                INSERT INTO access_requests (user_id, display_name, username, status, last_notified_at)
                VALUES (?, ?, ?, 'pending', ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name = CASE WHEN excluded.display_name != '' THEN excluded.display_name ELSE access_requests.display_name END,
                    username = CASE WHEN excluded.username != '' THEN excluded.username ELSE access_requests.username END,
                    status = 'pending',
                    last_notified_at = excluded.last_notified_at
                """,
                (user_id, cleaned_name, cleaned_username, now),
            )
            return True

    def get_access_request(self, user_id: int) -> AccessRequest | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT user_id, display_name, username, status, last_notified_at
                FROM access_requests WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
        if not row:
            return None
        return AccessRequest(
            user_id=int(row["user_id"]),
            display_name=str(row["display_name"] or ""),
            username=str(row["username"] or ""),
            status=str(row["status"] or "pending"),
            last_notified_at=float(row["last_notified_at"] or 0.0),
        )

    def set_access_request_status(self, user_id: int, status: str) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO access_requests (user_id, display_name, username, status, last_notified_at)
                VALUES (?, '', '', ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    status = excluded.status,
                    last_notified_at = excluded.last_notified_at
                """,
                (user_id, status, now),
            )

    # --- Словарь терминов (/vocab) ---

    def seed_vocabulary(self, initial_terms: Iterable[str]) -> None:
        """Однократно импортирует термины из .env в SQLite при первом запуске."""
        if self.get_meta(VOCAB_SEEDED_KEY) == "1":
            return
        terms = [t.strip() for t in initial_terms if t and t.strip()]
        if terms:
            self.add_vocabulary_terms(terms)
        self.set_meta(VOCAB_SEEDED_KEY, "1")

    def list_vocabulary(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT term FROM vocabulary ORDER BY term_norm ASC, term ASC"
            ).fetchall()
        return [str(r["term"]) for r in rows]

    def add_vocabulary_terms(
        self,
        terms: Iterable[str],
        max_terms: int = MAX_VOCABULARY_TERMS,
    ) -> tuple[list[str], list[str], list[str]]:
        """
        Добавляет термины в словарь (дедупликация без учёта регистра и ё/е).
        Возвращает (added, already_exists, skipped_limit).
        """
        now = datetime.now(timezone.utc).isoformat()
        added: list[str] = []
        already_exists: list[str] = []
        skipped_limit: list[str] = []

        with self._connect() as conn:
            count_row = conn.execute("SELECT COUNT(*) AS cnt FROM vocabulary").fetchone()
            current_count = int(count_row["cnt"]) if count_row else 0

            for raw in terms:
                term = " ".join(raw.strip().split())
                if not term:
                    continue
                term = term[:100]
                norm = _ru_lower(term) or ""
                if not norm:
                    continue

                existed = conn.execute(
                    "SELECT 1 FROM vocabulary WHERE term_norm = ?",
                    (norm,),
                ).fetchone()
                if existed:
                    already_exists.append(term)
                    continue

                if current_count >= max_terms:
                    skipped_limit.append(term)
                    continue

                conn.execute(
                    "INSERT INTO vocabulary (term_norm, term, created_at) VALUES (?, ?, ?)",
                    (norm, term, now),
                )
                current_count += 1
                added.append(term)

        return added, already_exists, skipped_limit

    def remove_vocabulary_terms(self, terms: Iterable[str]) -> tuple[list[str], list[str]]:
        """Удаляет термины (без учёта регистра и ё/е). Возвращает (removed, not_found)."""
        removed: list[str] = []
        not_found: list[str] = []
        with self._connect() as conn:
            for raw in terms:
                term = " ".join(raw.strip().split())
                if not term:
                    continue
                norm = _ru_lower(term) or ""
                row = conn.execute(
                    "SELECT term FROM vocabulary WHERE term_norm = ?",
                    (norm,),
                ).fetchone()
                if not row:
                    not_found.append(term)
                    continue
                conn.execute("DELETE FROM vocabulary WHERE term_norm = ?", (norm,))
                removed.append(str(row["term"]))
        return removed, not_found

    def clear_vocabulary(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM vocabulary")
            return cur.rowcount

    # --- Настройки пользователей и история задач ---

    def get_user_prefs(
        self,
        user_id: int,
        default_engine: str,
        default_flash_model: str,
        default_ui_lang: str = "ru",
        default_translate_lang: str = "ru",
    ) -> UserPrefs:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT engine, flash_model, ui_lang, translate_lang FROM user_prefs WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row:
            return UserPrefs(
                user_id=user_id,
                engine=str(row["engine"]),
                flash_model=str(row["flash_model"]),
                ui_lang=str(row["ui_lang"] or default_ui_lang),
                translate_lang=str(row["translate_lang"] or default_translate_lang),
            )
        return UserPrefs(
            user_id=user_id,
            engine=default_engine,
            flash_model=default_flash_model,
            ui_lang=default_ui_lang,
            translate_lang=default_translate_lang,
        )

    def save_user_prefs(
        self,
        user_id: int,
        engine: str,
        flash_model: str,
        ui_lang: str | None = None,
        translate_lang: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT ui_lang, translate_lang FROM user_prefs WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            final_ui = (
                ui_lang
                if ui_lang is not None
                else (str(existing["ui_lang"]) if existing and existing["ui_lang"] else "ru")
            )
            final_tr = (
                translate_lang
                if translate_lang is not None
                else (
                    str(existing["translate_lang"])
                    if existing and existing["translate_lang"]
                    else "ru"
                )
            )
            conn.execute(
                """
                INSERT INTO user_prefs (user_id, engine, flash_model, ui_lang, translate_lang, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    engine = excluded.engine,
                    flash_model = excluded.flash_model,
                    ui_lang = excluded.ui_lang,
                    translate_lang = excluded.translate_lang,
                    updated_at = excluded.updated_at
                """,
                (user_id, engine, flash_model, final_ui, final_tr, now),
            )

    def save_user_languages(
        self,
        user_id: int,
        default_engine: str,
        default_flash_model: str,
        ui_lang: str | None = None,
        translate_lang: str | None = None,
    ) -> UserPrefs:
        current = self.get_user_prefs(user_id, default_engine, default_flash_model)
        new_ui = ui_lang if ui_lang is not None else current.ui_lang
        new_tr = translate_lang if translate_lang is not None else current.translate_lang
        self.save_user_prefs(
            user_id=user_id,
            engine=current.engine,
            flash_model=current.flash_model,
            ui_lang=new_ui,
            translate_lang=new_tr,
        )
        return UserPrefs(
            user_id=user_id,
            engine=current.engine,
            flash_model=current.flash_model,
            ui_lang=new_ui,
            translate_lang=new_tr,
        )

    def migrate_all_users_to_engine(
        self,
        target_engine: str,
        migration_key: str = ENGINE_MIGRATED_TINYASR_KEY,
    ) -> int:
        """
        Однократно переводит всех существующих пользователей в user_prefs на target_engine,
        сохраняя их настройки flash_model, ui_lang и translate_lang.
        Повторные вызовы ничего не меняют, чтобы не перезаписывать будущий ручной выбор в /model.
        """
        if self.get_meta(migration_key) == "1":
            return 0
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE user_prefs SET engine = ?, updated_at = ? WHERE engine != ?",
                (target_engine, now, target_engine),
            )
            conn.execute(
                """
                INSERT INTO meta (key, value) VALUES (?, '1')
                ON CONFLICT(key) DO UPDATE SET value = '1'
                """,
                (migration_key,),
            )
            return int(cur.rowcount or 0)

    def list_user_ui_languages(self) -> dict[int, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT user_id, ui_lang FROM user_prefs").fetchall()
        return {int(r["user_id"]): str(r["ui_lang"] or "ru") for r in rows}

    def create_audio_job(
        self,
        user_id: int,
        file_id: str,
        mime_type: str,
        is_video_note: bool,
        duration_sec: int | None,
        last_text: str | None = None,
        file_size: int = 0,
        chat_id: int | None = None,
        message_id: int | None = None,
        source_title: str | None = None,
    ) -> str:
        job_id = secrets.token_urlsafe(8)
        now = time.time()
        cutoff = now - 7 * 86400  # храним историю кнопок 7 дней
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audio_jobs
                    (job_id, user_id, file_id, mime_type, is_video_note, duration_sec, last_text, file_size, chat_id, message_id, source_title, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    user_id,
                    file_id,
                    mime_type,
                    int(is_video_note),
                    duration_sec,
                    last_text,
                    int(file_size or 0),
                    chat_id,
                    message_id,
                    source_title,
                    now,
                ),
            )
            conn.execute("DELETE FROM audio_jobs WHERE created_at < ?", (cutoff,))
        return job_id

    def update_job_text(self, job_id: str, text: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE audio_jobs SET last_text = ? WHERE job_id = ?",
                (text, job_id),
            )

    def update_job_source_title(self, job_id: str, source_title: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE audio_jobs SET source_title = ? WHERE job_id = ?",
                (source_title, job_id),
            )

    def get_audio_job(self, job_id: str) -> AudioJob | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT job_id, user_id, file_id, mime_type, is_video_note, duration_sec, last_text, file_size, chat_id, message_id, source_title
                FROM audio_jobs WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
        if not row:
            return None
        return AudioJob(
            job_id=str(row["job_id"]),
            user_id=int(row["user_id"]),
            file_id=str(row["file_id"]),
            mime_type=str(row["mime_type"]),
            is_video_note=bool(row["is_video_note"]),
            duration_sec=row["duration_sec"],
            last_text=row["last_text"],
            file_size=int(row["file_size"] or 0),
            chat_id=int(row["chat_id"]) if row["chat_id"] is not None else None,
            message_id=int(row["message_id"]) if row["message_id"] is not None else None,
            source_title=str(row["source_title"]) if row["source_title"] else None,
        )