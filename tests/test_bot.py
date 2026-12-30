from __future__ import annotations

import asyncio
import json
import os
import sys
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from storage import Storage, TranscriptionStats, UserPrefs, _ru_lower


class TestStorage(unittest.TestCase):
    def test_prefs_jobs_and_stats_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "test.db")
            prefs = db.get_user_prefs(100, "flash_lite", "auto_lite")
            self.assertEqual(prefs.engine, "flash_lite")
            self.assertEqual(prefs.flash_model, "auto_lite")

            db.save_user_prefs(100, "transcribe_smart", "gemini-3.5-flash-lite")
            prefs2 = db.get_user_prefs(100, "flash_lite", "auto_lite")
            self.assertEqual(prefs2.engine, "transcribe_smart")
            self.assertEqual(prefs2.flash_model, "gemini-3.5-flash-lite")

            job_id = db.create_audio_job(100, "file123", "audio/ogg", False, 12, "Привет")
            job = db.get_audio_job(job_id)
            self.assertIsNotNone(job)
            assert job is not None
            self.assertEqual(job.file_id, "file123")
            self.assertEqual(job.last_text, "Привет")

            db.update_job_text(job_id, "Обновлённый текст")
            job2 = db.get_audio_job(job_id)
            assert job2 is not None
            self.assertEqual(job2.last_text, "Обновлённый текст")

            st0 = db.get_transcription_stats()
            self.assertEqual((st0.audio_count, st0.video_count, st0.total_count), (0, 0, 0))
            db.increment_transcription_stat(is_video_note=False)
            db.increment_transcription_stat(is_video_note=False)
            db.increment_transcription_stat(is_video_note=True)
            st1 = db.get_transcription_stats()
            self.assertEqual((st1.audio_count, st1.video_count, st1.total_count), (2, 1, 3))

    def test_dynamic_users_crud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "users.db")
            self.assertFalse(db.is_dynamic_user(555))
            self.assertTrue(db.add_dynamic_user(555, note="Иван", added_by=111))
            self.assertTrue(db.is_dynamic_user(555))
            # Повторное добавление обновляет заметку и возвращает False
            self.assertFalse(db.add_dynamic_user(555, note="Иван Петров", added_by=111))
            users = db.list_dynamic_users()
            self.assertEqual(len(users), 1)
            self.assertEqual(users[0].user_id, 555)
            self.assertEqual(users[0].note, "Иван Петров")

            self.assertTrue(db.remove_dynamic_user(555))
            self.assertFalse(db.is_dynamic_user(555))
            self.assertFalse(db.remove_dynamic_user(555))

    def test_vocabulary_seed_and_crud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "vocab.db")
            db.seed_vocabulary(["ММК", "ЛПЦ-11"])
            self.assertEqual(db.list_vocabulary(), ["ЛПЦ-11", "ММК"])

            # Добавление с дедупликацией по регистру и ё/е
            added, existed, skipped = db.add_vocabulary_terms(["ммк", "Ёжик", "ежик", "Флогистон"])
            self.assertEqual(added, ["Ёжик", "Флогистон"])
            self.assertEqual(existed, ["ммк", "ежик"])
            self.assertEqual(skipped, [])

            removed, not_found = db.remove_vocabulary_terms(["ежик", "НетТакого"])
            self.assertEqual(removed, ["Ёжик"])
            self.assertEqual(not_found, ["НетТакого"])

            # Повторный seed после удаления термина из .env не должен восстанавливать удалённое
            db.remove_vocabulary_terms(["ММК"])
            db.seed_vocabulary(["ММК", "ЛПЦ-11"])
            self.assertNotIn("ММК", db.list_vocabulary())

            cleared = db.clear_vocabulary()
            self.assertEqual(cleared, 2)
            self.assertEqual(db.list_vocabulary(), [])

    def test_stats_backfill_from_existing_audio_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE audio_jobs (
                    job_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    file_id TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    is_video_note INTEGER NOT NULL,
                    duration_sec INTEGER,
                    last_text TEXT,
                    created_at REAL NOT NULL
                );
                INSERT INTO audio_jobs VALUES ('j1', 1, 'f1', 'audio/ogg', 0, 5, 'a', 1.0);
                INSERT INTO audio_jobs VALUES ('j2', 1, 'f2', 'audio/ogg', 0, 6, 'b', 2.0);
                INSERT INTO audio_jobs VALUES ('j3', 1, 'f3', 'video/mp4', 1, 7, 'c', 3.0);
                """
            )
            conn.commit()
            conn.close()

            db = Storage(db_path)
            stats = db.get_transcription_stats()
            self.assertEqual((stats.audio_count, stats.video_count, stats.total_count), (2, 1, 3))

    def test_access_requests_cooldown_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "req.db")
            # Первое обращение — нужно уведомить админа
            self.assertTrue(
                db.register_access_request(
                    777, display_name="Иван Петров", username="ivan_p", cooldown_seconds=3600.0
                )
            )
            req = db.get_access_request(777)
            self.assertIsNotNone(req)
            assert req is not None
            self.assertEqual(req.status, "pending")
            self.assertEqual(req.format_note(), "Иван Петров (@ivan_p)")

            # Повторное обращение в пределах cooldown — не спамим админу
            self.assertFalse(
                db.register_access_request(
                    777, display_name="Иван Петров", username="ivan_p", cooldown_seconds=3600.0
                )
            )

            # После истечения cooldown (0 сек) — снова разрешено уведомить
            self.assertTrue(
                db.register_access_request(
                    777, display_name="Иван", username="ivan_p", cooldown_seconds=0.0
                )
            )

            db.set_access_request_status(777, "approved")
            req2 = db.get_access_request(777)
            assert req2 is not None
            self.assertEqual(req2.status, "approved")

    def test_remove_dynamic_user_with_undo_and_restore_preserves_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "undo.db")
            db.add_dynamic_user(501, note="Катя", added_by=111)
            db.add_dynamic_user(502, note="Коля", added_by=111)
            db.add_dynamic_user(503, note="Александра", added_by=111)
            self.assertIsNone(db.get_latest_deleted_user_undo())

            # Удаляем среднего пользователя (№2 — Коля)
            undo = db.remove_dynamic_user_with_undo(502)
            self.assertIsNotNone(undo)
            assert undo is not None
            self.assertEqual(undo.user_id, 502)
            self.assertEqual(undo.note, "Коля")
            self.assertFalse(db.is_dynamic_user(502))
            self.assertEqual([u.user_id for u in db.list_dynamic_users()], [501, 503])

            latest = db.get_latest_deleted_user_undo()
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest.undo_id, undo.undo_id)

            # Отменяем удаление — Коля возвращается ровно на 2-е место с тем же именем
            restored = db.restore_deleted_user(undo.undo_id)
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(restored.user_id, 502)
            self.assertEqual(restored.note, "Коля")
            self.assertTrue(db.is_dynamic_user(502))
            self.assertEqual([u.user_id for u in db.list_dynamic_users()], [501, 502, 503])
            # Повторный откат того же undo_id возвращает None
            self.assertIsNone(db.restore_deleted_user(undo.undo_id))
            self.assertIsNone(db.get_latest_deleted_user_undo())

    def test_access_request_resets_after_approve_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "re_req.db")
            # 1) Первая попытка входа -> админу отправляется заявка
            self.assertTrue(
                db.register_access_request(
                    777, display_name="Иван", username="ivan", cooldown_seconds=3600.0
                )
            )
            # 2) Админ одобряет доступ и добавляет пользователя
            db.add_dynamic_user(777, note="Иван (@ivan)", added_by=111)
            db.set_access_request_status(777, "approved")

            # 3) Админ удаляет пользователя (через undo-удаление) -> запись заявки очищается
            undo = db.remove_dynamic_user_with_undo(777)
            self.assertIsNotNone(undo)
            self.assertIsNone(db.get_access_request(777))

            # 4) Пользователь сразу же снова заходит в бот -> админ снова получает заявку (без ожидания 1 часа)
            self.assertTrue(
                db.register_access_request(
                    777, display_name="Иван", username="ivan", cooldown_seconds=3600.0
                )
            )
            req = db.get_access_request(777)
            self.assertIsNotNone(req)
            assert req is not None
            self.assertEqual(req.status, "pending")

            # 5) Даже если в БД осталась старая запись со статусом 'approved' (до обновления),
            #    cooldown не должен блокировать новый запрос
            db.set_access_request_status(888, "approved")
            self.assertTrue(
                db.register_access_request(
                    888, display_name="Пётр", username="petr", cooldown_seconds=3600.0
                )
            )

    def test_per_user_stats_increment_order_and_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ustats.db"
            # 1) Создаём базу с уже существующими audio_jobs и allowed_users (как при обновлении на VPS)
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE allowed_users (
                    user_id INTEGER PRIMARY KEY,
                    note TEXT NOT NULL DEFAULT '',
                    added_by INTEGER,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE audio_jobs (
                    job_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    file_id TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    is_video_note INTEGER NOT NULL,
                    duration_sec INTEGER,
                    last_text TEXT,
                    created_at REAL NOT NULL
                );
                INSERT INTO allowed_users VALUES (501, 'Катя', 111, '2026-12-11T09:00:00Z');
                INSERT INTO audio_jobs VALUES ('j1', 501, 'f1', 'audio/ogg', 0, 5, 'a', 1.0);
                INSERT INTO audio_jobs VALUES ('j2', 501, 'f2', 'video/mp4', 1, 6, 'b', 2.0);
                INSERT INTO audio_jobs VALUES ('j3', 502, 'f3', 'audio/ogg', 0, 7, 'c', 3.0);
                """
            )
            conn.commit()
            conn.close()

            db = Storage(db_path)
            seeded = db.list_user_transcription_stats()
            self.assertEqual(len(seeded), 2)
            self.assertEqual((seeded[0].user_id, seeded[0].display_name, seeded[0].audio_count, seeded[0].video_count), (501, "Катя", 1, 1))
            self.assertEqual((seeded[1].user_id, seeded[1].audio_count, seeded[1].video_count), (502, 1, 0))

            # 2) Добавляем новые транскрибации — пользователь 502 должен обогнать 501
            db.increment_transcription_stat(is_video_note=False, user_id=502, display_name="Коля")
            db.increment_transcription_stat(is_video_note=True, user_id=502, display_name="Коля")
            db.upsert_user_display_name(503, "Александра")

            ordered = db.list_user_transcription_stats()
            self.assertEqual([u.user_id for u in ordered], [502, 501, 503])
            self.assertEqual((ordered[0].audio_count, ordered[0].video_count, ordered[0].total_count), (2, 1, 3))
            self.assertEqual((ordered[0].display_name, ordered[2].display_name), ("Коля", "Александра"))
            self.assertEqual(ordered[2].total_count, 0)

    def test_user_prefs_language_migration_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_prefs.db"
            # Имитируем старую БД без колонок ui_lang / translate_lang
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE user_prefs (
                    user_id INTEGER PRIMARY KEY,
                    engine TEXT NOT NULL,
                    flash_model TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO user_prefs VALUES (100, 'flash_lite', 'auto_lite', '2026-12-11T00:00:00Z');
                """
            )
            conn.commit()
            conn.close()

            db = Storage(db_path)
            p0 = db.get_user_prefs(100, "transcribe_smart", "auto_lite")
            self.assertEqual((p0.engine, p0.ui_lang, p0.translate_lang), ("flash_lite", "ru", "ru"))

            # Меняем языки независимо (интерфейс EN, перевод RU)
            p1 = db.save_user_languages(
                100, "transcribe_smart", "auto_lite", ui_lang="en", translate_lang="ru"
            )
            self.assertEqual((p1.engine, p1.ui_lang, p1.translate_lang), ("flash_lite", "en", "ru"))

            # Смена движка через save_user_prefs НЕ должна сбрасывать выбранные языки
            db.save_user_prefs(100, "transcribe_smart", "gemini-3.5-flash-lite")
            p2 = db.get_user_prefs(100, "transcribe_smart", "auto_lite")
            self.assertEqual(
                (p2.engine, p2.flash_model, p2.ui_lang, p2.translate_lang),
                ("transcribe_smart", "gemini-3.5-flash-lite", "en", "ru"),
            )

            # Обновляем язык перевода на немецкий
            db.save_user_languages(100, "transcribe_smart", "auto_lite", translate_lang="de")
            p3 = db.get_user_prefs(100, "transcribe_smart", "auto_lite")
            self.assertEqual((p3.ui_lang, p3.translate_lang), ("en", "de"))

    def test_ru_lower(self) -> None:
        self.assertEqual(_ru_lower("Ёжик В Тумане"), "ежик в тумане")


class TestConfigAndChains(unittest.TestCase):
    def test_config_parsing_with_reserve_key(self) -> None:
        try:
            import config
        except ImportError:
            self.skipTest("python-dotenv not installed")

        env = {
            "TELEGRAM_BOT_TOKEN": "123456:ABCDEF_real_token",
            "GEMINI_API_KEY": "AIzaSyPrimaryKey12345",
            "GEMINI_API_KEY_RESERVE": "AIzaSyReserveKey67890",
            "ADMIN_TELEGRAM_ID": "111",
            "USER_TELEGRAM_ID": "222, 333, **********",
            "DEFAULT_ENGINE": "transcribe_smart",
            "CUSTOM_VOCABULARY": "ММК, ЛПЦ-11, aiogram",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = config.load_config(dotenv_path=Path("/nonexistent/.env"))
        self.assertEqual(cfg.admin_ids, frozenset({111}))
        self.assertEqual(cfg.user_ids, frozenset({222, 333}))
        self.assertEqual(cfg.allowed_ids, frozenset({111, 222, 333}))
        self.assertEqual(cfg.gemini_api_key_reserve, "AIzaSyReserveKey67890")
        self.assertEqual(cfg.default_engine, "transcribe_smart")
        self.assertEqual(cfg.custom_vocabulary, ("ММК", "ЛПЦ-11", "aiogram"))

        # Заглушка или дубликат основного ключа игнорируются
        env["GEMINI_API_KEY_RESERVE"] = "AIzaSyPrimaryKey12345"
        with patch.dict(os.environ, env, clear=True):
            cfg_dup = config.load_config(dotenv_path=Path("/nonexistent/.env"))
        self.assertIsNone(cfg_dup.gemini_api_key_reserve)

    def test_default_engine_is_tinyasr_hybrid(self) -> None:
        try:
            import config
        except ImportError:
            self.skipTest("python-dotenv not installed")

        env = {
            "TELEGRAM_BOT_TOKEN": "123456:ABCDEF_real_token",
            "GEMINI_API_KEY": "AIzaSyRealKey12345",
            "ADMIN_TELEGRAM_ID": "111",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = config.load_config(dotenv_path=Path("/nonexistent/.env"))
        self.assertEqual(cfg.default_engine, "tinyasr_hybrid")
        self.assertIsNone(cfg.gemini_api_key_reserve)

    def test_auto_chains_filters_image_and_diarization(self) -> None:
        try:
            import httpx
            from model_registry import (
                ModelInfo,
                build_gemini_auto_chain,
                build_gemini_auto_lite_chain,
            )
            from gemini_client import GeminiHybridClient, format_exc_brief
        except ImportError:
            self.skipTest("httpx not installed")

        models = [
            ModelInfo("gemini-2.5-flash-lite", "2.5 FL"),
            ModelInfo("gemini-3.1-flash-lite-image", "3.1 Image"),
            ModelInfo("gemini-nano-banana-3", "NB3"),
            ModelInfo("gemini-3.5-flash-lite", "3.5 FL"),
            ModelInfo("gemini-3.5-flash", "3.5 F"),
            ModelInfo("gemini-3.5-pro", "3.5 Pro"),
        ]
        self.assertEqual(
            build_gemini_auto_lite_chain(models),
            ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-flash-lite-latest"],
        )
        self.assertEqual(
            build_gemini_auto_chain(models),
            [
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
                "gemini-2.5-flash-lite",
                "gemini-flash-latest",
                "gemini-flash-lite-latest",
            ],
        )
        self.assertEqual(format_exc_brief(httpx.ReadTimeout("")), "ReadTimeout")

        nested_list_resp = {
            "status": "completed",
            "outputs": [
                {
                    "role": "model",
                    "content": [
                        {"type": "thought", "text": "internal"},
                        {"type": "text", "text": "Тестовая расшифровка."},
                    ],
                }
            ],
        }
        self.assertEqual(
            GeminiHybridClient._extract_interaction_text(nested_list_resp, with_diarization=False),
            "Тестовая расшифровка.",
        )

        nested_steps_resp = {
            "status": "completed",
            "steps": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": "Привет Как дела Отлично",
                        "annotations": [
                            {"speaker": "spk:0", "start_index": 0, "end_index": 6},
                            {"speaker": "spk:0", "start_index": 7, "end_index": 15},
                            {"speaker": "spk:1", "start_index": 16, "end_index": 23},
                        ],
                    },
                }
            ],
        }
        diarized = GeminiHybridClient._extract_interaction_text(
            nested_steps_resp, with_diarization=True
        )
        self.assertIn("Спикер 1:\nПривет Как дела", diarized)
        self.assertIn("Спикер 2:\nОтлично", diarized)

    def test_transcribe_400_retries_with_wav(self) -> None:
        try:
            import httpx
            from config import Config
            from gemini_client import GeminiHybridClient, normalize_transcribe_mime
        except ImportError:
            self.skipTest("httpx not installed")

        self.assertEqual(normalize_transcribe_mime("audio/mpeg"), "audio/mp3")
        self.assertEqual(normalize_transcribe_mime("audio/ogg; codecs=opus"), "audio/ogg")

        cfg = Config(
            bot_token="t",
            gemini_api_key="k_primary",
            admin_ids=frozenset({1}),
            user_ids=frozenset(),
            allowed_ids=frozenset({1}),
            default_engine="transcribe_smart",
            gemini_models="auto_lite",
            custom_vocabulary=(),
            telegram_proxy=None,
            gemini_proxy=None,
            llm_timeout_seconds=30.0,
            llm_auto_timeout_seconds=15.0,
            model_cache_ttl_seconds=3600,
            db_path=Path("data/voice_bot.db"),
        )

        async def _run() -> None:
            client = GeminiHybridClient(cfg)
            resp_400 = MagicMock()
            resp_400.status_code = 400
            resp_400.text = '{"error":{"message":"malformed","code":"invalid_request"}}'

            resp_200 = MagicMock()
            resp_200.status_code = 200
            resp_200.json.return_value = {"output_text": "Успешная расшифровка после WAV"}

            with patch.object(
                client, "_post_with_wait_status", AsyncMock(side_effect=[resp_400, resp_200])
            ) as mock_post, patch(
                "gemini_client.convert_media_for_transcribe",
                AsyncMock(return_value=(b"RIFF" + b"\x00" * 60, "audio/wav")),
            ) as mock_conv:
                res = await client.transcribe_dedicated(
                    b"raw_ogg_bytes", "audio/ogg", is_video_note=False, mode="smart"
                )
                self.assertEqual(res.text, "Успешная расшифровка после WAV")
                mock_conv.assert_awaited_once()
                self.assertEqual(mock_post.await_count, 2)
                second_payload = mock_post.await_args_list[1].args[1]
                self.assertEqual(second_payload["input"][0]["mime_type"], "audio/wav")
            await client.close()

        asyncio.run(_run())

    def test_reserve_key_failover_transcribe_and_flash(self) -> None:
        try:
            import httpx
            from config import Config
            from gemini_client import GeminiHybridClient, TRANSCRIBE_MODEL_ID
        except ImportError:
            self.skipTest("httpx not installed")

        cfg = Config(
            bot_token="t",
            gemini_api_key="PRIMARY_KEY",
            gemini_api_key_reserve="RESERVE_KEY",
            admin_ids=frozenset({1}),
            user_ids=frozenset(),
            allowed_ids=frozenset({1}),
            default_engine="transcribe_smart",
            gemini_models="gemini-3.5-flash-lite",
            custom_vocabulary=(),
            telegram_proxy=None,
            gemini_proxy=None,
            llm_timeout_seconds=30.0,
            llm_auto_timeout_seconds=15.0,
            model_cache_ttl_seconds=3600,
            db_path=Path("data/voice_bot.db"),
        )

        async def _run() -> None:
            client = GeminiHybridClient(cfg, vocab_provider=lambda: ["ММК", "ЛПЦ-11"])
            self.assertTrue(client.has_reserve_key)

            # 1) Transcribe 3.5: primary даёт 429 -> сразу переходит на reserve и успешно отвечает
            resp_429 = MagicMock()
            resp_429.status_code = 429
            resp_429.text = '{"error":{"message":"quota exceeded"}}'

            resp_200_tx = MagicMock()
            resp_200_tx.status_code = 200
            resp_200_tx.json.return_value = {"output_text": "Текст через резервный ключ"}

            with patch.object(
                client, "_post_with_wait_status", AsyncMock(side_effect=[resp_429, resp_200_tx])
            ) as mock_post:
                res = await client.transcribe_dedicated(
                    b"ogg_bytes",
                    "audio/ogg",
                    is_video_note=False,
                    mode="smart",
                    fallback_flash_selection="gemini-3.5-flash-lite",
                )
                self.assertEqual(res.text, "Текст через резервный ключ")
                self.assertEqual(res.key_used, "reserve")
                self.assertFalse(res.fallback_used)
                self.assertTrue(client.registry.is_on_cooldown(TRANSCRIBE_MODEL_ID, "primary"))
                self.assertFalse(client.registry.is_on_cooldown(TRANSCRIBE_MODEL_ID, "reserve"))
                self.assertEqual(mock_post.await_args_list[0].kwargs["api_key"], "PRIMARY_KEY")
                self.assertEqual(mock_post.await_args_list[1].kwargs["api_key"], "RESERVE_KEY")
                # Проверяем, что передался живой словарь из vocab_provider
                sent_vocab = mock_post.await_args_list[0].args[1]["generation_config"][
                    "transcription_config"
                ]["custom_vocabulary"]
                self.assertEqual(sent_vocab, ["ММК", "ЛПЦ-11"])

            # 2) Flash-Lite: primary падает по таймауту -> сразу переходит на reserve
            resp_200_fl = MagicMock()
            resp_200_fl.status_code = 200
            resp_200_fl.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Flash через резервный ключ"}]}}]
            }

            with patch.object(
                client,
                "_post_with_wait_status",
                AsyncMock(side_effect=[httpx.ReadTimeout("timeout"), resp_200_fl]),
            ) as mock_post_fl:
                res_fl = await client.transcribe_flash_lite(
                    b"ogg_bytes",
                    "audio/ogg",
                    flash_selection="gemini-3.5-flash-lite",
                )
                self.assertEqual(res_fl.text, "Flash через резервный ключ")
                self.assertEqual(res_fl.key_used, "reserve")
                self.assertEqual(mock_post_fl.await_args_list[0].kwargs["api_key"], "PRIMARY_KEY")
                self.assertEqual(mock_post_fl.await_args_list[1].kwargs["api_key"], "RESERVE_KEY")

            await client.close()

        asyncio.run(_run())

    def test_transcribe_fallback_to_flash_lite_and_cooldown(self) -> None:
        try:
            import httpx
            from config import Config
            from gemini_client import GeminiHybridClient, TRANSCRIBE_MODEL_ID, TranscriptionResult
        except ImportError:
            self.skipTest("httpx not installed")

        cfg = Config(
            bot_token="t",
            gemini_api_key="k",
            admin_ids=frozenset({1}),
            user_ids=frozenset(),
            allowed_ids=frozenset({1}),
            default_engine="transcribe_smart",
            gemini_models="auto_lite",
            custom_vocabulary=("ММК",),
            telegram_proxy=None,
            gemini_proxy=None,
            llm_timeout_seconds=30.0,
            llm_auto_timeout_seconds=15.0,
            model_cache_ttl_seconds=3600,
            db_path=Path("data/voice_bot.db"),
        )

        async def _run() -> None:
            client = GeminiHybridClient(cfg)
            resp_503 = MagicMock()
            resp_503.status_code = 503
            resp_503.text = '{"error":{"message":"unavailable"}}'

            flash_result = TranscriptionResult(
                text="Резервная расшифровка Flash-Lite",
                model_label="gemini-3.5-flash-lite (auto_lite)",
                fallback_used=True,
            )

            with patch.object(
                client, "_post_with_wait_status", AsyncMock(return_value=resp_503)
            ) as mock_post, patch.object(
                client, "transcribe_flash_lite", AsyncMock(return_value=flash_result)
            ) as mock_flash:
                res1 = await client.transcribe_dedicated(
                    b"ogg_data",
                    "audio/ogg",
                    is_video_note=False,
                    mode="smart",
                    fallback_flash_selection="auto_lite",
                )
                self.assertEqual(res1.text, "Резервная расшифровка Flash-Lite")
                self.assertTrue(res1.fallback_used)
                self.assertTrue(client.registry.is_on_cooldown(TRANSCRIBE_MODEL_ID))
                self.assertEqual(mock_post.await_count, 1)
                self.assertEqual(mock_flash.await_count, 1)

                res2 = await client.transcribe_dedicated(
                    b"ogg_data",
                    "audio/ogg",
                    is_video_note=False,
                    mode="smart",
                    fallback_flash_selection="auto_lite",
                )
                self.assertTrue(res2.fallback_used)
                self.assertEqual(mock_post.await_count, 1)
                self.assertEqual(mock_flash.await_count, 2)

            await client.close()

        asyncio.run(_run())


    def test_flash_lite_filter_excludes_flagships_and_pro(self) -> None:
        try:
            import httpx
            from model_registry import RuntimeModelManager, is_allowed_flash_lite_model
        except ImportError:
            self.skipTest("httpx not installed")

        # Разрешены только Flash / Flash-Lite
        for allowed in (
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash-lite",
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
        ):
            self.assertTrue(is_allowed_flash_lite_model(allowed), allowed)

        # Топовые Gemini 4 (Carbon/Neon/Hydrogen/Argon), Pro, Ultra и медиа-модели запрещены
        for blocked in (
            "gemini-4-carbon",
            "gemini-4-neon",
            "gemini-4-hydrogen",
            "gemini-4-argon",
            "gemini-4.0-carbon-preview",
            "gemini-3.1-pro-preview",
            "gemini-2.5-pro",
            "gemini-pro-latest",
            "gemini-3-ultra",
            "gemini-3.1-flash-lite-image",
            "gemini-2.5-flash-preview-tts",
            "gemini-3.5-transcribe",
            "gemini-nano-banana-3",
        ):
            self.assertFalse(is_allowed_flash_lite_model(blocked), blocked)

        # Проверяем живую фильтрацию в list_models и откат при сохранённой топовой модели
        async def _run() -> None:
            fake_resp = MagicMock()
            fake_resp.status_code = 200
            fake_resp.raise_for_status = MagicMock()
            fake_resp.json.return_value = {
                "models": [
                    {"name": "models/gemini-4-carbon", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-4-neon", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-4-hydrogen", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-4-argon", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.1-pro-preview", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                ]
            }
            fake_http = MagicMock()
            fake_http.get = AsyncMock(return_value=fake_resp)
            mgr = RuntimeModelManager(api_key="test_key", http_client=fake_http)

            models, warn = await mgr.list_models(force_refresh=True)
            self.assertIsNone(warn)
            ids = [m.model_id for m in models]
            self.assertEqual(ids, ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash-lite"])

            # Если у пользователя ранее была выбрана топовая модель — безопасный откат на auto_lite
            chain = await mgr.resolve_flash_chain("gemini-4-carbon")
            self.assertEqual(chain[0], "gemini-3.5-flash-lite")

        asyncio.run(_run())


class TestAiogramComponents(unittest.TestCase):
    def test_status_tracker_single_message(self) -> None:
        try:
            from main import StatusTracker
        except ImportError:
            self.skipTest("aiogram not installed")

        async def _run() -> None:
            bot = MagicMock()
            sent_msg = MagicMock()
            sent_msg.edit_text = AsyncMock()
            sent_msg.delete = AsyncMock()
            bot.send_message = AsyncMock(return_value=sent_msg)
            bot.send_chat_action = AsyncMock()

            tracker = StatusTracker(bot, chat_id=12345)
            await tracker.start()
            await tracker.emit("📥 Скачиваю...")
            await tracker.emit("⏳ Жду ответ...")
            await tracker.emit("⏳ Всё ещё жду (15 с)...")
            await tracker.cleanup()

            bot.send_message.assert_awaited_once()
            self.assertEqual(sent_msg.edit_text.await_count, 2)
            last_text = sent_msg.edit_text.await_args_list[-1].args[0]
            self.assertEqual(last_text, "📥 Скачиваю...\n⏳ Всё ещё жду (15 с)...")
            sent_msg.delete.assert_awaited_once()

        asyncio.run(_run())

    def test_send_chunked_result_has_no_model_footer(self) -> None:
        try:
            from gemini_client import TranscriptionResult
            from main import send_chunked_result
        except ImportError:
            self.skipTest("aiogram not installed")

        async def _run() -> None:
            msg = MagicMock()
            msg.reply = AsyncMock()
            res = TranscriptionResult(text="Готовый текст", model_label="gemini-3.5-flash-lite (auto_lite)")
            await send_chunked_result(msg, res)
            msg.reply.assert_awaited_once()
            sent_text = msg.reply.await_args.args[0]
            self.assertEqual(sent_text, "Готовый текст")
            self.assertNotIn("gemini-3.5-flash-lite", sent_text)

        asyncio.run(_run())

    def test_status_text_admin_vs_user(self) -> None:
        try:
            from config import Config
            from main import build_status_text
        except ImportError:
            self.skipTest("aiogram not installed")

        cfg = Config(
            bot_token="t",
            gemini_api_key="k",
            gemini_api_key_reserve="k_res",
            admin_ids=frozenset({111}),
            user_ids=frozenset({222}),
            allowed_ids=frozenset({111, 222}),
            default_engine="transcribe_smart",
            gemini_models="auto_lite",
            custom_vocabulary=(),
            telegram_proxy="socks5://127.0.0.1:49000",
            gemini_proxy=None,
            llm_timeout_seconds=90.0,
            llm_auto_timeout_seconds=30.0,
            model_cache_ttl_seconds=21600,
            db_path=Path("data/voice_bot.db"),
        )
        prefs = UserPrefs(user_id=222, engine="transcribe_smart", flash_model="auto_lite")
        stats = TranscriptionStats(audio_count=7, video_count=3)

        user_text = build_status_text(
            prefs=prefs,
            chain=["gemini-3.5-flash-lite"],
            stats=stats,
            config=cfg,
            cooldowns={},
            is_admin=False,
            vocab_count=4,
            dynamic_users_count=2,
            total_users_count=11,
        )
        self.assertIn("Статистика транскрибаций:", user_text)
        self.assertIn("Всего сообщений: 10", user_text)
        self.assertIn("Аудио / голосовые: 7", user_text)
        self.assertIn("Видео («кружочки»): 3", user_text)
        self.assertIn("Количество пользователей бота — 11", user_text)
        self.assertNotIn("Статус бота", user_text)
        self.assertNotIn("Режим:", user_text)
        self.assertNotIn("Резерв Flash-Lite", user_text)
        self.assertNotIn("Цепочка Flash / Lite", user_text)
        self.assertNotIn("Словарь терминов", user_text)
        self.assertNotIn("Админ-инфо", user_text)
        self.assertNotIn("Резервный Gemini API key", user_text)

        admin_text = build_status_text(
            prefs=prefs,
            chain=["gemini-3.5-flash-lite"],
            stats=stats,
            config=cfg,
            cooldowns={"primary:gemini-3.5-transcribe": 120},
            is_admin=True,
            vocab_count=4,
            dynamic_users_count=2,
            total_users_count=4,
        )
        self.assertIn("Статус бота", admin_text)
        self.assertIn("Словарь терминов: 4 слов", admin_text)
        self.assertIn("Количество пользователей бота — 4", admin_text)
        self.assertIn("Админ-инфо", admin_text)
        self.assertIn("добавлено в боте: 2", admin_text)
        self.assertIn("Резервный Gemini API key: настроен", admin_text)

    def test_result_actions_summary_button_label_and_parsers(self) -> None:
        try:
            from main import build_result_actions, parse_user_add_input, parse_vocab_terms
        except ImportError:
            self.skipTest("aiogram not installed")

        kb = build_result_actions("job123", "transcribe_smart")
        all_texts = [btn.text for row in kb.inline_keyboard for btn in row]
        self.assertIn("📋 Саммари", all_texts)
        self.assertFalse(any("TL;DR" in t or "TL; DR" in t for t in all_texts))

        self.assertEqual(parse_user_add_input("987654321 Алексей"), (987654321, "Алексей"))
        self.assertEqual(parse_user_add_input("987654321"), (987654321, ""))
        with self.assertRaises(ValueError):
            parse_user_add_input("@username")

        self.assertEqual(
            parse_vocab_terms("ММК, ЛПЦ-11;\nDocker Compose\n  aiogram  "),
            ["ММК", "ЛПЦ-11", "Docker Compose", "aiogram"],
        )

    def test_vocab_menu_does_not_list_terms(self) -> None:
        try:
            from main import build_vocab_menu
        except ImportError:
            self.skipTest("aiogram not installed")

        terms = [f"Термин_{i}" for i in range(150)]
        text, kb = build_vocab_menu(terms)
        self.assertIn("(150/1000)", text)
        self.assertIn("до 100 терминов", text)
        self.assertNotIn("Термин_0", text)
        self.assertNotIn("Термин_149", text)
        all_callbacks = [btn.callback_data for row in kb.inline_keyboard for btn in row]
        self.assertIn("voc:add", all_callbacks)
        self.assertIn("voc:delmode", all_callbacks)
        self.assertIn("voc:export", all_callbacks)
        self.assertIn("voc:clear", all_callbacks)
        self.assertFalse(any((cb or "").startswith("voc:rm:") for cb in all_callbacks))

    def test_silent_bot_defaults_and_unauthorized_stub(self) -> None:
        try:
            from aiogram.enums import ChatType
            from aiogram.types import Message, ReplyKeyboardRemove
            from config import Config
            from main import AccessMiddleware, build_bot_defaults, build_unauthorized_message
        except ImportError:
            self.skipTest("aiogram not installed")

        defaults = build_bot_defaults()
        self.assertTrue(defaults.disable_notification)

        stub = build_unauthorized_message(777888999)
        self.assertIn("Доступ к боту ограничен", stub)
        self.assertIn("777888999", stub)

        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "auth.db")
            cfg = Config(
                bot_token="123456:TOKEN_ABC",
                gemini_api_key="AIzaSyKey123456789012345678901234",
                admin_ids=frozenset({111}),
                user_ids=frozenset({222}),
                allowed_ids=frozenset({111, 222}),
                default_engine="transcribe_smart",
                gemini_models="auto_lite",
                custom_vocabulary=(),
                telegram_proxy=None,
                gemini_proxy=None,
                llm_timeout_seconds=90.0,
                llm_auto_timeout_seconds=30.0,
                model_cache_ttl_seconds=21600,
                db_path=Path(tmp) / "auth.db",
            )
            mw = AccessMiddleware(cfg, db)
            handler = AsyncMock()

            msg = MagicMock(spec=Message)
            msg.from_user = MagicMock(id=777888999)
            msg.chat = MagicMock(type=ChatType.PRIVATE)
            msg.answer = AsyncMock()

            async def _run() -> None:
                await mw(
                    handler,
                    msg,
                    {"event_from_user": msg.from_user, "event_chat": msg.chat},
                )

            asyncio.run(_run())
            handler.assert_not_awaited()
            msg.answer.assert_awaited_once()
            sent_text = msg.answer.await_args.args[0]
            self.assertIn("777888999", sent_text)
            self.assertIn("Доступ к боту ограничен", sent_text)
            self.assertTrue(msg.answer.await_args.kwargs.get("disable_notification"))
            self.assertIsInstance(
                msg.answer.await_args.kwargs.get("reply_markup"), ReplyKeyboardRemove
            )

    def test_unauthorized_notifies_admin_with_approve_button_and_cooldown(self) -> None:
        try:
            from aiogram.enums import ChatType
            from aiogram.types import Message
            from config import Config
            from main import AccessMiddleware
        except ImportError:
            self.skipTest("aiogram not installed")

        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "req_mw.db")
            cfg = Config(
                bot_token="123456:TOKEN_ABC",
                gemini_api_key="AIzaSyKey123456789012345678901234",
                admin_ids=frozenset({111}),
                user_ids=frozenset({222}),
                allowed_ids=frozenset({111, 222}),
                default_engine="transcribe_smart",
                gemini_models="auto_lite",
                custom_vocabulary=(),
                telegram_proxy=None,
                gemini_proxy=None,
                llm_timeout_seconds=90.0,
                llm_auto_timeout_seconds=30.0,
                model_cache_ttl_seconds=21600,
                db_path=Path(tmp) / "req_mw.db",
            )
            mw = AccessMiddleware(cfg, db)
            handler = AsyncMock()
            bot = MagicMock()
            bot.send_message = AsyncMock()

            user = MagicMock(id=888999, full_name="Пётр Сидоров", username="petr_s")
            msg = MagicMock(spec=Message)
            msg.from_user = user
            msg.chat = MagicMock(type=ChatType.PRIVATE)
            msg.answer = AsyncMock()

            async def _run() -> None:
                # 1-е сообщение — админу уходит карточка с кнопкой «Одобрить доступ»
                await mw(
                    handler,
                    msg,
                    {"event_from_user": user, "event_chat": msg.chat, "bot": bot},
                )
                # 2-е сообщение сразу же — повторного уведомления админу нет (cooldown)
                await mw(
                    handler,
                    msg,
                    {"event_from_user": user, "event_chat": msg.chat, "bot": bot},
                )

            asyncio.run(_run())
            handler.assert_not_awaited()
            bot.send_message.assert_awaited_once()
            admin_kwargs = bot.send_message.await_args.kwargs
            self.assertEqual(admin_kwargs["chat_id"], 111)
            self.assertIn("888999", admin_kwargs["text"])
            self.assertIn("Пётр Сидоров", admin_kwargs["text"])
            self.assertIn("@petr_s", admin_kwargs["text"])
            self.assertTrue(admin_kwargs["disable_notification"])
            kb = admin_kwargs["reply_markup"]
            buttons = [(b.text, b.callback_data) for row in kb.inline_keyboard for b in row]
            self.assertIn(("✅ Одобрить доступ", "req:approve:888999"), buttons)
            self.assertIn(("❌ Отклонить", "req:deny:888999"), buttons)

    def test_silent_notification_middleware_applies_disable_notification(self) -> None:
        try:
            from aiogram.client.default import DefaultBotProperties
            from aiogram.methods import EditMessageText, SendDocument, SendMessage
            from network import silent_notification_middleware
        except ImportError:
            self.skipTest("aiogram not installed")

        bot = MagicMock()
        bot.default = DefaultBotProperties(disable_notification=True)
        captured: list[object] = []

        async def _fake_make_request(_bot: object, method: object) -> str:
            captured.append(method)
            return "ok"

        async def _run() -> None:
            # SendMessage с disable_notification=None (как в message.answer/message.reply) -> True
            await silent_notification_middleware(
                _fake_make_request,
                bot,
                SendMessage(chat_id=1, text="hello"),
            )
            # SendDocument с disable_notification=None -> True
            await silent_notification_middleware(
                _fake_make_request,
                bot,
                SendDocument(chat_id=1, document="file_id_1"),
            )
            # Явное disable_notification=False не перезаписывается
            await silent_notification_middleware(
                _fake_make_request,
                bot,
                SendMessage(chat_id=1, text="loud", disable_notification=False),
            )
            # Методы без disable_notification (EditMessageText) проходят без ошибок
            await silent_notification_middleware(
                _fake_make_request,
                bot,
                EditMessageText(chat_id=1, message_id=2, text="edited"),
            )

        asyncio.run(_run())
        self.assertEqual(len(captured), 4)
        self.assertTrue(getattr(captured[0], "disable_notification"))
        self.assertTrue(getattr(captured[1], "disable_notification"))
        self.assertFalse(getattr(captured[2], "disable_notification"))
        self.assertFalse(hasattr(captured[3], "disable_notification"))

    def test_mode_menu_flash_button_label_without_suffix(self) -> None:
        try:
            from main import build_mode_menu
        except ImportError:
            self.skipTest("aiogram not installed")

        prefs = UserPrefs(user_id=1, engine="transcribe_smart", flash_model="auto_lite")
        _, kb = build_mode_menu(prefs)
        all_texts = [btn.text for row in kb.inline_keyboard for btn in row]
        self.assertIn("🔧 Выбрать версию Flash/Lite", all_texts)
        self.assertFalse(any("(auto_lite)" in t for t in all_texts))

    def test_users_menu_clean_buttons_and_index_parser(self) -> None:
        try:
            from config import Config
            from main import (
                build_cancel_delete_keyboard,
                build_users_menu,
                parse_user_index_input,
            )
            from storage import DynamicUser
        except ImportError:
            self.skipTest("aiogram not installed")

        # Парсер порядкового номера
        self.assertEqual(parse_user_index_input("5"), 5)
        self.assertEqual(parse_user_index_input("№5"), 5)
        self.assertEqual(parse_user_index_input("№ 12"), 12)
        self.assertEqual(parse_user_index_input("#3"), 3)
        self.assertEqual(parse_user_index_input("7."), 7)
        for bad in ("0", "-1", "abc", "", "№"):
            with self.assertRaises(ValueError):
                parse_user_index_input(bad)

        cfg = Config(
            bot_token="123456:TOKEN_ABC",
            gemini_api_key="AIzaSyKey123456789012345678901234",
            admin_ids=frozenset({111}),
            user_ids=frozenset({222}),
            allowed_ids=frozenset({111, 222}),
            default_engine="transcribe_smart",
            gemini_models="auto_lite",
            custom_vocabulary=(),
            telegram_proxy=None,
            gemini_proxy=None,
            llm_timeout_seconds=90.0,
            llm_auto_timeout_seconds=30.0,
            model_cache_ttl_seconds=21600,
            db_path=Path("data/voice_bot.db"),
        )
        dyn = [
            DynamicUser(user_id=501, note="Катя", added_by=111, created_at="2026-12-11T09:00:00Z"),
            DynamicUser(user_id=502, note="Коля", added_by=111, created_at="2026-12-11T09:01:00Z"),
            DynamicUser(user_id=503, note="Александра", added_by=111, created_at="2026-12-11T09:02:00Z"),
        ]

        text, kb = build_users_menu(cfg, dyn, page=0)
        self.assertNotIn("Быстрые команды", text)
        self.assertNotIn("/users add", text)
        self.assertNotIn("/users del", text)
        self.assertIn("1. 501 — Катя", text)
        self.assertIn("3. 503 — Александра", text)

        buttons = [(btn.text, btn.callback_data) for row in kb.inline_keyboard for btn in row]
        self.assertIn(("➕ Добавить пользователя по ID", "usr:add"), buttons)
        self.assertIn(("🗑️ Удалить пользователя", "usr:delmode"), buttons)
        # Нет отдельных кнопок удаления каждого пользователя
        self.assertFalse(any((cb or "").startswith("usr:del:") for _, cb in buttons))

        # Кнопка отмены ввода и кнопка отмены удаления ПОСЛЕ удаления
        from main import build_undo_delete_keyboard
        from storage import DeletedUserUndo

        cancel_kb = build_cancel_delete_keyboard()
        cancel_buttons = [
            (btn.text, btn.callback_data) for row in cancel_kb.inline_keyboard for btn in row
        ]
        self.assertEqual(cancel_buttons, [("❌ Отмена", "usr:del_cancel")])

        undo_kb = build_undo_delete_keyboard("abc123")
        undo_buttons = [
            (btn.text, btn.callback_data) for row in undo_kb.inline_keyboard for btn in row
        ]
        self.assertEqual(undo_buttons, [("↩️ Отменить удаление", "usr:undo:msg:abc123")])

        # Кнопка «Отменить удаление» также отображается в меню /users при наличии последнего удаления
        undo_rec = DeletedUserUndo(
            undo_id="abc123",
            user_id=502,
            note="Коля",
            added_by=111,
            original_created_at="2026-12-11T09:01:00Z",
            deleted_at=1700000000.0,
        )
        _, kb_with_undo = build_users_menu(cfg, dyn, page=0, last_undo=undo_rec)
        menu_buttons = [
            (btn.text, btn.callback_data) for row in kb_with_undo.inline_keyboard for btn in row
        ]
        self.assertIn(("↩️ Отменить удаление", "usr:undo:menu:abc123"), menu_buttons)

        # При пустом списке добавленных пользователей кнопки удаления нет
        _, empty_kb = build_users_menu(cfg, [], page=0)
        empty_cbs = [btn.callback_data for row in empty_kb.inline_keyboard for btn in row]
        self.assertIn("usr:add", empty_cbs)
        self.assertNotIn("usr:delmode", empty_cbs)

    def test_users_stats_button_and_descending_order(self) -> None:
        try:
            from config import Config
            from main import build_users_menu, build_users_stats_menu
            from storage import DynamicUser, UserTranscriptionStat
        except ImportError:
            self.skipTest("aiogram not installed")

        cfg = Config(
            bot_token="123456:TOKEN_ABC",
            gemini_api_key="AIzaSyKey123456789012345678901234",
            admin_ids=frozenset({111}),
            user_ids=frozenset({222}),
            allowed_ids=frozenset({111, 222}),
            default_engine="transcribe_smart",
            gemini_models="auto_lite",
            custom_vocabulary=(),
            telegram_proxy=None,
            gemini_proxy=None,
            llm_timeout_seconds=90.0,
            llm_auto_timeout_seconds=30.0,
            model_cache_ttl_seconds=21600,
            db_path=Path("data/voice_bot.db"),
        )
        dyn = [
            DynamicUser(user_id=501, note="Катя", added_by=111, created_at="2026-12-11T09:00:00Z"),
            DynamicUser(user_id=502, note="Коля", added_by=111, created_at="2026-12-11T09:01:00Z"),
        ]
        _, menu_kb = build_users_menu(cfg, dyn, page=0)
        menu_btns = [(b.text, b.callback_data) for row in menu_kb.inline_keyboard for b in row]
        self.assertIn(("📊 Статистика", "usr:stats:0"), menu_btns)

        user_stats = [
            UserTranscriptionStat(user_id=111, display_name="Админ", audio_count=2, video_count=1),
            UserTranscriptionStat(user_id=501, display_name="Катя", audio_count=1, video_count=0),
            UserTranscriptionStat(user_id=502, display_name="Коля", audio_count=7, video_count=3),
        ]
        stats_text, stats_kb = build_users_stats_menu(cfg, dyn, user_stats, page=0)
        self.assertIn("Активных пользователей: 4", stats_text)
        self.assertIn("Всего транскрибаций: 14 (аудио: 10, видео: 4)", stats_text)
        pos_502 = stats_text.index("1. 502 — Коля: всего 10 (аудио: 7, видео: 3)")
        pos_111 = stats_text.index("2. 👑 111 — Админ: всего 3 (аудио: 2, видео: 1)")
        pos_501 = stats_text.index("3. 501 — Катя: всего 1 (аудио: 1, видео: 0)")
        pos_222 = stats_text.index("4. 222: всего 0 (аудио: 0, видео: 0)")
        self.assertTrue(pos_502 < pos_111 < pos_501 < pos_222)

        stats_cbs = [b.callback_data for row in stats_kb.inline_keyboard for b in row]
        self.assertIn("usr:stats:0", stats_cbs)
        self.assertIn("usr:list:0", stats_cbs)

    def test_settings_menu_english_ui_and_translate_button(self) -> None:
        try:
            from main import (
                build_main_keyboard,
                build_mode_menu,
                build_result_actions,
                build_settings_menu,
                build_translate_lang_menu,
                build_ui_lang_menu,
                resolve_translation_target,
            )
        except ImportError:
            self.skipTest("aiogram not installed")

        # Интерфейс English, язык перевода Русский
        prefs_en_ru = UserPrefs(
            user_id=10,
            engine="transcribe_smart",
            flash_model="auto_lite",
            ui_lang="en",
            translate_lang="ru",
        )
        s_text, s_kb = build_settings_menu(prefs_en_ru)
        self.assertIn("Language Settings", s_text)
        self.assertIn("English", s_text)
        self.assertIn("Русский", s_text)
        s_cbs = [b.callback_data for row in s_kb.inline_keyboard for b in row]
        self.assertEqual(s_cbs, ["set:ui_menu", "set:tr_menu"])

        all_codes = ("ru", "en", "fr", "de", "it", "es", "pt", "hi", "zh", "ja")

        _, ui_kb = build_ui_lang_menu(prefs_en_ru)
        ui_cbs = [b.callback_data for row in ui_kb.inline_keyboard for b in row]
        for code in all_codes:
            self.assertIn(f"set:ui:{code}", ui_cbs)
        # 5 рядов по 2 языка + 1 ряд с кнопкой «Назад»
        self.assertEqual(len(ui_kb.inline_keyboard), 6)
        self.assertEqual(len(ui_kb.inline_keyboard[0]), 2)

        _, tr_kb = build_translate_lang_menu(prefs_en_ru)
        tr_cbs = [b.callback_data for row in tr_kb.inline_keyboard for b in row]
        for code in all_codes:
            self.assertIn(f"set:tr:{code}", tr_cbs)

        # Проверка французского интерфейса и динамических наборов кнопок клавиатуры
        from main import (
            ABOUT_BUTTON_TEXTS,
            MANUAL_BUTTON_TEXTS,
            MODEL_BUTTON_TEXTS,
            SETTINGS_BUTTON_TEXTS,
            STATUS_BUTTON_TEXTS,
        )
        kb_fr = build_main_keyboard("fr")
        kb_fr_texts = [btn.text for row in kb_fr.keyboard for btn in row]
        self.assertIn("⚙️ Modèle / Mode", kb_fr_texts)
        self.assertIn("🌐 Paramètres", kb_fr_texts)
        self.assertIn("📊 Statut", kb_fr_texts)
        self.assertIn("⚙️ Modèle / Mode", MODEL_BUTTON_TEXTS)
        self.assertIn("🌐 Paramètres", SETTINGS_BUTTON_TEXTS)
        self.assertIn("📊 Statut", STATUS_BUTTON_TEXTS)
        self.assertIn("📖 Manuel d’utilisation", MANUAL_BUTTON_TEXTS)
        self.assertIn("ℹ️ À propos", ABOUT_BUTTON_TEXTS)

        # Нижняя клавиатура и меню /model на английском
        kb_en = build_main_keyboard("en")
        kb_en_texts = [btn.text for row in kb_en.keyboard for btn in row]
        self.assertIn("⚙️ Model / Mode", kb_en_texts)
        self.assertIn("🌐 Settings", kb_en_texts)
        self.assertIn("📊 Status", kb_en_texts)

        mode_text_en, _ = build_mode_menu(prefs_en_ru)
        self.assertIn("Transcription Settings", mode_text_en)

        # Кнопка перевода на языке перевода (ru), остальные кнопки на языке интерфейса (en)
        act_kb = build_result_actions(
            "job1",
            "transcribe_smart",
            ui_lang="en",
            translate_target_lang="ru",
        )
        act_buttons = [(b.text, b.callback_data) for row in act_kb.inline_keyboard for b in row]
        self.assertIn(("📋 Summary", "act:job1:summary"), act_buttons)
        self.assertIn(("🌐 Перевести на русский язык", "act:job1:tr:ru"), act_buttons)

        # Кнопка перевода на английский при русском интерфейсе
        act_kb_en = build_result_actions(
            "job2",
            "transcribe_smart",
            ui_lang="ru",
            translate_target_lang="en",
        )
        act_buttons_en = [(b.text, b.callback_data) for row in act_kb_en.inline_keyboard for b in row]
        self.assertIn(("📋 Саммари", "act:job2:summary"), act_buttons_en)
        self.assertIn(("🌐 Translate into English", "act:job2:tr:en"), act_buttons_en)

        # Без translate_target_lang кнопки перевода нет
        act_kb_none = build_result_actions("job3", "transcribe_smart", ui_lang="ru")
        self.assertFalse(
            any(":tr:" in (b.callback_data or "") for row in act_kb_none.inline_keyboard for b in row)
        )

        # Проверяем resolve_translation_target
        fake_gemini = MagicMock()
        fake_gemini.detect_text_language = AsyncMock(return_value="it")

        async def _run() -> None:
            # Русский текст при translate_lang='ru' -> None (кнопка не нужна)
            self.assertIsNone(
                await resolve_translation_target("Привет, это тестовое голосовое сообщение.", prefs_en_ru, fake_gemini)
            )
            # Английский текст при translate_lang='ru' -> 'ru' (показать кнопку перевода на русский)
            self.assertEqual(
                await resolve_translation_target("Hello, this is a test voice message.", prefs_en_ru, fake_gemini),
                "ru",
            )
            # Русский текст при translate_lang='en' -> 'en' (показать кнопку перевода на английский)
            prefs_ru_en = UserPrefs(user_id=10, engine="transcribe_smart", flash_model="auto_lite", ui_lang="ru", translate_lang="en")
            self.assertEqual(
                await resolve_translation_target("Привет, как твои дела сегодня?", prefs_ru_en, fake_gemini),
                "en",
            )
            # Короткий итальянский текст при translate_lang='en' -> вызывает detect_text_language -> 'en'
            self.assertEqual(
                await resolve_translation_target("Ciao amico", prefs_ru_en, fake_gemini),
                "en",
            )
            fake_gemini.detect_text_language.assert_awaited_once()

        asyncio.run(_run())


class TestI18nAndTranslation(unittest.TestCase):
    def test_languages_catalog_and_native_button_labels(self) -> None:
        import string
        from i18n import (
            ENGINE_LABELS_BY_LANG,
            STRINGS,
            TRANSLATE_LANGUAGES,
            UI_LANGUAGES,
            normalize_ui_lang,
            t,
            translate_button_label,
        )

        expected_codes = ["ru", "en", "fr", "de", "it", "es", "pt", "hi", "zh", "ja"]
        self.assertEqual([u.code for u in UI_LANGUAGES], expected_codes)
        self.assertEqual([tr.code for tr in TRANSLATE_LANGUAGES], expected_codes)
        self.assertEqual(
            [(u.code, u.label) for u in UI_LANGUAGES],
            [(tr.code, tr.label) for tr in TRANSLATE_LANGUAGES],
        )
        self.assertEqual(normalize_ui_lang("fr-FR"), "fr")
        self.assertEqual(normalize_ui_lang("zh_CN"), "zh")

        self.assertEqual(translate_button_label("ru"), "🌐 Перевести на русский язык")
        self.assertEqual(translate_button_label("en"), "🌐 Translate into English")
        self.assertEqual(translate_button_label("fr"), "🌐 Traduire en français")
        self.assertEqual(translate_button_label("de"), "🌐 Ins Deutsche übersetzen")
        self.assertEqual(translate_button_label("it"), "🌐 Traduci in italiano")
        self.assertEqual(translate_button_label("es"), "🌐 Traducir al español")
        self.assertEqual(translate_button_label("pt"), "🌐 Traduzir para português")
        self.assertEqual(translate_button_label("hi"), "🌐 हिंदी में अनुवाद करें")
        self.assertEqual(translate_button_label("zh"), "🌐 翻译成中文")
        self.assertEqual(translate_button_label("ja"), "🌐 日本語に翻訳")

        # Все 10 локалей содержат полный набор ключей, движков и совместимые плейсхолдеры
        formatter = string.Formatter()
        ru_keys = set(STRINGS["ru"].keys())
        ru_engines = set(ENGINE_LABELS_BY_LANG["ru"].keys())
        ru_fields = {
            k: {fname for _, fname, _, _ in formatter.parse(v) if fname is not None}
            for k, v in STRINGS["ru"].items()
        }
        for code in expected_codes:
            self.assertEqual(set(STRINGS[code].keys()), ru_keys, f"Key mismatch for {code}")
            self.assertEqual(set(ENGINE_LABELS_BY_LANG[code].keys()), ru_engines, f"Engine mismatch for {code}")
            for key, expected_fields in ru_fields.items():
                actual_fields = {
                    fname for _, fname, _, _ in formatter.parse(STRINGS[code][key]) if fname is not None
                }
                self.assertEqual(actual_fields, expected_fields, f"Placeholder mismatch in {code}.{key}")
            manual = t(code, "manual_text")
            self.assertIn("YouTube", manual)
            self.assertIn("TinyASR", manual)
            self.assertNotIn("/users", manual)
            self.assertNotIn("/vocab", manual)
            about = t(code, "about_text_html", version_footer="Last update 30.12.2026, ver.1.7.17")
            self.assertIn("https://github.com/romualdomgn/Voice-decoding-bot", about)
            self.assertIn("https://t.me/litvinovroman", about)
            self.assertIn("Last update 30.12.2026, ver.1.7.17", about)

    def test_heuristic_language_detection_and_llm_trigger(self) -> None:
        from i18n import detect_language_heuristic, needs_llm_language_check

        lang_ru, conf_ru = detect_language_heuristic("Спикер 1:\nПривет, давай обсудим проект завтра утром.")
        self.assertEqual((lang_ru, conf_ru), ("ru", True))
        self.assertFalse(needs_llm_language_check("Привет, как дела?", "ru", lang_ru, conf_ru))

        lang_en, conf_en = detect_language_heuristic(
            "Hello, this is a quick update about the project and what we will do tomorrow."
        )
        self.assertEqual((lang_en, conf_en), ("en", True))
        self.assertFalse(needs_llm_language_check("Hello world", "ru", "latin", False))

        lang_fr, conf_fr = detect_language_heuristic(
            "Bonjour, nous devons parler du projet demain matin, merci pour votre aide."
        )
        self.assertEqual((lang_fr, conf_fr), ("fr", True))

        lang_de, conf_de = detect_language_heuristic(
            "Hallo, ich habe eine Frage über das Projekt und wir müssen das heute machen."
        )
        self.assertEqual((lang_de, conf_de), ("de", True))

        lang_es, conf_es = detect_language_heuristic(
            "Hola, ¿cómo estás? Necesito hablar contigo sobre el proyecto mañana por la tarde."
        )
        self.assertEqual((lang_es, conf_es), ("es", True))

        lang_pt, conf_pt = detect_language_heuristic(
            "Olá, não tenho certeza mas acho que isso está muito bom para nós hoje."
        )
        self.assertEqual((lang_pt, conf_pt), ("pt", True))

        lang_hi, conf_hi = detect_language_heuristic("नमस्ते, आज हम इस परियोजना के बारे में बात करेंगे।")
        self.assertEqual((lang_hi, conf_hi), ("hi", True))

        lang_zh, conf_zh = detect_language_heuristic("你好，我们明天上午讨论这个项目的细节。")
        self.assertEqual((lang_zh, conf_zh), ("zh", True))

        lang_ja, conf_ja = detect_language_heuristic("こんにちは、明日の会議について話しましょう。")
        self.assertEqual((lang_ja, conf_ja), ("ja", True))

        # Неоднозначная короткая латиница при латинском target требует уточнения через LLM
        short_lang, short_conf = detect_language_heuristic("Ciao amico")
        self.assertFalse(short_conf)
        self.assertTrue(needs_llm_language_check("Ciao amico", "en", short_lang, short_conf))
        self.assertFalse(needs_llm_language_check("Ciao amico", "ru", short_lang, short_conf))

    def test_translate_text_and_detect_language_client(self) -> None:
        try:
            import httpx
            from config import Config
            from gemini_client import GeminiHybridClient
        except ImportError:
            self.skipTest("httpx not installed")

        cfg = Config(
            bot_token="t",
            gemini_api_key="PRIMARY_KEY",
            admin_ids=frozenset({1}),
            user_ids=frozenset(),
            allowed_ids=frozenset({1}),
            default_engine="transcribe_smart",
            gemini_models="gemini-3.5-flash-lite",
            custom_vocabulary=(),
            telegram_proxy=None,
            gemini_proxy=None,
            llm_timeout_seconds=30.0,
            llm_auto_timeout_seconds=15.0,
            model_cache_ttl_seconds=3600,
            db_path=Path("data/voice_bot.db"),
        )

        async def _run() -> None:
            client = GeminiHybridClient(cfg)
            resp_tr = MagicMock()
            resp_tr.status_code = 200
            resp_tr.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Привет, мир!"}]}}]
            }

            resp_det = MagicMock()
            resp_det.status_code = 200
            resp_det.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "it"}]}}]
            }

            with patch.object(
                client, "_post_with_wait_status", AsyncMock(side_effect=[resp_tr, resp_det])
            ) as mock_post:
                res = await client.translate_text(
                    "Hello, world!",
                    target_lang="ru",
                    flash_selection="gemini-3.5-flash-lite",
                    ui_lang="en",
                )
                self.assertEqual(res.text, "Привет, мир!")
                sent_prompt = mock_post.await_args_list[0].args[1]["contents"][0]["parts"][0]["text"]
                self.assertIn("Russian", sent_prompt)

                detected = await client.detect_text_language("Ciao amico", "gemini-3.5-flash-lite")
                self.assertEqual(detected, "it")
            await client.close()

        asyncio.run(_run())


class TestVersionInfoAndManualAbout(unittest.TestCase):
    def test_version_info_hash_and_auto_increment(self) -> None:
        import json
        import os
        from version_info import resolve_app_version

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.py").write_text("print('v1')\n", encoding="utf-8")
            (root / "sub").mkdir()
            (root / "sub" / "helper.py").write_text("x = 1\n", encoding="utf-8")
            # venv и data должны игнорироваться
            (root / "venv").mkdir()
            (root / "venv" / "ignored.py").write_text("ignored = 1\n", encoding="utf-8")

            # Фиксируем mtime на известную дату
            ts1 = 1796601600  # 07.12.2026 UTC
            os.utime(root / "main.py", (ts1, ts1))
            os.utime(root / "sub" / "helper.py", (ts1, ts1))

            state_file = root / "data" / ".version_state.json"

            # 1) Первый запуск -> стартовая версия 1.7.3
            v1 = resolve_app_version(root_dir=root, state_file=state_file)
            self.assertEqual(v1.version, "1.7.3")
            self.assertEqual(v1.build, 3)
            self.assertTrue(state_file.exists())
            self.assertEqual(v1.format_footer(), f"Last update {v1.date}, ver.1.7.3")

            # 2) Повторный запуск без изменений (даже если изменился файл внутри venv) -> версия и дата те же
            (root / "venv" / "ignored.py").write_text("ignored = 2\n", encoding="utf-8")
            v2 = resolve_app_version(root_dir=root, state_file=state_file)
            self.assertEqual((v2.version, v2.build, v2.date, v2.code_hash), (v1.version, v1.build, v1.date, v1.code_hash))

            # 3) Изменяем любой .py-файл проекта -> build +1 (1.7.4), дата обновляется по новому mtime
            ts2 = ts1 + 86400 * 5
            (root / "sub" / "helper.py").write_text("x = 2\n", encoding="utf-8")
            os.utime(root / "sub" / "helper.py", (ts2, ts2))

            v3 = resolve_app_version(root_dir=root, state_file=state_file)
            self.assertEqual(v3.version, "1.7.4")
            self.assertEqual(v3.build, 4)
            self.assertNotEqual(v3.code_hash, v1.code_hash)
            self.assertNotEqual(v3.date, v1.date)

            saved = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["build"], 4)
            self.assertEqual(saved["hash"], v3.code_hash)
            self.assertEqual(saved["date"], v3.date)

    def test_version_info_ignores_zip_epoch_1980_mtime(self) -> None:
        import json
        import os
        from version_info import compute_project_code_state, resolve_app_version

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py_file = root / "main.py"
            py_file.write_text("print('epoch')\n", encoding="utf-8")
            # Имитируем дату ZIP-эпохи 01.01.1980 00:00:00 UTC
            os.utime(py_file, (315532800, 315532800))

            code_hash, date_str = compute_project_code_state(root)
            self.assertNotEqual(date_str, "01.01.1980")
            self.assertGreaterEqual(int(date_str.split(".")[2]), 2000)

            # Если в state уже сохранилась битая дата 01.01.1980 при том же хеше —
            # дата самоисправляется без увеличения номера сборки
            state_file = root / "data" / ".version_state.json"
            state_file.parent.mkdir(parents=True, exist_ok=True)
            state_file.write_text(
                json.dumps({"hash": code_hash, "build": 3, "date": "01.01.1980"}),
                encoding="utf-8",
            )
            healed = resolve_app_version(root_dir=root, state_file=state_file)
            self.assertEqual(healed.build, 3)
            self.assertEqual(healed.version, "1.7.3")
            self.assertEqual(healed.date, date_str)
            self.assertNotEqual(healed.date, "01.01.1980")

    def test_storage_audio_jobs_mtproto_columns_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_jobs.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE audio_jobs (
                    job_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    file_id TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    is_video_note INTEGER NOT NULL,
                    duration_sec INTEGER,
                    last_text TEXT,
                    created_at REAL NOT NULL
                );
                """
            )
            conn.commit()
            conn.close()

            db = Storage(db_path)
            jid = db.create_audio_job(
                user_id=42,
                file_id="f_big",
                mime_type="video/mp4",
                is_video_note=True,
                duration_sec=320,
                last_text="hello",
                file_size=55_000_000,
                chat_id=42,
                message_id=999,
            )
            job = db.get_audio_job(jid)
            self.assertIsNotNone(job)
            assert job is not None
            self.assertEqual((job.file_size, job.chat_id, job.message_id), (55_000_000, 42, 999))

    def test_manual_about_and_mtproto_i18n_keys(self) -> None:
        from i18n import STRINGS, t
        from audio_utils import mime_to_extension

        self.assertEqual(mime_to_extension("video/quicktime"), ".mov")
        self.assertEqual(mime_to_extension("audio/ogg; codecs=opus"), ".ogg")

        for lang in ("ru", "en"):
            for key in (
                "kb_manual",
                "kb_about",
                "cmd_manual_desc",
                "cmd_about_desc",
                "manual_text",
                "about_text_html",
                "status_mtproto",
                "media_too_large_mtproto",
                "mtproto_downloading",
                "mtproto_downloading_mb",
                "mtproto_progress",
                "mtproto_progress_unknown",
                "mtproto_extracting",
            ):
                self.assertIn(key, STRINGS[lang], f"Missing {key} in {lang}")

        # Руководство пользователя не должно содержать админских команд
        for lang in ("ru", "en"):
            manual = t(lang, "manual_text")
            self.assertNotIn("/users", manual)
            self.assertNotIn("/vocab", manual)

        about_ru = t("ru", "about_text_html", version_footer="Last update 29.12.2026, ver.1.7.3")
        self.assertIn("https://github.com/romualdomgn/Voice-decoding-bot", about_ru)
        self.assertIn('<a href="https://t.me/litvinovroman">@litvinovroman</a>', about_ru)
        self.assertIn("Last update 29.12.2026, ver.1.7.3", about_ru)

        about_en = t("en", "about_text_html", version_footer="Last update 29.12.2026, ver.1.7.3")
        self.assertIn("About app", about_en)
        self.assertIn('<a href="https://t.me/litvinovroman">@litvinovroman</a>', about_en)
        self.assertIn("Last update 29.12.2026, ver.1.7.3", about_en)

    def test_manual_and_about_aiogram_builders(self) -> None:
        try:
            from main import (
                build_about_text,
                build_bot_commands,
                build_main_keyboard,
                build_manual_text,
            )
            from version_info import AppVersion
        except ImportError:
            self.skipTest("aiogram not installed")

        kb_ru = [b.text for row in build_main_keyboard("ru").keyboard for b in row]
        self.assertIn("📖 Руководство пользователя", kb_ru)
        self.assertIn("ℹ️ О приложении", kb_ru)

        kb_en = [b.text for row in build_main_keyboard("en").keyboard for b in row]
        self.assertIn("📖 User’s manual", kb_en)
        self.assertIn("ℹ️ About app", kb_en)

        cmds_user = [c.command for c in build_bot_commands("ru", is_admin=False)]
        self.assertIn("manual", cmds_user)
        self.assertIn("about", cmds_user)
        self.assertNotIn("users", cmds_user)

        ver = AppVersion(version="1.7.3", build=3, date="29.12.2026", code_hash="abc")
        about_ru = build_about_text("ru", app_version=ver)
        self.assertIn("Last update 29.12.2026, ver.1.7.3", about_ru)
        self.assertIn("https://t.me/litvinovroman", about_ru)

        manual_en = build_manual_text("en")
        self.assertIn("User’s manual", manual_en)
        self.assertNotIn("/users", manual_en)


class TestLogSecurity(unittest.TestCase):
    def test_redact_secrets_and_proxy_mask(self) -> None:
        from log_security import SecretRedactingFormatter, mask_proxy_url, redact_secrets

        self.assertEqual(
            mask_proxy_url("socks5://myuser:s3cr3tPass@1.2.3.4:1080"),
            "socks5://***:***@1.2.3.4:1080",
        )
        self.assertEqual(
            mask_proxy_url("socks5://127.0.0.1:49000"),
            "socks5://127.0.0.1:49000",
        )

        raw = (
            "POST https://api.telegram.org/bot123456789:AAH_VerySecretBotTokenValue12345678/sendMessage "
            "key=AIzaSyDummyGoogleApiKey1234567890123 "
            "proxy=http://alice:hunter2@proxy.local:8080 "
            "x-goog-api-key: MyCustomKey999"
        )
        redacted = redact_secrets(raw, extra_secrets=["MyCustomKey999"])
        self.assertNotIn("AAH_VerySecretBotTokenValue12345678", redacted)
        self.assertNotIn("AIzaSyDummyGoogleApiKey1234567890123", redacted)
        self.assertNotIn("hunter2", redacted)
        self.assertNotIn("MyCustomKey999", redacted)
        self.assertIn("123456789:***", redacted)
        self.assertIn("http://***:***@proxy.local:8080", redacted)

        # Проверяем, что traceback тоже очищается
        import logging

        formatter = SecretRedactingFormatter(
            fmt="%(levelname)s | %(message)s",
            secrets=["SUPER_SECRET_TOKEN_XYZ"],
        )
        try:
            raise RuntimeError("Сбой при ключе SUPER_SECRET_TOKEN_XYZ и AIzaSySecretKey000000000000000000")
        except RuntimeError:
            record = logging.LogRecord(
                name="test",
                level=logging.ERROR,
                pathname=__file__,
                lineno=1,
                msg="Ошибка с секретом SUPER_SECRET_TOKEN_XYZ",
                args=(),
                exc_info=sys.exc_info(),
            )
            out = formatter.format(record)
            self.assertNotIn("SUPER_SECRET_TOKEN_XYZ", out)
            self.assertNotIn("AIzaSySecretKey000000000000000000", out)
            self.assertIn("***REDACTED***", out)

    def test_config_repr_hides_secrets(self) -> None:
        try:
            from config import Config
        except ImportError:
            self.skipTest("python-dotenv not installed")

        cfg = Config(
            bot_token="999999:SECRET_BOT_TOKEN_VALUE",
            gemini_api_key="AIzaSyPrimarySecret123456789012345",
            gemini_api_key_reserve="AIzaSyReserveSecret987654321098765",
            admin_ids=frozenset({1}),
            user_ids=frozenset({2}),
            allowed_ids=frozenset({1, 2}),
            default_engine="transcribe_smart",
            gemini_models="auto_lite",
            custom_vocabulary=(),
            telegram_proxy="socks5://u:p4ssw0rd@1.2.3.4:1080",
            gemini_proxy="http://u2:p2ssw0rd@5.6.7.8:8080",
            llm_timeout_seconds=90.0,
            llm_auto_timeout_seconds=30.0,
            model_cache_ttl_seconds=21600,
            db_path=Path("data/voice_bot.db"),
        )
        cfg_repr = repr(cfg)
        self.assertNotIn("SECRET_BOT_TOKEN_VALUE", cfg_repr)
        self.assertNotIn("AIzaSyPrimarySecret", cfg_repr)
        self.assertNotIn("AIzaSyReserveSecret", cfg_repr)
        self.assertNotIn("p4ssw0rd", cfg_repr)
        self.assertNotIn("p2ssw0rd", cfg_repr)
        self.assertIn("p4ssw0rd", cfg.secret_values())
        self.assertIn("p2ssw0rd", cfg.secret_values())


class TestTinyAsrHybrid(unittest.TestCase):
    def test_parse_tinyasr_jsonl_with_paragraphs(self) -> None:
        from tinyasr_client import parse_tinyasr_jsonl

        raw = (
            '{"type":"meta","language":"ru","prob":0.985,"model":"en-ru-uk.tzf","no_speech":false}\n'
            '{"type":"chunk","words":[{"text":"Привет,"},{"text":"мир."},{"text":"\\n\\n","join":true},{"text":"Второй"},{"text":"абзац."}]}\n'
        )
        res = parse_tinyasr_jsonl(raw)
        self.assertEqual(res.language, "ru")
        self.assertAlmostEqual(res.prob, 0.985, places=3)
        self.assertFalse(res.no_speech)
        self.assertEqual(res.text, "Привет, мир.\n\nВторой абзац.")

    def test_polish_transcript_and_hybrid_fallbacks(self) -> None:
        try:
            from config import Config
            from gemini_client import GeminiHybridClient, TranscriptionResult
            from main import run_engine
            from tinyasr_client import TinyAsrResult
        except ImportError:
            self.skipTest("dependencies not installed")

        cfg = Config(
            bot_token="t",
            gemini_api_key="PRIMARY_KEY",
            admin_ids=frozenset({1}),
            user_ids=frozenset(),
            allowed_ids=frozenset({1}),
            default_engine="tinyasr_hybrid",
            gemini_models="gemini-3.5-flash-lite",
            custom_vocabulary=(),
            telegram_proxy=None,
            gemini_proxy=None,
            llm_timeout_seconds=30.0,
            llm_auto_timeout_seconds=15.0,
            model_cache_ttl_seconds=3600,
            db_path=Path("data/voice_bot.db"),
        )

        async def _run() -> None:
            client = GeminiHybridClient(cfg, vocab_provider=lambda: ["Outline", "Codex", "ММК"])
            fake_tiny = MagicMock()
            fake_tiny.is_available.return_value = True
            fake_tiny.min_lang_prob = 0.55
            statuses: list[str] = []

            async def _on_status(msg: str) -> None:
                statuses.append(msg)

            fake_tiny.transcribe = AsyncMock(
                return_value=TinyAsrResult(
                    text="В IT в аутлайн через кодекс.",
                    language="ru",
                    prob=0.97,
                    model="en-ru-uk.tzf",
                )
            )
            # 1a) Proofreading starts with gemini-3.5-flash
            resp_ok = MagicMock()
            resp_ok.status_code = 200
            resp_ok.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Войти в Outline через Codex."}]}}]
            }
            with patch.object(client, "_post_with_wait_status", AsyncMock(return_value=resp_ok)) as mock_post:
                r1 = await run_engine(
                    gemini=client,
                    engine="tinyasr_hybrid",
                    flash_model="gemini-3.5-flash-lite",
                    media_bytes=b"ogg",
                    mime_type="audio/ogg",
                    is_video_note=False,
                    on_status=_on_status,
                    tinyasr=fake_tiny,
                )
                self.assertEqual(r1.text, "Войти в Outline через Codex.")
                self.assertFalse(r1.fallback_used)
                first_url = mock_post.await_args.args[0]
                self.assertIn("/models/gemini-3.5-flash:generateContent", first_url)
                sent_prompt = mock_post.await_args.args[1]["contents"][0]["parts"][0]["text"]
                self.assertIn("Outline, Codex, ММК", sent_prompt)

            # 1b) If gemini-3.5-flash is unavailable (429), falls back to Flash-Lite
            resp_429 = MagicMock()
            resp_429.status_code = 429
            resp_429.text = '{"error":{"message":"quota"}}'
            resp_lite_ok = MagicMock()
            resp_lite_ok.status_code = 200
            resp_lite_ok.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Войти в Outline через Codex (Lite)."}]}}]
            }
            with patch.object(
                client,
                "_post_with_wait_status",
                AsyncMock(side_effect=[resp_429, resp_lite_ok]),
            ) as mock_fb_post:
                r1b = await run_engine(
                    gemini=client,
                    engine="tinyasr_hybrid",
                    flash_model="gemini-3.5-flash-lite",
                    media_bytes=b"ogg",
                    mime_type="audio/ogg",
                    is_video_note=False,
                    on_status=_on_status,
                    tinyasr=fake_tiny,
                )
                self.assertEqual(r1b.text, "Войти в Outline через Codex (Lite).")
                self.assertEqual(mock_fb_post.await_count, 2)
                self.assertIn("/models/gemini-3.5-flash:generateContent", mock_fb_post.await_args_list[0].args[0])
                self.assertIn("/models/gemini-3.5-flash-lite:generateContent", mock_fb_post.await_args_list[1].args[0])
                self.assertTrue(client.registry.is_on_cooldown("gemini-3.5-flash"))

            with patch.object(client, "polish_transcript_text", AsyncMock(side_effect=RuntimeError("429 quota"))):
                r2 = await run_engine(
                    gemini=client,
                    engine="tinyasr_hybrid",
                    flash_model="gemini-3.5-flash-lite",
                    media_bytes=b"ogg",
                    mime_type="audio/ogg",
                    is_video_note=False,
                    on_status=_on_status,
                    tinyasr=fake_tiny,
                )
                self.assertEqual(r2.text, "В IT в аутлайн через кодекс.")
                self.assertTrue(r2.fallback_used)
                self.assertEqual(r2.key_used, "local")

            fake_tiny.transcribe = AsyncMock(
                return_value=TinyAsrResult(
                    text="?",
                    language="ru",
                    prob=0.20,
                    model="en-ru-uk.tzf",
                )
            )
            cloud_res = TranscriptionResult(text="Облачная расшифровка", model_label="gemini-3.5-transcribe (smart)")
            with patch.object(client, "transcribe_dedicated", AsyncMock(return_value=cloud_res)) as mock_cloud:
                r3 = await run_engine(
                    gemini=client,
                    engine="tinyasr_hybrid",
                    flash_model="gemini-3.5-flash-lite",
                    media_bytes=b"ogg",
                    mime_type="audio/ogg",
                    is_video_note=False,
                    on_status=_on_status,
                    tinyasr=fake_tiny,
                )
                self.assertEqual(r3.text, "Облачная расшифровка")
                mock_cloud.assert_awaited_once()

            await client.close()

        asyncio.run(_run())


    def test_one_time_migration_of_existing_users_to_tinyasr_hybrid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "migrate.db")
            db.save_user_prefs(101, "transcribe_smart", "auto_lite", ui_lang="ru", translate_lang="en")
            db.save_user_prefs(102, "flash_lite", "gemini-2.5-flash-lite", ui_lang="en", translate_lang="de")
            db.save_user_prefs(103, "transcribe_diarize", "auto_lite")
            db.save_user_prefs(104, "tinyasr_hybrid", "auto_lite")

            updated = db.migrate_all_users_to_engine("tinyasr_hybrid")
            self.assertEqual(updated, 3)

            p101 = db.get_user_prefs(101, "tinyasr_hybrid", "auto_lite")
            p102 = db.get_user_prefs(102, "tinyasr_hybrid", "auto_lite")
            p103 = db.get_user_prefs(103, "tinyasr_hybrid", "auto_lite")
            self.assertEqual((p101.engine, p101.ui_lang, p101.translate_lang), ("tinyasr_hybrid", "ru", "en"))
            self.assertEqual((p102.engine, p102.flash_model, p102.ui_lang, p102.translate_lang), ("tinyasr_hybrid", "gemini-2.5-flash-lite", "en", "de"))
            self.assertEqual(p103.engine, "tinyasr_hybrid")

            # Manual switch afterwards is NOT overwritten on next startup
            db.save_user_prefs(102, "transcribe_diarize", "gemini-2.5-flash-lite")
            updated_again = db.migrate_all_users_to_engine("tinyasr_hybrid")
            self.assertEqual(updated_again, 0)
            self.assertEqual(db.get_user_prefs(102, "tinyasr_hybrid", "auto_lite").engine, "transcribe_diarize")


class TestYouTubeSupport(unittest.TestCase):
    def test_extract_youtube_url_variants(self) -> None:
        from youtube_utils import extract_youtube_url

        cases = [
            ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
            ("Посмотри это: https://youtu.be/dQw4w9WgXcQ?t=42.", "dQw4w9WgXcQ"),
            ("https://m.youtube.com/watch?si=abc&v=aBcDeFgHiJ1&feature=share", "aBcDeFgHiJ1"),
            ("https://www.youtube.com/shorts/1234567890_", "1234567890_"),
            ("https://youtube.com/live/AbCdEfGhIj-?feature=shared", "AbCdEfGhIj-"),
            ("https://www.youtube.com/embed/ZzYyXxWwVv0)", "ZzYyXxWwVv0"),
        ]
        for raw, expected_id in cases:
            res = extract_youtube_url(raw)
            self.assertIsNotNone(res, f"Failed to parse: {raw}")
            assert res is not None
            self.assertEqual(res[0], expected_id)
            self.assertEqual(res[1], f"https://www.youtube.com/watch?v={expected_id}")

        for invalid in (
            "",
            "Просто текст без ссылки",
            "https://example.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/@channel",
            "https://www.youtube.com/watch?v=short",
        ):
            self.assertIsNone(extract_youtube_url(invalid), f"Should ignore: {invalid}")

    def test_split_text_for_proofreading_preserves_content(self) -> None:
        from youtube_utils import split_text_for_proofreading

        self.assertEqual(split_text_for_proofreading("  Привет   мир  ", max_chars=100), ["Привет мир"])

        text = "Первое предложение. " * 60
        chunks = split_text_for_proofreading(text, max_chars=250)
        self.assertGreater(len(chunks), 3)
        for ch in chunks:
            self.assertLessEqual(len(ch), 250)
        self.assertEqual(" ".join(chunks), " ".join(text.split()))

    def test_select_best_transcript_prefers_original_manual_over_translated(self) -> None:
        from types import SimpleNamespace
        from youtube_utils import _select_best_transcript, _snippets_to_clean_text

        tr_ru_manual = SimpleNamespace(language_code="ru", is_generated=False)
        tr_en_manual = SimpleNamespace(language_code="en", is_generated=False)
        tr_en_auto = SimpleNamespace(language_code="en", is_generated=True)

        tr_ru_auto = SimpleNamespace(language_code="ru", is_generated=True)
        tr_de_manual = SimpleNamespace(language_code="de", is_generated=False)

        # Английский ролик: ручные en + перевод ru, авто en -> берём ручные en (оригинал)
        picked = _select_best_transcript([tr_ru_manual, tr_en_manual, tr_en_auto], preferred_langs=("ru", "en"))
        self.assertIs(picked, tr_en_manual)

        # Русский ролик: авто ru + ручной перевод ТОЛЬКО на en (или en+de) -> берём авто ru, а не перевод en
        picked_ru_vs_en = _select_best_transcript([tr_en_manual, tr_ru_auto], preferred_langs=("ru", "en"))
        self.assertIs(picked_ru_vs_en, tr_ru_auto)

        picked_ru_vs_multi = _select_best_transcript([tr_en_manual, tr_de_manual, tr_ru_auto], preferred_langs=("ru", "en"))
        self.assertIs(picked_ru_vs_multi, tr_ru_auto)

        # Несколько автодорожек (auto-dubbing en + ru): выбираем ru по preferred_langs
        picked_autodub = _select_best_transcript([tr_en_manual, tr_en_auto, tr_ru_auto], preferred_langs=("ru", "en"))
        self.assertIs(picked_autodub, tr_ru_auto)

        # Русский ролик: ручные ru + en, авто ru -> берём ручные ru
        picked_ru_manual = _select_best_transcript([tr_en_manual, tr_ru_manual, tr_ru_auto], preferred_langs=("ru", "en"))
        self.assertIs(picked_ru_manual, tr_ru_manual)

        # Только ручные дорожки без автосубтитров -> приоритет по preferred_langs
        picked_manual_only = _select_best_transcript([tr_en_manual, tr_ru_manual], preferred_langs=("ru", "en"))
        self.assertIs(picked_manual_only, tr_ru_manual)

        picked2 = _select_best_transcript([tr_en_auto], preferred_langs=("ru", "en"))
        self.assertIs(picked2, tr_en_auto)

        v1_snips = [SimpleNamespace(text="Hello &amp; welcome"), SimpleNamespace(text="to\nPython")]
        v0_snips = [{"text": "Привет"}, {"text": "мир &quot;1&quot;"}]
        self.assertEqual(_snippets_to_clean_text(v1_snips), "Hello & welcome to Python")
        self.assertEqual(_snippets_to_clean_text(v0_snips), 'Привет мир "1"')

    def test_about_text_has_blank_line_between_sentences_and_manual_has_youtube_and_tinyasr(self) -> None:
        from i18n import t

        about_ru = t("ru", "about_text_html", version_footer="Last update 30.12.2026, ver.1.7.16")
        self.assertIn(
            '<a href="https://github.com/romualdomgn/Voice-decoding-bot">https://github.com/romualdomgn/Voice-decoding-bot</a>.\n\nПредложения по улучшению',
            about_ru,
        )

        about_en = t("en", "about_text_html", version_footer="Last update 30.12.2026, ver.1.7.16")
        self.assertIn(
            '<a href="https://github.com/romualdomgn/Voice-decoding-bot">https://github.com/romualdomgn/Voice-decoding-bot</a>.\n\nSend suggestions',
            about_en,
        )

        for lang in ("ru", "en"):
            manual = t(lang, "manual_text")
            self.assertIn("YouTube", manual)
            self.assertIn("TinyASR", manual)
            self.assertNotIn("/users", manual)
            self.assertNotIn("/vocab", manual)

    def test_youtube_proofread_and_direct_gemini_client(self) -> None:
        try:
            import httpx
            from config import Config
            from gemini_client import GeminiHybridClient
        except ImportError:
            self.skipTest("httpx or dotenv not installed")

        seen_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            parts = body["contents"][0]["parts"]
            if any("fileData" in p for p in parts):
                return httpx.Response(
                    200,
                    json={"candidates": [{"content": {"parts": [{"text": "Direct Gemini transcript"}]}}]},
                )
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Вычитанный текст субтитров."}]}}]},
            )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                bot_token="123456:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
                gemini_api_key="AIzaPrimaryKey12345678901234567890",
                admin_ids=frozenset({1}),
                user_ids=frozenset(),
                allowed_ids=frozenset({1}),
                default_engine="tinyasr_hybrid",
                gemini_models="gemini-3.5-flash-lite",
                custom_vocabulary=("ММК",),
                telegram_proxy=None,
                gemini_proxy=None,
                llm_timeout_seconds=60.0,
                llm_auto_timeout_seconds=30.0,
                model_cache_ttl_seconds=3600,
                db_path=Path(tmp) / "test.db",
            )

            async def _run() -> None:
                client = GeminiHybridClient(cfg)
                await client.http.aclose()
                client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
                client.registry._http = client.http
                try:
                    res_sub = await client.proofread_subtitles(
                        raw_text="привет это тестовые субтитры ммк",
                        flash_selection="gemini-3.5-flash-lite",
                    )
                    self.assertEqual(res_sub.text, "Вычитанный текст субтитров.")
                    self.assertIn("ММК", seen_payloads[0]["contents"][0]["parts"][0]["text"])

                    res_direct = await client.transcribe_youtube_direct(
                        youtube_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                        flash_selection="gemini-3.5-flash-lite",
                    )
                    self.assertEqual(res_direct.text, "Direct Gemini transcript")
                    direct_parts = seen_payloads[1]["contents"][0]["parts"]
                    self.assertEqual(
                        direct_parts[0],
                        {"fileData": {"fileUri": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}},
                    )
                finally:
                    await client.close()

            asyncio.run(_run())

    def test_build_youtube_txt_payload_and_smart_filename(self) -> None:
        from youtube_utils import (
            MAX_FILENAME_STEM_BYTES,
            MAX_FILENAME_STEM_CHARS,
            build_youtube_txt_payload,
            format_youtube_filename_stem,
        )

        # 1. Штатное имя «Имя канала - Название видео.txt»
        fname_named, data_named = build_youtube_txt_payload(
            text="  Привет, это расшифровка подкаста.  ",
            source_url="https://youtu.be/4YmUbW73Taw?si=abc",
            channel_name="Теплица социальных технологий",
            video_title="Ente Auth - надёжная двухфакторная аутентификация",
        )
        self.assertEqual(
            fname_named,
            "Теплица социальных технологий - Ente Auth надёжная двухфакторная аутентификация.txt",
        )
        self.assertEqual(
            data_named.decode("utf-8"),
            "https://www.youtube.com/watch?v=4YmUbW73Taw\n\nПривет, это расшифровка подкаста.\n",
        )

        # 2. Спецсимволы, эмодзи, хэштеги (сохраняем Python 3.12 и Wi-Fi, убираем запрещённые символы)
        clean_special = format_youtube_filename_stem(
            channel_name='AI / Tech 🔥 | Official',
            video_title='Python 3.12 & Wi-Fi: Full Guide? (2026) #ai #shorts',
        )
        self.assertEqual(clean_special, "AI Tech Official - Python 3.12 Wi-Fi Full Guide 2026")
        for forbidden in '<>:"/\\|?*!#🔥':
            self.assertNotIn(forbidden, clean_special)

        # 3. Слишком длинные имя канала и название -> краткое, по границам слов, в пределах лимитов
        long_stem = format_youtube_filename_stem(
            channel_name="Very Long Technology & Engineering Channel Name Exceeding Normal Limits",
            video_title="How to build and deploy a production distributed system from scratch with full observability and zero downtime",
        )
        self.assertIn(" - ", long_stem)
        self.assertLessEqual(len(long_stem), MAX_FILENAME_STEM_CHARS)
        self.assertLessEqual(len(long_stem.encode("utf-8")), MAX_FILENAME_STEM_BYTES)
        self.assertFalse(long_stem.endswith(" ") or long_stem.endswith("-"))

        # 4. Зарезервированное имя Windows (CON / NUL) защищено префиксом
        self.assertEqual(format_youtube_filename_stem(channel_name="", video_title="CON"), "yt_CON")
        self.assertEqual(format_youtube_filename_stem(channel_name="", video_title="nul."), "yt_nul")

        # 5. Переведённая версия получает суффикс языка и сохраняет source_title
        fname_tr, data_tr = build_youtube_txt_payload(
            text="Translated podcast text.",
            source_url="https://www.youtube.com/watch?v=4YmUbW73Taw",
            lang_suffix="ru",
            source_title="Lex Fridman - AI Podcast 400",
        )
        self.assertEqual(fname_tr, "Lex Fridman - AI Podcast 400_ru.txt")
        self.assertIn("Translated podcast text.", data_tr.decode("utf-8"))

        # 6. Откат на youtube_<video_id>.txt при отсутствии метаданных
        fname_fallback, _ = build_youtube_txt_payload(
            text="No metadata fallback",
            source_url="https://youtu.be/VcAaXBJy6iw",
        )
        self.assertEqual(fname_fallback, "youtube_VcAaXBJy6iw.txt")

        # 7. CJK UTF-8 лимит байтов (< 255 байт на ext4/APFS)
        cjk_stem = format_youtube_filename_stem(
            channel_name="人工智能频道" * 10,
            video_title="深度学习与大语言模型实战教程" * 10,
        )
        self.assertLessEqual(len(cjk_stem.encode("utf-8")), MAX_FILENAME_STEM_BYTES)

        fname_fb, data_fb = build_youtube_txt_payload(
            text="Plain text",
            source_url="not_a_url",
            fallback_id="transcript_abc",
        )
        self.assertEqual(fname_fb, "transcript_abc.txt")
        self.assertEqual(data_fb.decode("utf-8"), "Plain text\n")

    def test_fetch_youtube_metadata_oembed_and_html_fallback(self) -> None:
        try:
            import httpx
        except ImportError:
            self.skipTest("httpx not installed")

        from youtube_utils import fetch_youtube_metadata_async

        # 1. Успешный oEmbed
        def handler_oembed(request: httpx.Request) -> httpx.Response:
            if "/oembed" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "author_name": "Veritasium",
                        "title": "The Fastest Maze-Solving Competition On Earth",
                    },
                )
            return httpx.Response(404)

        async def _run_oembed() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler_oembed)) as client:
                meta = await fetch_youtube_metadata_async("VcAaXBJy6iw", http_client=client)
            self.assertEqual(meta.channel_name, "Veritasium")
            self.assertEqual(meta.title, "The Fastest Maze-Solving Competition On Earth")

        asyncio.run(_run_oembed())

        # 2. oEmbed вернул 401 (запрещён embed) -> откат на HTML watch-страницу
        def handler_html(request: httpx.Request) -> httpx.Response:
            if "/oembed" in str(request.url):
                return httpx.Response(401)
            return httpx.Response(
                200,
                text=(
                    '<html><head><meta property="og:title" content="Test &amp; Demo: Video"></head>'
                    '<body><script>var x={"ownerChannelName":"My \\u041a\\u0430\\u043d\\u0430\\u043b"};</script></body></html>'
                ),
            )

        async def _run_html() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler_html)) as client:
                meta = await fetch_youtube_metadata_async("VcAaXBJy6iw", http_client=client)
            self.assertEqual(meta.channel_name, "My Канал")
            self.assertEqual(meta.title, "Test & Demo: Video")

        asyncio.run(_run_html())

    def test_storage_audio_jobs_source_title_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_no_title.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE audio_jobs (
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
                    created_at REAL NOT NULL
                );
                """
            )
            conn.commit()
            conn.close()

            db = Storage(db_path)
            jid = db.create_audio_job(
                user_id=7,
                file_id="https://www.youtube.com/watch?v=VcAaXBJy6iw",
                mime_type="video/youtube",
                is_video_note=True,
                duration_sec=None,
                last_text="Transcript body",
                source_title="Channel - Video Title",
            )
            job = db.get_audio_job(jid)
            self.assertIsNotNone(job)
            assert job is not None
            self.assertEqual(job.source_title, "Channel - Video Title")

            db.update_job_source_title(jid, "Updated Channel - Updated Title")
            job2 = db.get_audio_job(jid)
            assert job2 is not None
            self.assertEqual(job2.source_title, "Updated Channel - Updated Title")

    def test_youtube_result_actions_buttons(self) -> None:
        try:
            from main import build_result_actions
        except ImportError:
            self.skipTest("aiogram not installed")

        kb_sub = build_result_actions("job1", "youtube_subtitles", ui_lang="ru", translate_target_lang="en")
        buttons_sub = [(btn.text, btn.callback_data) for row in kb_sub.inline_keyboard for btn in row]
        self.assertEqual(
            [cb for _, cb in buttons_sub],
            ["act:job1:summary", "act:job1:yt_direct", "act:job1:txt", "act:job1:tr:en"],
        )
        self.assertIn(("📄 Скачать текст как .txt файл", "act:job1:txt"), buttons_sub)

        kb_dir = build_result_actions("job2", "youtube_direct", ui_lang="en", translate_target_lang=None)
        buttons_dir = [(btn.text, btn.callback_data) for row in kb_dir.inline_keyboard for btn in row]
        self.assertEqual(
            [cb for _, cb in buttons_dir],
            ["act:job2:summary", "act:job2:txt"],
        )
        self.assertIn(("📄 Download text as .txt file", "act:job2:txt"), buttons_dir)

        kb_txt = build_result_actions("job3", "youtube_txt_only", ui_lang="fr", translate_target_lang=None)
        buttons_txt = [(btn.text, btn.callback_data) for row in kb_txt.inline_keyboard for btn in row]
        self.assertEqual(buttons_txt, [("📄 Télécharger le texte en fichier .txt", "act:job3:txt")])


if __name__ == "__main__":
    unittest.main()
