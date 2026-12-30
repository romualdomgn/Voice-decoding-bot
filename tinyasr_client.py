from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from audio_utils import convert_media_to_wav_16k_file
from i18n import t

if TYPE_CHECKING:
    from config import Config

logger = logging.getLogger(__name__)

StatusCallback = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class TinyAsrResult:
    text: str
    language: str
    prob: float
    model: str
    no_speech: bool = False


def parse_tinyasr_jsonl(stdout_text: str) -> TinyAsrResult:
    """Parses JSONL output produced by tinyasr_cli into clean text with paragraphs."""
    language = ""
    prob = 0.0
    model = ""
    no_speech = False
    parts: list[str] = []

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            logger.debug("Skipping non-JSON line from tinyasr_cli: %s", line[:120])
            continue

        msg_type = item.get("type")
        if msg_type == "meta":
            language = str(item.get("language") or "").strip()
            try:
                prob = float(item.get("prob") or 0.0)
            except (TypeError, ValueError):
                prob = 0.0
            model = str(item.get("model") or "").strip()
            no_speech = bool(item.get("no_speech", False))
        elif msg_type == "chunk":
            words = item.get("words") or []
            if not isinstance(words, list):
                continue
            for w in words:
                if not isinstance(w, dict):
                    continue
                token = str(w.get("text") or "")
                if not token:
                    continue
                if (
                    not parts
                    or w.get("join")
                    or token.startswith("\n")
                    or parts[-1].endswith("\n")
                ):
                    parts.append(token)
                else:
                    parts.append(" " + token)

    text = "".join(parts).strip()
    return TinyAsrResult(
        text=text,
        language=language,
        prob=prob,
        model=model,
        no_speech=no_speech,
    )


class TinyAsrClient:
    """Async subprocess wrapper around /opt/tinyasr/tinyasr_cli with 1-slot RAM guard."""

    def __init__(self, config: Config) -> None:
        self.enabled = config.tinyasr_enabled
        self.bin_path = config.tinyasr_bin
        self.models_dir = config.tinyasr_models_dir
        self.beam = config.tinyasr_beam
        self.min_lang_prob = config.tinyasr_min_lang_prob
        self.timeout_seconds = config.tinyasr_timeout_seconds
        self._semaphore = asyncio.Semaphore(1)

    @property
    def lang_map_path(self) -> Path:
        return self.models_dir / "lang_map.tsv"

    def is_available(self) -> bool:
        return (
            self.enabled
            and self.bin_path.is_file()
            and os.access(self.bin_path, os.X_OK)
            and self.lang_map_path.is_file()
        )

    def supported_languages_count(self) -> int:
        if not self.lang_map_path.is_file():
            return 0
        try:
            return sum(
                1
                for line in self.lang_map_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and "\t" in line
            )
        except OSError:
            return 0

    async def transcribe(
        self,
        media_bytes: bytes,
        mime_type: str = "application/octet-stream",
        vocab: list[str] | None = None,
        lang: str = "auto",
        on_status: StatusCallback | None = None,
        ui_lang: str = "ru",
    ) -> TinyAsrResult:
        if not self.is_available():
            raise RuntimeError("TinyASR binary or models are not available.")
        if not media_bytes:
            raise RuntimeError("Empty media payload for TinyASR.")

        with tempfile.TemporaryDirectory(prefix="voice_bot_tinyasr_") as tmpdir:
            tmp_path = Path(tmpdir)
            wav_path = tmp_path / "input_16k.wav"

            if on_status:
                await on_status(t(ui_lang, "tinyasr_converting"))
            await convert_media_to_wav_16k_file(media_bytes, mime_type, wav_path)

            vocab_file: Path | None = None
            cleaned_vocab = [term.strip() for term in (vocab or []) if term and term.strip()][:500]
            if cleaned_vocab:
                vocab_file = tmp_path / "vocab.txt"
                vocab_file.write_text(", ".join(cleaned_vocab), encoding="utf-8")

            cmd = [
                str(self.bin_path),
                "--models-dir",
                str(self.models_dir),
                "--wav",
                str(wav_path),
                "--lang",
                lang,
                "--beam",
                str(self.beam),
            ]
            if vocab_file is not None:
                cmd.extend(["--vocab-file", str(vocab_file)])

            async with self._semaphore:
                if on_status:
                    await on_status(t(ui_lang, "tinyasr_running"))

                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout_b, stderr_b = await asyncio.wait_for(
                        proc.communicate(),
                        timeout=self.timeout_seconds,
                    )
                except asyncio.TimeoutError as exc:
                    proc.kill()
                    await proc.communicate()
                    raise RuntimeError(
                        f"TinyASR timed out after {int(self.timeout_seconds)} s"
                    ) from exc

            rc = proc.returncode or 0
            stderr_text = stderr_b.decode("utf-8", errors="replace").strip()
            if rc != 0:
                raise RuntimeError(
                    f"tinyasr_cli exited with code {rc}: {stderr_text or 'unknown error'}"
                )

            result = parse_tinyasr_jsonl(stdout_b.decode("utf-8", errors="replace"))
            logger.info(
                "TinyASR finished: lang=%s, prob=%.3f, model=%s, no_speech=%s, chars=%d",
                result.language or "-",
                result.prob,
                result.model or "-",
                result.no_speech,
                len(result.text),
            )
            return result
