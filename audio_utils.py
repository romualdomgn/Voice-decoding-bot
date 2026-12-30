from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import tempfile

MAX_WAV_BYTES = 14 * 1024 * 1024  # ~7.5 мин 16 кГц mono PCM (~18.6 МБ в base64)
MAX_INLINE_AUDIO_BYTES = 18 * 1024 * 1024  # безопасный потолок inlineData/Interactions API

_MIME_TO_EXT = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/webm": ".webm",
    "video/x-msvideo": ".avi",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/flac": ".flac",
    "audio/webm": ".webm",
}


def mime_to_extension(mime_type: str) -> str:
    base = (mime_type or "").lower().split(";")[0].strip()
    return _MIME_TO_EXT.get(base, ".bin")


async def _run_ffmpeg(args: list[str]) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    return proc.returncode or 0, stderr.decode("utf-8", errors="replace").strip()


async def extract_audio_from_file_for_transcribe(
    input_path: Path,
    max_wav_bytes: int = MAX_WAV_BYTES,
) -> tuple[bytes, str]:
    """
    Извлекает аудиодорожку из медиафайла на диске через временные файлы ffmpeg:
      - короткие записи -> 16 кГц mono WAV (audio/wav);
      - средние записи -> MP3 64 кбит/с (audio/mp3);
      - очень длинные записи (>38 мин) -> OGG Opus 24 кбит/с / 16 кбит/с (audio/ogg).
    Все промежуточные файлы создаются в TemporaryDirectory и удаляются сразу после чтения.
    """
    if not input_path.exists() or input_path.stat().st_size == 0:
        raise RuntimeError("Входной медиафайл пуст (0 байт).")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "Для конвертации медиа под Gemini 3.5 Transcribe нужен установленный ffmpeg "
            "(sudo apt install -y ffmpeg). Либо переключитесь на Flash-Lite."
        )

    with tempfile.TemporaryDirectory(prefix="voice_bot_audio_") as tmpdir:
        tmp_path = Path(tmpdir)
        wav_file = tmp_path / "output.wav"

        rc, err = await _run_ffmpeg(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(wav_file),
            ]
        )
        if rc != 0 or not wav_file.exists() or wav_file.stat().st_size <= 44:
            raise RuntimeError(
                f"Ошибка ffmpeg при извлечении аудио в WAV: {err or 'файл не содержит аудиодорожки'}"
            )

        if wav_file.stat().st_size <= max_wav_bytes:
            return wav_file.read_bytes(), "audio/wav"

        # Длинная запись: пробуем MP3 64k
        mp3_file = tmp_path / "output.mp3"
        rc_mp3, _ = await _run_ffmpeg(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(wav_file),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k",
                str(mp3_file),
            ]
        )
        if (
            rc_mp3 == 0
            and mp3_file.exists()
            and 0 < mp3_file.stat().st_size <= MAX_INLINE_AUDIO_BYTES
        ):
            return mp3_file.read_bytes(), "audio/mp3"

        # Очень длинная запись (или отсутствует libmp3lame): OGG Opus 24k -> 16k
        last_err = ""
        for bitrate in ("24k", "16k"):
            ogg_file = tmp_path / f"output_{bitrate}.ogg"
            rc_ogg, err_ogg = await _run_ffmpeg(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(wav_file),
                    "-c:a",
                    "libopus",
                    "-b:a",
                    bitrate,
                    str(ogg_file),
                ]
            )
            last_err = err_ogg
            if (
                rc_ogg == 0
                and ogg_file.exists()
                and 0 < ogg_file.stat().st_size <= MAX_INLINE_AUDIO_BYTES
            ):
                return ogg_file.read_bytes(), "audio/ogg"

        if mp3_file.exists() and mp3_file.stat().st_size > 0:
            return mp3_file.read_bytes(), "audio/mp3"

        raise RuntimeError(
            f"Аудио слишком длинное для WAV и не удалось сжать в MP3/OGG: {last_err or 'ошибка кодека'}"
        )


async def convert_media_for_transcribe(
    media_bytes: bytes,
    mime_type: str = "application/octet-stream",
    max_wav_bytes: int = MAX_WAV_BYTES,
) -> tuple[bytes, str]:
    """
    Конвертирует видео («кружочки»/MP4) или проблемное аудио из памяти через временный файл ffmpeg
    в 16 кГц mono WAV (или MP3/OGG для длинных записей).
    """
    if not media_bytes:
        raise RuntimeError("Входные медиаданные пустые (0 байт).")

    ext = mime_to_extension(mime_type)
    with tempfile.TemporaryDirectory(prefix="voice_bot_") as tmpdir:
        in_file = Path(tmpdir) / f"input{ext}"
        in_file.write_bytes(media_bytes)
        return await extract_audio_from_file_for_transcribe(in_file, max_wav_bytes=max_wav_bytes)


async def convert_media_to_wav_16k_file(
    media_bytes: bytes,
    mime_type: str,
    output_wav: Path,
) -> None:
    """Converts any audio/video bytes to 16 kHz mono PCM WAV directly on disk."""
    if not media_bytes:
        raise RuntimeError("Входные медиаданные пустые (0 байт).")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Для TinyASR требуется установленный ffmpeg.")
    ext = mime_to_extension(mime_type)
    with tempfile.TemporaryDirectory(prefix="voice_bot_wav_") as tmpdir:
        in_file = Path(tmpdir) / f"input{ext}"
        in_file.write_bytes(media_bytes)
        rc, err = await _run_ffmpeg(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(in_file),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(output_wav),
            ]
        )
        if rc != 0 or not output_wav.exists() or output_wav.stat().st_size <= 44:
            raise RuntimeError(
                f"Ошибка ffmpeg при конвертации в WAV 16 кГц: {err or 'нет аудиодорожки'}"
            )


async def extract_audio_ogg_from_video(video_bytes: bytes) -> bytes:
    """Обратная совместимость: возвращает сконвертированный аудиопоток из видео."""
    audio_bytes, _ = await convert_media_for_transcribe(video_bytes, mime_type="video/mp4")
    return audio_bytes
