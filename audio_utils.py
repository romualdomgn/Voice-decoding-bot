from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import tempfile

MAX_WAV_BYTES = 14 * 1024 * 1024  # ~7.5 мин 16 кГц mono PCM (~18.6 МБ в base64)

_MIME_TO_EXT = {
    "video/mp4": ".mp4",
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


async def _run_ffmpeg(args: list[str]) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    return proc.returncode or 0, stderr.decode("utf-8", errors="replace").strip()


async def convert_media_for_transcribe(
    media_bytes: bytes,
    mime_type: str = "application/octet-stream",
    max_wav_bytes: int = MAX_WAV_BYTES,
) -> tuple[bytes, str]:
    """
    Конвертирует видео («кружочки» MP4) или проблемное аудио через временные файлы ffmpeg
    в чистый 16 кГц mono WAV (audio/wav), который стабильно принимает Gemini 3.5 Transcribe.
    Использование временного файла (вместо pipe:0/pipe:1) гарантирует корректное чтение MP4
    с атомом moov в конце и валидный заголовок итогового контейнера.
    Для длинных записей (>14 МБ WAV) автоматически сжимает в audio/mp3 (или audio/ogg).
    """
    if not media_bytes:
        raise RuntimeError("Входные медиаданные пустые (0 байт).")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "Для конвертации медиа под Gemini 3.5 Transcribe нужен установленный ffmpeg "
            "(sudo apt install -y ffmpeg). Либо переключитесь на Flash-Lite."
        )

    ext = _MIME_TO_EXT.get(mime_type.lower().split(";")[0].strip(), ".bin")

    with tempfile.TemporaryDirectory(prefix="voice_bot_") as tmpdir:
        tmp_path = Path(tmpdir)
        in_file = tmp_path / f"input{ext}"
        wav_file = tmp_path / "output.wav"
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
                str(wav_file),
            ]
        )
        if rc != 0 or not wav_file.exists() or wav_file.stat().st_size <= 44:
            raise RuntimeError(
                f"Ошибка ffmpeg при извлечении аудио в WAV: {err or 'файл не содержит аудиодорожки'}"
            )

        if wav_file.stat().st_size <= max_wav_bytes:
            return wav_file.read_bytes(), "audio/wav"

        # Длинная запись: пробуем MP3 64k, при отсутствии libmp3lame — OGG Opus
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
        if rc_mp3 == 0 and mp3_file.exists() and mp3_file.stat().st_size > 0:
            return mp3_file.read_bytes(), "audio/mp3"

        ogg_file = tmp_path / "output.ogg"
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
                "32k",
                str(ogg_file),
            ]
        )
        if rc_ogg == 0 and ogg_file.exists() and ogg_file.stat().st_size > 0:
            return ogg_file.read_bytes(), "audio/ogg"

        raise RuntimeError(
            f"Аудио слишком длинное для WAV и не удалось сжать в MP3/OGG: {err_ogg or 'ошибка кодека'}"
        )


async def extract_audio_ogg_from_video(video_bytes: bytes) -> bytes:
    """Обратная совместимость: возвращает сконвертированный аудиопоток из видео."""
    audio_bytes, _ = await convert_media_for_transcribe(video_bytes, mime_type="video/mp4")
    return audio_bytes
