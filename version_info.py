from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

VERSION_PREFIX = "1.7"
INITIAL_BUILD = 3
STATE_FILENAME = ".version_state.json"
MIN_VALID_TIMESTAMP = 946684800.0  # 01.01.2000 UTC (отсекает ZIP-эпоху 01.01.1980)

EXCLUDED_DIRS = frozenset(
    {
        "venv",
        ".venv",
        "__pycache__",
        ".git",
        "data",
        "node_modules",
        ".pytest_cache",
        "backups",
        "exports",
        "build",
        "dist",
    }
)


@dataclass(frozen=True)
class AppVersion:
    version: str
    build: int
    date: str
    code_hash: str

    def format_footer(self) -> str:
        return f"Last update {self.date}, ver.{self.version}"


def _iter_python_files(root_dir: Path) -> list[Path]:
    result: list[Path] = []
    if not root_dir.exists():
        return result
    for path in root_dir.rglob("*.py"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root_dir).parts[:-1]
        if any(part in EXCLUDED_DIRS or part.startswith(".") for part in rel_parts):
            continue
        result.append(path)
    result.sort(key=lambda p: p.relative_to(root_dir).as_posix())
    return result


def _is_valid_release_date(value: str) -> bool:
    try:
        parsed = datetime.strptime(value.strip(), "%d.%m.%Y")
        return parsed.year >= 2000
    except ValueError:
        return False


def compute_project_code_state(root_dir: Path) -> tuple[str, str]:
    """
    Вычисляет общий SHA-256 всех .py-файлов проекта (и подкаталогов, кроме venv/data/__pycache__)
    и дату последнего изменённого .py-файла по mtime в формате DD.MM.YYYY.
    Если mtime файла указывает на ZIP-эпоху (ранее 2000 года, например 01.01.1980),
    используется st_ctime файла (фактическое время распаковки/записи на диск) или текущая дата.
    """
    py_files = _iter_python_files(root_dir)
    hasher = hashlib.sha256()
    latest_valid_mtime = 0.0
    latest_fallback_ctime = 0.0

    for py_file in py_files:
        rel_posix = py_file.relative_to(root_dir).as_posix()
        data = py_file.read_bytes()
        hasher.update(rel_posix.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(data)
        hasher.update(b"\0")
        try:
            st = py_file.stat()
            if st.st_mtime >= MIN_VALID_TIMESTAMP:
                if st.st_mtime > latest_valid_mtime:
                    latest_valid_mtime = st.st_mtime
            elif st.st_ctime >= MIN_VALID_TIMESTAMP:
                if st.st_ctime > latest_fallback_ctime:
                    latest_fallback_ctime = st.st_ctime
        except OSError:
            pass

    effective_ts = latest_valid_mtime or latest_fallback_ctime
    if effective_ts >= MIN_VALID_TIMESTAMP:
        release_date = datetime.fromtimestamp(effective_ts).strftime("%d.%m.%Y")
    else:
        release_date = datetime.now().strftime("%d.%m.%Y")

    return hasher.hexdigest(), release_date


def _read_state(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception as exc:
        logger.warning("Не удалось прочитать %s: %s", path, exc)
    return None


def _write_state(path: Path, payload: dict[str, object]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, ensure_ascii=False)
        tmp_path = path.with_name(f"{path.name}.tmp")
        tmp_path.write_text(encoded, encoding="utf-8")
        tmp_path.replace(path)
    except OSError as exc:
        logger.warning("Не удалось сохранить %s: %s", path, exc)


def resolve_app_version(
    root_dir: Path | None = None,
    state_file: Path | None = None,
    version_prefix: str = VERSION_PREFIX,
    initial_build: int = INITIAL_BUILD,
) -> AppVersion:
    """
    Определяет текущую версию и дату последнего релиза при запуске бота:
      - считает SHA-256 и max(mtime) всех .py-файлов проекта;
      - сверяет хеш с файлом состояния .version_state.json;
      - если хеш не изменился — возвращает сохранённые build и date (автоисправляя дату, если там 01.01.1980);
      - если код изменился — увеличивает build на +1 и обновляет date по mtime последнего .py-файла;
      - при первом запуске инициализирует build = initial_build (например, 1.7.3).
    """
    project_root = (root_dir or Path(__file__).resolve().parent).resolve()
    target_state = state_file or (project_root / "data" / STATE_FILENAME)

    current_hash, latest_date = compute_project_code_state(project_root)

    # Читаем состояние из target_state; если его нет, проверяем legacy-файл в корне проекта
    state = _read_state(target_state)
    migrated_from_root = False
    if state is None:
        legacy_root_state = project_root / STATE_FILENAME
        if legacy_root_state != target_state:
            state = _read_state(legacy_root_state)
            migrated_from_root = state is not None

    if state is not None:
        prev_hash = str(state.get("hash") or "").strip()
        try:
            prev_build = int(state.get("build", initial_build))
        except (TypeError, ValueError):
            prev_build = initial_build
        raw_prev_date = str(state.get("date") or "").strip()
        prev_date_valid = _is_valid_release_date(raw_prev_date)

        if prev_hash == current_hash and prev_build >= 0:
            build = prev_build
            release_date = raw_prev_date if prev_date_valid else latest_date
            if migrated_from_root or not prev_date_valid:
                _write_state(
                    target_state,
                    {"hash": current_hash, "build": build, "date": release_date},
                )
        else:
            build = prev_build + 1
            release_date = latest_date
            _write_state(
                target_state,
                {"hash": current_hash, "build": build, "date": release_date},
            )
    else:
        build = initial_build
        release_date = latest_date
        _write_state(
            target_state,
            {"hash": current_hash, "build": build, "date": release_date},
        )

    return AppVersion(
        version=f"{version_prefix}.{build}",
        build=build,
        date=release_date,
        code_hash=current_hash,
    )
