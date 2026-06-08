from __future__ import annotations

import os
from pathlib import Path


def resolve_usa_cars_dataset_path(*, project_root: Path | None = None) -> Path:
    """Возвращает путь к CSV, не ломаясь на устаревшем USA_CARS_DATASET_PATH."""
    root = project_root or Path(__file__).resolve().parent

    candidates: list[Path] = []
    env_raw = os.environ.get("USA_CARS_DATASET_PATH", "").strip()
    if env_raw:
        candidates.append(Path(env_raw))

    candidates.extend(
        [
            root / "USA_cars_datasets.csv",
            Path.home() / "USA_cars_datasets.csv",
            Path(r"C:\Users\Huawei\USA_cars_datasets.csv"),
        ]
    )

    seen: set[str] = set()
    for p in candidates:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if p.is_file():
            return p

    tried = "\n".join(f"- {p}" for p in candidates)
    raise FileNotFoundError(
        "Не найден CSV датасет.\n"
        "Положите файл `USA_cars_datasets.csv` в папку проекта, в домашнюю папку пользователя, "
        "или задайте переменную окружения USA_CARS_DATASET_PATH на существующий файл.\n"
        f"Проверено:\n{tried}"
    )
