from pathlib import Path


def data_dir() -> Path:
    """Находим каталог данных рядом с experiments по расположению этого модуля."""
    for folder in Path(__file__).resolve().parents:
        if (folder / "src").is_dir():
            return folder.parent / "data"
    raise FileNotFoundError("Не найден каталог src экспериментов")
