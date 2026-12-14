import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


DATASETS = "https://huggingface.co/datasets/miracl"
CORPUS = f"{DATASETS}/miracl-corpus/resolve/d921ec7e349ce0d28daf30b2da9da5ee698bef0d"
QA = f"{DATASETS}/miracl/resolve/5be20db9509754dadad47689368639fcec739c00"


def download_miracl(raw_dir: Path) -> list[Path]:
    files = [(CORPUS, f"miracl-corpus-v1.0-ru/docs-{i}.jsonl.gz") for i in range(20)]
    for split in ("train", "dev", "test-a", "test-b"):
        files.append((QA, f"miracl-v1.0-ru/topics/topics.miracl-v1.0-ru-{split}.tsv"))
    for split in ("train", "dev"):
        files.append((QA, f"miracl-v1.0-ru/qrels/qrels.miracl-v1.0-ru-{split}.tsv"))

    raw_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=raw_dir) as tmp:
        for source, name in files:
            part = Path(tmp) / name
            part.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(f"{source}/{name}?download=true", timeout=90) as response, part.open("wb") as file:
                shutil.copyfileobj(response, file, length=1024 * 1024)
                length = response.headers.get("Content-Length")
                if length is not None and file.tell() != int(length):
                    raise OSError(f"Файл {name} загружен не полностью")
        for _, name in files:
            path = raw_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / name).replace(path)
    return [raw_dir / name for _, name in files]
