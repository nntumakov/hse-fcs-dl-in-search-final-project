import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODELS = {
    "e5": (
        "intfloat/multilingual-e5-base",
        "d128750597153bb5987e10b1c3493a34e5a4502a",
        512,
        768,
    ),
    "minilm": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e04d38a7d68c60a7a95390045400a555127ab033",
        128,
        384,
    ),
}


def passage(doc: dict, title: bool = True) -> str:
    if title and doc["title"]:
        return doc["title"] + "\n" + doc["text"]
    return doc["text"]


def weights(data: Path, name: str) -> Path:
    repo, revision, _, _ = MODELS[name]
    folder = data / "embeddings/weights" / revision
    folder.mkdir(parents=True, exist_ok=True)
    model_file = "model.safetensors" if name == "e5" else "pytorch_model.bin"
    for filename in [
        model_file,
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
    ]:
        path = folder / filename
        if not path.is_file():
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}?download=true"
            with (
                urlopen(url, timeout=120) as src,
                NamedTemporaryFile(dir=folder, delete=False) as out,
            ):
                temp = Path(out.name)
                try:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                except BaseException:
                    temp.unlink(missing_ok=True)
                    raise
            temp.replace(path)
    return folder


class Encoder:
    def __init__(self, data: Path, name: str):
        self.name = name
        _, _, self.limit, self.dim = MODELS[name]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        start = perf_counter()
        folder = weights(data, name)
        self.download_s = perf_counter() - start
        start = perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = (
            AutoModel.from_pretrained(folder, dtype=torch.float32)
            .eval()
            .to(self.device)
        )
        self.sync()
        self.load_s = perf_counter() - start
        self.weight_bytes = sum(
            p.stat().st_size
            for p in folder.iterdir()
            if p.suffix in (".bin", ".safetensors")
        )

    def sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def inputs(self, texts, role):
        if self.name == "e5" and role:
            return [role + ": " + text for text in texts]
        return list(texts)

    @torch.inference_mode()
    def batches(self, texts, role, batch_size, layers=(), labels=None):
        """Внутри блока сортируем тексты по длине. Возвращаем векторы в исходном порядке."""
        tokens = self.tokenizer(
            self.inputs(texts, role), truncation=True, max_length=self.limit
        )
        lengths = np.array([len(row) for row in tokens["input_ids"]])
        order = np.argsort(lengths, kind="stable")
        outputs = {
            layer: np.empty((len(texts), self.dim), np.float32)
            for layer in layers or (-1,)
        }
        norms = np.empty(len(texts), np.float32)
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            features = [{k: column[i] for k, column in tokens.items()} for i in ids]
            batch = self.tokenizer.pad(features, padding=True, return_tensors="pt").to(
                self.device
            )
            with torch.autocast(self.device, enabled=False):
                result = self.model(**batch, output_hidden_states=bool(layers))
            mask = batch.attention_mask.unsqueeze(-1)
            for layer in outputs:
                hidden = (
                    result.hidden_states[layer] if layers else result.last_hidden_state
                )
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                norm = pooled.norm(dim=1)
                vectors = (pooled / norm[:, None]).cpu().numpy()
                raw_norms = norm.cpu().numpy()
                valid = (
                    np.isfinite(raw_norms)
                    & (raw_norms > 0)
                    & np.isfinite(vectors).all(axis=1)
                )
                if not valid.all():
                    i = ids[np.flatnonzero(~valid)[0]]
                    label = labels[i] if labels is not None else i
                    raise ValueError(
                        f"{self.name}: некорректный вектор {role} для {label}"
                    )
                outputs[layer][ids] = vectors
                norms[ids] = raw_norms
        return outputs, lengths, norms

    def encode(self, texts, role, batch_size=32, labels=None):
        return self.batches(texts, role, batch_size, labels=labels)[0][-1]
