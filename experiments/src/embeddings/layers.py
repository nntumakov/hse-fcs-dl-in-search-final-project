from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from ..retrieval.bm25 import documents
from .encode import Encoder, MODELS, passage


def save_half(data, weights):
    encoder = Encoder(data, "e5")
    encoder.model.half().save_pretrained(weights)
    encoder.tokenizer.save_pretrained(weights)


class HalfEncoder(Encoder):
    """Читаем сохраненные веса fp16. Перед усреднением возвращаемся к fp32."""

    def __init__(self, folder: Path):
        self.name, self.device = "e5", "cuda"
        _, _, self.limit, self.dim = MODELS[self.name]
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModel.from_pretrained(folder, dtype=torch.float16).eval().cuda()
        self.model.register_forward_hook(float_output)
        self.weight_bytes = (folder / "model.safetensors").stat().st_size


def float_output(module, inputs, output):
    output.last_hidden_state = output.last_hidden_state.float()


def encode_corpus(data, folder, encoder, n, batch):
    docs = np.lib.format.open_memmap(folder / "docs.npy", "w+", dtype=np.float32, shape=(n, encoder.dim))
    stream = documents(data / "sample")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for i in range(0, n, 1024):
        texts = [passage(d) for d in islice(stream, 1024)]
        docs[i:i + len(texts)] = encoder.encode(texts, "passage", batch)
    docs.flush()
    elapsed = perf_counter() - start
    return dict(build_s=elapsed, docs_s=n / elapsed, vram_mib=torch.cuda.max_memory_allocated() / 2**20)


def layer_encoder(data: Path, layer: int) -> Encoder:
    """Оставляем блоки E5 с первого по layer включительно."""
    encoder = Encoder(data, "e5")
    blocks = encoder.model.encoder.layer
    if not 1 <= layer <= len(blocks):
        raise ValueError(f"У E5 нет слоя {layer}")
    del blocks[layer:]
    encoder.model.config.num_hidden_layers = layer
    encoder.weight_bytes = sum(p.numel() * p.element_size() for p in encoder.model.parameters())
    return encoder


def encode_layer(
    encoder: Encoder, texts: list[str], role: str, layer: int, batch_size: int = 32
) -> np.ndarray:
    """Векторы после заданного блока в порядке texts. Для замера скорости берем укороченный E5."""
    depth = len(encoder.model.encoder.layer)
    if not 1 <= layer <= depth:
        raise ValueError(f"Запрошен слой {layer}, в модели {depth} блоков")
    vectors = np.empty((len(texts), encoder.dim), dtype=np.float32)
    for start in range(0, len(texts), 1024):
        block = texts[start : start + 1024]
        if layer == depth:
            part = encoder.encode(block, role, batch_size)
        else:
            outputs, _, _ = encoder.batches(block, role, batch_size, layers=(layer,))
            part = outputs[layer]
        vectors[start : start + len(block)] = part
    return vectors


def transform_layer(
    vectors: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray | None = None,
    components: np.ndarray | None = None,
) -> np.ndarray:
    """Среднее, стандартные отклонения и строки базиса PCA берем по абзацам."""
    centered = vectors - mean
    if std is not None:
        centered /= np.where(std > 0, std, 1)
    if components is not None:
        centered -= (centered @ components.T) @ components
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("После преобразования есть вектор с нулевой или неконечной нормой")
    return (centered / norms).astype(np.float32)
