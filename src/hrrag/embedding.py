"""Embedding backend.

bge-m3 is used because it is trained for cross-lingual retrieval (a German
question must match an English passage) and because it produces dense and
sparse representations from a single model, so hybrid search needs one model
and one filtered code path rather than a vector store plus a separate keyword
index that could be filtered inconsistently.

The interface deliberately hides which library produces the vectors, so the
backend can be swapped without touching the store or the retrieval logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

MODEL_NAME = "BAAI/bge-m3"
DENSE_DIM = 1024


@dataclass(frozen=True)
class Encoded:
    """One text's representations."""

    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


def resolve_device(prefer_gpu: bool = True) -> str:
    """Pick a device, verifying the GPU can actually run a kernel.

    An RTX 50-series card reports as available under a torch build that has no
    kernel image for its architecture, and only fails at the first real
    operation. So availability is not trusted on its own: a tensor op is
    executed before returning "cuda".
    """
    if not prefer_gpu:
        return "cpu"
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        probe = torch.zeros(8, device="cuda")
        _ = (probe + 1).sum().item()
        return "cuda"
    except Exception:
        return "cpu"


class Embedder:
    """bge-m3 wrapper returning dense and sparse vectors together."""

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None, use_fp16: bool = True):
        from FlagEmbedding import BGEM3FlagModel

        self.device = device or resolve_device()
        # fp16 is a GPU-only optimisation; on CPU it is slower, not faster.
        fp16 = use_fp16 and self.device == "cuda"
        self.model_name = model_name
        self._model = BGEM3FlagModel(model_name, use_fp16=fp16, devices=self.device)

    def _encode(self, texts: list[str], batch_size: int, max_length: int) -> list[Encoded]:
        out = self._model.encode(
            texts,
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense = out["dense_vecs"]
        lexical = out["lexical_weights"]

        encoded: list[Encoded] = []
        for i in range(len(texts)):
            weights = lexical[i]
            indices = [int(k) for k in weights]
            values = [float(weights[k]) for k in weights]
            encoded.append(
                Encoded(
                    dense=[float(x) for x in dense[i]],
                    sparse_indices=indices,
                    sparse_values=values,
                )
            )
        return encoded

    def encode_documents(
        self, texts: Iterable[str], batch_size: int = 16, max_length: int = 1024
    ) -> list[Encoded]:
        return self._encode(list(texts), batch_size=batch_size, max_length=max_length)

    def encode_query(self, text: str, max_length: int = 512) -> Encoded:
        return self._encode([text], batch_size=1, max_length=max_length)[0]

    def query_terms(self, text: str, enc: Encoded) -> list[dict]:
        """The sparse half of the query, as readable words in question order.

        bge-m3 assigns a weight to each subword token it considers important.
        Subwords are merged back into whole words (keeping the strongest
        weight) so the breakdown reads as the user's own words.
        """
        tok = self._model.tokenizer
        weights = dict(zip(enc.sparse_indices, enc.sparse_values))
        ids = tok(text, add_special_tokens=False)["input_ids"]
        pieces = tok.convert_ids_to_tokens(ids)

        words: list[dict] = []
        for tid, piece in zip(ids, pieces):
            starts_word = piece.startswith("▁") or not words
            clean = piece.replace("▁", "")
            w = float(weights.get(int(tid), 0.0))
            if starts_word:
                words.append({"token": clean, "weight": w})
            else:
                words[-1]["token"] += clean
                words[-1]["weight"] = max(words[-1]["weight"], w)

        out, seen = [], set()
        for word in words:
            t = word["token"].strip().strip("?!.,;:\"'()[]")
            # Words the model gave no weight to (the, a, for) carry no signal.
            if not t or word["weight"] <= 0 or not any(ch.isalnum() for ch in t):
                continue
            key = t.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append({"token": t, "weight": round(word["weight"], 4)})
        return out

    @staticmethod
    def dense_preview(enc: Encoded, cells: int = 96) -> list[float]:
        """Downsample the 1024-d dense vector to a strip for display, scaled to [-1, 1]."""
        v = enc.dense
        step = len(v) / cells
        means = [sum(v[int(i * step): int((i + 1) * step)]) / max(1, int((i + 1) * step) - int(i * step)) for i in range(cells)]
        peak = max(abs(x) for x in means) or 1.0
        return [round(x / peak, 3) for x in means]
