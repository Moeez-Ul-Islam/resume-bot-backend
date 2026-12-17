"""Embedding interface.

Production local: sentence-transformers all-MiniLM-L6-v2 (384 dims).
Deploy: fastembed ONNX export of the same model (384 dims, no torch).
Dev/test fallback: deterministic hashing embedder. It is NOT semantic
quality and is clearly labelled dev-only wherever it is reported.
"""
import hashlib
import math
import os
import re

DIM = 384
_TOKEN = re.compile(r"[a-z0-9+#.]+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "who", "where",
    "when", "how", "does", "did", "do", "in", "on", "of", "to", "for",
    "and", "or", "with", "about", "tell", "me", "his", "her", "their",
    "he", "she", "they", "it", "this", "that", "please",
}


def _stem(token: str) -> str:
    # Light stemming so scoring/score and sources/source match in
    # keyword search. Not a full Porter stemmer.
    for suffix in ("ing", "edly", "ed", "es", "s", "e"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def raw_tokens(text: str) -> list[str]:
    tokens = (t.strip(".") for t in _TOKEN.findall(text.lower()))
    return [t for t in tokens if t and t not in STOPWORDS]


def tokenize(text: str) -> list[str]:
    tokens = (t.strip(".") for t in _TOKEN.findall(text.lower()))
    return [_stem(t) for t in tokens if t and t not in STOPWORDS]


class HashingEmbedder:
    """Deterministic dev-only embedder for tests and local runs."""

    name = "hashing_dev_only"
    dim = DIM

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * DIM
            for token in tokenize(text):
                digest = hashlib.md5(token.encode()).digest()
                idx = int.from_bytes(digest[:4], "little") % DIM
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class SentenceTransformerEmbedder:
    name = "sentence-transformers/all-MiniLM-L6-v2"
    dim = DIM

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]


class LazySentenceTransformerEmbedder:
    """Loads the real model on first embed, not at app import.

    Measured 2026-12-17: eager loading added about 20 seconds to
    every process start, including tests. Health still reports the
    real model name because selection is based on the package being
    installed; a load failure raises instead of silently falling back.
    """

    name = SentenceTransformerEmbedder.name
    dim = DIM

    def __init__(self):
        self._inner = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._inner is None:
            self._inner = SentenceTransformerEmbedder()
        return self._inner.embed(texts)


class FastEmbedEmbedder:
    """ONNX MiniLM via fastembed. Deploy embedder for Vercel Hobby:
    same model family and 384 dims, no PyTorch in the bundle.
    Model files download to cache_dir on first embed; on Vercel the
    filesystem is read-only except /tmp, so default cache is /tmp.
    """

    name = "fastembed-onnx/sentence-transformers/all-MiniLM-L6-v2"
    dim = DIM

    def __init__(self, cache_dir: str | None = None):
        from fastembed import TextEmbedding

        cache_dir = (cache_dir or os.getenv("FASTEMBED_CACHE_PATH")
                     or "/tmp/fastembed_cache")
        # Bundled model first: Vercel functions cannot reliably
        # download the model on cold start (verified 2026-12-17,
        # "Could not load model from any source").
        from pathlib import Path
        bundled = Path(__file__).resolve().parent.parent / "models" / "minilm-onnx"
        if (bundled / "model.onnx").exists():
            self._model = TextEmbedding(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                cache_dir=cache_dir,
                specific_model_path=str(bundled))
        else:
            self._model = TextEmbedding(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                cache_dir=cache_dir)

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for vector in self._model.embed(texts):
            values = [float(v) for v in vector]
            norm = math.sqrt(sum(v * v for v in values)) or 1.0
            out.append([v / norm for v in values])
        return out


class LazyFastEmbedEmbedder:
    name = FastEmbedEmbedder.name
    dim = DIM

    def __init__(self):
        self._inner = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._inner is None:
            self._inner = FastEmbedEmbedder()
        return self._inner.embed(texts)


def make_embedder(backend: str):
    if backend == "hash":
        return HashingEmbedder()
    if backend == "sentence":
        return LazySentenceTransformerEmbedder()
    if backend == "fastembed":
        return LazyFastEmbedEmbedder()
    # auto: real model when installed, labelled hashing fallback otherwise.
    import importlib.util

    if importlib.util.find_spec("sentence_transformers") is not None:
        return LazySentenceTransformerEmbedder()
    return HashingEmbedder()
