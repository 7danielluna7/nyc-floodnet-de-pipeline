"""Pluggable dense embedding providers for FloodNet hybrid RAG."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from typing import Protocol, runtime_checkable

from ai.config import DEFAULT_EMBEDDING_DIMENSION, DEFAULT_EMBEDDING_PROVIDER, get_embedding_dimension

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_OPENAI_PROVIDERS = frozenset({"openai", "openai-compatible", "openai_compatible"})
_LOCAL_PROVIDERS = frozenset({"local", "hash", "local-hash", "local_hash"})


@runtime_checkable
class Embedder(Protocol):
    """Dense text embedder used by corpus build and hybrid search."""

    dimension: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one dense vector per input string."""


def l2_normalize(values: list[float]) -> list[float]:
    """Return a unit-length copy of ``values``. Zero vectors stay zero."""
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        return [0.0 for _ in values]
    return [value / norm for value in values]


def _signed_hash(feature: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    index = int.from_bytes(digest[:4], "little") % dimension
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return index, sign


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LocalHashEmbedder:
    """Deterministic signed feature-hashing embedder with no model downloads.

    Mixes character n-grams and word n-grams into a fixed-width vector, then
    L2-normalizes so cosine distance is well-defined for pgvector HNSW search.
    """

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIMENSION) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        normalized = (text or "").strip().lower()
        features: list[str] = []
        padded = f"#{normalized}#"
        for ngram_size in (3, 4, 5):
            limit = len(padded) - ngram_size + 1
            for start in range(max(limit, 0)):
                features.append(f"c{ngram_size}:{padded[start:start + ngram_size]}")
        tokens = _tokenize(normalized)
        features.extend(f"w1:{token}" for token in tokens)
        features.extend(
            f"w2:{left}_{right}" for left, right in zip(tokens, tokens[1:])
        )
        if not features:
            features.append("empty")
        for feature in features:
            index, sign = _signed_hash(feature, self.dimension)
            vector[index] += sign
        return l2_normalize(vector)


class OpenAICompatibleEmbedder:
    """OpenAI-compatible embeddings client using stdlib urllib only."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "text-embedding-3-small",
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        timeout_seconds: float = 30.0,
        send_dimensions: bool = True,
    ) -> None:
        if not api_key:
            raise ValueError("OpenAI-compatible embeddings require EMBEDDING_API_KEY or OPENAI_API_KEY")
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimension = dimension
        self.timeout_seconds = timeout_seconds
        self.send_dimensions = send_dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict[str, object] = {"model": self.model, "input": texts}
        if self.send_dimensions:
            payload["dimensions"] = self.dimension
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"embedding API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"embedding API request failed: {exc}") from exc

        rows = body.get("data")
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise RuntimeError("embedding API returned an unexpected payload shape")
        ordered = sorted(rows, key=lambda row: int(row.get("index", 0)))
        vectors: list[list[float]] = []
        for row in ordered:
            embedding = row.get("embedding")
            if not isinstance(embedding, list) or len(embedding) != self.dimension:
                raise RuntimeError(
                    f"embedding API returned dimension {0 if not isinstance(embedding, list) else len(embedding)}; "
                    f"expected {self.dimension}"
                )
            vectors.append(l2_normalize([float(value) for value in embedding]))
        return vectors


def get_embedder(
    provider: str | None = None,
    *,
    dimension: int | None = None,
    environ: dict[str, str] | None = None,
) -> Embedder:
    """Select the local hash embedder by default, or OpenAI-compatible when configured."""
    env = environ if environ is not None else os.environ
    dim = get_embedding_dimension(env) if dimension is None else dimension
    chosen = (provider or env.get("EMBEDDING_PROVIDER") or DEFAULT_EMBEDDING_PROVIDER).strip().lower()
    if chosen in _LOCAL_PROVIDERS:
        return LocalHashEmbedder(dimension=dim)
    if chosen in _OPENAI_PROVIDERS:
        api_key = (env.get("EMBEDDING_API_KEY") or env.get("OPENAI_API_KEY") or "").strip()
        base_url = (env.get("EMBEDDING_BASE_URL") or "https://api.openai.com/v1").strip()
        model = (env.get("EMBEDDING_MODEL") or "text-embedding-3-small").strip()
        send_dimensions = env.get("EMBEDDING_SEND_DIMENSIONS", "true").strip().lower() not in {
            "0",
            "false",
            "no",
        }
        return OpenAICompatibleEmbedder(
            api_key=api_key,
            base_url=base_url,
            model=model,
            dimension=dim,
            send_dimensions=send_dimensions,
        )
    raise ValueError(
        f"unknown embedding provider {chosen!r}; expected 'local' or 'openai'"
    )


def format_vector_literal(values: list[float]) -> str:
    """Format a dense vector as a pgvector literal."""
    return "[" + ",".join(f"{value:.8f}" for value in values) + "]"
