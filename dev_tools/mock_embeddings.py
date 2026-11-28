# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A local stand-in for the embedding endpoint, for development only.

Serves ``POST /v1/embeddings`` in the OpenAI format, so ingestion and search
can run on a machine with no access to the real embedding model:

    EMBED_DIMENSIONS=384 uv run python -m dev_tools.mock_embeddings   # :8089

    EMBED_ENDPOINT=http://localhost:8089/v1
    EMBED_MODEL=mock-hash-embedding

The vectors are **lexical, not semantic**: each word (and each part of a
``snake_case`` identifier) is hashed to a fixed signed position and the result
is normalised. Texts that share words land close together, which is enough to
see search return sensible neighbours; it knows nothing about meaning, so
"revenue" and "sales" are unrelated to it. Never point a real deployment here.
"""

from __future__ import annotations

import hashlib
import math
import os
import re

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

_WORD = re.compile(r"[a-z0-9]+")


def embed(text: str, dimensions: int) -> list[float]:
    """A deterministic bag-of-words vector for *text*, unit length."""
    vector = [0.0] * dimensions
    for token in _WORD.findall(text.lower().replace("_", " ")):
        digest = hashlib.md5(token.encode(), usedforsecurity=False).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        vector[0] = 1.0
        return vector
    return [value / norm for value in vector]


class EmbeddingsRequest(BaseModel):
    model: str = "mock-hash-embedding"
    input: str | list[str]

    model_config = {"extra": "allow"}


def create_app() -> FastAPI:
    app = FastAPI(title="Mock embeddings (development only)")
    dimensions = int(os.environ.get("EMBED_DIMENSIONS", "1024"))

    @app.post("/v1/embeddings")
    def embeddings(request: EmbeddingsRequest) -> dict:
        inputs = [request.input] if isinstance(request.input, str) else request.input
        return {
            "object": "list",
            "model": request.model,
            "data": [
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": embed(text, dimensions),
                }
                for i, text in enumerate(inputs)
            ],
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }

    return app


if __name__ == "__main__":
    uvicorn.run(
        create_app(),
        host=os.environ.get("MOCK_EMBEDDINGS_HOST", "127.0.0.1"),
        port=int(os.environ.get("MOCK_EMBEDDINGS_PORT", "8089")),
        log_level="warning",
    )
