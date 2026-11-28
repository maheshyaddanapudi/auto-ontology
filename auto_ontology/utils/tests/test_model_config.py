# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model roles resolve from the environment, with no built-in endpoints."""

from __future__ import annotations

import pytest

from auto_ontology.utils import model_config

_PREFIXES = ("DEFAULT_MODELS", "REASONING", "NON_REASONING", "EMBED", "RERANK")
_FIELDS = ("ENDPOINT", "API_KEY", "MODEL")


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for prefix in _PREFIXES:
        for field in _FIELDS:
            monkeypatch.delenv(f"{prefix}_{field}", raising=False)
    return monkeypatch


@pytest.mark.parametrize("role", ["REASONING", "NON_REASONING", "EMBED", "RERANK"])
@pytest.mark.parametrize("field", _FIELDS)
def test_nothing_is_built_in(
    clean_env: pytest.MonkeyPatch, role: str, field: str
) -> None:
    """An unconfigured role resolves to nothing, never to a hosted default."""
    assert model_config.resolve(role, field) == ""


def test_a_role_falls_back_to_the_shared_default(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", "http://llm.internal/v1")
    clean_env.setenv("DEFAULT_MODELS_MODEL", "house-model")

    assert model_config.resolve("REASONING", "ENDPOINT") == "http://llm.internal/v1"
    assert model_config.resolve("NON_REASONING", "MODEL") == "house-model"


def test_a_role_setting_wins_over_the_shared_default(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_MODEL", "house-model")
    clean_env.setenv("EMBED_MODEL", "house-embedder")

    assert model_config.resolve("EMBED", "MODEL") == "house-embedder"
    assert model_config.resolve("REASONING", "MODEL") == "house-model"


def test_configured_needs_an_endpoint_and_a_model_but_no_key(
    clean_env: pytest.MonkeyPatch,
) -> None:
    assert model_config.is_configured("EMBED") is False
    clean_env.setenv("EMBED_ENDPOINT", "http://embed.internal/v1")
    assert model_config.is_configured("EMBED") is False
    clean_env.setenv("EMBED_MODEL", "house-embedder")
    assert model_config.is_configured("EMBED") is True
