# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared resolution of model-endpoint env var triplets.

Every model role (``REASONING``, ``NON_REASONING``, ``EMBED``, ``RERANK``)
exposes three fields -- ``ENDPOINT`` (URL), ``API_KEY`` and ``MODEL`` -- as
``<ROLE>_<FIELD>`` env vars. Any field left unset falls back to the matching
``DEFAULT_MODELS_<FIELD>``, so one ``DEFAULT_MODELS_*`` triplet can supply the
shared endpoint and key for all of them.

There are no built-in endpoints or model names: this service talks to whatever
OpenAI-compatible endpoints the deployment hosts, and a role that is not
configured resolves to an empty string. ``API_KEY`` may be empty for an
endpoint that needs none.
"""

from __future__ import annotations

import os


def resolve(prefix: str, field: str) -> str:
    """Resolve one triplet field.

    Order of precedence: the ``<prefix>_<field>`` env var, then the shared
    ``DEFAULT_MODELS_<field>``, then the empty string.
    """
    return (
        os.environ.get(f"{prefix}_{field}", "").strip()
        or os.environ.get(f"DEFAULT_MODELS_{field}", "").strip()
    )


def is_configured(prefix: str) -> bool:
    """Whether *prefix* has both an endpoint and a model to call."""
    return bool(resolve(prefix, "ENDPOINT") and resolve(prefix, "MODEL"))
