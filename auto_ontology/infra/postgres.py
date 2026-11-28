# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The default ontology database URL, built from ``POSTGRES_*`` env vars.

Used when ``ONTOLOGY_DATABASE_URL`` is not set (see
:mod:`auto_ontology.tenancy`), so a local stack can be described with the same
variables its Postgres container reads.
"""

from __future__ import annotations

import os
from urllib.parse import quote


def get_postgres_connection_string() -> str:
    """Build a Postgres URL from ``POSTGRES_*`` env vars.

    Raises ``KeyError`` when ``POSTGRES_USER`` or ``POSTGRES_PASSWORD`` is
    missing.
    """
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    user = os.environ["POSTGRES_USER"]
    password = os.environ["POSTGRES_PASSWORD"]
    db = os.environ.get("POSTGRES_DATABASE", "auto_ontology")
    return f"postgresql://{quote(user, safe='')}:{quote(password, safe='')}@{host}:{port}/{db}"
