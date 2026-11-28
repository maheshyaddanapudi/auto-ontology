# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-database connectors. PostgreSQL is the only supported source."""

from __future__ import annotations

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.connectors.postgres import PostgresDatabase
from auto_ontology.connectors.registry import (
    get_connector,
    get_connectors,
    invalidate_connectors_cache,
)

__all__ = [
    "SQLDatabase",
    "PostgresDatabase",
    "get_connector",
    "get_connectors",
    "invalidate_connectors_cache",
]
