# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The current tenant's source connector.

Every tenant has exactly one source: a Postgres database, read through one
schema (see :mod:`auto_ontology.tenancy`). The connector is built on first use
and cached per tenant, because it owns a connection pool.
"""

from __future__ import annotations

import logging
import threading
from urllib.parse import urlparse

from auto_ontology.catalog.table_filter import ALLOW_KEY, DENY_KEY, from_connection
from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.connectors.postgres import PostgresDatabase
from auto_ontology.tenancy import Tenant, current_tenant

logger = logging.getLogger(__name__)

_SCHEMES = frozenset({"postgres", "postgresql"})

_connectors: dict[Tenant, PostgresDatabase] = {}
_lock = threading.Lock()


def _redact(connection_string: str) -> str:
    """Mask the password in a connection string before logging it."""
    parsed = urlparse(connection_string)
    if not parsed.password:
        return connection_string
    return connection_string.replace(parsed.password, "***", 1)


def create_connector(
    connection_string: str, schemas: list[str] | None = None
) -> PostgresDatabase:
    """Open a Postgres connector, limited to *schemas* when given."""
    scheme = urlparse(connection_string).scheme.split("+", 1)[0].lower()
    if scheme not in _SCHEMES:
        raise ValueError(
            f"Unsupported source database type {scheme!r}: only PostgreSQL "
            "sources are supported."
        )
    try:
        return PostgresDatabase(connection_string, schemas=schemas)
    except Exception:
        logger.exception(
            "Failed to initialize connector for connection string: %s",
            _redact(connection_string),
        )
        raise


def get_connector(tenant: Tenant | None = None) -> PostgresDatabase:
    """The source connector of *tenant* (default: the current tenant)."""
    tenant = tenant or current_tenant()
    with _lock:
        connector = _connectors.get(tenant)
        if connector is None:
            connector = create_connector(
                tenant.source_url, schemas=[tenant.source_schema]
            )
            table_filter = from_connection(
                {
                    ALLOW_KEY: tenant.table_allow_regex,
                    DENY_KEY: tenant.table_deny_regex,
                }
            )
            if table_filter.active:
                connector.table_filter = table_filter
            _connectors[tenant] = connector
        return connector


def get_connectors() -> list[SQLDatabase]:
    """The current tenant's connectors -- always a list of one.

    Kept as a list because callers resolve a connector by ``database_name``
    from it; a tenant with an unreachable source yields an empty list rather
    than raising, which those callers already treat as "no live connection".
    """
    try:
        return [get_connector()]
    except Exception:
        logger.warning(
            "Source database of tenant %s is unreachable", current_tenant().code
        )
        return []


def invalidate_connectors_cache(tenant: Tenant | None = None) -> None:
    """Close and forget cached connectors -- *tenant*'s, or every tenant's."""
    with _lock:
        if tenant is None:
            dropped = list(_connectors.values())
            _connectors.clear()
        else:
            connector = _connectors.pop(tenant, None)
            dropped = [connector] if connector is not None else []
    for connector in dropped:
        try:
            connector.close()
        except Exception:
            logger.exception("Failed to close connector during cache invalidation")
