# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test-wide tenant setup.

Every store access needs a current tenant, so the whole suite runs as one
dedicated tenant, ``pytest_tenant``, whose ontology lives in a schema of that
name in the ``POSTGRES_*`` database.

* With ``POSTGRES_USER`` set, the schema is dropped and provisioned once per
  session, so store-backed tests run against the real, migrated schema.
* Without it nothing is created; store-backed tests skip themselves (they
  check ``POSTGRES_USER``) and pure unit tests still find a tenant to run as.

Runs at import time, before any test module is collected: several modules read
their configuration when first imported.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from urllib.parse import quote

import pytest

TEST_TENANT = "pytest_tenant"
#: Database the suite's source-side fixtures live in (see the ``source_url``
#: fixture). Created on demand.
TEST_SOURCE_DATABASE = "auto_ontology_test_source"

HAVE_POSTGRES = bool(os.environ.get("POSTGRES_USER"))


def _server_url(database: str) -> str:
    user = quote(os.environ.get("POSTGRES_USER", "postgres"), safe="")
    password = quote(os.environ.get("POSTGRES_PASSWORD", ""), safe="")
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"


STORE_URL = _server_url(os.environ.get("POSTGRES_DATABASE", "auto_ontology"))
SOURCE_URL = _server_url(TEST_SOURCE_DATABASE)

# Pin the tenant configuration for the session, whatever the caller's shell or
# .env carries: the suite must never run against a real tenant's schema.
for _name in list(os.environ):
    if _name.startswith("TENANT_"):
        del os.environ[_name]
os.environ["TENANTS"] = TEST_TENANT
os.environ["ONTOLOGY_DATABASE_URL"] = STORE_URL
os.environ["SOURCE_DATABASE_URL"] = SOURCE_URL
os.environ["AUTO_CREATE_TENANT_SCHEMAS"] = "true"
os.environ.setdefault("EMBED_DIMENSIONS", "64")

# The whole session runs as the test tenant. Set here, at import, rather than
# in a fixture: test modules bring their own module- and session-scoped
# fixtures that touch the store, and those run before any function-scoped
# fixture could make a tenant current.
from auto_ontology import tenancy  # noqa: E402

tenancy.reload_tenants()
tenancy._current.set(tenancy.get_tenant(TEST_TENANT))


@pytest.fixture(scope="session", autouse=True)
def _provision_test_tenant() -> Iterator[None]:
    """Build the test tenant's schema from scratch, once."""
    if not HAVE_POSTGRES:
        yield
        return
    import psycopg
    from psycopg import sql

    from auto_ontology.bootstrap import provision_tenant
    from auto_ontology.tenancy import get_tenant

    with psycopg.connect(_server_url("postgres"), autocommit=True) as conn:
        for database in (
            os.environ.get("POSTGRES_DATABASE", "auto_ontology"),
            TEST_SOURCE_DATABASE,
        ):
            exists = conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (database,)
            ).fetchone()
            if not exists:
                conn.execute(
                    sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database))
                )
    with psycopg.connect(STORE_URL, autocommit=True) as conn:
        conn.execute(
            sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                sql.Identifier(TEST_TENANT)
            )
        )
    provision_tenant(get_tenant(TEST_TENANT))
    yield
    from auto_ontology.dal import close_store

    close_store()
