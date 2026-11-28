# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Alembic environment: one migration history per tenant schema.

Every tenant's ontology schema carries the same tables and its own
``alembic_version`` row, so tenants are migrated -- and can be provisioned --
independently. One run migrates:

* the tenant passed by :mod:`auto_ontology.bootstrap` (``config.attributes``),
* or the one named on the command line (``alembic -x tenant=dacco upgrade head``),
* or, with neither, every tenant in ``TENANTS`` in turn.

The tables are unqualified in the metadata and are placed by ``search_path``,
which is pinned to the tenant's schema for the run -- the same mechanism the
application's own connections use (see ``auto_ontology/dal/session.py``).

**Autogenerate never proposes dropping a table it does not know.** A tenant
schema also holds the pgvector tables, which are not in this metadata; to a
plain diff they look like tables someone deleted from the model. The
``include_object`` filter below excludes every reflected object that the
metadata does not declare.
"""

from __future__ import annotations

import logging
from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool, text

from auto_ontology.dal.schema import METADATA
from auto_ontology.dal.session import search_path, sqlalchemy_url
from auto_ontology.env import load_env
from auto_ontology.tenancy import Tenant, get_tenant, list_tenants

load_env()

config = context.config

#: Set when a caller inside the application drives the migration. Logging is
#: then the application's to configure: ``fileConfig`` would replace its
#: handlers and silence every logger created before this point.
_programmatic_tenant: Tenant | None = config.attributes.get("tenant")

if config.config_file_name is not None and _programmatic_tenant is None:
    fileConfig(config.config_file_name)

logger = logging.getLogger("alembic.env")

target_metadata = METADATA


def _tenants() -> list[Tenant]:
    if _programmatic_tenant is not None:
        return [_programmatic_tenant]
    requested = context.get_x_argument(as_dictionary=True).get("tenant")
    if requested:
        return [get_tenant(requested)]
    tenants = list_tenants()
    if not tenants:
        raise RuntimeError(
            "No tenant to migrate: set TENANTS, or pass -x tenant=<code>."
        )
    return tenants


def include_object(obj, name, type_, reflected, compare_to) -> bool:
    """Keep autogenerate to the tables this metadata declares.

    A reflected table with no counterpart in the metadata is somebody else's
    -- in practice a pgvector table -- and must never be proposed for a drop.
    """
    if type_ == "table" and reflected and compare_to is None:
        return False
    return True


def _configure(tenant: Tenant, **kwargs) -> None:
    context.configure(
        target_metadata=target_metadata,
        include_object=include_object,
        version_table="alembic_version",
        version_table_schema=tenant.schema,
        compare_type=True,
        compare_server_default=True,
        **kwargs,
    )


def run_migrations_offline() -> None:
    """Emit the DDL for each tenant instead of running it (``--sql``)."""
    for tenant in _tenants():
        _configure(
            tenant,
            url=sqlalchemy_url(tenant),
            literal_binds=True,
            dialect_opts={"paramstyle": "named"},
        )
        with context.begin_transaction():
            context.execute(f"SET search_path TO {search_path(tenant)}")
            context.run_migrations()


def run_migrations_online() -> None:
    for tenant in _tenants():
        engine = create_engine(
            sqlalchemy_url(tenant),
            poolclass=pool.NullPool,
            connect_args={"options": f"-c search_path={search_path(tenant)}"},
        )
        with engine.connect() as connection:
            current = connection.execute(text("SELECT current_schema()")).scalar()
            if current != tenant.schema:
                # `current_schema()` is the first schema on the path that
                # exists. Anything else means the tenant's schema is missing,
                # and migrating would create its tables in the extension schema.
                raise RuntimeError(
                    f"Schema {tenant.schema!r} does not exist in the ontology "
                    f"database of tenant {tenant.code!r}. Create it first "
                    "(python -m auto_ontology.bootstrap)."
                )
            connection.commit()
            logger.info("Migrating tenant %s (schema %s)", tenant.code, tenant.schema)
            _configure(tenant, connection=connection)
            with context.begin_transaction():
                context.run_migrations()
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
