# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provision a tenant's ontology schema -- or verify one provisioned elsewhere.

Everything this service ever creates in a database is created here:

1. the tenant's schema,
2. the ``vector`` and ``pg_trgm`` extensions,
3. the catalog and semantic tables (the Alembic migrations), and
4. the two pgvector tables.

All four are skipped when ``AUTO_CREATE_TENANT_SCHEMAS=false``. That is the
setting for an estate where every tenant's database is built ahead of time:
:func:`ensure_tenant` then only *checks*, and reports what is missing without
touching anything. ``--print-ddl`` prints the exact statements, so the database
can be built by whoever owns it.

Usage::

    uv run python -m auto_ontology.bootstrap              # every tenant
    uv run python -m auto_ontology.bootstrap --tenant dacco
    uv run python -m auto_ontology.bootstrap --check      # verify only
    uv run python -m auto_ontology.bootstrap --print-ddl  # emit SQL, run nothing
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import psycopg
from psycopg import sql

from auto_ontology.dal.schema_version import schema_state
from auto_ontology.dal.session import EXTENSION_SCHEMA
from auto_ontology.tenancy import (
    AUTO_CREATE_ENV,
    Tenant,
    auto_create_enabled,
    get_tenant,
    list_tenants,
    tenant_context,
)
from auto_ontology.vdb import VDB_COLLECTIONS
from auto_ontology.vdb.postgres import embedding_dimensions, vector_table_ddl

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: Extensions the store needs: ``vector`` for the embedding tables, ``pg_trgm``
#: for the name-search indexes on the catalog and semantic tables.
EXTENSIONS: tuple[str, ...] = ("vector", "pg_trgm")


class ProvisioningDisabledError(RuntimeError):
    """Creation was requested while ``AUTO_CREATE_TENANT_SCHEMAS`` is off."""


@dataclass
class TenantReadiness:
    """Whether a tenant's store can be used, and what is wrong if not."""

    tenant: str
    schema: str
    problems: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict[str, object]:
        return {
            "tenant": self.tenant,
            "schema": self.schema,
            "ready": self.ready,
            "problems": list(self.problems),
        }


def _prelude_statements(tenant: Tenant) -> list[str]:
    """Schema and extensions -- everything the migrations assume exists."""
    statements = [
        sql.SQL("CREATE SCHEMA IF NOT EXISTS {}")
        .format(sql.Identifier(tenant.schema))
        .as_string()
    ]
    for extension in EXTENSIONS:
        statements.append(
            sql.SQL("CREATE EXTENSION IF NOT EXISTS {} WITH SCHEMA {}")
            .format(sql.Identifier(extension), sql.Identifier(EXTENSION_SCHEMA))
            .as_string()
        )
    return statements


def _vector_statements(tenant: Tenant) -> list[str]:
    dimensions = embedding_dimensions()
    return [
        statement
        for collection in VDB_COLLECTIONS
        for statement in vector_table_ddl(tenant.schema, collection, dimensions)
    ]


def _alembic_config(tenant: Tenant, output_buffer: io.TextIOBase | None = None):
    """An Alembic config for *tenant*; *output_buffer* receives ``--sql`` output."""
    from alembic.config import Config

    config = Config(str(_REPO_ROOT / "alembic.ini"), output_buffer=output_buffer)
    config.set_main_option("script_location", str(_REPO_ROOT / "alembic"))
    config.attributes["tenant"] = tenant
    return config


def provision_tenant(tenant: Tenant) -> None:
    """Create whatever *tenant*'s store is missing. Idempotent.

    Raises :class:`ProvisioningDisabledError` when creation is switched off, so
    no caller can provision by accident in an estate that forbids it.
    """
    if not auto_create_enabled():
        raise ProvisioningDisabledError(
            f"{AUTO_CREATE_ENV} is off: not creating anything for tenant "
            f"{tenant.code!r}. Provision its database with the output of "
            "`python -m auto_ontology.bootstrap --print-ddl`."
        )
    from alembic import command

    logger.info(
        "Provisioning tenant %s (ontology schema %s)", tenant.code, tenant.schema
    )
    with psycopg.connect(tenant.store_url, connect_timeout=10) as conn:
        for statement in _prelude_statements(tenant):
            conn.execute(statement)
        conn.commit()
    command.upgrade(_alembic_config(tenant), "head")
    with psycopg.connect(tenant.store_url, connect_timeout=10) as conn:
        for statement in _vector_statements(tenant):
            conn.execute(statement)
        conn.commit()


def tenant_ddl(tenant: Tenant) -> str:
    """The SQL that provisions *tenant*'s store, without connecting anywhere."""
    from alembic import command

    migrations = io.StringIO()
    command.upgrade(_alembic_config(tenant, migrations), "head", sql=True)
    parts = [
        f"-- Auto Ontology store for tenant {tenant.code} (schema {tenant.schema})",
        "-- 1. Schema and extensions",
        *(f"{statement};" for statement in _prelude_statements(tenant)),
        "",
        "-- 2. Catalog and semantic tables",
        migrations.getvalue().strip(),
        "",
        f"-- 3. Vector tables ({embedding_dimensions()} dimensions, from "
        "EMBED_DIMENSIONS)",
        *(f"{statement};" for statement in _vector_statements(tenant)),
        "",
    ]
    return "\n".join(parts)


def _missing_vector_tables(tenant: Tenant) -> list[str]:
    with psycopg.connect(tenant.store_url, connect_timeout=5) as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = %s AND table_name = ANY(%s)",
            (tenant.schema, list(VDB_COLLECTIONS)),
        ).fetchall()
    present = {row[0] for row in rows}
    return [name for name in VDB_COLLECTIONS if name not in present]


def check_tenant(tenant: Tenant) -> TenantReadiness:
    """Report whether *tenant*'s store is usable. Never raises, never writes."""
    readiness = TenantReadiness(tenant=tenant.code, schema=tenant.schema)
    with tenant_context(tenant):
        state = schema_state()
    if not state.current:
        readiness.problems.append(state.detail)
    if state.unreachable is None:
        try:
            missing = _missing_vector_tables(tenant)
        except Exception as exc:
            readiness.problems.append(f"could not inspect vector tables: {exc}"[:200])
        else:
            if missing:
                readiness.problems.append(
                    "missing vector table(s): "
                    + ", ".join(f"{tenant.schema}.{name}" for name in missing)
                )
    return readiness


def ensure_tenant(tenant: Tenant) -> TenantReadiness:
    """Bring *tenant*'s store up if creation is allowed, then report on it."""
    if auto_create_enabled():
        try:
            provision_tenant(tenant)
        except Exception:
            logger.exception("Provisioning tenant %s failed", tenant.code)
    readiness = check_tenant(tenant)
    if readiness.ready:
        logger.info("Tenant %s is ready (schema %s)", tenant.code, tenant.schema)
    else:
        logger.error(
            "Tenant %s is NOT ready (schema %s): %s",
            tenant.code,
            tenant.schema,
            "; ".join(readiness.problems),
        )
    return readiness


def main(argv: list[str] | None = None) -> int:
    from auto_ontology.env import load_env

    load_env()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--tenant",
        action="append",
        help="Tenant code; repeatable. Default: every tenant in TENANTS.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Verify only; create nothing."
    )
    mode.add_argument(
        "--print-ddl",
        action="store_true",
        help="Print the provisioning SQL instead of running it.",
    )
    args = parser.parse_args(argv)

    tenants = (
        [get_tenant(code) for code in args.tenant] if args.tenant else list_tenants()
    )
    if not tenants:
        parser.error("no tenants configured: set TENANTS or pass --tenant")

    if args.print_ddl:
        logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
        for tenant in tenants:
            print(tenant_ddl(tenant))
        return 0

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if not args.check and not auto_create_enabled():
        logger.warning(
            "%s is off: verifying only. Use --print-ddl for the SQL to run.",
            AUTO_CREATE_ENV,
        )
    results = [
        check_tenant(tenant) if args.check else ensure_tenant(tenant)
        for tenant in tenants
    ]
    for result in results:
        status = "ready" if result.ready else "NOT READY: " + "; ".join(result.problems)
        print(f"{result.tenant} (schema {result.schema}): {status}")
    return 0 if all(result.ready for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
