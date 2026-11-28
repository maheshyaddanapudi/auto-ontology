"""Tenants: who they are, where their data lives, and which one is current.

Every tenant has two Postgres locations, and each is a schema named after the
tenant code unless overridden:

* the **source** -- the business tables ingestion reads, and
* the **ontology store** -- the catalog, the semantic layer and the pgvector
  embedding tables this service writes.

Nothing is shared between tenants. A tenant's catalog rows, terms and vectors
live only in its own schema, and every query reaches them through a connection
whose ``search_path`` is pinned to that schema (see
:mod:`auto_ontology.dal.session`), so there is no tenant column to forget in a
``WHERE`` clause.

Configuration is environment-only::

    TENANTS=dacco,greenco

    # Shared defaults -- one source database, one ontology database.
    SOURCE_DATABASE_URL=postgresql://user:pw@host:5432/source
    ONTOLOGY_DATABASE_URL=postgresql://user:pw@host:5432/ontology

    # Per-tenant overrides, for a tenant with its own prebuilt database.
    TENANT_DACCO_SOURCE_DATABASE_URL=...
    TENANT_DACCO_ONTOLOGY_DATABASE_URL=...
    TENANT_DACCO_SOURCE_SCHEMA=...      # default: the tenant code
    TENANT_DACCO_ONTOLOGY_SCHEMA=...    # default: the tenant code
    TENANT_DACCO_TABLE_ALLOW_REGEX=...  # ingest only matching source tables
    TENANT_DACCO_TABLE_DENY_REGEX=...   # never ingest matching source tables

``ONTOLOGY_DATABASE_URL`` falls back to the ``POSTGRES_*`` variables.

**The current tenant is a context variable**, set with :func:`tenant_context`.
A context variable does not follow work into a ``ThreadPoolExecutor`` thread on
its own, and the pipeline fans out across several, so every pool in this
package is a :class:`TenantThreadPoolExecutor`, which carries the submitting
context into the worker. ``asyncio.to_thread`` already copies it.
"""

from __future__ import annotations

import contextvars
import os
import re
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from auto_ontology.infra.postgres import get_postgres_connection_string

__all__ = [
    "NoTenantError",
    "Tenant",
    "TenantConfigError",
    "TenantThreadPoolExecutor",
    "UnknownTenantError",
    "auto_create_enabled",
    "current_tenant",
    "current_tenant_or_none",
    "get_tenant",
    "list_tenants",
    "reload_tenants",
    "tenant_context",
]

#: Tenant codes become schema names and environment-variable infixes, so they
#: are held to the intersection of what both accept without quoting.
_CODE_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,62}$")

#: Schemas Postgres or this service reserves; a tenant must not claim one.
_RESERVED_SCHEMAS = frozenset({"public", "information_schema", "pg_catalog"})

AUTO_CREATE_ENV = "AUTO_CREATE_TENANT_SCHEMAS"


class TenantConfigError(RuntimeError):
    """The tenant configuration in the environment cannot be used."""


class UnknownTenantError(LookupError):
    """A tenant code that is not in ``TENANTS``."""


class NoTenantError(RuntimeError):
    """Tenant-scoped work was attempted outside :func:`tenant_context`."""


@dataclass(frozen=True)
class Tenant:
    """One tenant's locations. Hashable, so it can key per-tenant caches."""

    code: str
    #: Schema in the ontology database holding this tenant's catalog, semantic
    #: layer and vector tables.
    schema: str
    #: libpq URL of the ontology (pgvector) database.
    store_url: str
    #: Schema in the source database holding the tables to ingest.
    source_schema: str
    #: libpq URL of the source database.
    source_url: str
    #: Optional regexes over unqualified source table names: when
    #: ``table_allow_regex`` is set only matching tables are ingested, and a
    #: table matching ``table_deny_regex`` never is. Deny wins.
    table_allow_regex: str = ""
    table_deny_regex: str = ""

    def __repr__(self) -> str:  # URLs carry passwords; keep them out of logs.
        return (
            f"Tenant(code={self.code!r}, schema={self.schema!r}, "
            f"source_schema={self.source_schema!r})"
        )


def _flag(name: str, *, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def auto_create_enabled() -> bool:
    """Whether this service may create tenant schemas and tables.

    On by default, for local and first-run use. Turn it off
    (``AUTO_CREATE_TENANT_SCHEMAS=false``) where each tenant's database is
    provisioned ahead of time: the service then issues no DDL at all --
    no ``CREATE SCHEMA``, no ``CREATE EXTENSION``, no migration, no vector
    table -- and reports a tenant whose schema is missing or out of date as
    not ready instead of repairing it.
    """
    return _flag(AUTO_CREATE_ENV, default=True)


def normalize_code(raw: str) -> str:
    """The canonical form of a tenant code: trimmed and lower-cased.

    ``Dacco`` and ``dacco`` are one tenant. Postgres folds an unquoted
    identifier to lower case anyway, so a mixed-case schema would have to be
    quoted in every hand-written query against it.
    """
    code = raw.strip().lower()
    if not _CODE_PATTERN.match(code):
        raise TenantConfigError(
            f"Invalid tenant code {raw!r}: use a letter followed by letters, "
            "digits or underscores (at most 63 characters)."
        )
    return code


def _schema_name(value: str, *, what: str) -> str:
    schema = value.strip().lower()
    if not _CODE_PATTERN.match(schema) or schema in _RESERVED_SCHEMAS:
        raise TenantConfigError(f"Invalid {what} schema name {value!r}.")
    return schema


def _tenant_env(code: str, suffix: str) -> str:
    return os.environ.get(f"TENANT_{code.upper()}_{suffix}", "").strip()


def _location(url: str, schema: str) -> tuple[str, int, str, str]:
    """Where a URL and schema point, for telling two locations apart."""
    parsed = urlparse(url)
    return (
        (parsed.hostname or "localhost").lower(),
        parsed.port or 5432,
        parsed.path.lstrip("/"),
        schema,
    )


def _default_store_url() -> str:
    url = os.environ.get("ONTOLOGY_DATABASE_URL", "").strip()
    if url:
        return url
    try:
        return get_postgres_connection_string()
    except KeyError as exc:
        raise TenantConfigError(
            "No ontology database configured: set ONTOLOGY_DATABASE_URL, or "
            "POSTGRES_USER and POSTGRES_PASSWORD (with POSTGRES_HOST, "
            "POSTGRES_PORT and POSTGRES_DATABASE as needed)."
        ) from exc


def _build_tenant(raw_code: str) -> Tenant:
    code = normalize_code(raw_code)
    store_url = _tenant_env(code, "ONTOLOGY_DATABASE_URL") or _default_store_url()
    source_url = (
        _tenant_env(code, "SOURCE_DATABASE_URL")
        or os.environ.get("SOURCE_DATABASE_URL", "").strip()
    )
    if not source_url:
        raise TenantConfigError(
            f"No source database for tenant {code!r}: set SOURCE_DATABASE_URL "
            f"or TENANT_{code.upper()}_SOURCE_DATABASE_URL."
        )
    schema = _schema_name(_tenant_env(code, "ONTOLOGY_SCHEMA") or code, what="ontology")
    source_schema = _schema_name(
        _tenant_env(code, "SOURCE_SCHEMA") or code, what="source"
    )
    if _location(store_url, schema) == _location(source_url, source_schema):
        # One schema holding both would have ingestion catalogue the ontology's
        # own tables, and a source table named ``term`` would collide outright.
        raise TenantConfigError(
            f"Tenant {code!r}: the source and the ontology store resolve to the "
            f"same schema ({schema!r}) of the same database. Point them at "
            f"different databases, or set TENANT_{code.upper()}_ONTOLOGY_SCHEMA "
            f"(for example {code}_ontology)."
        )
    return Tenant(
        code=code,
        schema=schema,
        store_url=store_url,
        source_schema=source_schema,
        source_url=source_url,
        table_allow_regex=_tenant_env(code, "TABLE_ALLOW_REGEX"),
        table_deny_regex=_tenant_env(code, "TABLE_DENY_REGEX"),
    )


_tenants: dict[str, Tenant] | None = None


def _load() -> dict[str, Tenant]:
    global _tenants
    if _tenants is None:
        # Split on commas and newlines only: a code with a space in it is a
        # mistake to report, not two tenants.
        codes = [
            code.strip()
            for code in re.split(r"[,\n]+", os.environ.get("TENANTS", ""))
            if code.strip()
        ]
        tenants: dict[str, Tenant] = {}
        for raw in codes:
            tenant = _build_tenant(raw)
            if tenant.code in tenants:
                raise TenantConfigError(f"Tenant {tenant.code!r} is listed twice.")
            tenants[tenant.code] = tenant
        stores: dict[tuple[str, int, str, str], str] = {}
        for tenant in tenants.values():
            location = _location(tenant.store_url, tenant.schema)
            other = stores.setdefault(location, tenant.code)
            if other != tenant.code:
                raise TenantConfigError(
                    f"Tenants {other!r} and {tenant.code!r} share one ontology "
                    f"schema ({tenant.schema!r}); each needs its own."
                )
        _tenants = tenants
    return _tenants


def reload_tenants() -> None:
    """Forget the parsed configuration, so the next read re-reads the env."""
    global _tenants
    _tenants = None


def list_tenants() -> list[Tenant]:
    """Every configured tenant, in ``TENANTS`` order."""
    return list(_load().values())


def get_tenant(code: str) -> Tenant:
    """The tenant for *code* (case-insensitive)."""
    tenant = _load().get(code.strip().lower())
    if tenant is None:
        raise UnknownTenantError(f"Unknown tenant {code!r}")
    return tenant


_current: contextvars.ContextVar[Tenant | None] = contextvars.ContextVar(
    "auto_ontology_tenant", default=None
)


def current_tenant_or_none() -> Tenant | None:
    return _current.get()


def current_tenant() -> Tenant:
    """The tenant this code is running for.

    Raises rather than falling back to a default: a query that silently lands
    in *some* tenant's schema is the one failure this module exists to prevent.
    """
    tenant = _current.get()
    if tenant is None:
        raise NoTenantError(
            "No tenant is active. Run tenant-scoped work inside "
            "auto_ontology.tenancy.tenant_context(<tenant>)."
        )
    return tenant


@contextmanager
def tenant_context(tenant: Tenant | str) -> Iterator[Tenant]:
    """Make *tenant* current for the block."""
    resolved = get_tenant(tenant) if isinstance(tenant, str) else tenant
    token = _current.set(resolved)
    try:
        yield resolved
    finally:
        _current.reset(token)


class TenantThreadPoolExecutor(ThreadPoolExecutor):
    """A ``ThreadPoolExecutor`` whose tasks run for the submitter's tenant.

    A worker thread starts with an empty context, so without this the current
    tenant -- and the store connection chosen from it -- would be lost the
    moment work is fanned out. ``map`` goes through ``submit`` and is covered.

    Only the tenant is carried over, not the whole context: the store keeps
    its open transaction in a context variable too, and a worker that inherited
    it would share one connection with the thread that submitted it.
    """

    def submit(  # type: ignore[override]
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Future[Any]:
        tenant = _current.get()

        def run() -> Any:
            token = _current.set(tenant)
            try:
                return fn(*args, **kwargs)
            finally:
                _current.reset(token)

        return super().submit(run)
