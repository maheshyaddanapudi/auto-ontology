# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection and transaction scope for the Postgres DAL.

Two entry points, used by every read and write in the DAL:

* :func:`store` returns the active transaction if there is one, otherwise a
  handle that runs each statement in its own autocommitted transaction — the
  same split the DAL relies on for single-statement writes.
* :func:`write_transaction` makes every statement in the block one unit of
  work. Nesting reuses the outermost scope, so a routine that calls another
  transactional routine still commits once.

**Pooling.** The DAL is called from two places with different concurrency
shapes: FastAPI request handlers and the pipeline's ``ThreadPoolExecutor``
threads (``write_to_graph`` fans out). SQLAlchemy's ``QueuePool`` is
thread-safe, and the ``ContextVar`` holding the active transaction is
per-thread and per-task, so two threads inside ``write_transaction`` get
genuinely separate transactions rather than trampling one connection.

**Tenancy.** There is one engine per tenant store, chosen from
:func:`auto_ontology.tenancy.current_tenant`, and every connection it opens has
``search_path`` pinned to that tenant's schema. Nothing in the DAL names a
schema or filters by tenant; isolation is a property of the connection.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from sqlalchemy import Connection, create_engine, text
from sqlalchemy.engine import Engine

from auto_ontology.tenancy import Tenant, current_tenant

logger = logging.getLogger(__name__)

# psycopg / libpq reject a statement with more than 65535 bind parameters.
# Callers that expand an ``IN`` list of catalog ids stay at this size, well
# under the cap and in the same range illumex used for the equivalent Neo4j
# writes. Read at call time so tests can shrink it without rewriting queries.
IN_QUERY_BATCH = 1000

# Auto Ontology's tables are unqualified and resolve through `search_path`,
# which `get_engine` pins to the current tenant's schema on every connection.
# There is deliberately no schema on the table metadata: naming one is what
# produced permanent autogenerate drift, and an unqualified name is what lets
# one set of table definitions serve every tenant. The pin is an assertion
# about the connection rather than a name the model reads.

#: Schema the ``vector`` and ``pg_trgm`` extensions are installed in. It trails
#: the tenant schema on ``search_path`` so their types and operators resolve;
#: no tenant table is ever created there.
EXTENSION_SCHEMA = os.environ.get("PG_EXTENSION_SCHEMA", "public").strip() or "public"

_engines: dict[tuple[str, str], Engine] = {}
_engines_lock = threading.Lock()
_active: ContextVar[StoreConn | None] = ContextVar("_active_pg_conn", default=None)


def _psycopg_url(url: str) -> str:
    """Pin a bare ``postgresql://`` URL to the psycopg 3 driver.

    SQLAlchemy resolves the bare scheme to **psycopg2**, a package this repo
    does not install.
    """
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    return url


def sqlalchemy_url(tenant: Tenant | None = None) -> str:
    """The SQLAlchemy URL of *tenant*'s ontology database (default: current)."""
    return _psycopg_url((tenant or current_tenant()).store_url)


def search_path(tenant: Tenant | None = None) -> str:
    """The ``search_path`` every store connection for *tenant* runs with."""
    schema = (tenant or current_tenant()).schema
    if schema == EXTENSION_SCHEMA:
        return schema
    return f"{schema},{EXTENSION_SCHEMA}"


def get_engine(tenant: Tenant | None = None) -> Engine:
    """The pooled engine for *tenant*'s store (default: the current tenant).

    One engine per (database, schema). Each connection it opens is pinned to
    the tenant's schema through ``search_path``, so an unqualified table name
    can only ever resolve inside that tenant -- raw SQL included.
    """
    tenant = tenant or current_tenant()
    key = (tenant.store_url, tenant.schema)
    engine = _engines.get(key)
    if engine is not None:
        return engine
    with _engines_lock:
        engine = _engines.get(key)
        if engine is None:
            engine = _engines[key] = create_engine(
                sqlalchemy_url(tenant),
                pool_size=int(os.environ.get("AUTO_ONTOLOGY_PG_POOL_SIZE", "5")),
                max_overflow=int(os.environ.get("AUTO_ONTOLOGY_PG_MAX_OVERFLOW", "5")),
                # Recycle below any middlebox idle timeout, and check liveness
                # before handing a connection out. Without pre_ping, a
                # connection killed server-side surfaces as a failed query on
                # an unrelated request rather than as a reconnect.
                pool_recycle=1800,
                pool_pre_ping=True,
                # A TCP connect must not hang forever: a blackholed database
                # drops packets with no RST, so without a timeout every request
                # that touches Postgres waits indefinitely and holds its worker.
                #
                # `search_path` is pinned here, per connection, and not
                # inherited from the role or the database. Every table in the
                # metadata is unqualified, so it is the only thing deciding
                # which tenant a query lands in.
                connect_args={
                    "connect_timeout": 3,
                    "options": f"-c search_path={search_path(tenant)}",
                },
                future=True,
            )
    return engine


def dispose_engine() -> None:
    """Close every pooled connection of every tenant. Idempotent.

    Called from ``auto_ontology.dal.close_store()`` on shutdown, and before
    handing a process to a child, since pooled sockets must not be shared
    across a fork.
    """
    with _engines_lock:
        engines = list(_engines.values())
        _engines.clear()
    for engine in engines:
        try:
            engine.dispose()
        except Exception:
            logger.warning("dispose_engine: engine failed to dispose", exc_info=True)


def _rows(result: Any) -> list[dict[str, Any]]:
    """Normalise a result to ``list[dict]``."""
    if result.returns_rows:
        return [dict(row) for row in result.mappings()]
    return []


class StoreConn:
    """A thin handle over a SQLAlchemy connection.

    The ``query_read`` / ``query_write`` split is naming only: it documents
    intent at the call site, and Postgres needs no routing hint.
    """

    def __init__(
        self, connection: Connection | None = None, tenant: Tenant | None = None
    ) -> None:
        self._connection = connection
        #: The tenant an open transaction belongs to; ``None`` when autocommit.
        self.tenant = tenant

    def query(
        self, statement: Any, parameters: dict[str, Any] | None = None, **_: Any
    ) -> list[dict[str, Any]]:
        compiled = text(statement) if isinstance(statement, str) else statement
        if self._connection is not None:
            return _rows(self._connection.execute(compiled, parameters or {}))
        # No open transaction: one autocommitted statement, connection returned
        # to the pool immediately. This is why a multi-statement write that
        # must be all-or-nothing has to go through write_transaction().
        with (
            get_engine()
            .connect()
            .execution_options(isolation_level="AUTOCOMMIT") as connection
        ):
            return _rows(connection.execute(compiled, parameters or {}))

    def query_read(
        self, statement: Any, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return self.query(statement, parameters)

    def query_write(
        self, statement: Any, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return self.query(statement, parameters)


def store() -> StoreConn:
    """Return the active transaction, or an autocommitting handle."""
    active = _active.get()
    # A transaction opened for one tenant must never serve another's query:
    # entering a different tenant_context inside the block gets an autocommit
    # handle on that tenant's own engine instead.
    if active is not None and active.tenant == current_tenant():
        return active
    return StoreConn()


@contextmanager
def write_transaction() -> Iterator[None]:
    """Run every :func:`store` query in the block in one transaction.

    Commits on clean exit, rolls back on any exception. Nesting reuses the
    outermost transaction so the whole block stays a single unit of work —
    ``model_interchange``'s import depends on this.
    """
    tenant = current_tenant()
    active = _active.get()
    if active is not None and active.tenant == tenant:
        yield
        return

    with get_engine(tenant).connect() as connection:
        transaction = connection.begin()
        token = _active.set(StoreConn(connection, tenant))
        try:
            yield
        except BaseException:
            transaction.rollback()
            raise
        else:
            transaction.commit()
        finally:
            _active.reset(token)
