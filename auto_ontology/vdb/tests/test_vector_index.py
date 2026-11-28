# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A vector table's HNSW index must be reachable from the store's own query.

Nothing fails when it isn't: the same rows come back, in the same order, just
slowly, and the only place it shows up is a latency graph. So the assertion is
on the *plan*, for the table exactly as ``vector_table_ddl`` creates it.

Two widths, because the column type follows the width:

* up to 2000 dimensions the column is ``vector`` and is indexed directly;
* beyond that pgvector cannot index ``vector``, so the column is ``halfvec``.
  Typing the column -- rather than indexing a cast of it -- is what keeps the
  plain ``embedding <=> $1`` that ``PGVectorStore`` writes on the index: an
  expression index is matched syntactically and would be silently skipped.

``enable_seqscan = off`` makes the check independent of table size -- at the few
rows a fixture holds Postgres would prefer a sequential scan either way, and the
test would prove nothing.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest

from auto_ontology.tenancy import current_tenant
from auto_ontology.vdb.postgres import vector_table_ddl

pytestmark = pytest.mark.skipif(
    not os.environ.get("POSTGRES_USER"), reason="needs Postgres (POSTGRES_USER)"
)


def _pgvector_version(conn: psycopg.Connection) -> tuple[int, ...]:
    row = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    return tuple(int(part) for part in row[0].split(".")) if row else (0,)


@pytest.fixture
def table() -> Iterator[tuple[str, str]]:
    """``(schema, name)`` of a throwaway vector table in the tenant's schema."""
    tenant = current_tenant()
    name = f"probe_{uuid.uuid4().hex[:8]}"
    try:
        yield tenant.schema, name
    finally:
        with psycopg.connect(tenant.store_url) as conn:
            conn.execute(f'DROP TABLE IF EXISTS "{tenant.schema}"."{name}"')
            conn.commit()


def _create(schema: str, name: str, dimensions: int) -> None:
    with psycopg.connect(current_tenant().store_url) as conn:
        for statement in vector_table_ddl(schema, name, dimensions):
            conn.execute(statement)
        conn.commit()


def _plan(schema: str, name: str, dimensions: int) -> str:
    """The plan for the query ``PGVectorStore`` writes: a vector-typed parameter."""
    vector = "[" + ",".join("0.1" for _ in range(dimensions)) + "]"
    with psycopg.connect(current_tenant().store_url) as conn:
        conn.execute("SET enable_seqscan = off")
        rows = conn.execute(
            f'EXPLAIN SELECT langchain_id FROM "{schema}"."{name}" '
            f"ORDER BY embedding <=> '{vector}'::vector({dimensions}) LIMIT 5"
        ).fetchall()
    return "\n".join(row[0] for row in rows)


def test_a_narrow_embedding_is_a_vector_column_and_search_uses_its_index(
    table: tuple[str, str],
) -> None:
    schema, name = table
    _create(schema, name, 384)

    plan = _plan(schema, name, 384)

    assert "Index Scan" in plan, f"the search fell back to a scan:\n{plan}"
    assert f"ix_hnsw_{name}_embedding" in plan


def test_a_wide_embedding_is_a_halfvec_column_and_search_uses_its_index(
    table: tuple[str, str],
) -> None:
    with psycopg.connect(current_tenant().store_url) as conn:
        if _pgvector_version(conn) < (0, 7):
            pytest.skip("halfvec needs pgvector 0.7 or newer")
    schema, name = table
    _create(schema, name, 2048)

    plan = _plan(schema, name, 2048)

    assert "Index Scan" in plan, f"the search fell back to a scan:\n{plan}"
    # `embedding <=> ($1)::halfvec`, not `(embedding)::halfvec <=> ...`: casting
    # the column instead would put the index out of reach again.
    assert "(embedding)::halfvec" not in plan, f"the column is being cast:\n{plan}"


def test_the_ddl_is_idempotent(table: tuple[str, str]) -> None:
    schema, name = table
    _create(schema, name, 64)
    _create(schema, name, 64)
