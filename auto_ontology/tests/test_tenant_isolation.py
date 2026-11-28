# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two tenants in one database must not see each other's rows or vectors.

Runs against real Postgres: isolation here is a property of the connection
(``search_path``) and of where the vector table lives, so nothing short of the
database can vouch for it.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from sqlalchemy import select, text

from auto_ontology import bootstrap, tenancy
from auto_ontology.dal import schema as s
from auto_ontology.dal import session as pg_session
from auto_ontology.tenancy import Tenant, tenant_context

pytestmark = pytest.mark.skipif(
    not os.environ.get("POSTGRES_USER"), reason="needs Postgres (POSTGRES_USER)"
)

_DIMENSIONS = 8


def _tenant(code: str) -> Tenant:
    base = tenancy.get_tenant("pytest_tenant")
    return Tenant(
        code=code,
        schema=code,
        store_url=base.store_url,
        source_schema=code,
        source_url=base.source_url,
    )


def _drop(tenant: Tenant) -> None:
    with psycopg.connect(tenant.store_url, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA IF EXISTS "{tenant.schema}" CASCADE')


def _schema_exists(tenant: Tenant) -> bool:
    with psycopg.connect(tenant.store_url) as conn:
        return (
            conn.execute(
                "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s",
                (tenant.schema,),
            ).fetchone()
            is not None
        )


@pytest.fixture(scope="module")
def tenants() -> Iterator[tuple[Tenant, Tenant]]:
    """Two freshly provisioned tenants sharing one ontology database."""
    suffix = uuid.uuid4().hex[:6]
    alpha, beta = _tenant(f"iso_alpha_{suffix}"), _tenant(f"iso_beta_{suffix}")
    previous = os.environ.get("EMBED_DIMENSIONS")
    os.environ["EMBED_DIMENSIONS"] = str(_DIMENSIONS)
    try:
        for tenant in (alpha, beta):
            bootstrap.provision_tenant(tenant)
        yield alpha, beta
    finally:
        if previous is None:
            os.environ.pop("EMBED_DIMENSIONS", None)
        else:
            os.environ["EMBED_DIMENSIONS"] = previous
        pg_session.dispose_engine()
        for tenant in (alpha, beta):
            _drop(tenant)


def _add_database(name: str) -> None:
    pg_session.store().query_write(s.catalog_database.insert().values(name=name))


def _database_names() -> set[str]:
    rows = pg_session.store().query_read(select(s.catalog_database.c.name))
    return {row["name"] for row in rows}


def test_each_tenant_is_provisioned_in_its_own_schema(tenants) -> None:
    for tenant in tenants:
        assert bootstrap.check_tenant(tenant).ready
        with tenant_context(tenant):
            current = pg_session.store().query_read(
                text("SELECT current_schema() AS s")
            )
        assert current[0]["s"] == tenant.schema


def test_rows_written_for_one_tenant_are_invisible_to_the_other(tenants) -> None:
    alpha, beta = tenants
    with tenant_context(alpha):
        _add_database("alpha_only")
    with tenant_context(beta):
        _add_database("beta_only")

    with tenant_context(alpha):
        assert _database_names() == {"alpha_only"}
    with tenant_context(beta):
        assert _database_names() == {"beta_only"}


def test_raw_sql_is_confined_too(tenants) -> None:
    """Isolation must not depend on a query going through the table metadata."""
    alpha, beta = tenants
    with tenant_context(alpha):
        _add_database("raw_probe")
        seen = pg_session.store().query_read(
            "SELECT name FROM catalog_database WHERE name = 'raw_probe'"
        )
    with tenant_context(beta):
        unseen = pg_session.store().query_read(
            "SELECT name FROM catalog_database WHERE name = 'raw_probe'"
        )
    assert len(seen) == 1
    assert unseen == []


def test_a_transaction_never_serves_another_tenants_query(tenants) -> None:
    """Switching tenant inside a transaction must not reuse its connection."""
    alpha, beta = tenants
    with tenant_context(alpha):
        with pg_session.write_transaction():
            _add_database("alpha_in_tx")
            with tenant_context(beta):
                assert "alpha_in_tx" not in _database_names()
                _add_database("beta_during_alpha_tx")
            assert "beta_during_alpha_tx" not in _database_names()
    with tenant_context(beta):
        assert "beta_during_alpha_tx" in _database_names()


def test_a_rolled_back_transaction_leaves_only_its_own_tenant_untouched(
    tenants,
) -> None:
    alpha, beta = tenants
    with tenant_context(alpha):
        with pytest.raises(RuntimeError):
            with pg_session.write_transaction():
                _add_database("alpha_rolled_back")
                raise RuntimeError("boom")
        assert "alpha_rolled_back" not in _database_names()


def test_vectors_live_in_the_tenants_own_table(tenants) -> None:
    from auto_ontology.vdb import DATA_VDB_COLLECTION, get_data_vdb

    alpha, beta = tenants

    def record(node_id: str, axis: int) -> dict:
        vector = [0.0] * _DIMENSIONS
        vector[axis] = 1.0
        return {
            "text": f"table {node_id}",
            "document_type": "text",
            "metadata": {
                "id": node_id,
                "label": "Table",
                "name": node_id,
                "database_name": "shop",
                "embedding": vector,
            },
        }

    with tenant_context(alpha):
        alpha_vdb = get_data_vdb()
        assert alpha_vdb.schema_name == alpha.schema
        alpha_vdb.run([record("alpha_orders", 0)])
    with tenant_context(beta):
        beta_vdb = get_data_vdb()
        beta_vdb.run([record("beta_readings", 0)])

    query = [1.0] + [0.0] * (_DIMENSIONS - 1)
    try:
        alpha_hits = alpha_vdb.retrieval([query], top_k=10)[0]
        beta_hits = beta_vdb.retrieval([query], top_k=10)[0]
    finally:
        alpha_vdb.close()
        beta_vdb.close()

    assert [hit["metadata"]["id"] for hit in alpha_hits] == ["alpha_orders"]
    assert [hit["metadata"]["id"] for hit in beta_hits] == ["beta_readings"]
    with psycopg.connect(alpha.store_url) as conn:
        for tenant in tenants:
            count = conn.execute(
                f'SELECT count(*) FROM "{tenant.schema}"."{DATA_VDB_COLLECTION}"'
            ).fetchone()[0]
            assert count == 1, tenant.code


# ---------------------------------------------------------------------------
# AUTO_CREATE_TENANT_SCHEMAS=false: verify, never create
# ---------------------------------------------------------------------------


@pytest.fixture
def unprovisioned(monkeypatch: pytest.MonkeyPatch) -> Iterator[Tenant]:
    tenant = _tenant(f"iso_absent_{uuid.uuid4().hex[:6]}")
    monkeypatch.setenv("AUTO_CREATE_TENANT_SCHEMAS", "false")
    try:
        yield tenant
    finally:
        pg_session.dispose_engine()
        _drop(tenant)


def test_with_creation_off_nothing_is_created(unprovisioned: Tenant) -> None:
    readiness = bootstrap.ensure_tenant(unprovisioned)

    assert not readiness.ready
    assert any("alembic_version" in problem for problem in readiness.problems)
    assert any("vector table" in problem for problem in readiness.problems)
    assert not _schema_exists(unprovisioned), "ensure_tenant created the schema"


def test_with_creation_off_provisioning_is_refused(unprovisioned: Tenant) -> None:
    with pytest.raises(bootstrap.ProvisioningDisabledError):
        bootstrap.provision_tenant(unprovisioned)
    assert not _schema_exists(unprovisioned)


def test_with_creation_off_a_write_to_a_missing_vector_table_raises(
    unprovisioned: Tenant,
) -> None:
    """The write path must not quietly create the table it was told not to."""
    from auto_ontology.vdb import get_data_vdb
    from auto_ontology.vdb.postgres import VectorTableMissingError

    with tenant_context(unprovisioned):
        vdb = get_data_vdb()
        try:
            with pytest.raises(VectorTableMissingError):
                vdb.run(
                    [
                        {
                            "text": "t",
                            "metadata": {"id": "x", "embedding": [1.0] * _DIMENSIONS},
                        }
                    ]
                )
            assert vdb.retrieval([[1.0] * _DIMENSIONS])[0] == []
        finally:
            vdb.close()
    assert not _schema_exists(unprovisioned)


def test_the_printed_ddl_provisions_a_tenant_by_hand(
    unprovisioned: Tenant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a DBA runs from ``--print-ddl`` must leave the tenant ready."""
    monkeypatch.setenv("EMBED_DIMENSIONS", str(_DIMENSIONS))
    ddl = bootstrap.tenant_ddl(unprovisioned)

    with psycopg.connect(unprovisioned.store_url, autocommit=True) as conn:
        conn.execute(ddl)

    assert bootstrap.check_tenant(unprovisioned).ready
