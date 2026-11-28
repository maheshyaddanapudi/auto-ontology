# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tenant configuration and the current-tenant context. No database needed."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from auto_ontology import tenancy
from auto_ontology.tenancy import (
    NoTenantError,
    TenantConfigError,
    TenantThreadPoolExecutor,
    UnknownTenantError,
    current_tenant,
    get_tenant,
    list_tenants,
    tenant_context,
)

SOURCE = "postgresql://reader:pw@source-host:5432/source"
STORE = "postgresql://writer:pw@store-host:5432/ontology"


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """A two-tenant environment; the suite's own is restored afterwards."""
    import os

    for name in list(os.environ):
        if name.startswith("TENANT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("TENANTS", "Dacco, GreenCo")
    monkeypatch.setenv("SOURCE_DATABASE_URL", SOURCE)
    monkeypatch.setenv("ONTOLOGY_DATABASE_URL", STORE)
    tenancy.reload_tenants()
    yield monkeypatch
    monkeypatch.undo()
    tenancy.reload_tenants()


def test_each_tenant_gets_a_schema_named_after_its_code(env) -> None:
    dacco, greenco = list_tenants()

    assert (dacco.code, dacco.schema, dacco.source_schema) == (
        "dacco",
        "dacco",
        "dacco",
    )
    assert (greenco.code, greenco.schema, greenco.source_schema) == (
        "greenco",
        "greenco",
        "greenco",
    )
    assert dacco.store_url == greenco.store_url == STORE
    assert dacco.source_url == greenco.source_url == SOURCE


def test_codes_are_case_insensitive(env) -> None:
    assert get_tenant("DACCO") is get_tenant("dacco") is get_tenant(" Dacco ")


def test_a_tenant_can_have_its_own_databases_and_schemas(env) -> None:
    env.setenv("TENANT_GREENCO_ONTOLOGY_DATABASE_URL", "postgresql://u@greenco-db/vec")
    env.setenv("TENANT_GREENCO_SOURCE_DATABASE_URL", "postgresql://u@greenco-src/erp")
    env.setenv("TENANT_GREENCO_ONTOLOGY_SCHEMA", "ontology")
    env.setenv("TENANT_GREENCO_SOURCE_SCHEMA", "erp")
    tenancy.reload_tenants()

    greenco = get_tenant("greenco")
    assert greenco.store_url == "postgresql://u@greenco-db/vec"
    assert greenco.source_url == "postgresql://u@greenco-src/erp"
    assert (greenco.schema, greenco.source_schema) == ("ontology", "erp")
    # The other tenant keeps the shared defaults.
    assert get_tenant("dacco").store_url == STORE


def test_an_unknown_tenant_is_refused(env) -> None:
    with pytest.raises(UnknownTenantError):
        get_tenant("acme")


@pytest.mark.parametrize("code", ["9lives", "has space", "semi;colon", "", "a-b"])
def test_a_code_that_is_not_a_plain_identifier_is_rejected(env, code: str) -> None:
    """It becomes a schema name, so it must never need quoting -- or escaping."""
    env.setenv("TENANTS", f"dacco,{code}" if code else "dacco,,")
    tenancy.reload_tenants()
    if not code:
        assert [tenant.code for tenant in list_tenants()] == ["dacco"]
        return
    with pytest.raises(TenantConfigError):
        list_tenants()


def test_source_and_store_may_not_be_the_same_schema(env) -> None:
    """Ingestion would otherwise catalogue the ontology's own tables."""
    env.setenv("SOURCE_DATABASE_URL", STORE)
    tenancy.reload_tenants()
    with pytest.raises(TenantConfigError, match="same schema"):
        list_tenants()

    env.setenv("TENANT_DACCO_ONTOLOGY_SCHEMA", "dacco_ontology")
    env.setenv("TENANT_GREENCO_ONTOLOGY_SCHEMA", "greenco_ontology")
    tenancy.reload_tenants()
    assert get_tenant("dacco").schema == "dacco_ontology"


def test_two_tenants_may_not_share_an_ontology_schema(env) -> None:
    env.setenv("TENANT_GREENCO_ONTOLOGY_SCHEMA", "dacco")
    tenancy.reload_tenants()
    with pytest.raises(TenantConfigError, match="share one ontology schema"):
        list_tenants()


def test_a_missing_source_database_is_reported(env) -> None:
    env.delenv("SOURCE_DATABASE_URL")
    tenancy.reload_tenants()
    with pytest.raises(TenantConfigError, match="SOURCE_DATABASE_URL"):
        list_tenants()


def test_passwords_stay_out_of_repr(env) -> None:
    assert "pw" not in repr(get_tenant("dacco"))


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, True), ("true", True), ("1", True), ("false", False), ("0", False)],
)
def test_creation_is_on_unless_switched_off(env, value, expected: bool) -> None:
    if value is None:
        env.delenv("AUTO_CREATE_TENANT_SCHEMAS", raising=False)
    else:
        env.setenv("AUTO_CREATE_TENANT_SCHEMAS", value)
    assert tenancy.auto_create_enabled() is expected


def test_the_context_nests_and_restores(env) -> None:
    with tenant_context("dacco"):
        assert current_tenant().code == "dacco"
        with tenant_context("greenco"):
            assert current_tenant().code == "greenco"
        assert current_tenant().code == "dacco"


def test_work_outside_a_tenant_is_refused(env) -> None:
    token = tenancy._current.set(None)
    try:
        with pytest.raises(NoTenantError):
            current_tenant()
    finally:
        tenancy._current.reset(token)


def test_the_executor_carries_the_tenant_into_worker_threads(env) -> None:
    """A plain pool would lose it: worker threads start with an empty context."""
    with TenantThreadPoolExecutor(max_workers=2) as pool:
        with tenant_context("dacco"):
            dacco = [pool.submit(lambda: current_tenant().code) for _ in range(4)]
        with tenant_context("greenco"):
            greenco = list(pool.map(lambda _: current_tenant().code, range(4)))

    assert {future.result() for future in dacco} == {"dacco"}
    assert set(greenco) == {"greenco"}


def test_a_worker_does_not_keep_the_previous_tasks_tenant(env) -> None:
    """One thread serves both tenants in turn; neither may leak into the next."""
    with TenantThreadPoolExecutor(max_workers=1) as pool:
        with tenant_context("dacco"):
            first = pool.submit(lambda: current_tenant().code).result()
        with tenant_context("greenco"):
            second = pool.submit(lambda: current_tenant().code).result()
        token = tenancy._current.set(None)
        try:
            third = pool.submit(tenancy.current_tenant_or_none).result()
        finally:
            tenancy._current.reset(token)

    assert (first, second, third) == ("dacco", "greenco", None)
