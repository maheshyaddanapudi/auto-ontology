# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The whole flow for the two demo tenants, end to end, against real Postgres.

Seed each tenant's source schema, provision its ontology schema, ingest the
catalog, seed the synthetic semantic layer, then read it all back through the
HTTP API -- and check that neither tenant can see the other.

Only the embedding endpoint is replaced, by the same lexical embedder
``dev_tools.mock_embeddings`` serves. Everything else is the real code path:
the Postgres connector, the catalog write, pgvector, the DAL and the routes.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from auto_ontology import tenancy
from auto_ontology.tenancy import Tenant
from dev_tools.mock_embeddings import embed

pytestmark = pytest.mark.skipif(
    not os.environ.get("POSTGRES_USER"), reason="needs Postgres (POSTGRES_USER)"
)

# Schemas of their own, so a developer's real `dacco` schema is never touched.
_SCHEMAS = {
    "dacco": ("e2e_dacco_src", "e2e_dacco"),
    "greenco": ("e2e_greenco_src", "e2e_greenco"),
}


def _embeddings_response(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    inputs = [body["input"]] if isinstance(body["input"], str) else body["input"]
    dimensions = int(os.environ["EMBED_DIMENSIONS"])
    data = [
        {"object": "embedding", "index": i, "embedding": embed(text, dimensions)}
        for i, text in enumerate(inputs)
    ]
    return httpx.Response(200, json={"object": "list", "data": data, "model": "mock"})


def _drop_schemas(tenant: Tenant) -> None:
    with psycopg.connect(tenant.store_url, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA IF EXISTS "{tenant.schema}" CASCADE')
    with psycopg.connect(tenant.source_url, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA IF EXISTS "{tenant.source_schema}" CASCADE')


@pytest.fixture(scope="module")
def demo() -> Iterator[TestClient]:
    """Both demo tenants seeded, ingested and served."""
    from auto_ontology import bootstrap
    from auto_ontology.connectors.registry import invalidate_connectors_cache
    from auto_ontology.dal import close_store
    from auto_ontology.pipeline.runner import run_pipeline
    from auto_ontology.server.__main__ import create_app
    from auto_ontology.utils import embedding
    from auto_ontology.utils.retriever import close_retrievers
    from dev_tools.seed import ontology, source

    patch = pytest.MonkeyPatch()
    patch.setenv("TENANTS", "Dacco,GreenCo")
    for code, (source_schema, ontology_schema) in _SCHEMAS.items():
        patch.setenv(f"TENANT_{code.upper()}_SOURCE_SCHEMA", source_schema)
        patch.setenv(f"TENANT_{code.upper()}_ONTOLOGY_SCHEMA", ontology_schema)
    patch.setenv("EMBED_ENDPOINT", "http://embeddings.invalid/v1")
    patch.setenv("EMBED_MODEL", "mock-hash-embedding")
    patch.delenv("AUTO_ONTOLOGY_API_KEY", raising=False)
    patch.delenv("PIPELINE_RUN_ON_STARTUP", raising=False)
    patch.setattr(
        embedding,
        "_client",
        lambda params: OpenAI(
            base_url="http://embeddings.invalid/v1",
            api_key="unused",
            max_retries=0,
            http_client=httpx.Client(
                transport=httpx.MockTransport(_embeddings_response)
            ),
        ),
    )
    tenancy.reload_tenants()
    tenants = tenancy.list_tenants()
    try:
        for tenant in tenants:
            _drop_schemas(tenant)
            source.seed_tenant(tenant)
            bootstrap.provision_tenant(tenant)
            result = run_pipeline(tenant, compile=False)
            assert result.ok, result.error
            ontology.seed_tenant(tenant)
        with TestClient(create_app()) as client:
            yield client
    finally:
        invalidate_connectors_cache()
        close_retrievers()
        close_store()
        for tenant in tenants:
            _drop_schemas(tenant)
        patch.undo()
        tenancy.reload_tenants()


def _names(items: list[dict]) -> set[str]:
    return {item["name"] for item in items}


def test_both_tenants_are_ready(demo: TestClient) -> None:
    response = demo.get("/api/health")

    assert response.status_code == 200
    assert {t["tenant"]: t["ready"] for t in response.json()["tenants"]} == {
        "dacco": True,
        "greenco": True,
    }
    listed = {t["code"]: t["ontology_schema"] for t in demo.get("/api/tenants").json()}
    assert listed == {"dacco": "e2e_dacco", "greenco": "e2e_greenco"}


def test_ingestion_catalogued_only_the_tenants_own_schema(demo: TestClient) -> None:
    for code, (source_schema, _) in _SCHEMAS.items():
        tables = demo.get(f"/api/tenants/{code}/tables").json()
        assert tables, code
        assert {table["schema_name"] for table in tables} == {source_schema}, code

    dacco = _names(demo.get("/api/tenants/dacco/tables").json())
    greenco = _names(demo.get("/api/tenants/greenco/tables").json())
    assert {"orders", "order_items", "order_revenue"} <= dacco
    assert {"energy_readings", "power_purchase_agreements"} <= greenco
    # Both sources have a `customers` table; everything else is disjoint.
    assert dacco & greenco == {"customers"}


def test_status_reports_what_each_ontology_holds(demo: TestClient) -> None:
    dacco = demo.get("/api/tenants/dacco/status").json()
    greenco = demo.get("/api/tenants/greenco/status").json()

    assert dacco["ready"] and greenco["ready"]
    assert (dacco["ontology"]["tables"], dacco["ontology"]["terms"]) == (11, 11)
    assert (greenco["ontology"]["tables"], greenco["ontology"]["terms"]) == (10, 10)
    assert dacco["ontology"]["sql_attributes"] == 4
    assert greenco["ontology"]["sql_attributes"] == 4


def test_each_tenant_has_its_own_glossary(demo: TestClient) -> None:
    dacco = _names(demo.get("/api/tenants/dacco/terms?limit=100").json()["items"])
    greenco = _names(demo.get("/api/tenants/greenco/terms?limit=100").json()["items"])

    assert {"Customer", "Sales Order", "Order Item", "Product"} <= dacco
    assert {"Offtaker", "Site", "Energy Reading", "Carbon Credit"} <= greenco
    assert not dacco & greenco
    # The same physical table name means different things per tenant.
    assert "Offtaker" not in dacco and "Customer" not in greenco


def test_the_tenant_code_in_the_path_is_case_insensitive(demo: TestClient) -> None:
    assert demo.get("/api/tenants/GreenCo/terms").status_code == 200


def test_a_term_carries_its_columns_metrics_and_relations(demo: TestClient) -> None:
    listing = demo.get("/api/tenants/dacco/terms", params={"search": "Order Item"})
    term_id = next(
        item["id"] for item in listing.json()["items"] if item["name"] == "Order Item"
    )

    term = demo.get(f"/api/tenants/dacco/terms/{term_id}").json()

    assert term["description"].startswith("One product line on a sales order")
    attributes = {a["source_column"]: a for a in term["column_attributes"]}
    assert set(attributes) == {
        "order_item_id", "order_id", "product_id", "quantity", "unit_price",
        "discount_pct",
    }  # fmt: skip
    assert "percentage" in attributes["discount_pct"]["description"]
    metrics = {m["name"]: m for m in term["sql_attributes"]}
    assert set(metrics) == {"Net Revenue", "Gross Margin"}
    assert "e2e_dacco_src.order_items" in metrics["Net Revenue"]["expression"]
    # Declared foreign keys became relationships between terms.
    assert _names(term["related_terms"]) == {"Sales Order", "Product"}


def test_a_term_of_one_tenant_does_not_exist_for_the_other(demo: TestClient) -> None:
    term_id = demo.get("/api/tenants/dacco/terms").json()["items"][0]["id"]

    assert demo.get(f"/api/tenants/dacco/terms/{term_id}").status_code == 200
    assert demo.get(f"/api/tenants/greenco/terms/{term_id}").status_code == 404


def test_two_terms_are_connected_by_a_join_path(demo: TestClient) -> None:
    items = demo.get("/api/tenants/greenco/terms?limit=100").json()["items"]
    ids = {item["name"]: item["id"] for item in items}

    path = demo.get(
        f"/api/tenants/greenco/terms/{ids['Energy Reading']}/path/{ids['Site']}"
    ).json()["path"]

    # Energy Reading -> Asset -> Site, through the two declared foreign keys.
    assert len(path) >= 2, path


def test_a_table_is_described_with_its_columns_and_term(demo: TestClient) -> None:
    tables = demo.get("/api/tenants/greenco/tables").json()
    table_id = next(t["id"] for t in tables if t["name"] == "energy_readings")

    table = demo.get(f"/api/tenants/greenco/tables/{table_id}").json()

    assert table["id"] == table_id
    assert {c["column_name"] for c in table["columns"]} == {
        "reading_id", "asset_id", "reading_date", "energy_mwh", "availability_pct",
        "curtailed_mwh",
    }  # fmt: skip
    assert table["term"]["name"] == "Energy Reading"
    assert [fk["target_table"] for fk in table["foreign_keys"]] == ["assets"]


def test_search_finds_a_tenants_own_metric(demo: TestClient) -> None:
    result = demo.post(
        "/api/tenants/dacco/search",
        json={"query": "net revenue after line discounts", "limit": 5},
    ).json()

    top = result["hits"][0]
    assert (top["label"], top["name"]) == ("SqlAttribute", "Net Revenue")
    assert top["layer"] == "semantic"


def test_search_never_returns_another_tenants_nodes(demo: TestClient) -> None:
    """GreenCo's vocabulary, asked of Dacco, must come back with Dacco's nodes."""
    query = {"query": "curtailment rate energy mwh offtaker site", "limit": 50}

    dacco = demo.post("/api/tenants/dacco/search", json=query).json()
    greenco = demo.post("/api/tenants/greenco/search", json=query).json()

    greenco_names = _names(greenco["hits"])
    assert "Curtailment Rate" in greenco_names
    dacco_names = _names(dacco["hits"]) | _names(dacco["name_matches"])
    assert not dacco_names & {"Curtailment Rate", "Offtaker", "Site", "Energy Reading"}
    greenco_ids = {hit["id"] for hit in greenco["hits"]}
    assert not greenco_ids & {hit["id"] for hit in dacco["hits"]}


def test_search_can_be_limited_to_a_layer_and_a_label(demo: TestClient) -> None:
    result = demo.post(
        "/api/tenants/greenco/search",
        json={"query": "site capacity", "layers": ["semantic"], "labels": ["Term"]},
    ).json()

    assert result["hits"]
    assert {hit["label"] for hit in result["hits"]} == {"Term"}
    assert {hit["layer"] for hit in result["hits"]} == {"semantic"}


def test_name_matches_find_an_identifier_by_substring(demo: TestClient) -> None:
    result = demo.post(
        "/api/tenants/dacco/search", json={"query": "reorder", "limit": 20}
    ).json()

    assert any("reorder" in match["name"].lower() for match in result["name_matches"])


def test_an_unknown_layer_is_rejected(demo: TestClient) -> None:
    response = demo.post(
        "/api/tenants/dacco/search", json={"query": "x", "layers": ["everything"]}
    )
    assert response.status_code == 422


def test_an_unknown_tenant_is_not_found(demo: TestClient) -> None:
    assert demo.get("/api/tenants/acme/terms").status_code == 404
    assert demo.post("/api/tenants/acme/pipeline/run").status_code == 404


def test_the_api_key_is_enforced_when_configured(
    demo: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_API_KEY", "s3cret")

    assert demo.get("/api/tenants/dacco/terms").status_code == 401
    assert demo.get("/api/tenants").status_code == 401
    wrong = demo.get("/api/tenants/dacco/terms", headers={"x-api-key": "nope"})
    assert wrong.status_code == 401
    right = demo.get("/api/tenants/dacco/terms", headers={"x-api-key": "s3cret"})
    assert right.status_code == 200
    # Probes stay open: an orchestrator has no key to send.
    assert demo.get("/api/health/live").status_code == 200


def test_a_pipeline_run_can_be_triggered_and_followed(demo: TestClient) -> None:
    """Re-ingest through the API: it runs in the background and reports back."""
    started = demo.post("/api/tenants/greenco/pipeline/run", json={"compile": False})
    assert started.status_code == 202

    deadline = time.monotonic() + 60
    status = demo.get("/api/tenants/greenco/status").json()["pipeline"]
    while status["running"] and time.monotonic() < deadline:
        time.sleep(0.2)
        status = demo.get("/api/tenants/greenco/status").json()["pipeline"]

    assert not status["running"], "the run did not finish"
    last = status["last_run"]
    assert last["ok"], last["error"]
    assert last["ingested"] is True and last["compiled_tables"] is None
    # An unchanged source re-ingests to the same catalog and keeps the ontology.
    after = demo.get("/api/tenants/greenco/status").json()["ontology"]
    assert (after["tables"], after["terms"]) == (10, 10)
    # The other tenant was not involved.
    assert demo.get("/api/tenants/dacco/status").json()["pipeline"]["last_run"] is None


# ---------------------------------------------------------------------------
# MCP: the same ontology, as tools, bound to the tenant in the URL
# ---------------------------------------------------------------------------

_MCP_HEADERS = {"accept": "application/json, text/event-stream"}


def _mcp(client: TestClient, tenant: str, method: str, params: dict | None = None):
    """One stateless JSON-RPC call to a tenant's MCP endpoint."""
    return client.post(
        f"/mcp/{tenant}",
        headers=_MCP_HEADERS,
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
    )


def _call(client: TestClient, tenant: str, tool: str, **arguments):
    """Call a tool; returns ``(is_error, payload)``."""
    response = _mcp(
        client, tenant, "tools/call", {"name": tool, "arguments": arguments}
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    text = result["content"][0]["text"]
    if result.get("isError"):
        return True, text
    return False, json.loads(text)


def test_mcp_lists_read_only_tools_that_take_no_tenant(demo: TestClient) -> None:
    """The tenant is the connection's, so no tool may accept one as an argument."""
    tools = _mcp(demo, "dacco", "tools/list").json()["result"]["tools"]

    assert {tool["name"] for tool in tools} == {
        "check_readiness", "search_ontology", "list_terms", "get_term",
        "find_term_path", "list_sql_attributes", "get_sql_attribute", "list_tables",
        "describe_table",
    }  # fmt: skip
    for tool in tools:
        assert tool["annotations"]["readOnlyHint"] is True, tool["name"]
        arguments = set(tool["inputSchema"].get("properties", {}))
        assert not arguments & {"tenant", "tenant_code", "schema"}, tool["name"]


def test_mcp_answers_for_the_tenant_in_the_url(demo: TestClient) -> None:
    for tenant, tables in (("dacco", 11), ("greenco", 10)):
        is_error, readiness = _call(demo, tenant, "check_readiness")
        assert not is_error
        assert readiness["tenant"] == tenant and readiness["ready"] is True
        assert readiness["ontology"]["tables"] == tables


def test_mcp_urls_work_with_and_without_a_trailing_slash(demo: TestClient) -> None:
    """A redirect on a POST is something not every MCP client follows."""
    for path in ("/mcp/dacco", "/mcp/dacco/", "/mcp/Dacco"):
        response = demo.post(
            path,
            headers=_MCP_HEADERS,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            follow_redirects=False,
        )
        assert response.status_code == 200, path


def test_mcp_search_then_get_term_gives_what_sql_needs(demo: TestClient) -> None:
    _, found = _call(
        demo, "dacco", "search_ontology", query="net revenue after discounts", limit=5
    )
    top = found["hits"][0]
    assert (top["label"], top["name"]) == ("SqlAttribute", "Net Revenue")

    _, listing = _call(demo, "dacco", "list_terms", search="Order Item")
    term_id = next(i["id"] for i in listing["items"] if i["name"] == "Order Item")
    is_error, term = _call(demo, "dacco", "get_term", term_id=term_id)

    assert not is_error
    columns = {a["source_column"] for a in term["column_attributes"]}
    assert {"quantity", "unit_price", "discount_pct"} <= columns
    metrics = {m["name"]: m["expression"] for m in term["sql_attributes"]}
    assert "e2e_dacco_src.order_items" in metrics["Net Revenue"]
    assert {t["name"] for t in term["related_terms"]} == {"Sales Order", "Product"}


def test_mcp_results_leave_out_bookkeeping_fields(demo: TestClient) -> None:
    """Every field returned is context the agent pays for."""
    _, listing = _call(demo, "greenco", "list_terms", limit=3)
    _, tables = _call(demo, "greenco", "list_tables")

    for item in listing["items"]:
        assert not set(item) & {"zones", "tags", "owner_id", "certification"}
        assert all(value not in (None, "", []) for value in item.values())
    assert tables and all("name" in table for table in tables)


def test_mcp_never_crosses_tenants(demo: TestClient) -> None:
    query = "curtailment rate energy mwh offtaker site"
    _, dacco = _call(demo, "dacco", "search_ontology", query=query, limit=50)
    _, greenco = _call(demo, "greenco", "search_ontology", query=query, limit=50)

    assert "Curtailment Rate" in _names(greenco["hits"])
    dacco_names = _names(dacco["hits"]) | _names(dacco.get("name_matches", []))
    assert not dacco_names & {"Curtailment Rate", "Offtaker", "Site", "Energy Reading"}

    # A GreenCo id, asked of Dacco's endpoint, does not exist.
    _, listing = _call(demo, "greenco", "list_terms", limit=1)
    greenco_term = listing["items"][0]["id"]
    assert _call(demo, "greenco", "get_term", term_id=greenco_term)[0] is False
    is_error, message = _call(demo, "dacco", "get_term", term_id=greenco_term)
    assert is_error and "No term" in message


def test_mcp_refuses_an_unknown_tenant_and_a_missing_key(
    demo: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _mcp(demo, "acme", "tools/list").status_code == 404

    monkeypatch.setenv("AUTO_ONTOLOGY_API_KEY", "s3cret")
    assert _mcp(demo, "dacco", "tools/list").status_code == 401
    allowed = demo.post(
        "/mcp/dacco",
        headers={**_MCP_HEADERS, "x-api-key": "s3cret"},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )
    assert allowed.status_code == 200


def test_resetting_the_semantic_layer_keeps_the_catalog_and_the_other_tenant(
    demo: TestClient,
) -> None:
    """Last on purpose: it deletes GreenCo's terms."""
    response = demo.post("/api/tenants/greenco/semantic/reset")
    assert response.status_code == 200

    greenco = demo.get("/api/tenants/greenco/status").json()["ontology"]
    dacco = demo.get("/api/tenants/dacco/status").json()["ontology"]
    assert (greenco["tables"], greenco["terms"], greenco["sql_attributes"]) == (
        10,
        0,
        0,
    )
    assert (dacco["tables"], dacco["terms"], dacco["sql_attributes"]) == (11, 11, 4)
    hits = demo.post(
        "/api/tenants/greenco/search",
        json={"query": "site capacity", "layers": ["semantic"]},
    ).json()["hits"]
    assert hits == []
