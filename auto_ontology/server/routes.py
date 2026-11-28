# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP routes. Everything that touches data is under ``/tenants/{tenant}``.

Handlers are plain ``def`` on purpose: the DAL, the vector store and the
embedding client are synchronous, so FastAPI dispatches each call to a worker
thread instead of blocking the event loop.

**Every tenant route enters ``tenant_context`` itself**, inside the handler. A
dependency cannot do it: FastAPI runs a sync dependency in a different worker
thread from the handler, and a context variable set there never reaches the
code that needs it.
"""

from __future__ import annotations

import hmac
import os
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from auto_ontology.bootstrap import check_tenant, ensure_tenant
from auto_ontology.server import reads
from auto_ontology.tenancy import Tenant, get_tenant, list_tenants, tenant_context

# ---------------------------------------------------------------------------
# Auth and tenant resolution
# ---------------------------------------------------------------------------


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Check ``x-api-key`` against ``AUTO_ONTOLOGY_API_KEY``, when one is set.

    Unset means no check: the service is then expected to sit on a private
    network behind the agent that calls it.
    """
    expected = os.environ.get("AUTO_ONTOLOGY_API_KEY", "")
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing x-api-key")


def resolve_tenant(tenant: str) -> Tenant:
    """The configured tenant for the path's code; 404 for an unknown one."""
    return get_tenant(tenant)


router = APIRouter()
tenant_router = APIRouter(
    prefix="/tenants/{tenant}", dependencies=[Depends(require_api_key)]
)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class PipelineRunRequest(BaseModel):
    """Which steps to run. Compilation defaults to the service setting."""

    ingest: bool = True
    compile: bool | None = Field(
        default=None,
        description="Run semantic compilation. Default: SEMANTIC_COMPILATION_ENABLED.",
    )


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=100)
    layers: list[str] = Field(
        default_factory=lambda: ["semantic", "data"],
        description=(
            "Which vector collections to search: 'semantic' (terms, column "
            "attributes, SQL attributes) and/or 'data' (tables, columns)."
        ),
    )
    labels: list[str] | None = Field(
        default=None,
        description="Restrict hits to these node labels, e.g. ['Term'].",
    )
    include_name_matches: bool = Field(
        default=True,
        description="Also return substring matches on names and descriptions.",
    )


# ---------------------------------------------------------------------------
# Health and tenants
# ---------------------------------------------------------------------------


@router.get("/health/live")
def liveness() -> dict[str, str]:
    """Liveness only: no dependency is checked, and this must never fail."""
    return {"status": "ok"}


@router.get("/health")
def health() -> JSONResponse:
    """Readiness: is every tenant's ontology store reachable and provisioned?

    200 only when all are. A tenant that is not ready is listed with what is
    wrong; the others keep being served either way.
    """
    tenants = [check_tenant(tenant).as_dict() for tenant in list_tenants()]
    ready = bool(tenants) and all(item["ready"] for item in tenants)
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ok" if ready else "degraded", "tenants": tenants},
    )


@router.get("/tenants", dependencies=[Depends(require_api_key)])
def tenants(request: Request) -> list[dict[str, Any]]:
    """Every configured tenant, with its schemas and pipeline state."""
    pipelines = request.app.state.pipelines
    return [
        {
            "code": tenant.code,
            "ontology_schema": tenant.schema,
            "source_schema": tenant.source_schema,
            "pipeline": pipelines.status(tenant),
        }
        for tenant in list_tenants()
    ]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@tenant_router.get("/status")
def tenant_status(
    request: Request, tenant: Tenant = Depends(resolve_tenant)
) -> dict[str, Any]:
    """Readiness, pipeline state and what the tenant's ontology holds."""
    readiness = check_tenant(tenant)
    body: dict[str, Any] = {
        **readiness.as_dict(),
        "pipeline": request.app.state.pipelines.status(tenant),
    }
    if readiness.ready:
        with tenant_context(tenant):
            body["ontology"] = reads.ontology_summary()
    return body


@tenant_router.post("/pipeline/run", status_code=202)
def pipeline_run(
    request: Request,
    body: PipelineRunRequest | None = None,
    tenant: Tenant = Depends(resolve_tenant),
) -> dict[str, str]:
    """Start a pipeline run in the background: ingest, then compile.

    409 when a run is already in flight for the tenant, and 503 when the
    tenant's store is not provisioned.
    """
    body = body or PipelineRunRequest()
    readiness = ensure_tenant(tenant)
    request.app.state.readiness[tenant.code] = readiness
    if not readiness.ready:
        raise HTTPException(status_code=503, detail=readiness.as_dict())
    started = request.app.state.pipelines.start(
        tenant, ingest=body.ingest, compile=body.compile
    )
    if not started:
        raise HTTPException(status_code=409, detail="A run is already in progress")
    return {"status": "accepted"}


@tenant_router.post("/pipeline/stop", status_code=202)
def pipeline_stop(
    request: Request, tenant: Tenant = Depends(resolve_tenant)
) -> dict[str, str]:
    """Ask the in-flight compilation to stop at the next table."""
    stopping = request.app.state.pipelines.stop(tenant)
    return {"status": "stopping" if stopping else "idle"}


@tenant_router.post("/semantic/reset", status_code=200)
def semantic_reset(
    request: Request, tenant: Tenant = Depends(resolve_tenant)
) -> dict[str, Any]:
    """Delete the tenant's semantic layer (terms, attributes, their vectors).

    The catalog is kept. Refused while a run is in flight; start a new run
    afterwards to rebuild.
    """
    from auto_ontology.dal.reset import delete_semantic_layer

    if request.app.state.pipelines.is_running(tenant):
        raise HTTPException(status_code=409, detail="A run is in progress")
    with tenant_context(tenant):
        return {"deleted": delete_semantic_layer(None)}


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


@tenant_router.get("/tables")
def list_tables(tenant: Tenant = Depends(resolve_tenant)) -> list[dict[str, Any]]:
    """Every ingested table."""
    from auto_ontology.dal.datasources import fetch_sorted_tables

    with tenant_context(tenant):
        return fetch_sorted_tables()


@tenant_router.get("/tables/{table_id}")
def get_table(
    table_id: str, tenant: Tenant = Depends(resolve_tenant)
) -> dict[str, Any]:
    """One table: its columns, declared keys, joins and the term it represents."""
    with tenant_context(tenant):
        table = reads.table_detail(table_id)
    if table is None:
        raise HTTPException(status_code=404, detail="Table not found")
    return table


# ---------------------------------------------------------------------------
# Semantic layer
# ---------------------------------------------------------------------------


@tenant_router.get("/terms")
def list_terms(
    search: str | None = None,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
    tenant: Tenant = Depends(resolve_tenant),
) -> dict[str, Any]:
    """The glossary, paged: each term with its description and synonyms."""
    from auto_ontology.dal.terms import count_terms, fetch_all_terms

    with tenant_context(tenant):
        return {
            "total": count_terms(search=search),
            "items": fetch_all_terms(search=search, skip=skip, limit=limit),
        }


@tenant_router.get("/terms/{term_id}")
def get_term(term_id: str, tenant: Tenant = Depends(resolve_tenant)) -> dict[str, Any]:
    """One term with everything an agent needs to query it.

    Its tables, its column attributes (each mapped to a physical column), its
    SQL attributes (named, reviewed calculations) and the terms related to it.
    """
    with tenant_context(tenant):
        term = reads.term_detail(term_id)
    if term is None:
        raise HTTPException(status_code=404, detail="Term not found")
    return term


@tenant_router.get("/terms/{term_id}/path/{other_term_id}")
def get_term_path(
    term_id: str, other_term_id: str, tenant: Tenant = Depends(resolve_tenant)
) -> dict[str, Any]:
    """The shortest join route between two terms, as ordered hops."""
    from auto_ontology.dal.terms import find_term_link_path

    with tenant_context(tenant):
        return {"path": find_term_link_path(term_id, other_term_id)}


@tenant_router.get("/sql-attributes")
def list_sql_attributes_route(
    tenant: Tenant = Depends(resolve_tenant),
) -> list[dict[str, Any]]:
    """Every SQL attribute, with its term and SQL text."""
    from auto_ontology.dal.sql_attributes import list_sql_attributes

    with tenant_context(tenant):
        return list_sql_attributes()


@tenant_router.get("/sql-attributes/{attribute_id}")
def get_sql_attribute(
    attribute_id: str, tenant: Tenant = Depends(resolve_tenant)
) -> dict[str, Any]:
    """One SQL attribute with its term and SQL text."""
    from auto_ontology.dal.sql_attributes import get_full_sql_attribute_by_id

    with tenant_context(tenant):
        attribute = get_full_sql_attribute_by_id(attribute_id)
    if attribute is None:
        raise HTTPException(status_code=404, detail="SQL attribute not found")
    return attribute


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


@tenant_router.post("/search")
def search(
    body: SearchRequest, tenant: Tenant = Depends(resolve_tenant)
) -> dict[str, Any]:
    """Search the tenant's ontology by meaning, and by name.

    ``hits`` are nearest neighbours from pgvector (smaller ``distance`` is
    closer), across the requested layers. ``name_matches`` are substring
    matches on names, descriptions and term synonyms -- what finds an exact
    identifier that an embedding ranks poorly.
    """
    with tenant_context(tenant):
        try:
            return reads.search_ontology(
                body.query,
                limit=body.limit,
                layers=body.layers,
                labels=body.labels,
                include_name_matches=body.include_name_matches,
            )
        except reads.UnknownLayerError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except reads.VectorSearchError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc


router.include_router(tenant_router)
