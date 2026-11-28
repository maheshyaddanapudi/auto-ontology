# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Auto Ontology service.

One FastAPI app. It runs the ingest-and-compile pipeline for each tenant and
serves the resulting ontology to the agent that consumes it. Every data route
is scoped to a tenant by its path: ``/api/tenants/{tenant}/...`` over REST, and
``/mcp/{tenant}`` over MCP for agents.

Usage::

    uv run python -m auto_ontology.server
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from auto_ontology.env import load_env

load_env()

from auto_ontology.bootstrap import TenantReadiness, ensure_tenant  # noqa: E402
from auto_ontology.infra.feature_flags import read_flag  # noqa: E402
from auto_ontology.pipeline.runner import PipelineManager  # noqa: E402
from auto_ontology.server.mcp import MOUNT_PATH, create_mcp_app  # noqa: E402
from auto_ontology.server.routes import router  # noqa: E402
from auto_ontology.tenancy import (  # noqa: E402
    NoTenantError,
    TenantConfigError,
    UnknownTenantError,
    auto_create_enabled,
    list_tenants,
)
from auto_ontology.version import get_app_version  # noqa: E402

logger = logging.getLogger(__name__)


def _interval_seconds() -> float:
    """Seconds between automatic pipeline runs; 0 disables them."""
    try:
        return max(0.0, float(os.environ.get("PIPELINE_INTERVAL_HOURS", "0"))) * 3600
    except ValueError:
        return 0.0


async def _run_all(app: FastAPI) -> None:
    """Start a pipeline run for every ready tenant that is not already running."""
    readiness: dict[str, TenantReadiness] = app.state.readiness
    for tenant in list_tenants():
        if not readiness.get(tenant.code) or not readiness[tenant.code].ready:
            # Re-check: a tenant provisioned since startup becomes usable
            # without restarting the service.
            readiness[tenant.code] = await asyncio.to_thread(ensure_tenant, tenant)
        if readiness[tenant.code].ready:
            app.state.pipelines.start(tenant)


async def _scheduler(app: FastAPI, *, run_now: bool, interval: float) -> None:
    if run_now:
        await _run_all(app)
    while interval > 0:
        await asyncio.sleep(interval)
        await _run_all(app)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    tenants = list_tenants()  # raises TenantConfigError on a bad configuration
    logger.info(
        "Starting with %d tenant(s): %s (schema/table creation %s)",
        len(tenants),
        ", ".join(tenant.code for tenant in tenants) or "none",
        "enabled" if auto_create_enabled() else "disabled",
    )
    app.state.pipelines = PipelineManager()
    # One tenant whose store is missing or stale must not stop the others from
    # being served, so readiness is per tenant and never fatal here.
    app.state.readiness = {
        tenant.code: await asyncio.to_thread(ensure_tenant, tenant)
        for tenant in tenants
    }

    run_now = read_flag("PIPELINE_RUN_ON_STARTUP", default=False)
    interval = _interval_seconds()
    task = (
        asyncio.create_task(_scheduler(app, run_now=run_now, interval=interval))
        if run_now or interval > 0
        else None
    )
    try:
        mcp_app = getattr(app.state, "mcp_app", None)
        if mcp_app is None:
            yield
        else:
            # A mounted app's lifespan is not run for it; the MCP session
            # manager has to be started here or every MCP request fails.
            async with mcp_app.lifespan(mcp_app):
                yield
    finally:
        if task is not None:
            task.cancel()
        from auto_ontology.connectors.registry import invalidate_connectors_cache
        from auto_ontology.dal import close_store
        from auto_ontology.utils.retriever import close_retrievers

        invalidate_connectors_cache()
        close_retrievers()
        close_store()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Auto Ontology",
        version=get_app_version(),
        description=(
            "Multi-tenant ontology layer: ingests each tenant's Postgres schema, "
            "compiles a semantic layer over it, and serves it from pgvector."
        ),
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    @app.exception_handler(UnknownTenantError)
    def unknown_tenant(request: Request, exc: UnknownTenantError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(NoTenantError)
    def no_tenant(request: Request, exc: NoTenantError) -> JSONResponse:
        logger.error("Tenant-scoped code ran without a tenant: %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.exception_handler(TenantConfigError)
    def bad_config(request: Request, exc: TenantConfigError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    app.include_router(router, prefix="/api")
    if read_flag("MCP_ENABLED", default=True):
        # The MCP endpoint for agents: /mcp/<tenant>. See server/mcp.py.
        app.state.mcp_app = create_mcp_app()
        app.mount(MOUNT_PATH, app.state.mcp_app)
    return app


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(
        create_app(),
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "3001")),
    )


if __name__ == "__main__":
    main()
