# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the pipeline for one tenant, and keep track of runs across tenants.

A run is two steps, each optional:

1. **Ingest** -- read the tenant's source schema (tables, columns, keys, views),
   write the catalog to the tenant's ontology schema and embed it into the
   tenant's pgvector table. No language model, only the embedding model.
2. **Compile** -- build the semantic layer over that catalog: terms, column
   attributes, semantic foreign keys and SQL attributes, each embedded as it
   is written. This is the step that calls the language model.

:func:`run_pipeline` is the synchronous whole, used by the CLI.
:class:`PipelineManager` runs it on a thread per tenant for the service, so
tenants proceed independently and one tenant never has two runs at once.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from auto_ontology.infra.feature_flags import is_semantic_compilation_enabled
from auto_ontology.tenancy import Tenant, tenant_context

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """What one run did. ``error`` is set when a step failed."""

    tenant: str
    database: str | None = None
    ingested: bool = False
    compiled_tables: int | None = None
    stopped: bool = False
    error: str | None = None
    started_at: str = ""
    finished_at: str = ""
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None

    def as_dict(self) -> dict[str, Any]:
        return {
            "tenant": self.tenant,
            "database": self.database,
            "ingested": self.ingested,
            "compiled_tables": self.compiled_tables,
            "stopped": self.stopped,
            "ok": self.ok,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": round(self.duration_s, 1),
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _catalog_database_names() -> list[str]:
    from auto_ontology.dal.datasources import fetch_databases

    return [str(row["name"]) for row in fetch_databases()]


def _compile(database_name: str) -> tuple[int, bool]:
    """Compile one database for the current tenant, recording the pass."""
    from auto_ontology.pipeline.history import (
        RUN_FAILED,
        RUN_SUCCEEDED,
        record_run_finish,
        record_run_start,
    )
    from auto_ontology.semantic.cancellation import clear_cancel, is_cancelled
    from auto_ontology.semantic.compile import run_semantic_compilation

    clear_cancel()
    run_id = record_run_start()
    try:
        tables = run_semantic_compilation(database_name)
    except BaseException:
        record_run_finish(run_id, RUN_FAILED)
        raise
    stopped = is_cancelled()
    # A stopped pass is not a verdict: its row stays open, as a crashed one would.
    record_run_finish(run_id, None if stopped else RUN_SUCCEEDED)
    return tables, stopped


def run_pipeline(
    tenant: Tenant, *, ingest: bool = True, compile: bool | None = None
) -> PipelineResult:
    """Ingest and/or compile *tenant*, synchronously. Never raises.

    *compile* defaults to the ``SEMANTIC_COMPILATION_ENABLED`` setting. A
    failure is logged and returned on the result, so a caller looping over
    tenants carries on to the next one.
    """
    do_compile = is_semantic_compilation_enabled() if compile is None else compile
    result = PipelineResult(tenant=tenant.code, started_at=_now())
    started = time.monotonic()
    with tenant_context(tenant):
        try:
            databases: list[str] = []
            if ingest:
                from auto_ontology.connectors.registry import get_connector
                from auto_ontology.pipeline.ingest import run_ingest

                connector = get_connector()
                run_ingest(connector)
                result.ingested = True
                databases = [connector.database_name]
            if do_compile:
                databases = databases or _catalog_database_names()
                compiled = 0
                for database_name in databases:
                    tables, stopped = _compile(database_name)
                    compiled += tables
                    if stopped:
                        result.stopped = True
                        break
                result.compiled_tables = compiled
            result.database = databases[0] if databases else None
        except Exception as exc:
            logger.exception("Pipeline failed for tenant %s", tenant.code)
            result.error = f"{type(exc).__name__}: {exc}"[:500]
    result.finished_at = _now()
    result.duration_s = time.monotonic() - started
    logger.info("Pipeline finished for tenant %s: %s", tenant.code, result.as_dict())
    return result


@dataclass
class _TenantState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    running: bool = False
    started_at: str | None = None
    last_result: PipelineResult | None = None


class PipelineManager:
    """Background pipeline runs, at most one per tenant at a time."""

    def __init__(self) -> None:
        self._states: dict[str, _TenantState] = {}
        self._guard = threading.Lock()

    def _state(self, tenant: Tenant) -> _TenantState:
        with self._guard:
            return self._states.setdefault(tenant.code, _TenantState())

    def start(
        self, tenant: Tenant, *, ingest: bool = True, compile: bool | None = None
    ) -> bool:
        """Start a run for *tenant*. False when one is already in flight."""
        state = self._state(tenant)
        with state.lock:
            if state.running:
                return False
            state.running = True
            state.started_at = _now()

        def _run() -> None:
            try:
                result = run_pipeline(tenant, ingest=ingest, compile=compile)
            except BaseException as exc:  # run_pipeline should not raise
                result = PipelineResult(
                    tenant=tenant.code, error=f"{type(exc).__name__}: {exc}"[:500]
                )
            with state.lock:
                state.last_result = result
                state.running = False

        threading.Thread(
            target=_run, daemon=True, name=f"pipeline-{tenant.code}"
        ).start()
        return True

    def stop(self, tenant: Tenant) -> bool:
        """Ask *tenant*'s in-flight compilation to stop at the next table."""
        from auto_ontology.semantic.cancellation import request_cancel

        if not self.is_running(tenant):
            return False
        with tenant_context(tenant):
            request_cancel()
        return True

    def is_running(self, tenant: Tenant) -> bool:
        return self._state(tenant).running

    def status(self, tenant: Tenant) -> dict[str, Any]:
        state = self._state(tenant)
        with state.lock:
            return {
                "running": state.running,
                "started_at": state.started_at if state.running else None,
                "last_run": state.last_result.as_dict() if state.last_result else None,
            }
