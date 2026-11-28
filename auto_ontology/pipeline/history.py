# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""History of semantic compilation passes, per tenant.

One row per pass in the current tenant's ``semantic_compilation_history``:
inserted when the pass starts, updated when it ends with a verdict.

``status`` is ``NULL`` until the pass succeeds or fails. A pass that was
stopped, or whose process died, is left ``NULL`` on purpose: it is not a
verdict, and it reads the same as "still running" so that neither shows up as
a failure.

Best-effort throughout. A database hiccup while recording history must not
fail the compilation it describes, and a missing table must not break a status
endpoint.
"""

from __future__ import annotations

import logging

from sqlalchemy import text

from auto_ontology.dal.schema import RUN_FAILED, RUN_SUCCEEDED
from auto_ontology.dal.session import store

logger = logging.getLogger(__name__)

__all__ = [
    "RUN_FAILED",
    "RUN_SUCCEEDED",
    "get_last_failure_if_most_recent",
    "get_last_successful_run",
    "record_run_finish",
    "record_run_start",
]

_VALID_OUTCOMES = frozenset({RUN_SUCCEEDED, RUN_FAILED})


def record_run_start() -> int | None:
    """Insert a row for a pass starting now; returns its id, or ``None``."""
    try:
        rows = store().query_write(
            text(
                "INSERT INTO semantic_compilation_history (started_at) "
                "VALUES (now()) RETURNING id"
            )
        )
        return int(rows[0]["id"]) if rows else None
    except Exception:
        logger.exception("Failed to record semantic compilation run start")
        return None


def record_run_finish(run_id: int | None, outcome: str | None) -> None:
    """Mark a previously-started run as finished with *outcome*.

    *outcome* must be ``RUN_SUCCEEDED``, ``RUN_FAILED``, or ``None``. ``None``
    (a stop, or anything else short of a verdict) leaves the row as inserted.
    """
    if run_id is None or outcome is None:
        return
    if outcome not in _VALID_OUTCOMES:
        raise ValueError(f"invalid semantic compilation run outcome: {outcome!r}")
    try:
        store().query_write(
            text(
                "UPDATE semantic_compilation_history "
                "SET finished_at = now(), status = :status WHERE id = :id"
            ),
            {"status": outcome, "id": run_id},
        )
    except Exception:
        logger.exception(
            "Failed to record semantic compilation run finish (id=%s)", run_id
        )


def _latest(sql: str, parameters: dict[str, str], what: str) -> str | None:
    try:
        rows = store().query_read(text(sql), parameters)
    except Exception:
        logger.exception("Failed to read %s", what)
        return None
    value = rows[0]["finished_at"] if rows else None
    return value.isoformat() if value is not None else None


def get_last_successful_run() -> str | None:
    """ISO 8601 timestamp of the most recently finished successful pass."""
    return _latest(
        "SELECT finished_at FROM semantic_compilation_history "
        "WHERE status = :succeeded ORDER BY finished_at DESC LIMIT 1",
        {"succeeded": RUN_SUCCEEDED},
        "last successful semantic compilation run",
    )


def get_last_failure_if_most_recent() -> str | None:
    """ISO 8601 timestamp of the last failed pass, if no success followed it.

    Scoping to "more recent than the last success" means a stale failure stops
    being surfaced the moment a later run succeeds.
    """
    return _latest(
        "SELECT finished_at FROM semantic_compilation_history "
        "WHERE status = :failed AND finished_at > COALESCE("
        "  (SELECT MAX(finished_at) FROM semantic_compilation_history "
        "   WHERE status = :succeeded), '-infinity') "
        "ORDER BY finished_at DESC LIMIT 1",
        {"succeeded": RUN_SUCCEEDED, "failed": RUN_FAILED},
        "last failed semantic compilation run",
    )
