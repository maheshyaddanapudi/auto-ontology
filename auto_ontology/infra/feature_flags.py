# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Instance-wide switches, read from the environment.

Each is read at the point of use rather than cached, so a test or a restart
with a different environment sees the new value without further ceremony.
"""

from __future__ import annotations

import os

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def read_flag(name: str, *, default: bool) -> bool:
    """The boolean value of env var *name*, or *default* when unset or unclear."""
    value = os.environ.get(name, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


SEMANTIC_COMPILATION_ENABLED_ENV = "SEMANTIC_COMPILATION_ENABLED"


def is_semantic_compilation_enabled() -> bool:
    """Whether a pipeline run compiles the semantic layer after ingesting.

    On by default. Turning it off leaves the service ingesting catalogs and
    embedding them without calling a language model.
    """
    return read_flag(SEMANTIC_COMPILATION_ENABLED_ENV, default=True)


DISTINCT_VALUE_PROBING_ENABLED_ENV = "DISTINCT_VALUE_PROBING_ENABLED"


def is_distinct_value_probing_enabled() -> bool:
    """Whether compilation may run per-column ``SELECT DISTINCT`` probes.

    Scoped to those probes only. The bounded ``SELECT * ... LIMIT 1000`` row
    sample always runs -- it is one cheap query per table. The DISTINCT probes
    are the unbounded ones: one per low-cardinality text column, which is what
    makes them worth switching off on a large source.
    """
    return read_flag(DISTINCT_VALUE_PROBING_ENABLED_ENV, default=True)


PREVENT_SEMANTIC_FK_DB_QUERIES_ENV = "PREVENT_SEMANTIC_FK_DB_QUERIES"


def is_semantic_fk_db_query_prevented() -> bool:
    """Whether semantic FK creation must not query the source database.

    Covers the distinct-value probes on suspected key columns and the join
    check an inferred FK must pass before it is stored. Unset means allowed.
    """
    return read_flag(PREVENT_SEMANTIC_FK_DB_QUERIES_ENV, default=False)


TABLE_SQL_ATTRIBUTES_ENABLED_ENV = "ENABLE_TABLE_SQL_ATTRIBUTES"


def is_table_sql_attribute_extraction_enabled() -> bool:
    """Whether compilation proposes SqlAttributes from each term's columns.

    These are LLM-derived row-level metrics (``source="table"``), one LLM call
    per term with at least two mapped columns. Opt-in: unset means off.
    """
    return read_flag(TABLE_SQL_ATTRIBUTES_ENABLED_ENV, default=False)
