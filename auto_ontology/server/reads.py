# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The composite reads behind both front doors: the REST routes and MCP tools.

Each function answers for **the current tenant** -- the caller has entered
``tenant_context`` -- and returns plain data or ``None`` for "no such thing".
Kept here, rather than in either caller, so an agent connected over MCP and a
script calling REST cannot be told different things about the same ontology.
"""

from __future__ import annotations

from typing import Any

#: The vector collections a search may cover.
LAYERS: tuple[str, ...] = ("semantic", "data")


class UnknownLayerError(ValueError):
    """A search named a layer that does not exist."""


class VectorSearchError(RuntimeError):
    """The vector search itself failed -- usually the embedding endpoint."""


def ontology_summary() -> dict[str, Any]:
    """What the tenant's ontology holds, and when it was last compiled."""
    from auto_ontology.dal.datasources import fetch_databases, fetch_sorted_tables
    from auto_ontology.dal.sql_attributes import list_sql_attributes
    from auto_ontology.dal.terms import count_terms
    from auto_ontology.pipeline.history import (
        get_last_failure_if_most_recent,
        get_last_successful_run,
    )

    return {
        "databases": [row["name"] for row in fetch_databases()],
        "tables": len(fetch_sorted_tables()),
        "terms": count_terms(),
        "sql_attributes": len(list_sql_attributes()),
        "last_compile_success_at": get_last_successful_run(),
        "last_compile_failure_at": get_last_failure_if_most_recent(),
    }


def table_detail(table_id: str) -> dict[str, Any] | None:
    """One table: its columns, declared keys, joins and the term it represents."""
    from auto_ontology.dal.datasources import (
        fetch_columns_for_table,
        fetch_join_neighbors,
        fetch_table_context,
    )
    from auto_ontology.dal.terms import get_term_record_for_table

    table = fetch_columns_for_table(table_id)
    if table is None:
        return None
    context = fetch_table_context(table_id)
    return {
        "id": table_id,
        **table,
        "foreign_keys": context.get("fks", []),
        "joins": fetch_join_neighbors(table_id),
        "term": get_term_record_for_table(table_id),
    }


def term_detail(term_id: str) -> dict[str, Any] | None:
    """One term with its tables, column attributes, SQL attributes and relations."""
    from auto_ontology.dal.sql_attributes import fetch_sql_attributes_by_term_id
    from auto_ontology.dal.terms import (
        fetch_column_attributes_by_term_id,
        fetch_related_terms,
        get_full_term_by_id,
    )

    term = get_full_term_by_id(term_id)
    if term is None:
        return None
    return {
        **term,
        "column_attributes": fetch_column_attributes_by_term_id(term_id),
        "sql_attributes": fetch_sql_attributes_by_term_id(term_id),
        "related_terms": fetch_related_terms(term_id),
    }


def _vector_hits(
    layer: str, query: str, limit: int, labels: list[str] | None
) -> list[dict[str, Any]]:
    from auto_ontology.utils.retriever import (
        get_data_objects_retriever,
        get_semantic_objects_retriever,
    )

    retriever = (
        get_semantic_objects_retriever()
        if layer == "semantic"
        else get_data_objects_retriever()
    )
    where = {"label": {"$in": labels}} if labels else None
    hits = retriever.query(query, top_k=limit, vdb_kwargs={"where": where})
    return [
        {
            "layer": layer,
            "id": hit["metadata"].get("id"),
            "label": hit["metadata"].get("label"),
            "name": hit["metadata"].get("name"),
            "text": hit["text"],
            "distance": round(hit["_distance"], 4),
            "metadata": hit["metadata"],
        }
        for hit in hits
    ]


def search_ontology(
    query: str,
    *,
    limit: int = 10,
    layers: list[str] | None = None,
    labels: list[str] | None = None,
    include_name_matches: bool = True,
) -> dict[str, Any]:
    """Search the tenant's ontology by meaning, and by name.

    ``hits`` are nearest neighbours from pgvector (smaller ``distance`` is
    closer), across the requested layers. ``name_matches`` are substring
    matches on names, descriptions and term synonyms -- what finds an exact
    identifier that an embedding ranks poorly.

    Raises :class:`UnknownLayerError` for a layer outside :data:`LAYERS`, and
    :class:`VectorSearchError` when the vector search cannot be run.
    """
    from auto_ontology.dal.search import (
        SEARCH_OBJECT_TYPES,
        fetch_global_search,
        search_tokens,
        synonym_word_tokens,
    )

    layers = list(LAYERS) if layers is None else layers
    unknown = [layer for layer in layers if layer not in LAYERS]
    if unknown:
        raise UnknownLayerError(f"Unknown layer(s) {unknown}; use {list(LAYERS)}")

    hits: list[dict[str, Any]] = []
    for layer in dict.fromkeys(layers):
        try:
            hits.extend(_vector_hits(layer, query, limit, labels))
        except Exception as exc:
            raise VectorSearchError(
                f"Vector search failed ({layer} layer): {exc}"[:300]
            ) from exc
    hits.sort(key=lambda hit: hit["distance"])

    name_matches: list[dict[str, Any]] = []
    tokens = search_tokens(query)
    if include_name_matches and tokens:
        object_types = (
            set(labels) & set(SEARCH_OBJECT_TYPES)
            if labels
            else set(SEARCH_OBJECT_TYPES)
        )
        if object_types:
            name_matches = fetch_global_search(
                tokens,
                object_types,
                include_description=True,
                synonym_tokens=synonym_word_tokens(query),
                limit=limit,
            )
    return {"hits": hits[:limit], "name_matches": name_matches}
