# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MCP endpoint: read-only ontology tools for an external agent.

Mounted on the service at ``/mcp/{tenant}`` (streamable HTTP), so an agent
connects to one URL per tenant::

    http://<service>:3001/mcp/dacco

**The tenant comes from the URL the agent's harness is configured with, never
from a tool argument.** A model chooses tool arguments; if the tenant were
one, a prompt could talk an agent serving Dacco into reading GreenCo. Here the
tools take no tenant at all, and every call on a connection answers for the
tenant in its path.

The endpoint is stateless -- each request stands alone -- so it needs no
session affinity. With ``AUTO_ONTOLOGY_API_KEY`` set, the same ``x-api-key``
header the REST routes require is required here.

Every tool is read-only. Running the pipeline and resetting a semantic layer
stay on the REST API, where they are an operator's call rather than a model's.
"""

from __future__ import annotations

import hmac
import os
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from auto_ontology.bootstrap import check_tenant
from auto_ontology.server import reads
from auto_ontology.tenancy import (
    UnknownTenantError,
    current_tenant,
    get_tenant,
    tenant_context,
)

#: Where the endpoint is mounted on the service. The tenant is the next path
#: segment (``/mcp/dacco``), taken off the path by :class:`TenantScope`.
MOUNT_PATH = "/mcp"

_INSTRUCTIONS = """\
This server exposes one tenant's ontology: a governed map from business terms \
to the tables and columns of that tenant's database. Use it to work out what a \
question means and how to write SQL for it; it does not run SQL.

Typical order:
1. `search_ontology` with the words of the question, to find the relevant \
terms, columns and named calculations.
2. `get_term` on each term that matters, for its columns (with the physical \
table and column behind each), its SQL attributes and its related terms.
3. `get_sql_attribute` when a named calculation exists for a measure: reuse \
its SQL rather than re-deriving the measure.
4. `find_term_path` to learn how two terms join; `describe_table` for a \
table's columns and foreign keys.

Call `check_readiness` first if results look empty: an ontology that has not \
been built yet answers every search with nothing.\
"""

mcp = FastMCP(name="auto-ontology", instructions=_INSTRUCTIONS)

_READ_ONLY = {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}

#: Bookkeeping fields that carry nothing an agent can act on. Dropped from tool
#: results, along with empty values, to keep them small: every byte here is
#: context the agent pays for on each call.
_NOISE = frozenset(
    {
        "zones", "tags", "owner_id", "created", "modified", "created_by",
        "modified_by", "name_certified", "description_certified", "certified",
        "certification", "description_suggestion", "metadata", "imported_id",
        "content_metadata", "source_metadata", "source_path", "document_type",
    }
)  # fmt: skip


def _slim(value: Any) -> Any:
    """*value* without bookkeeping fields and without empty values."""
    if isinstance(value, dict):
        slimmed = {key: _slim(item) for key, item in value.items() if key not in _NOISE}
        return {
            key: item for key, item in slimmed.items() if item not in (None, "", [], {})
        }
    if isinstance(value, list):
        return [_slim(item) for item in value]
    return value


@mcp.tool(annotations=_READ_ONLY)
def check_readiness() -> dict[str, Any]:
    """Whether this tenant's ontology is usable, and what it holds.

    Returns the tenant code, whether its store is ready, and counts of tables,
    terms and SQL attributes. Zero terms means the semantic layer has not been
    built: searches will find tables and columns but no business terms.
    """
    tenant = current_tenant()
    readiness = check_tenant(tenant)
    result: dict[str, Any] = {
        "tenant": tenant.code,
        "ready": readiness.ready,
        "problems": readiness.problems,
    }
    if readiness.ready:
        result["ontology"] = reads.ontology_summary()
    return result


@mcp.tool(annotations=_READ_ONLY)
def search_ontology(
    query: Annotated[
        str,
        Field(
            description="What to look for, in the words of the question.", min_length=1
        ),
    ],
    limit: Annotated[int, Field(description="Maximum results.", ge=1, le=50)] = 10,
    layers: Annotated[
        list[str] | None,
        Field(
            description=(
                "Collections to search: 'semantic' (terms, column attributes, "
                "SQL attributes) and/or 'data' (physical tables and columns). "
                "Default: both."
            )
        ),
    ] = None,
    labels: Annotated[
        list[str] | None,
        Field(
            description=(
                "Restrict results to these kinds: Term, ColumnAttribute, "
                "SqlAttribute, Table, Column. Default: all."
            )
        ),
    ] = None,
) -> dict[str, Any]:
    """Search the ontology by meaning and by name. Start here.

    Returns `hits`, nearest by meaning first (smaller `distance` is closer),
    and `name_matches`, which contain the query words in a name, description or
    synonym. Each result has an `id` and a `label`: pass a Term's id to
    `get_term`, a SqlAttribute's to `get_sql_attribute`, a Table's to
    `describe_table`.
    """
    try:
        result = reads.search_ontology(query, limit=limit, layers=layers, labels=labels)
    except (reads.UnknownLayerError, reads.VectorSearchError) as exc:
        raise ToolError(str(exc)) from exc
    return _slim(result)


@mcp.tool(annotations=_READ_ONLY)
def list_terms(
    search: Annotated[
        str | None, Field(description="Only terms whose name contains this.")
    ] = None,
    skip: Annotated[int, Field(description="Terms to skip, for paging.", ge=0)] = 0,
    limit: Annotated[int, Field(description="Maximum terms.", ge=1, le=200)] = 50,
) -> dict[str, Any]:
    """The glossary: every business term, with its description and synonyms.

    Returns `total` and a page of `items`. Use it to see what the ontology
    covers; use `search_ontology` to find the terms for a specific question.
    """
    from auto_ontology.dal.terms import count_terms, fetch_all_terms

    return {
        "total": count_terms(search=search),
        "items": _slim(fetch_all_terms(search=search, skip=skip, limit=limit)),
    }


@mcp.tool(annotations=_READ_ONLY)
def get_term(
    term_id: Annotated[str, Field(description="A term id, from a search or list.")],
) -> dict[str, Any]:
    """Everything about one term, enough to write SQL for it.

    Returns its description and synonyms, the table(s) it represents, its
    `column_attributes` (each with the physical table and column that holds
    it), its `sql_attributes` (named calculations with their SQL) and
    `related_terms` it can be joined to.
    """
    term = reads.term_detail(term_id)
    if term is None:
        raise ToolError(f"No term with id {term_id!r} in this tenant's ontology.")
    return _slim(term)


@mcp.tool(annotations=_READ_ONLY)
def find_term_path(
    term_id: Annotated[str, Field(description="The term to start from.")],
    other_term_id: Annotated[str, Field(description="The term to reach.")],
) -> dict[str, Any]:
    """How two terms join: the shortest route between them, hop by hop.

    Returns `path`, an ordered list of hops through tables and the columns
    that link them. An empty path means the ontology knows no join between the
    two; do not invent one.
    """
    from auto_ontology.dal.terms import find_term_link_path

    return {"path": _slim(find_term_link_path(term_id, other_term_id))}


@mcp.tool(annotations=_READ_ONLY)
def list_sql_attributes() -> list[dict[str, Any]]:
    """Every SQL attribute: a named, reviewed calculation such as a revenue measure.

    Each has a name, a description, the term that owns it and its SQL. Prefer
    one of these over writing a measure from scratch, so the same measure is
    computed the same way every time.
    """
    from auto_ontology.dal.sql_attributes import list_sql_attributes as fetch

    return _slim(fetch())


@mcp.tool(annotations=_READ_ONLY)
def get_sql_attribute(
    attribute_id: Annotated[str, Field(description="A SQL attribute id.")],
) -> dict[str, Any]:
    """One SQL attribute with its owning term and its SQL."""
    from auto_ontology.dal.sql_attributes import get_full_sql_attribute_by_id

    attribute = get_full_sql_attribute_by_id(attribute_id)
    if attribute is None:
        raise ToolError(
            f"No SQL attribute with id {attribute_id!r} in this tenant's ontology."
        )
    return _slim(attribute)


@mcp.tool(annotations=_READ_ONLY)
def list_tables() -> list[dict[str, Any]]:
    """Every table ingested from the tenant's database, with its schema and keys."""
    from auto_ontology.dal.datasources import fetch_sorted_tables

    return _slim(fetch_sorted_tables())


@mcp.tool(annotations=_READ_ONLY)
def describe_table(
    table_id: Annotated[str, Field(description="A table id, from a search or list.")],
) -> dict[str, Any]:
    """One physical table: its columns and types, foreign keys, and its term.

    Use the schema and table name returned here, exactly, when writing SQL.
    """
    table = reads.table_detail(table_id)
    if table is None:
        raise ToolError(f"No table with id {table_id!r} in this tenant's catalog.")
    return _slim(table)


class TenantScope:
    """ASGI middleware: bind each MCP request to the tenant in its URL.

    Runs before any MCP handling, so a request for an unknown tenant, or one
    without the API key, is refused with a plain HTTP status and never reaches
    a tool. For the rest it makes the tenant current for the whole request;
    the tools read it from there and have no other way to name a tenant.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        expected = os.environ.get("AUTO_ONTOLOGY_API_KEY", "")
        if expected:
            headers = dict(scope.get("headers") or [])
            supplied = headers.get(b"x-api-key", b"").decode("latin-1")
            if not supplied or not hmac.compare_digest(supplied, expected):
                response = JSONResponse(
                    {"detail": "Invalid or missing x-api-key"}, status_code=401
                )
                await response(scope, receive, send)
                return

        # The path below the mount is `/<tenant>` or `/<tenant>/`. The tenant
        # segment is moved onto `root_path`, so the MCP app underneath sees
        # its own root -- and `/mcp/dacco` and `/mcp/dacco/` are one endpoint,
        # with no redirect for a client to follow on a POST.
        root_path = scope.get("root_path", "")
        code, _, rest = scope["path"][len(root_path) :].strip("/").partition("/")
        try:
            tenant = get_tenant(code)
        except UnknownTenantError:
            response = JSONResponse(
                {"detail": f"Unknown tenant {code!r}"}, status_code=404
            )
            await response(scope, receive, send)
            return

        tenant_root = f"{root_path}/{code}"
        scope = {
            **scope,
            "root_path": tenant_root,
            "path": f"{tenant_root}/{rest}",
        }
        scope.pop("raw_path", None)

        with tenant_context(tenant):
            await self.app(scope, receive, send)


def create_mcp_app() -> Any:
    """The MCP ASGI app, to mount at :data:`MOUNT_PATH`.

    Its ``lifespan`` must be entered by the host application.
    """
    from starlette.middleware import Middleware

    return mcp.http_app(
        path="/",
        stateless_http=True,
        json_response=True,
        middleware=[Middleware(TenantScope)],
    )
