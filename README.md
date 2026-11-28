<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Auto Ontology

A multi-tenant ontology layer over PostgreSQL.

For each tenant it reads a source schema, builds an ontology from it — business
terms, the columns that hold them, how tables join, named calculations — and
stores that ontology with its embeddings in pgvector. An agent that lives
elsewhere connects over [MCP](#connect-an-agent-mcp), or REST, and reads the
ontology to ground its questions in the tenant's data.

This repository is only that layer. It has no UI and no built-in answering
agent, and it talks to model endpoints you host.

- **One source type:** PostgreSQL.
- **One store:** PostgreSQL 17 with pgvector.
- **Tenant isolation by schema:** each tenant's source tables and its ontology
  live in schemas named after the tenant code (`dacco`, `greenco`).
- **Models:** any OpenAI-compatible chat and embedding endpoints.

## How it works

```mermaid
flowchart LR
  agent["Your agent"]
  subgraph svc["Auto Ontology service (FastAPI, :3001)"]
    direction TB
    mcp["/mcp/{tenant}: read-only MCP tools"]
    api["/api/tenants/{tenant}/...: REST"]
    pipe["Pipeline: ingest, then compile"]
  end
  subgraph src["Source database (read)"]
    direction TB
    s1[("schema dacco")]
    s2[("schema greenco")]
  end
  subgraph store["Ontology database (pg17 + pgvector)"]
    direction TB
    o1[("schema dacco: catalog, semantic layer, vectors")]
    o2[("schema greenco: catalog, semantic layer, vectors")]
  end
  models["Model endpoints: chat + embeddings (OpenAI-compatible)"]
  agent --> mcp
  agent -.-> api
  mcp --> store
  api --> store
  pipe -- "tables, columns, keys, samples" --> src
  pipe --> store
  pipe --> models
  mcp -- "embed the query" --> models
```

A pipeline run for a tenant has two steps:

| Step | What it does | Calls |
| --- | --- | --- |
| **Ingest** | Reads the tenant's source schema — tables, columns, primary and foreign keys, views — writes the catalog to the tenant's ontology schema, and embeds each table and column. | Embedding model |
| **Compile** | Builds the semantic layer over the catalog: a term per table with a description and synonyms, a column attribute per column, semantic foreign keys (declared ones, plus inferred ones confirmed against the data), and SQL attributes. Each node is embedded as it is written. | Chat model, embedding model |

Compilation only processes tables that do not have a term yet, so re-running it
keeps what is already there.

What a tenant's ontology schema holds:

| Element | Tables | Meaning |
| --- | --- | --- |
| Catalog | `catalog_database`, `catalog_schema`, `catalog_table`, `catalog_column`, `column__foreign_key` | The source schema as ingested |
| Term | `term`, `table__term` | A business concept and the table that represents it |
| Column attribute | `column_attribute`, `column__has_attribute` | A term's property, mapped to a physical column |
| Semantic foreign key | `column__semantic_fk` | How terms connect; the join paths |
| SQL attribute | `sql_attribute`, `sql_attribute__sql` | A named calculation, as reviewed SQL |
| Vectors | `data_objects_layer`, `semantic_layer` | pgvector tables: one row per catalog node, one per semantic node |

## Tenants

Tenants are configured in the environment. A tenant code is case-insensitive
(`Dacco` and `dacco` are one tenant) and is also the default name of both of its
schemas.

```dotenv
TENANTS=dacco,greenco

# Shared defaults
SOURCE_DATABASE_URL=postgresql://reader:...@source-host:5432/source
ONTOLOGY_DATABASE_URL=postgresql://writer:...@vector-host:5432/ontology
```

Any tenant can be pointed somewhere else — its own database, or a schema not
named after its code:

| Variable | Default |
| --- | --- |
| `TENANT_<CODE>_SOURCE_DATABASE_URL` | `SOURCE_DATABASE_URL` |
| `TENANT_<CODE>_ONTOLOGY_DATABASE_URL` | `ONTOLOGY_DATABASE_URL`, else built from `POSTGRES_*` |
| `TENANT_<CODE>_SOURCE_SCHEMA` | the tenant code |
| `TENANT_<CODE>_ONTOLOGY_SCHEMA` | the tenant code |
| `TENANT_<CODE>_TABLE_ALLOW_REGEX` / `_TABLE_DENY_REGEX` | none: ingest every table in the source schema |

Isolation does not depend on a tenant filter in each query. Every connection to
a tenant's store has `search_path` pinned to that tenant's schema, the table
definitions carry no schema of their own, and each tenant's vector tables are
separate tables in its schema. A tenant's source connector only introspects its
source schema.

Two configurations are refused at startup: a tenant whose source and ontology
resolve to the same schema of the same database, and two tenants sharing one
ontology schema.

### Schema and table creation

By default the service creates what a tenant's store needs, on startup and
before a pipeline run: the schema, the `vector` and `pg_trgm` extensions, the
catalog and semantic tables (Alembic migrations, one history per tenant
schema), and the two pgvector tables.

Set **`AUTO_CREATE_TENANT_SCHEMAS=false`** where each tenant's database is
provisioned ahead of time. The service then issues no DDL at all. It verifies
each tenant's schema instead, and reports a tenant whose schema is missing or
from another build as not ready (`GET /api/health`, `GET
/api/tenants/{tenant}/status`) while it keeps serving the others.

To build a tenant's database by hand, print the exact SQL and run it as whoever
owns the database:

```bash
uv run python -m auto_ontology.bootstrap --print-ddl --tenant dacco > dacco.sql
uv run python -m auto_ontology.bootstrap --check      # verify, create nothing
```

The vector tables are created with `EMBED_DIMENSIONS` columns; a prebuilt table
keeps whatever width it was built with, which must match the embedding model.

## Quickstart

This brings up the two demo tenants, `dacco` (an industrial equipment
distributor) and `greenco` (a renewable energy operator), on synthetic data.
You need [uv](https://docs.astral.sh/uv/) and Docker with Compose v2.

1. Configure and start Postgres:

   ```bash
   cp .env.example .env        # then set POSTGRES_PASSWORD and the two URLs to match
   docker compose up -d --wait postgres
   uv sync
   ```

2. Seed the source schemas — 10 business tables per tenant:

   ```bash
   uv run python -m dev_tools.seed.source
   ```

3. Provision each tenant's ontology schema:

   ```bash
   uv run python -m auto_ontology.bootstrap
   ```

4. Build the ontology. With your model endpoints set in `.env`
   (`DEFAULT_MODELS_*`, `EMBED_*`), run the real pipeline:

   ```bash
   uv run python -m auto_ontology.pipeline
   ```

   Without model endpoints, use the local stand-ins instead: a lexical mock for
   embeddings, and a hand-written semantic layer in place of compilation.

   ```bash
   EMBED_DIMENSIONS=1024 uv run python -m dev_tools.mock_embeddings &   # :8089
   export EMBED_ENDPOINT=http://localhost:8089/v1 EMBED_MODEL=mock-hash-embedding
   uv run python -m auto_ontology.pipeline --no-compile   # real ingestion
   uv run python -m dev_tools.seed.ontology               # synthetic terms and metrics
   ```

   The mock embeds by shared words, not by meaning, and
   `dev_tools.seed.ontology` replaces a tenant's semantic layer. Both are for
   development only.

5. Start the service and read the ontology:

   ```bash
   uv run python -m auto_ontology.server

   curl -s localhost:3001/api/tenants/dacco/status
   curl -s 'localhost:3001/api/tenants/dacco/terms?limit=5'
   curl -s -X POST localhost:3001/api/tenants/dacco/search \
     -H 'Content-Type: application/json' \
     -d '{"query": "revenue after discounts", "limit": 5}'
   ```

   The same search against `greenco` returns only GreenCo's nodes. An agent
   connects to `http://localhost:3001/mcp/dacco`; see
   [Connect an agent](#connect-an-agent-mcp).

To run the service in a container instead, `docker compose up -d --build`; the
image's entrypoint also takes `pipeline` and `bootstrap` (with their
arguments) in place of the default `server`.

## Connect an agent (MCP)

The service is its own [MCP](https://modelcontextprotocol.io) server. Each
tenant has an endpoint, over streamable HTTP:

```text
http://<service>:3001/mcp/<tenant>        e.g. http://localhost:3001/mcp/dacco
```

Point the agent's MCP client at that URL. For a client configured with JSON:

```json
{
  "mcpServers": {
    "dacco-ontology": {
      "url": "http://localhost:3001/mcp/dacco",
      "headers": { "x-api-key": "<AUTO_ONTOLOGY_API_KEY, if one is set>" }
    }
  }
}
```

**The tenant is fixed by the URL, not chosen by the model.** No tool takes a
tenant argument, so nothing in a prompt can steer an agent that serves Dacco
into GreenCo's ontology; an agent that serves both is given both URLs, as two
servers. An unknown tenant is a 404 before any tool runs.

| Tool | Returns |
| --- | --- |
| `check_readiness` | Whether the tenant's ontology is usable, and what it holds |
| `search_ontology` | Terms, columns and named calculations matching a question, by meaning and by name |
| `list_terms` | The glossary, paged |
| `get_term` | One term: its tables, its columns with the physical column behind each, its SQL attributes, related terms |
| `find_term_path` | How two terms join, hop by hop |
| `list_sql_attributes`, `get_sql_attribute` | Named calculations with their SQL |
| `list_tables`, `describe_table` | Physical tables: columns, types, foreign keys, and the term each represents |

Every tool is read-only, and none of them runs SQL against the source: the
agent gets what it needs to write a query, and runs it with its own
connection. Starting a pipeline run or resetting a semantic layer is an
operator action and stays on the REST API.

The endpoint is stateless, so it needs no session affinity behind a load
balancer. `MCP_ENABLED=false` turns it off.

## API

Interactive docs are served at `/api/docs`, and the spec at
`/api/openapi.json`. Everything that touches data is under
`/api/tenants/{tenant}`; an unknown tenant is a 404.

| Method and path | Purpose |
| --- | --- |
| `GET /api/health/live` | Liveness; checks nothing |
| `GET /api/health` | Readiness of every tenant's store; 503 if any is not ready |
| `GET /api/tenants` | Configured tenants and their pipeline state |
| `GET /api/tenants/{t}/status` | Readiness, pipeline state, and counts of what the ontology holds |
| `POST /api/tenants/{t}/pipeline/run` | Start a run in the background. Body: `{"ingest": true, "compile": true}`. 409 if one is running |
| `POST /api/tenants/{t}/pipeline/stop` | Stop the running compilation at the next table |
| `POST /api/tenants/{t}/semantic/reset` | Delete the semantic layer and its vectors; keeps the catalog |
| `GET /api/tenants/{t}/tables` | Ingested tables |
| `GET /api/tenants/{t}/tables/{id}` | A table: columns, foreign keys, joins, its term |
| `GET /api/tenants/{t}/terms` | The glossary, paged (`search`, `skip`, `limit`) |
| `GET /api/tenants/{t}/terms/{id}` | A term: its tables, column attributes, SQL attributes, related terms |
| `GET /api/tenants/{t}/terms/{id}/path/{other}` | The join route between two terms |
| `GET /api/tenants/{t}/sql-attributes` | Every SQL attribute with its SQL |
| `GET /api/tenants/{t}/sql-attributes/{id}` | One SQL attribute |
| `POST /api/tenants/{t}/search` | Search by meaning (pgvector) and by name |

`POST .../search` takes `query`, `limit`, `layers` (`semantic`, `data`),
`labels` (for example `["Term", "SqlAttribute"]`) and `include_name_matches`.
It returns `hits`, nearest first with a `distance`, and `name_matches`,
substring matches on names, descriptions and term synonyms.

Set `AUTO_ONTOLOGY_API_KEY` to require that value in an `x-api-key` header on
every tenant route and on the MCP endpoint. Without it there is no authentication, so keep the service
on a private network.

## Models

The service calls OpenAI-compatible endpoints and has no built-in ones. Each
role reads `<ROLE>_ENDPOINT`, `<ROLE>_MODEL` and `<ROLE>_API_KEY`, falling back
to `DEFAULT_MODELS_<FIELD>`; leave a key empty for an endpoint that needs none.

| Role | Used for | Required |
| --- | --- | --- |
| `REASONING` | Every LLM step of compilation | For compilation |
| `NON_REASONING` | Lighter calls; falls back to `REASONING` | No |
| `EMBED` | Embedding catalog and semantic nodes, and search queries | Yes |
| `RERANK` | Choosing the owning term of a bridge-table metric | No |

Settings that matter with self-hosted models:

- `EMBED_DIMENSIONS` — the embedding width, used when a vector table is created.
- `EMBED_QUERY_PREFIX`, `EMBED_PASSAGE_PREFIX` — for asymmetric embedding
  models that expect a prefix.
- `LLM_STRUCTURED_OUTPUT_METHOD` — `json_schema` (default), `function_calling`
  or `json_mode`, for a server that supports only one.
- `LLM_SEND_TEMPERATURE=false` — for a model that rejects a temperature.

Model endpoints are read when the process starts.

Every other setting is documented in [`.env.example`](./.env.example).

## Running the pipeline

- **On demand:** `POST /api/tenants/{tenant}/pipeline/run`, or the CLI
  (`uv run python -m auto_ontology.pipeline --tenant dacco`).
- **At startup and on a timer:** `PIPELINE_RUN_ON_STARTUP=true` and
  `PIPELINE_INTERVAL_HOURS=24`. Both are off by default.
- **Without a language model:** `SEMANTIC_COMPILATION_ENABLED=false`, or
  `--no-compile`, ingests and embeds the catalog only.

Tenants run independently, and a tenant never has two runs at once. Run state
is held in memory by one service process, so run a single replica, or trigger
runs from the CLI in a job.

Query history is not ingested unless `INGEST_QUERY_HISTORY=true`.
`pg_stat_activity` shows the statements of every session in a database, so with
tenants sharing a source database one tenant's ingest would otherwise read
another's query text.

## Development

```bash
uv run ruff check auto_ontology alembic dev_tools conftest.py
uv run ruff format --check auto_ontology alembic dev_tools conftest.py
POSTGRES_USER=... POSTGRES_PASSWORD=... uv run pytest auto_ontology dev_tools -q
```

The suite needs a Postgres with pgvector it can create databases on; without
`POSTGRES_USER` the database-backed tests skip. It runs as its own tenant,
`pytest_tenant`, and touches no other schema. See
[CONTRIBUTING.md](./CONTRIBUTING.md).

| Path | What it is |
| --- | --- |
| `auto_ontology/tenancy.py` | Tenant configuration and the current-tenant context |
| `auto_ontology/bootstrap.py` | Provisioning and verifying tenant schemas |
| `auto_ontology/pipeline/` | Ingest, run tracking, the pipeline runner and its CLI |
| `auto_ontology/server/` | The FastAPI app: REST routes (`routes.py`), MCP tools (`mcp.py`), the reads both share (`reads.py`) |
| `auto_ontology/connectors/` | The PostgreSQL source connector |
| `auto_ontology/catalog/` | Source introspection and the catalog write |
| `auto_ontology/semantic/` | Semantic compilation |
| `auto_ontology/dal/` | The store: table definitions, pooled engines, queries |
| `auto_ontology/vdb/` | pgvector tables |
| `alembic/` | The per-tenant schema migrations |
| `dev_tools/` | Synthetic source data, a synthetic ontology, a mock embedding server |

## License

Apache-2.0. See [LICENSE](./LICENSE) and
[THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
