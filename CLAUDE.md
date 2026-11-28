# Auto-Ontology

Multi-tenant ontology layer: a FastAPI service (`/auto_ontology`) that ingests
each tenant's PostgreSQL schema, compiles a semantic layer over it, and stores
it in pgvector. No UI; the agent that consumes it lives elsewhere. Start with
[`README.md`](./README.md).

## Dev Commands

All commands run from the repo root:

| Command | Description |
|---|---|
| `uv run uvicorn auto_ontology.server.__main__:create_app --factory --reload --host 127.0.0.1 --port 3001` | Start the service on :3001 with hot reload |
| `uv run python -m auto_ontology.server` | Start the service on :3001 without reload (what the container runs) |
| `uv run python -m auto_ontology.bootstrap` | Provision every tenant's ontology schema (`--check`, `--print-ddl`, `--tenant`) |
| `uv run python -m auto_ontology.pipeline` | Ingest and compile every tenant (`--tenant`, `--no-ingest`, `--no-compile`) |
| `uv run python -m dev_tools.seed.source` | Seed synthetic source schemas for the demo tenants |
| `uv run python -m dev_tools.seed.ontology` | Seed a synthetic semantic layer (replaces the tenant's) |
| `uv run python -m dev_tools.mock_embeddings` | Local lexical stand-in for the embedding endpoint (:8089) |

The app factory is `create_app()` in `auto_ontology/server/__main__.py`. REST
routes live in `auto_ontology/server/routes.py`, MCP tools in
`auto_ontology/server/mcp.py` (mounted at `/mcp/<tenant>`), and the composite
reads both of them serve in `auto_ontology/server/reads.py`.

## Tenancy Rules

- **Everything that touches the store runs inside `tenant_context(...)`**
  (`auto_ontology/tenancy.py`). `current_tenant()` raises outside one; there is
  no default tenant, on purpose.
- **Never name a schema in a query or on a table.** A tenant's connections have
  `search_path` pinned to its schema (`auto_ontology/dal/session.py`), and the
  table metadata is unqualified so the same definitions serve every tenant.
  Qualifying a table, or filtering by a tenant column, breaks that.
- **Use `TenantThreadPoolExecutor`, not `ThreadPoolExecutor`.** A worker thread
  starts with no tenant; the tenant-aware pool carries it over.
  `asyncio.to_thread` already copies it. A bare `threading.Thread` does not.
- **An MCP tool never takes a tenant argument.** The tenant is the one in the
  connection's URL, bound by `TenantScope` in `server/mcp.py`. A model picks
  tool arguments, so a tenant argument would let a prompt cross tenants.
- **MCP tools are read-only.** Anything that writes or runs the pipeline is a
  REST route. A new read goes in `reads.py` so REST and MCP answer alike.
- **Route handlers enter `tenant_context` themselves**, inside the handler. A
  FastAPI dependency cannot: it runs in a different worker thread.
- **Process-wide caches are keyed by tenant** (engines, source connectors,
  retrievers, the cancellation flag). A new cache must be too.
- **All DDL goes through `auto_ontology/bootstrap.py`** and respects
  `AUTO_CREATE_TENANT_SCHEMAS`. With it off the service must issue no DDL at
  all — do not add a `CREATE ... IF NOT EXISTS` on a write path.

## Backend Rules

- **The store is Postgres.** `auto_ontology/dal/` queries it with SQLAlchemy Core (no ORM); `auto_ontology/dal/schema.py` is the single source of truth for the schema and `auto_ontology/dal/session.py` owns the pooled engines, one per tenant. Schema changes go through Alembic — `uv run alembic -x tenant=<code> revision --autogenerate -m "..."` against a provisioned tenant — never by hand-editing a migration that has been applied. Several column types and constraints are deliberate and non-obvious — read the comments in `schema.py` before changing a table.
- **The vector tables are not in the Alembic metadata.** Their one definition is `vector_table_ddl` in `auto_ontology/vdb/postgres.py`.
- **The only source connector is PostgreSQL** (`auto_ontology/connectors/postgres.py`), limited to the tenant's source schema.
- **Model clients are plain OpenAI-compatible.** No vendor-specific request fields by default, and an API key is always optional.
- **Formatting/Linting**: Run `uv run ruff check auto_ontology/ alembic/ dev_tools/ conftest.py` and `uv run ruff format auto_ontology/ alembic/ dev_tools/ conftest.py` from repo root before committing.
- **Dependencies**: Managed with `uv`. Add dependencies via `uv add`, not pip. Do not edit `pyproject.toml` manually for deps.
- **API prefix**: All routes under `/api/`; tenant data under `/api/tenants/{tenant}/`.
- **Type hints**: Required on all function signatures.
- **Exception handlers**: Use plain `def` (not `async def`) for `@app.exception_handler` functions. They perform no async I/O, so synchronous handlers are preferred.
- **Blocking I/O in routes**: Handlers are plain `def` so FastAPI dispatches the synchronous DAL, vector-store and embedding calls to a worker thread, not the event loop. Keep that when adding a route.

## Git

- Commit messages: concise imperative style, no `Co-Authored-By` trailers.
- Sign off every commit (`git commit -s`). The `DCO` check fails a PR to `main` if any commit lacks a `Signed-off-by:` trailer. The check skips merge commits and commits whose author email is a `[bot]@users.noreply.github.com` address, so it does not guarantee a sign-off on every commit.
- Branch from `main`.

### Opening a PR

**A PR is not done until every GitHub Actions workflow passes.** After opening
one, poll `gh pr checks <number>` until no check is pending, then fix whatever
failed and push again — repeat until the run is green. Report the final state
honestly; do not hand back a PR with unexamined or failing checks.

Run these locally first — they are the same gates CI applies, and catching a
failure here costs seconds instead of a CI round-trip:

| Check | Command | Catches |
|---|---|---|
| Ruff | `uv run ruff check auto_ontology/ alembic/ dev_tools/ conftest.py && uv run ruff format --check auto_ontology/ alembic/ dev_tools/ conftest.py` | Lint/format |
| Pytest | `POSTGRES_USER=... POSTGRES_PASSWORD=... uv run pytest auto_ontology dev_tools -q` | Tests; the database-backed ones **skip** without `POSTGRES_USER`, and CI fails on any skip |
| Schema drift | `uv run python -m auto_ontology.bootstrap && uv run alembic -x tenant=<code> check` | A `schema.py` change with no migration |
