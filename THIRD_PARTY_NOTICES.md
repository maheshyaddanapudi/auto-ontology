<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Third-Party Notices

Auto-Ontology — Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.

This product includes the third-party open-source software listed below.
The complete text of each license referenced here is reproduced in the
`licenses/` folder of the corresponding upstream project, or is available
at the URL provided. Inclusion of an OSS component on this list does not
imply that the component is statically or dynamically linked into every
build artifact — see `pyproject.toml` and the `Dockerfile` for the actual
dependency graph.

---

## Backend (Python — `pyproject.toml`)

| Component | Version | License | Project URL |
| --- | --- | --- | --- |
| Alembic | >=1.19.1 | MIT | https://github.com/sqlalchemy/alembic |
| FastAPI | >=0.141.1 | MIT | https://github.com/fastapi/fastapi |
| FastMCP | >=3.2.4,<4 | Apache-2.0 | https://github.com/jlowin/fastmcp |
| HTTPX | >=0.28.1 | BSD-3-Clause | https://github.com/encode/httpx |
| langchain-core | >=1.6.1 | MIT | https://github.com/langchain-ai/langchain |
| langchain-openai | >=1.3.0 | MIT | https://github.com/langchain-ai/langchain |
| langchain-postgres | >=0.0.17 | MIT | https://github.com/langchain-ai/langchain-postgres |
| NumPy | >=2.5.2 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | https://github.com/numpy/numpy |
| openai | >=2.44.0,<3 | Apache-2.0 | https://github.com/openai/openai-python |
| pandas | >=2.3.3,<3 | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| psycopg (`psycopg[binary]`) | >=3.3.4 | LGPL-3.0-only — see note below | https://github.com/psycopg/psycopg |
| psycopg-pool | >=3.3.1 | LGPL-3.0-only | https://github.com/psycopg/psycopg |
| Pydantic | >=2.13.5 | MIT | https://github.com/pydantic/pydantic |
| python-dotenv | >=1.2.3 | BSD-3-Clause | https://github.com/theskumar/python-dotenv |
| Requests | >=2.34.2 | Apache-2.0 | https://github.com/psf/requests |
| SQLAlchemy | >=2.0.52 | MIT | https://github.com/sqlalchemy/sqlalchemy |
| SQLGlot | >=30.17.0 | MIT | https://github.com/tobymao/sqlglot |
| tqdm | >=4.70.0 | MPL-2.0 AND MIT | https://github.com/tqdm/tqdm |
| Uvicorn (`uvicorn[standard]`) | >=0.52.4 | BSD-3-Clause | https://github.com/Kludex/uvicorn |

The `binary` extra installs the `psycopg-binary` wheel, which bundles
prebuilt native libraries rather than linking the system ones. Those carry
their own licenses and are redistributed inside any image built from this
repo: libpq (PostgreSQL License), OpenSSL 3 (Apache-2.0), MIT Kerberos
(MIT-style), and OpenLDAP (OpenLDAP Public License). Building against a
system libpq instead — `psycopg[c]` or plain `psycopg` — avoids bundling
them.

### Backend development dependencies (not redistributed)

| Component | Version | License | Project URL |
| --- | --- | --- | --- |
| pytest | >=9.1.1 | MIT | https://github.com/pytest-dev/pytest |
| Ruff | >=0.16.5 | MIT | https://github.com/astral-sh/ruff |

## License texts

- **Mozilla Public License 2.0 (MPL-2.0)** — https://www.mozilla.org/MPL/2.0/
- **Apache License 2.0** — see [`LICENSE`](./LICENSE) in this repository, or
  https://www.apache.org/licenses/LICENSE-2.0.
- **MIT License** — https://opensource.org/license/mit/
- **BSD 3-Clause "New" or "Revised" License** — https://opensource.org/license/bsd-3-clause/
- **GNU Lesser General Public License v3.0 only (LGPL-3.0-only)** —
  https://www.gnu.org/licenses/lgpl-3.0.html
- **PostgreSQL License** — https://opensource.org/license/postgresql/
- **OpenLDAP Public License** — https://www.openldap.org/software/release/license.html

The Apache 2.0 license under which Auto-Ontology is distributed is fully compatible
with each of the licenses listed above when those components are used as
unmodified upstream dependencies. If you redistribute any modified copy of
a third-party component, you must preserve and follow the terms of that
component's original license in addition to the terms of `LICENSE`.

---

## Updating this file

The tables above list the **direct** dependencies declared in
`pyproject.toml`, not the full transitive closure. When adding, removing,
or upgrading a direct dependency, update the corresponding row in the same
change. For the resolved closure and its pinned versions, see `uv.lock`.
