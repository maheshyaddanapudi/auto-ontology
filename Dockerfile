# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# Auto Ontology service image
# ---------------------------------------------------------------------------
# Build:
#
#   docker build -t auto-ontology:latest .
#
# Run:
#
#   docker run --rm -p 3001:3001 --env-file .env auto-ontology:latest
#   docker run --rm --env-file .env auto-ontology:latest pipeline --tenant dacco
#   docker run --rm --env-file .env auto-ontology:latest bootstrap --print-ddl
#
# ---------------------------------------------------------------------------

# The image ships uv's managed CPython, and each uv release only knows the
# patch releases that existed when it was cut, so bump both together. 3.12.16
# needs uv >= 0.13; the build fails if uv cannot install the pinned version.
ARG PYTHON_VERSION=3.12.16
ARG UV_VERSION=0.13.7
ARG BASE_IMG=nvcr.io/nvidia/base/ubuntu
ARG BASE_IMG_TAG=jammy-20250619

############################
# Stage 1: builder
############################
FROM $BASE_IMG:$BASE_IMG_TAG AS builder

ARG PYTHON_VERSION
ARG UV_VERSION

# UV_PYTHON overrides .python-version ("3.12", for local development), so the
# image gets exactly PYTHON_VERSION rather than whatever 3.12.x uv defaults to.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON=${PYTHON_VERSION}

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        libpq-dev \
 && rm -rf /var/lib/apt/lists/*

# Install uv without introducing a non-NVIDIA build stage.
RUN curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" \
        -o /tmp/install-uv.sh \
 && env UV_UNMANAGED_INSTALL=/usr/local/bin sh /tmp/install-uv.sh \
 && rm /tmp/install-uv.sh

WORKDIR /app

# Copy lock + project metadata first to maximise layer caching.
COPY pyproject.toml uv.lock .python-version ./

# Resolve and install the dependency closure into /opt/venv.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project

############################
# Stage 2: runtime
############################
FROM $BASE_IMG:$BASE_IMG_TAG AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    PORT=3001

# The pinned base image predates later Ubuntu security fixes (libssl3, gpgv,
# ...), so apply them before installing anything on top.
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && apt-get install -y --no-install-recommends \
        ca-certificates \
        libpq5 \
        tini \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 1000 auto_ontology \
 && useradd  --system --uid 1000 --gid auto_ontology --home /app --shell /usr/sbin/nologin auto_ontology

WORKDIR /app

COPY --from=builder /opt/python /opt/python
COPY --from=builder /opt/venv /opt/venv
COPY --chown=auto_ontology:auto_ontology auto_ontology/ ./auto_ontology/
COPY --chown=auto_ontology:auto_ontology pyproject.toml ./
# The per-tenant schema migrations, applied by `auto_ontology.bootstrap`.
COPY --chown=auto_ontology:auto_ontology alembic/ ./alembic/
COPY --chown=auto_ontology:auto_ontology alembic.ini ./

# Dispatcher entrypoint: selects between the service, a one-shot pipeline
# run and tenant provisioning based on the first arg; the rest are passed
# through. Defaults to the service.
COPY --chmod=0755 <<'EOF' /usr/local/bin/entrypoint.sh
#!/bin/sh
set -e
mode="${1:-server}"
[ "$#" -gt 0 ] && shift
case "$mode" in
  server)
    # The service: per-tenant pipeline control and ontology reads on $PORT.
    exec python -m auto_ontology.server
    ;;
  pipeline)
    # One-shot: ingest and compile, e.g. `pipeline --tenant dacco`.
    exec python -m auto_ontology.pipeline "$@"
    ;;
  bootstrap)
    # Provision or verify tenant schemas, e.g. `bootstrap --print-ddl`.
    exec python -m auto_ontology.bootstrap "$@"
    ;;
  *)
    echo "Unknown mode: $mode" >&2
    echo "Usage: docker run <image> [server|pipeline|bootstrap] [args...]" >&2
    exit 2
    ;;
esac
EOF

# License and attribution files.
COPY LICENSE THIRD_PARTY_NOTICES.md OPEN_SOURCE_NOTICE /licenses/

USER auto_ontology

EXPOSE 3001

# `/api/health/live`, not `/api/health`. The latter is the *readiness* probe:
# it queries Postgres and returns 503 when the database is unreachable. Docker
# has no notion of readiness -- HEALTHCHECK produces one binary container state
# -- so pointing it there makes a database blip, or one tenant whose schema
# is not provisioned yet, mark this container unhealthy while it is serving
# every other tenant perfectly well.
#
# Restarting this process cannot fix an unreachable database, which is the whole
# reason the two are split. Readiness stays available on /api/health for the
# things that can act on it.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{__import__(\"os\").environ.get(\"PORT\",\"3001\")}/api/health/live', timeout=3).status == 200 else 1)"

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["server"]
