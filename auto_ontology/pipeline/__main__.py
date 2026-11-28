# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the pipeline from the command line.

    uv run python -m auto_ontology.pipeline                    # every tenant
    uv run python -m auto_ontology.pipeline --tenant dacco
    uv run python -m auto_ontology.pipeline --tenant dacco --no-compile
    uv run python -m auto_ontology.pipeline --tenant dacco --no-ingest

Each tenant's store is provisioned first when ``AUTO_CREATE_TENANT_SCHEMAS``
allows it, and otherwise only checked; a tenant that is not ready is skipped.
"""

from __future__ import annotations

import argparse
import logging

from auto_ontology.env import load_env

load_env()


def main(argv: list[str] | None = None) -> int:
    from auto_ontology.bootstrap import ensure_tenant
    from auto_ontology.pipeline.runner import run_pipeline
    from auto_ontology.tenancy import get_tenant, list_tenants

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--tenant",
        action="append",
        help="Tenant code; repeatable. Default: every tenant in TENANTS.",
    )
    parser.add_argument("--no-ingest", action="store_true", help="Skip ingestion.")
    parser.add_argument(
        "--no-compile", action="store_true", help="Skip semantic compilation."
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    tenants = (
        [get_tenant(code) for code in args.tenant] if args.tenant else list_tenants()
    )
    if not tenants:
        parser.error("no tenants configured: set TENANTS or pass --tenant")

    failed = False
    for tenant in tenants:
        readiness = ensure_tenant(tenant)
        if not readiness.ready:
            failed = True
            continue
        result = run_pipeline(
            tenant,
            ingest=not args.no_ingest,
            compile=False if args.no_compile else None,
        )
        failed = failed or not result.ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
