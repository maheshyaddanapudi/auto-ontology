# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vector store access -- the data-layer and semantic-layer collections.

Both collections are tables in the **current tenant's schema** of its ontology
database, beside the catalog and semantic tables. A store built here can only
see that tenant's vectors: the table it reads is schema-qualified with the
tenant's schema, so there is no cross-tenant filter to get wrong.
"""

from __future__ import annotations

from auto_ontology.dal.session import search_path
from auto_ontology.tenancy import Tenant, auto_create_enabled, current_tenant
from auto_ontology.vdb.postgres import PostgresVDB

#: One vector per catalog node (table or column).
DATA_VDB_COLLECTION: str = "data_objects_layer"
#: One vector per semantic node (term, column attribute, SQL attribute).
SEMANTIC_VDB_COLLECTION: str = "semantic_layer"

VDB_COLLECTIONS: tuple[str, ...] = (DATA_VDB_COLLECTION, SEMANTIC_VDB_COLLECTION)


def get_vdb(
    *,
    database_name: str | None = None,
    collection_name: str = DATA_VDB_COLLECTION,
    reset: bool = False,
    tenant: Tenant | None = None,
) -> PostgresVDB:
    """Build a PostgresVDB over *tenant*'s collection (default: current tenant).

    When database_name is provided, the VDB will use it to reset old embeddings
    for the given source database.
    """
    tenant = tenant or current_tenant()
    kwargs: dict = {
        "connection_string": tenant.store_url,
        "collection_name": collection_name,
        "schema_name": tenant.schema,
        "search_path": search_path(tenant),
        "allow_create": auto_create_enabled(),
    }
    if database_name:
        kwargs["database_name"] = database_name
    return PostgresVDB(reset=reset, **kwargs)


def get_data_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> PostgresVDB:
    """Build a PostgresVDB for the data layer (tables and columns)."""
    return get_vdb(database_name=database_name, reset=reset)


def get_semantic_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> PostgresVDB:
    """Build a PostgresVDB for the semantic layer."""
    return get_vdb(
        database_name=database_name,
        collection_name=SEMANTIC_VDB_COLLECTION,
        reset=reset,
    )
