# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seed a synthetic semantic layer for the demo tenants.

The real semantic layer is written by compilation, which needs a language
model. This writes a hand-authored one instead -- for the datasets
``dev_tools.seed.source`` creates -- so the stored ontology and the read API
can be exercised without one:

* a **term** per table, with a description and synonyms,
* a **column attribute** per column, mapped to its physical column,
* a **semantic foreign key** per declared foreign key, and
* a few **SQL attributes** (named calculations) per tenant.

It goes through the same write path compilation uses (``upsert_table_term``,
``merge_column_attribute``, ``merge_semantic_fk``, ``create_sql_attribute``)
and embeds every node into the tenant's pgvector table, so what lands in the
store has exactly the shape a compiled ontology has. Only the *content* is
synthetic.

Run it after the catalog has been ingested::

    uv run python -m dev_tools.seed.source
    uv run python -m auto_ontology.pipeline --no-compile
    uv run python -m dev_tools.seed.ontology            # every seedable tenant
    uv run python -m dev_tools.seed.ontology --tenant dacco

Embedding uses the configured ``EMBED_*`` endpoint (``dev_tools.mock_embeddings``
works).

**Each run replaces the tenant's semantic layer** for the seeded database --
terms, attributes, SQL attributes and their vectors are deleted and rewritten,
so running it twice leaves one copy. Do not run it against a tenant whose
ontology was compiled for real.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field

from sqlalchemy import select

from auto_ontology.env import load_env
from auto_ontology.tenancy import Tenant, get_tenant, list_tenants, tenant_context

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TermSpec:
    """The term one table represents."""

    name: str
    description: str
    synonyms: tuple[str, ...] = ()
    #: column name -> description, for the columns worth explaining.
    columns: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MetricSpec:
    """A SQL attribute: a named calculation owned by a term."""

    table: str
    name: str
    description: str
    expression: str


# ---------------------------------------------------------------------------
# Dacco
# ---------------------------------------------------------------------------

DACCO_TERMS: dict[str, TermSpec] = {
    "customers": TermSpec(
        "Customer",
        "A business that buys industrial equipment from Dacco. Carries its "
        "industry, size segment, location, credit limit and account owner.",
        ("Account", "Buyer", "Client"),
        {
            "segment": "Size tier of the account: Enterprise, Mid-Market or Small Business.",
            "credit_limit": "Maximum outstanding balance the customer may carry, in USD.",
            "sales_rep_id": "The sales representative who owns the account.",
        },
    ),
    "sales_reps": TermSpec(
        "Sales Representative",
        "A Dacco employee who owns customer accounts and takes orders in a region.",
        ("Sales Rep", "Account Manager", "Account Executive"),
    ),
    "product_categories": TermSpec(
        "Product Category",
        "A family of products sold together, such as Hydraulics or Pneumatics.",
        ("Category", "Product Line", "Product Family"),
    ),
    "suppliers": TermSpec(
        "Supplier",
        "A manufacturer Dacco buys products from, with its country and the "
        "lead time it quotes.",
        ("Vendor", "Manufacturer"),
        {
            "lead_time_days": "Days between placing a purchase order and receiving stock.",
            "is_preferred": "True for suppliers on the preferred-vendor programme.",
        },
    ),
    "products": TermSpec(
        "Product",
        "An item in Dacco's catalogue, identified by SKU, with its cost, list "
        "price, category and supplier.",
        ("Item", "SKU", "Part", "Stock Item"),
        {
            "unit_cost": "What Dacco pays the supplier for one unit, in USD.",
            "list_price": "Catalogue price for one unit before discounts, in USD.",
            "discontinued": "True when the product is no longer ordered from the supplier.",
        },
    ),
    "warehouses": TermSpec(
        "Warehouse",
        "A distribution centre that stores stock and ships orders.",
        ("Distribution Center", "DC", "Depot"),
    ),
    "inventory_levels": TermSpec(
        "Inventory Level",
        "The quantity of one product on hand at one warehouse, with the level "
        "at which it should be reordered.",
        ("Stock Level", "Stock on Hand", "Inventory"),
        {
            "quantity_on_hand": "Units physically in the warehouse at the last count.",
            "reorder_point": "On-hand quantity at or below which the product is reordered.",
        },
    ),
    "orders": TermSpec(
        "Sales Order",
        "A customer's order for one or more products, with its date, status "
        "and payment terms. Revenue lives on its order items.",
        ("Order", "Purchase", "SO"),
        {
            "status": "Lifecycle state: processing, shipped, delivered or cancelled.",
            "payment_terms": "Agreed payment terms, e.g. NET30 or PREPAID.",
        },
    ),
    "order_items": TermSpec(
        "Order Item",
        "One product line on a sales order: the quantity sold, the unit price "
        "charged and the discount applied. The grain of revenue.",
        ("Order Line", "Line Item"),
        {
            "unit_price": "Price charged per unit on this line, before discount, in USD.",
            "discount_pct": "Discount applied to this line, as a percentage (0-100).",
        },
    ),
    "shipments": TermSpec(
        "Shipment",
        "A delivery of an order from a warehouse by a carrier, with ship and "
        "delivery dates and freight cost.",
        ("Delivery", "Consignment"),
        {
            "delivered_on": "Date the carrier delivered; empty while still in transit.",
            "freight_cost": "What the carrier charged for the shipment, in USD.",
        },
    ),
    "order_revenue": TermSpec(
        "Order Revenue",
        "Net revenue per sales order: the sum of its order items after "
        "discounts. A view over orders and order items.",
        ("Order Total", "Order Value"),
        {"net_revenue": "Order total after line discounts, in USD."},
    ),
}

DACCO_METRICS: list[MetricSpec] = [
    MetricSpec(
        "order_items",
        "Net Revenue",
        "Revenue after line discounts: quantity times unit price, less the "
        "discount percentage. The standard revenue measure.",
        "SELECT SUM(oi.quantity * oi.unit_price * (1 - oi.discount_pct / 100)) "
        "AS net_revenue FROM {schema}.order_items oi",
    ),
    MetricSpec(
        "order_items",
        "Gross Margin",
        "Net revenue minus the cost of the units sold, using each product's unit cost.",
        "SELECT SUM(oi.quantity * (oi.unit_price * (1 - oi.discount_pct / 100) "
        "- p.unit_cost)) AS gross_margin FROM {schema}.order_items oi "
        "JOIN {schema}.products p ON p.product_id = oi.product_id",
    ),
    MetricSpec(
        "shipments",
        "Delivery Lead Time Days",
        "Average days from shipping an order to its delivery, over delivered "
        "shipments.",
        "SELECT AVG(s.delivered_on - s.shipped_on) AS delivery_lead_time_days "
        "FROM {schema}.shipments s WHERE s.delivered_on IS NOT NULL",
    ),
    MetricSpec(
        "inventory_levels",
        "Stock Below Reorder Point",
        "Number of product-warehouse positions whose on-hand quantity is at "
        "or below the reorder point.",
        "SELECT COUNT(*) AS positions_to_reorder FROM {schema}.inventory_levels il "
        "WHERE il.quantity_on_hand <= il.reorder_point",
    ),
]

# ---------------------------------------------------------------------------
# GreenCo
# ---------------------------------------------------------------------------

GREENCO_TERMS: dict[str, TermSpec] = {
    "sites": TermSpec(
        "Site",
        "A generating facility GreenCo operates -- a wind farm, solar park or "
        "battery storage plant -- with its technology, location and capacity.",
        ("Plant", "Facility", "Project", "Wind Farm", "Solar Park"),
        {
            "capacity_mw": "Nameplate capacity of the whole site, in megawatts.",
            "grid_operator": "The grid operator (ISO/RTO) the site delivers into.",
            "technology": "Generation technology: wind, solar or battery.",
        },
    ),
    "asset_types": TermSpec(
        "Asset Type",
        "A model of generating equipment, such as a turbine or inverter "
        "model, with its manufacturer and rated power.",
        ("Equipment Model", "Asset Model"),
        {"rated_power_kw": "Rated output of one unit of this model, in kilowatts."},
    ),
    "assets": TermSpec(
        "Asset",
        "One piece of generating equipment installed at a site: a turbine, a "
        "solar array, an inverter or a battery unit.",
        ("Unit", "Turbine", "Equipment", "Generator"),
        {"status": "Operating state: operational, derated or offline."},
    ),
    "energy_readings": TermSpec(
        "Energy Reading",
        "Energy produced by one asset on one day, with its availability and "
        "any curtailed energy. The grain of generation.",
        ("Generation", "Production Reading", "Output", "Meter Reading"),
        {
            "energy_mwh": "Energy the asset delivered that day, in megawatt-hours.",
            "availability_pct": "Share of the day the asset was available to run (0-100).",
            "curtailed_mwh": "Energy the asset could have produced but was ordered not to.",
        },
    ),
    "technicians": TermSpec(
        "Technician",
        "A field technician who carries out maintenance, with a certification "
        "and a home site.",
        ("Field Engineer", "Maintenance Engineer"),
    ),
    "maintenance_work_orders": TermSpec(
        "Maintenance Work Order",
        "A maintenance job on one asset: when it was opened and closed, its "
        "type and priority, the downtime it caused and its cost.",
        ("Work Order", "Maintenance Job", "Service Ticket"),
        {
            "work_type": "Kind of job: preventive, corrective, inspection or retrofit.",
            "downtime_hours": "Hours the asset was out of service because of this job.",
            "cost_usd": "Total cost of the job, parts and labour, in USD.",
        },
    ),
    "customers": TermSpec(
        "Offtaker",
        "A buyer of GreenCo's electricity under contract: a utility, a "
        "corporate buyer, a retailer or a community aggregator.",
        ("Customer", "Power Buyer", "Counterparty"),
        {"credit_rating": "The offtaker's credit rating, e.g. AA or BBB+."},
    ),
    "power_purchase_agreements": TermSpec(
        "Power Purchase Agreement",
        "A long-term contract to sell a site's energy to an offtaker at an "
        "agreed price per megawatt-hour.",
        ("PPA", "Offtake Agreement", "Contract"),
        {
            "price_per_mwh": "Contract price for delivered energy, in USD per MWh.",
            "contracted_mwh_per_year": "Energy the contract commits to each year, in MWh.",
        },
    ),
    "invoices": TermSpec(
        "Invoice",
        "A monthly bill to an offtaker for energy delivered under a power "
        "purchase agreement.",
        ("Bill", "Billing Statement"),
        {
            "delivered_mwh": "Energy delivered and billed for the month, in MWh.",
            "paid_on": "Date the invoice was paid; empty while outstanding.",
        },
    ),
    "carbon_credits": TermSpec(
        "Carbon Credit",
        "A batch of carbon credits issued for a site's avoided emissions in a "
        "vintage year, with its registry, volume and sale status.",
        ("Offset", "Carbon Offset", "Emissions Credit"),
        {
            "tonnes_co2e": "Volume of the batch, in tonnes of CO2 equivalent.",
            "vintage_year": "The year in which the emissions were avoided.",
        },
    ),
}

GREENCO_METRICS: list[MetricSpec] = [
    MetricSpec(
        "energy_readings",
        "Net Generation MWh",
        "Total energy delivered, in megawatt-hours. The standard generation measure.",
        "SELECT SUM(er.energy_mwh) AS net_generation_mwh "
        "FROM {schema}.energy_readings er",
    ),
    MetricSpec(
        "energy_readings",
        "Curtailment Rate",
        "Share of potential energy that was curtailed: curtailed energy over "
        "delivered plus curtailed energy.",
        "SELECT SUM(er.curtailed_mwh) / NULLIF(SUM(er.energy_mwh + er.curtailed_mwh), 0) "
        "AS curtailment_rate FROM {schema}.energy_readings er",
    ),
    MetricSpec(
        "maintenance_work_orders",
        "Corrective Downtime Hours",
        "Hours of asset downtime caused by corrective (unplanned) maintenance.",
        "SELECT SUM(wo.downtime_hours) AS corrective_downtime_hours "
        "FROM {schema}.maintenance_work_orders wo WHERE wo.work_type = 'corrective'",
    ),
    MetricSpec(
        "invoices",
        "Outstanding Receivables USD",
        "Total amount of invoices that have not been paid yet.",
        "SELECT SUM(i.amount_usd) AS outstanding_receivables_usd "
        "FROM {schema}.invoices i WHERE i.paid_on IS NULL",
    ),
]

#: tenant code -> (terms by table, metrics)
ONTOLOGIES: dict[str, tuple[dict[str, TermSpec], list[MetricSpec]]] = {
    "dacco": (DACCO_TERMS, DACCO_METRICS),
    "greenco": (GREENCO_TERMS, GREENCO_METRICS),
}


def _display_name(column: str) -> str:
    """``order_date`` -> ``Order Date``, keeping common abbreviations upper-case."""
    upper = {"id", "sku", "usd", "mwh", "mw", "kw", "kg", "pct", "ppa", "co2e"}
    return " ".join(
        part.upper() if part in upper else part.capitalize()
        for part in column.split("_")
    )


def _catalog_tables(database_name: str, schema_name: str) -> dict[str, dict]:
    """``table name -> {id, columns: {name: {id, data_type}}}`` from the catalog."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    rows = store().query_read(
        select(
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_column.c.id.label("column_id"),
            s.catalog_column.c.name.label("column_name"),
            s.catalog_column.c.data_type,
        )
        .select_from(
            s.catalog_database.join(
                s.catalog_schema,
                s.catalog_schema.c.database_id == s.catalog_database.c.id,
            )
            .join(s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
            .join(s.catalog_column, s.catalog_column.c.table_id == s.catalog_table.c.id)
        )
        .where(
            s.catalog_database.c.name == database_name,
            s.catalog_schema.c.name == schema_name,
        )
        .order_by(s.catalog_table.c.name, s.catalog_column.c.ordinal_position)
    )
    tables: dict[str, dict] = {}
    for row in rows:
        table = tables.setdefault(
            row["table_name"], {"id": row["table_id"], "columns": {}}
        )
        table["columns"][row["column_name"]] = {
            "id": row["column_id"],
            "data_type": row["data_type"] or "",
        }
    return tables


def _link_declared_foreign_keys() -> int:
    """Turn every declared foreign key into a semantic foreign key."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.attributes import (
        find_column_attribute_by_column_id,
        merge_semantic_fk,
    )
    from auto_ontology.dal.session import store

    linked = 0
    for row in store().query_read(
        select(
            s.column__foreign_key.c.source_column_id,
            s.column__foreign_key.c.target_column_id,
        )
    ):
        target_attribute = find_column_attribute_by_column_id(row["target_column_id"])
        if target_attribute and merge_semantic_fk(
            row["source_column_id"], target_attribute
        ):
            linked += 1
    return linked


def seed_tenant(tenant: Tenant) -> dict[str, int]:
    """Replace *tenant*'s semantic layer with the synthetic one.

    Returns what was written.
    """
    if tenant.code not in ONTOLOGIES:
        raise ValueError(
            f"No synthetic ontology for tenant {tenant.code!r} "
            f"(available: {', '.join(ONTOLOGIES)})"
        )
    terms, metrics = ONTOLOGIES[tenant.code]

    with tenant_context(tenant):
        from auto_ontology.connectors.registry import get_connector
        from auto_ontology.dal.attributes import (
            merge_column_attribute,
            store_attribute_descriptions,
        )
        from auto_ontology.dal.datasources import store_column_descriptions
        from auto_ontology.dal.reset import delete_semantic_layer
        from auto_ontology.dal.session import write_transaction
        from auto_ontology.dal.terms import (
            fetch_terms_and_attributes_for_table,
            upsert_table_term,
        )
        from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_MANUAL
        from auto_ontology.semantic.embed import build_semantic_embedder
        from auto_ontology.semantic.sql_attribute_service import (
            SqlAttributeExpressionConflict,
            SqlAttributeNameConflict,
            create_sql_attribute,
        )

        database_name = get_connector().database_name
        catalog = _catalog_tables(database_name, tenant.source_schema)
        missing = sorted(set(terms) - set(catalog))
        if missing:
            raise RuntimeError(
                f"Tenant {tenant.code}: table(s) {missing} are not in the catalog. "
                "Ingest first: python -m auto_ontology.pipeline --no-compile"
            )
        # Start clean: the vector writes below append, so seeding over an
        # existing layer would leave two vectors for every node.
        delete_semantic_layer(database_name)

        counts = {
            "terms": 0,
            "column_attributes": 0,
            "semantic_fks": 0,
            "sql_attributes": 0,
        }
        term_ids: dict[str, str] = {}

        # 1. Terms and column attributes, one transaction per table -- the unit
        #    compilation commits in.
        for table_name, spec in terms.items():
            table = catalog[table_name]
            with write_transaction():
                persisted = upsert_table_term(
                    spec.name,
                    spec.description,
                    table["id"],
                    synonyms=list(spec.synonyms),
                )
                if persisted is None:
                    continue
                term_ids[table_name], term_name = persisted
                counts["terms"] += 1
                described: dict[str, str] = {}
                for column_name, column in table["columns"].items():
                    attribute_id = merge_column_attribute(
                        term_name=term_name,
                        table_id=table["id"],
                        source_column=column_name,
                        attr_name=_display_name(column_name),
                        datatype=column["data_type"],
                    )
                    if attribute_id is None:
                        continue
                    counts["column_attributes"] += 1
                    if column_name in spec.columns:
                        described[attribute_id] = spec.columns[column_name]
                if spec.columns:
                    store_column_descriptions(table["id"], dict(spec.columns))
                if described:
                    store_attribute_descriptions(described)

        # 2. Relationships between terms, from the declared foreign keys.
        counts["semantic_fks"] = _link_declared_foreign_keys()

        # 3. Embed every term with its attributes into the semantic collection.
        embedder = build_semantic_embedder(database_name, reset=False)
        if embedder is None:
            raise RuntimeError(
                "No embedding model configured (EMBED_ENDPOINT/EMBED_MODEL)"
            )
        embedded = 0
        for table_name in terms:
            term_rows, attribute_rows = fetch_terms_and_attributes_for_table(
                catalog[table_name]["id"]
            )
            for term_row in term_rows:
                embedded += embedder.embed_term(
                    term_row,
                    [
                        a
                        for a in attribute_rows
                        if a.get("term_name") == term_row["name"]
                    ],
                )
        counts["embedded_rows"] = embedded

        # 4. SQL attributes. create_sql_attribute validates the SQL against the
        #    catalog, stores it and embeds it.
        for metric in metrics:
            try:
                create_sql_attribute(
                    name=metric.name,
                    description=metric.description,
                    expression=metric.expression.format(schema=tenant.source_schema),
                    term_id=term_ids[metric.table],
                    connector=database_name,
                    source=SQL_ATTR_SOURCE_MANUAL,
                )
                counts["sql_attributes"] += 1
            except (SqlAttributeNameConflict, SqlAttributeExpressionConflict):
                logger.info("SQL attribute %r already exists; kept", metric.name)
    return counts


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--tenant",
        action="append",
        help="Tenant code; repeatable. Default: every configured tenant that "
        "has a synthetic ontology.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    tenants = (
        [get_tenant(code) for code in args.tenant]
        if args.tenant
        else [tenant for tenant in list_tenants() if tenant.code in ONTOLOGIES]
    )
    if not tenants:
        parser.error(
            f"no seedable tenant configured (ontologies: {', '.join(ONTOLOGIES)})"
        )
    for tenant in tenants:
        counts = seed_tenant(tenant)
        logger.info("Seeded ontology for tenant %s: %s", tenant.code, counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
