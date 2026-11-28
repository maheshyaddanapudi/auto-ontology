# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seed synthetic source data for the demo tenants.

Creates each tenant's **source** schema and fills it with a small, coherent
business dataset, so there is something to ingest:

* ``dacco``   -- an industrial equipment distributor: customers, products,
  warehouses, orders, shipments, suppliers, stock.
* ``greenco`` -- a renewable energy operator: sites, generating assets,
  energy readings, maintenance, offtakers, power purchase agreements, billing.

The two are deliberately unrelated, and both have a ``customers`` table with a
different meaning, so anything leaking between tenants is obvious.

Deterministic (fixed random seed) and idempotent: a tenant's schema is dropped
and rebuilt on every run. This writes to the *source* database only; the
ontology store is provisioned by ``auto_ontology.bootstrap``.

    uv run python -m dev_tools.seed.source              # every seedable tenant
    uv run python -m dev_tools.seed.source --tenant dacco
"""

from __future__ import annotations

import argparse
import logging
import random
from collections.abc import Callable
from datetime import date, datetime, timedelta

import psycopg
from psycopg import sql

from auto_ontology.env import load_env
from auto_ontology.tenancy import Tenant, get_tenant, list_tenants

logger = logging.getLogger(__name__)

Rows = dict[str, tuple[list[str], list[tuple]]]

# ---------------------------------------------------------------------------
# Dacco -- industrial equipment distribution
# ---------------------------------------------------------------------------

DACCO_DDL = """
CREATE TABLE product_categories (
    category_id   integer PRIMARY KEY,
    category_name text NOT NULL UNIQUE,
    description   text
);
CREATE TABLE suppliers (
    supplier_id    integer PRIMARY KEY,
    supplier_name  text NOT NULL,
    country        text NOT NULL,
    lead_time_days integer NOT NULL,
    is_preferred   boolean NOT NULL DEFAULT false
);
CREATE TABLE products (
    product_id   integer PRIMARY KEY,
    sku          text NOT NULL UNIQUE,
    product_name text NOT NULL,
    category_id  integer NOT NULL REFERENCES product_categories (category_id),
    supplier_id  integer NOT NULL REFERENCES suppliers (supplier_id),
    unit_cost    numeric(12, 2) NOT NULL,
    list_price   numeric(12, 2) NOT NULL,
    weight_kg    numeric(8, 2),
    discontinued boolean NOT NULL DEFAULT false
);
CREATE TABLE warehouses (
    warehouse_id   integer PRIMARY KEY,
    warehouse_code text NOT NULL UNIQUE,
    city           text NOT NULL,
    region         text NOT NULL,
    capacity_units integer NOT NULL
);
CREATE TABLE inventory_levels (
    warehouse_id     integer NOT NULL REFERENCES warehouses (warehouse_id),
    product_id       integer NOT NULL REFERENCES products (product_id),
    quantity_on_hand integer NOT NULL,
    reorder_point    integer NOT NULL,
    last_counted_at  date NOT NULL,
    PRIMARY KEY (warehouse_id, product_id)
);
CREATE TABLE sales_reps (
    sales_rep_id integer PRIMARY KEY,
    full_name    text NOT NULL,
    email        text NOT NULL UNIQUE,
    region       text NOT NULL,
    hired_on     date NOT NULL
);
CREATE TABLE customers (
    customer_id   integer PRIMARY KEY,
    customer_name text NOT NULL,
    industry      text NOT NULL,
    segment       text NOT NULL,
    city          text NOT NULL,
    region        text NOT NULL,
    credit_limit  numeric(12, 2) NOT NULL,
    sales_rep_id  integer REFERENCES sales_reps (sales_rep_id),
    created_at    date NOT NULL
);
CREATE TABLE orders (
    order_id      integer PRIMARY KEY,
    order_number  text NOT NULL UNIQUE,
    customer_id   integer NOT NULL REFERENCES customers (customer_id),
    sales_rep_id  integer REFERENCES sales_reps (sales_rep_id),
    order_date    date NOT NULL,
    status        text NOT NULL,
    payment_terms text NOT NULL,
    currency      text NOT NULL DEFAULT 'USD'
);
CREATE TABLE order_items (
    order_item_id integer PRIMARY KEY,
    order_id      integer NOT NULL REFERENCES orders (order_id),
    product_id    integer NOT NULL REFERENCES products (product_id),
    quantity      integer NOT NULL,
    unit_price    numeric(12, 2) NOT NULL,
    discount_pct  numeric(5, 2) NOT NULL DEFAULT 0
);
CREATE TABLE shipments (
    shipment_id     integer PRIMARY KEY,
    order_id        integer NOT NULL REFERENCES orders (order_id),
    warehouse_id    integer NOT NULL REFERENCES warehouses (warehouse_id),
    carrier         text NOT NULL,
    shipped_on      date NOT NULL,
    delivered_on    date,
    freight_cost    numeric(10, 2) NOT NULL,
    tracking_number text NOT NULL
);
CREATE VIEW order_revenue AS
SELECT o.order_id,
       o.order_number,
       o.customer_id,
       o.order_date,
       SUM(oi.quantity * oi.unit_price * (1 - oi.discount_pct / 100)) AS net_revenue
FROM orders o
JOIN order_items oi ON oi.order_id = o.order_id
GROUP BY o.order_id, o.order_number, o.customer_id, o.order_date;
"""

_REGIONS = ["Northeast", "Midwest", "South", "West"]
_CITIES = {
    "Northeast": ["Boston", "Pittsburgh", "Newark"],
    "Midwest": ["Chicago", "Detroit", "Columbus"],
    "South": ["Houston", "Atlanta", "Nashville"],
    "West": ["Denver", "Phoenix", "Portland"],
}


def _dacco_rows(rng: random.Random) -> Rows:
    categories = [
        (1, "Hydraulics", "Pumps, cylinders, valves and hoses"),
        (2, "Power Transmission", "Bearings, belts, chains and gearboxes"),
        (3, "Pneumatics", "Compressors, actuators and air fittings"),
        (4, "Electrical", "Motors, drives, sensors and controls"),
        (5, "Safety", "Guards, lockout kits and protective equipment"),
        (6, "Fasteners", "Bolts, anchors and industrial adhesives"),
    ]
    supplier_names = [
        ("Kessler Hydraulik GmbH", "Germany"),
        ("Norvik Bearings AB", "Sweden"),
        ("Tanaka Pneumatics", "Japan"),
        ("Midland Drives Inc", "United States"),
        ("Aurora Safety Supply", "Canada"),
        ("Bharat Fastening Works", "India"),
        ("Lombardi Motori SpA", "Italy"),
        ("Great Lakes Industrial", "United States"),
    ]
    suppliers = [
        (i, name, country, rng.choice([7, 10, 14, 21, 30, 45]), i % 3 == 0)
        for i, (name, country) in enumerate(supplier_names, start=1)
    ]
    product_stems = {
        1: ["Gear Pump", "Hydraulic Cylinder", "Relief Valve", "High-Pressure Hose"],
        2: ["Ball Bearing", "Timing Belt", "Roller Chain", "Helical Gearbox"],
        3: ["Rotary Compressor", "Air Actuator", "Quick Coupler", "Air Regulator"],
        4: ["AC Motor", "Variable Frequency Drive", "Proximity Sensor", "Contactor"],
        5: ["Machine Guard", "Lockout Kit", "Safety Light Curtain", "Emergency Stop"],
        6: ["Hex Bolt Pack", "Wedge Anchor", "Threadlocker", "Structural Rivet"],
    }
    products = []
    product_id = 0
    for category_id, stems in product_stems.items():
        for stem in stems:
            for size in ("S", "M", "L"):
                product_id += 1
                cost = round(rng.uniform(8, 900), 2)
                products.append(
                    (
                        product_id,
                        f"DC-{category_id}{product_id:03d}-{size}",
                        f"{stem} {size}",
                        category_id,
                        rng.randint(1, len(suppliers)),
                        cost,
                        round(cost * rng.uniform(1.25, 1.9), 2),
                        round(rng.uniform(0.2, 85), 2),
                        rng.random() < 0.06,
                    )
                )
    warehouses = [
        (1, "WH-CHI", "Chicago", "Midwest", 120000),
        (2, "WH-HOU", "Houston", "South", 95000),
        (3, "WH-DEN", "Denver", "West", 60000),
        (4, "WH-NWK", "Newark", "Northeast", 80000),
    ]
    inventory = [
        (
            warehouse[0],
            product[0],
            rng.randint(0, 800),
            rng.choice([20, 50, 100]),
            date(2025, 10, 1) + timedelta(days=rng.randint(0, 50)),
        )
        for warehouse in warehouses
        for product in products
        if rng.random() < 0.8
    ]
    rep_names = [
        "Avery Collins", "Jordan Reyes", "Morgan Whitfield", "Priya Raman",
        "Samir Haddad", "Elena Petrova", "Marcus Oyelaran", "Tessa Lindqvist",
    ]  # fmt: skip
    reps = [
        (
            i,
            name,
            name.lower().replace(" ", ".") + "@dacco.example",
            _REGIONS[(i - 1) % 4],
            date(2016, 1, 1) + timedelta(days=rng.randint(0, 3000)),
        )
        for i, name in enumerate(rep_names, start=1)
    ]
    industries = ["Food Processing", "Automotive", "Mining", "Packaging", "Chemicals"]
    segments = ["Enterprise", "Mid-Market", "Small Business"]
    prefixes = ["Apex", "Bluewater", "Cascade", "Dynamo", "Evergreen", "Forge"]
    suffixes = ["Manufacturing", "Industries", "Mills", "Fabrication", "Works"]
    customers = []
    for i in range(1, 61):
        region = rng.choice(_REGIONS)
        customers.append(
            (
                i,
                f"{rng.choice(prefixes)} {rng.choice(suffixes)} {i:02d}",
                rng.choice(industries),
                rng.choice(segments),
                rng.choice(_CITIES[region]),
                region,
                rng.choice([25000, 50000, 100000, 250000]),
                rng.choice([rep[0] for rep in reps if rep[3] == region]),
                date(2019, 1, 1) + timedelta(days=rng.randint(0, 2200)),
            )
        )
    statuses = ["delivered"] * 6 + ["shipped", "processing", "cancelled"]
    orders, items, shipments = [], [], []
    item_id = shipment_id = 0
    for order_id in range(1, 401):
        customer = rng.choice(customers)
        ordered = date(2024, 1, 1) + timedelta(days=rng.randint(0, 690))
        status = rng.choice(statuses)
        orders.append(
            (
                order_id,
                f"SO-{2024 + (ordered.year - 2024)}-{order_id:05d}",
                customer[0],
                customer[7],
                ordered,
                status,
                rng.choice(["NET30", "NET45", "NET60", "PREPAID"]),
                "USD",
            )
        )
        for product in rng.sample(products, rng.randint(1, 5)):
            item_id += 1
            items.append(
                (
                    item_id,
                    order_id,
                    product[0],
                    rng.randint(1, 40),
                    product[6],
                    rng.choice([0, 0, 0, 5, 10, 15]),
                )
            )
        if status in ("delivered", "shipped"):
            shipment_id += 1
            shipped = ordered + timedelta(days=rng.randint(1, 6))
            shipments.append(
                (
                    shipment_id,
                    order_id,
                    rng.choice(warehouses)[0],
                    rng.choice(["FedEx Freight", "XPO", "Old Dominion", "UPS"]),
                    shipped,
                    shipped + timedelta(days=rng.randint(1, 7))
                    if status == "delivered"
                    else None,
                    round(rng.uniform(35, 950), 2),
                    f"TRK{rng.randint(10**9, 10**10 - 1)}",
                )
            )
    return {
        "product_categories": (["category_id", "category_name", "description"], categories),
        "suppliers": (
            ["supplier_id", "supplier_name", "country", "lead_time_days", "is_preferred"],
            suppliers,
        ),
        "products": (
            ["product_id", "sku", "product_name", "category_id", "supplier_id",
             "unit_cost", "list_price", "weight_kg", "discontinued"],
            products,
        ),
        "warehouses": (
            ["warehouse_id", "warehouse_code", "city", "region", "capacity_units"],
            warehouses,
        ),
        "inventory_levels": (
            ["warehouse_id", "product_id", "quantity_on_hand", "reorder_point",
             "last_counted_at"],
            inventory,
        ),
        "sales_reps": (["sales_rep_id", "full_name", "email", "region", "hired_on"], reps),
        "customers": (
            ["customer_id", "customer_name", "industry", "segment", "city", "region",
             "credit_limit", "sales_rep_id", "created_at"],
            customers,
        ),
        "orders": (
            ["order_id", "order_number", "customer_id", "sales_rep_id", "order_date",
             "status", "payment_terms", "currency"],
            orders,
        ),
        "order_items": (
            ["order_item_id", "order_id", "product_id", "quantity", "unit_price",
             "discount_pct"],
            items,
        ),
        "shipments": (
            ["shipment_id", "order_id", "warehouse_id", "carrier", "shipped_on",
             "delivered_on", "freight_cost", "tracking_number"],
            shipments,
        ),
    }  # fmt: skip


# ---------------------------------------------------------------------------
# GreenCo -- renewable energy operations
# ---------------------------------------------------------------------------

GREENCO_DDL = """
CREATE TABLE sites (
    site_id         integer PRIMARY KEY,
    site_name       text NOT NULL UNIQUE,
    technology      text NOT NULL,
    state           text NOT NULL,
    grid_operator   text NOT NULL,
    commissioned_on date NOT NULL,
    capacity_mw     numeric(8, 2) NOT NULL
);
CREATE TABLE asset_types (
    asset_type_id   integer PRIMARY KEY,
    type_name       text NOT NULL UNIQUE,
    manufacturer    text NOT NULL,
    rated_power_kw  numeric(10, 2) NOT NULL,
    expected_life_years integer NOT NULL
);
CREATE TABLE assets (
    asset_id      integer PRIMARY KEY,
    asset_tag     text NOT NULL UNIQUE,
    site_id       integer NOT NULL REFERENCES sites (site_id),
    asset_type_id integer NOT NULL REFERENCES asset_types (asset_type_id),
    installed_on  date NOT NULL,
    status        text NOT NULL
);
CREATE TABLE energy_readings (
    reading_id      bigint PRIMARY KEY,
    asset_id        integer NOT NULL REFERENCES assets (asset_id),
    reading_date    date NOT NULL,
    energy_mwh      numeric(12, 3) NOT NULL,
    availability_pct numeric(5, 2) NOT NULL,
    curtailed_mwh   numeric(12, 3) NOT NULL DEFAULT 0
);
CREATE TABLE technicians (
    technician_id integer PRIMARY KEY,
    full_name     text NOT NULL,
    certification text NOT NULL,
    home_site_id  integer REFERENCES sites (site_id)
);
CREATE TABLE maintenance_work_orders (
    work_order_id  integer PRIMARY KEY,
    asset_id       integer NOT NULL REFERENCES assets (asset_id),
    technician_id  integer REFERENCES technicians (technician_id),
    opened_at      timestamp NOT NULL,
    closed_at      timestamp,
    work_type      text NOT NULL,
    priority       text NOT NULL,
    downtime_hours numeric(8, 2) NOT NULL DEFAULT 0,
    cost_usd       numeric(12, 2) NOT NULL DEFAULT 0
);
CREATE TABLE customers (
    customer_id   integer PRIMARY KEY,
    customer_name text NOT NULL,
    customer_type text NOT NULL,
    credit_rating text NOT NULL
);
CREATE TABLE power_purchase_agreements (
    ppa_id             integer PRIMARY KEY,
    site_id            integer NOT NULL REFERENCES sites (site_id),
    customer_id        integer NOT NULL REFERENCES customers (customer_id),
    start_date         date NOT NULL,
    end_date           date NOT NULL,
    price_per_mwh      numeric(8, 2) NOT NULL,
    contracted_mwh_per_year numeric(12, 2) NOT NULL
);
CREATE TABLE invoices (
    invoice_id    integer PRIMARY KEY,
    ppa_id        integer NOT NULL REFERENCES power_purchase_agreements (ppa_id),
    billing_month date NOT NULL,
    delivered_mwh numeric(12, 3) NOT NULL,
    amount_usd    numeric(14, 2) NOT NULL,
    paid_on       date
);
CREATE TABLE carbon_credits (
    credit_id    integer PRIMARY KEY,
    site_id      integer NOT NULL REFERENCES sites (site_id),
    vintage_year integer NOT NULL,
    registry     text NOT NULL,
    tonnes_co2e  numeric(12, 2) NOT NULL,
    status       text NOT NULL,
    sold_price_usd numeric(8, 2)
);
"""


def _greenco_rows(rng: random.Random) -> Rows:
    sites = [
        (1, "Prairie Wind I", "wind", "Iowa", "MISO", date(2017, 6, 1), 150.0),
        (2, "Prairie Wind II", "wind", "Iowa", "MISO", date(2020, 9, 15), 201.6),
        (3, "Mesa Verde Solar", "solar", "Arizona", "CAISO", date(2019, 3, 20), 120.0),
        (4, "Sunridge Solar", "solar", "Texas", "ERCOT", date(2021, 11, 5), 180.0),
        (5, "Lone Star Wind", "wind", "Texas", "ERCOT", date(2018, 4, 10), 250.0),
        (6, "Harbor Storage", "battery", "California", "CAISO", date(2022, 7, 1), 60.0),
    ]
    asset_types = [
        (1, "V150-4.2 Turbine", "Vestas", 4200.0, 25),
        (2, "GE 2.8-127 Turbine", "GE Vernova", 2800.0, 25),
        (3, "Tracker Array 5MW", "Nextracker", 5000.0, 30),
        (4, "Central Inverter 4MW", "SMA", 4000.0, 15),
        (5, "Megapack 2XL", "Tesla", 1900.0, 20),
    ]
    type_by_tech = {"wind": [1, 2], "solar": [3, 4], "battery": [5]}
    assets = []
    asset_id = 0
    for site in sites:
        for n in range(1, 13):
            asset_id += 1
            assets.append(
                (
                    asset_id,
                    f"{site[1].split()[0][:3].upper()}{site[0]}-{n:03d}",
                    site[0],
                    rng.choice(type_by_tech[site[2]]),
                    site[5] + timedelta(days=rng.randint(0, 120)),
                    rng.choices(
                        ["operational", "derated", "offline"], weights=[88, 8, 4]
                    )[0],
                )
            )
    readings = []
    reading_id = 0
    first_day = date(2025, 8, 1)
    for asset in assets:
        rated_mw = next(t[3] for t in asset_types if t[0] == asset[3]) / 1000
        for offset in range(0, 92, 2):
            reading_id += 1
            capacity_factor = rng.uniform(0.12, 0.52)
            availability = round(rng.uniform(86, 100), 2)
            energy = round(rated_mw * 24 * capacity_factor * availability / 100, 3)
            readings.append(
                (
                    reading_id,
                    asset[0],
                    first_day + timedelta(days=offset),
                    energy,
                    availability,
                    round(energy * rng.choice([0, 0, 0, 0.03, 0.08]), 3),
                )
            )
    tech_names = [
        "Dana Okafor", "Luis Mendoza", "Hannah Schmidt", "Kofi Asante",
        "Mei Nakamura", "Owen Gallagher", "Sofia Marin", "Ravi Deshmukh",
    ]  # fmt: skip
    technicians = [
        (
            i,
            name,
            rng.choice(["GWO Basic", "NABCEP PV", "High Voltage", "BESS Level 2"]),
            sites[(i - 1) % len(sites)][0],
        )
        for i, name in enumerate(tech_names, start=1)
    ]
    work_orders = []
    for work_order_id in range(1, 181):
        opened = datetime(2025, 1, 1, 8) + timedelta(
            days=rng.randint(0, 320), hours=rng.randint(0, 9)
        )
        closed = (
            opened + timedelta(hours=rng.randint(2, 96)) if rng.random() < 0.9 else None
        )
        work_type = rng.choice(["preventive", "corrective", "inspection", "retrofit"])
        work_orders.append(
            (
                work_order_id,
                rng.choice(assets)[0],
                rng.choice(technicians)[0],
                opened,
                closed,
                work_type,
                rng.choice(["low", "medium", "high", "critical"]),
                round(
                    rng.uniform(0, 72)
                    if work_type == "corrective"
                    else rng.uniform(0, 8),
                    2,
                ),
                round(rng.uniform(300, 42000), 2),
            )
        )
    customers = [
        (1, "Heartland Municipal Utility", "utility", "AA"),
        (2, "Sonoran Power Cooperative", "utility", "A"),
        (3, "Northbridge Data Centers", "corporate", "AA-"),
        (4, "Lakeshore Steel", "corporate", "BBB+"),
        (5, "Gulf Coast Retail Energy", "retailer", "BBB"),
        (6, "Pacific Community Choice", "community choice aggregator", "A-"),
    ]
    ppas = []
    for ppa_id, site in enumerate(sites + sites[:2], start=1):
        ppas.append(
            (
                ppa_id,
                site[0],
                customers[(ppa_id - 1) % len(customers)][0],
                date(2022, 1, 1),
                date(2022 + rng.choice([10, 12, 15, 20]), 1, 1),
                round(rng.uniform(24, 62), 2),
                round(float(site[6]) * 8760 * rng.uniform(0.12, 0.22), 2),
            )
        )
    invoices = []
    invoice_id = 0
    for ppa in ppas:
        for month in range(1, 11):
            invoice_id += 1
            delivered = round(float(ppa[6]) / 12 * rng.uniform(0.8, 1.15), 3)
            billing_month = date(2025, month, 1)
            invoices.append(
                (
                    invoice_id,
                    ppa[0],
                    billing_month,
                    delivered,
                    round(delivered * float(ppa[5]), 2),
                    billing_month + timedelta(days=rng.randint(35, 70))
                    if rng.random() < 0.85
                    else None,
                )
            )
    credits = []
    credit_id = 0
    for site in sites:
        for vintage in (2023, 2024, 2025):
            credit_id += 1
            status = rng.choice(["issued", "sold", "retired"])
            credits.append(
                (
                    credit_id,
                    site[0],
                    vintage,
                    rng.choice(["Verra", "Gold Standard", "ACR"]),
                    round(float(site[6]) * rng.uniform(600, 1100), 2),
                    status,
                    round(rng.uniform(4, 19), 2) if status == "sold" else None,
                )
            )
    return {
        "sites": (
            ["site_id", "site_name", "technology", "state", "grid_operator",
             "commissioned_on", "capacity_mw"],
            sites,
        ),
        "asset_types": (
            ["asset_type_id", "type_name", "manufacturer", "rated_power_kw",
             "expected_life_years"],
            asset_types,
        ),
        "assets": (
            ["asset_id", "asset_tag", "site_id", "asset_type_id", "installed_on",
             "status"],
            assets,
        ),
        "energy_readings": (
            ["reading_id", "asset_id", "reading_date", "energy_mwh",
             "availability_pct", "curtailed_mwh"],
            readings,
        ),
        "technicians": (
            ["technician_id", "full_name", "certification", "home_site_id"],
            technicians,
        ),
        "maintenance_work_orders": (
            ["work_order_id", "asset_id", "technician_id", "opened_at", "closed_at",
             "work_type", "priority", "downtime_hours", "cost_usd"],
            work_orders,
        ),
        "customers": (
            ["customer_id", "customer_name", "customer_type", "credit_rating"],
            customers,
        ),
        "power_purchase_agreements": (
            ["ppa_id", "site_id", "customer_id", "start_date", "end_date",
             "price_per_mwh", "contracted_mwh_per_year"],
            ppas,
        ),
        "invoices": (
            ["invoice_id", "ppa_id", "billing_month", "delivered_mwh", "amount_usd",
             "paid_on"],
            invoices,
        ),
        "carbon_credits": (
            ["credit_id", "site_id", "vintage_year", "registry", "tonnes_co2e",
             "status", "sold_price_usd"],
            credits,
        ),
    }  # fmt: skip


#: tenant code -> (DDL, row builder, random seed)
DATASETS: dict[str, tuple[str, Callable[[random.Random], Rows], int]] = {
    "dacco": (DACCO_DDL, _dacco_rows, 20251),
    "greenco": (GREENCO_DDL, _greenco_rows, 20252),
}


def seed_tenant(tenant: Tenant) -> dict[str, int]:
    """Rebuild *tenant*'s source schema. Returns the row count per table."""
    if tenant.code not in DATASETS:
        raise ValueError(
            f"No synthetic dataset for tenant {tenant.code!r} "
            f"(available: {', '.join(DATASETS)})"
        )
    ddl, build_rows, seed = DATASETS[tenant.code]
    rows = build_rows(random.Random(seed))
    schema = sql.Identifier(tenant.source_schema)
    counts: dict[str, int] = {}
    with psycopg.connect(tenant.source_url) as conn:
        conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(schema))
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        conn.execute(sql.SQL("SET search_path TO {}").format(schema))
        conn.execute(ddl)
        with conn.cursor() as cur:
            for table, (columns, values) in rows.items():
                cur.executemany(
                    sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
                        sql.Identifier(table),
                        sql.SQL(", ").join(map(sql.Identifier, columns)),
                        sql.SQL(", ").join(sql.Placeholder() * len(columns)),
                    ),
                    values,
                )
                counts[table] = len(values)
        conn.execute(sql.SQL("ANALYZE"))
        conn.commit()
    return counts


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--tenant",
        action="append",
        help="Tenant code; repeatable. Default: every configured tenant that "
        "has a synthetic dataset.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    tenants = (
        [get_tenant(code) for code in args.tenant]
        if args.tenant
        else [tenant for tenant in list_tenants() if tenant.code in DATASETS]
    )
    if not tenants:
        parser.error(f"no seedable tenant configured (datasets: {', '.join(DATASETS)})")
    for tenant in tenants:
        counts = seed_tenant(tenant)
        logger.info(
            "Seeded source schema %s for tenant %s: %d table(s), %d row(s)",
            tenant.source_schema,
            tenant.code,
            len(counts),
            sum(counts.values()),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
