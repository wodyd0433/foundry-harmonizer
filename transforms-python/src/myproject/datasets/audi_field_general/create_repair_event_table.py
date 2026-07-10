"""
Audi Field General Repair Event — Harmonizer
==============================================
Creates RepairEvent schema from AUDI FG Warranty Claim.

Input  : AUDI FG Warranty Claim (40 cols, 6,665 rows)
Output : AUDI FG Repair Event   (31 cols, ~5,356 rows)

Logic:
  1. Filter repair_event_pk IS NOT NULL (exclude 88 rows: 85 extra + 3 NoVIN)
  2. group_by(repair_event_pk) → aggregate claims into repair events
  3. Aggregations:
     - first: vin, customer_id, claim_category, project
     - max: repair_date (latest in group)
     - min: mileage (lowest), received_date
     - sum: all 16 cost columns
     - len: claim_count
     - mode: currency_code
     - mean: exchange_rate_to_usd
     - max: invoice_date → latest_invoice_date
  4. Derive: project_pk, title

Result: ~5,356 unique repair events (14-day date-only grouping)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.repair_event import RepairEvent
from ...schemas.warranty_claim import WarrantyClaim


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.fce9e8ad-3d99-489c-ab1c-b637d9367936",
        checks=RepairEvent.checks("Audi FG"),
    ),
    warranty_claim=Input("ri.foundry.main.dataset.c84c6c14-a283-4d6d-84cf-c03610793018"),
)
def compute(
    output_dataset: LightweightOutput,
    warranty_claim: LightweightInput,
):
    df = warranty_claim.polars()

    # ──────────────────────────────────────────────────────────────
    # Step 1: Filter out NULL repair_event_pk (88 rows)
    #   - 85 extra claims (NoVIN, invoice-level)
    #   - 3 base claims with NULL VIN
    # ──────────────────────────────────────────────────────────────
    df = df.filter(pl.col(WarrantyClaim.repair_event_pk).is_not_null())

    # ──────────────────────────────────────────────────────────────
    # Step 2: group_by(repair_event_pk) → aggregate
    # ──────────────────────────────────────────────────────────────
    result = df.group_by(WarrantyClaim.repair_event_pk).agg(
        # Identity / first
        pl.col(WarrantyClaim.vin).first().alias(RepairEvent.vin),
        pl.col(WarrantyClaim.customer_id).first().alias(RepairEvent.customer_id),
        pl.col(WarrantyClaim.claim_category).first().alias(RepairEvent.claim_category),
        pl.col(WarrantyClaim.project).first().alias(RepairEvent.project),
        # Dates
        pl.col(WarrantyClaim.received_date).min().alias(RepairEvent.received_date),
        pl.col(WarrantyClaim.repair_date).max().alias(RepairEvent.repair_date),
        pl.col(WarrantyClaim.invoice_date).max().alias(RepairEvent.latest_invoice_date),
        # Mileage
        pl.col(WarrantyClaim.mileage).min().alias(RepairEvent.mileage),
        pl.col(WarrantyClaim.mileage_type).first().alias(RepairEvent.mileage_type),
        # Claim count
        pl.len().alias(RepairEvent.claim_count),
        # Cost aggregation (SUM)
        pl.col(WarrantyClaim.labor_cost).sum().alias(RepairEvent.labor_cost),
        pl.col(WarrantyClaim.part_cost).sum().alias(RepairEvent.part_cost),
        pl.col(WarrantyClaim.extra_cost).sum().alias(RepairEvent.extra_cost),
        pl.col(WarrantyClaim.total_cost).sum().alias(RepairEvent.total_cost),
        pl.col(WarrantyClaim.labor_cost_usd).sum().alias(RepairEvent.labor_cost_usd),
        pl.col(WarrantyClaim.part_cost_usd).sum().alias(RepairEvent.part_cost_usd),
        pl.col(WarrantyClaim.extra_cost_usd).sum().alias(RepairEvent.extra_cost_usd),
        pl.col(WarrantyClaim.total_cost_usd).sum().alias(RepairEvent.total_cost_usd),
        pl.col(WarrantyClaim.labor_cost_tf).sum().alias(RepairEvent.labor_cost_tf),
        pl.col(WarrantyClaim.part_cost_tf).sum().alias(RepairEvent.part_cost_tf),
        pl.col(WarrantyClaim.extra_cost_tf).sum().alias(RepairEvent.extra_cost_tf),
        pl.col(WarrantyClaim.total_cost_tf).sum().alias(RepairEvent.total_cost_tf),
        pl.col(WarrantyClaim.labor_cost_usd_tf).sum().alias(RepairEvent.labor_cost_usd_tf),
        pl.col(WarrantyClaim.part_cost_usd_tf).sum().alias(RepairEvent.part_cost_usd_tf),
        pl.col(WarrantyClaim.extra_cost_usd_tf).sum().alias(RepairEvent.extra_cost_usd_tf),
        pl.col(WarrantyClaim.total_cost_usd_tf).sum().alias(RepairEvent.total_cost_usd_tf),
        # Currency
        pl.col(WarrantyClaim.currency_code).mode().first().alias(RepairEvent.currency_code),
        pl.col(WarrantyClaim.exchange_rate_to_usd).mean().alias(RepairEvent.exchange_rate_to_usd),
    )

    # ──────────────────────────────────────────────────────────────
    # Step 3: Derive project_pk and title
    # ──────────────────────────────────────────────────────────────
    result = result.with_columns(
        # project_pk: "AUDI-{project}" (FK to Project table)
        (
            pl.col(RepairEvent.customer_id)
            + pl.lit("-")
            + pl.col(RepairEvent.project)
        ).alias(RepairEvent.project_pk),
        # title: "VIN (repair_date)"
        (
            pl.col(RepairEvent.vin)
            + pl.lit(" (")
            + pl.col(RepairEvent.repair_date).cast(pl.Utf8)
            + pl.lit(")")
        ).alias(RepairEvent.title),
    )

    # ──────────────────────────────────────────────────────────────
    # Step 4: Select final schema order
    # ──────────────────────────────────────────────────────────────
    result = result.select(RepairEvent.SCHEMA.names())

    output_dataset.write_table(result)
