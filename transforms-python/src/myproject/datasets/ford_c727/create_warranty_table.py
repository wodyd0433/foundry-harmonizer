"""Ford C727 — Harmonized Warranty Claim table.

Reuses the same WarrantyClaim schema and logic as the 48V pipeline,
with C727-specific input/output datasets.
"""
from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..fca.utils import generate_claim_pk, assign_repair_event_groups
from ..shared import MILEAGE_TYPE_MAP

REPAIR_EVENT_DATE_TOLERANCE_DAYS = 7  # days tolerance for grouping repair events
REPAIR_EVENT_MILEAGE_TOLERANCE = 50  # mileage tolerance for grouping repair events


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f7646ec9-eaa7-4cf6-b0d7-b7c9a07b4d43",
        checks=WarrantyClaim.checks(),
    ),
    basic_info=Input("ri.foundry.main.dataset.be51093d-cbb6-4ed2-ae17-3fdc6be089c6"),
    cost_table=Input("ri.foundry.main.dataset.f9322af6-d801-4b35-9ee4-a519f5d2fc6e"),
)
def compute(
    output_dataset: LightweightOutput,
    basic_info: LightweightInput,
    cost_table: LightweightInput,
):
    basic_df = basic_info.polars()
    cost_df = cost_table.polars()

    # -----------------------------------------------------------
    # 1. Parse country and market from Market column
    #    e.g. "ITA - ITALY" → market="ITA", country="ITALY"
    #         "US"          → market="US",  country="US"
    # -----------------------------------------------------------
    claims = basic_df.with_columns(
        pl.when(pl.col("Market").str.contains(" - "))
        .then(pl.col("Market").str.split(" - ").list.first().str.strip_chars())
        .otherwise(pl.col("Market").str.strip_chars())
        .alias(WarrantyClaim.market),
        pl.when(pl.col("Market").str.contains(" - "))
        .then(pl.col("Market").str.split(" - ").list.last().str.strip_chars())
        .otherwise(pl.col("Market").str.strip_chars())
        .alias(WarrantyClaim.country),
    )

    # -----------------------------------------------------------
    # 2. Type conversions: String → Date, String → Int64
    #    Note: Invoice_Date / Invoice_Id may be non-string types
    #    in C727, so we cast to Utf8 first for safety.
    # -----------------------------------------------------------
    claims = claims.with_columns(
        pl.col("Repair_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.repair_date),
        pl.col("Occurrence_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.occurrence_date),
        pl.col("Vechicle_Received_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.received_date),
        pl.col("Invoice_Date").cast(pl.Utf8).str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.invoice_date),
        pl.col("Mileage").cast(pl.Int64, strict=False).alias(WarrantyClaim.mileage),
        # Convert DTC from string to list - handle null/empty strings
        pl.when(pl.col("DTC").is_not_null() & (pl.col("DTC").str.strip_chars() != ""))
        .then(pl.col("DTC").str.strip_chars().str.split(",").list.eval(pl.element().str.strip_chars()))
        .otherwise(pl.lit(None))
        .alias("dtc_list"),
    )

    # -----------------------------------------------------------
    # 3. Select and rename basic info columns (including new fields)
    # -----------------------------------------------------------
    claims = claims.select(
        pl.col("VIN").alias("vin"),
        pl.col("Claim_ID").alias("claim_id"),
        pl.col(WarrantyClaim.repair_date),
        pl.col(WarrantyClaim.occurrence_date),
        pl.col(WarrantyClaim.received_date),
        pl.col(WarrantyClaim.mileage),
        pl.col("Milage_Type_M/KM_").alias(WarrantyClaim.mileage_type),
        pl.col(WarrantyClaim.country),
        pl.col(WarrantyClaim.market),
        pl.col("Invoice_Id").cast(pl.Utf8).alias(WarrantyClaim.invoice_id),
        pl.col(WarrantyClaim.invoice_date),
        pl.col("Project_Name").alias(WarrantyClaim.project),
        pl.when(pl.col("S/N").is_not_null() & (pl.col("S/N").str.strip_chars() != ""))
        .then(pl.concat_list(pl.col("S/N")))
        .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
        .alias(WarrantyClaim.serial_number),
        pl.col("dtc_list").alias(WarrantyClaim.dtc),
        pl.col("VOC").alias(WarrantyClaim.voc),
    ).unique(subset=["vin", "claim_id"])

    # -----------------------------------------------------------
    # 4. Pivot cost table: extract claim-level totals
    #    - Total Labor Cost (1 per claim)
    #    - Total Cost Gross (1 per claim)
    #    - Part Cost (line-level → aggregate per claim)
    # -----------------------------------------------------------
    # 4a. Claim-level totals from EAV
    claim_totals = (
        cost_df.filter(pl.col("Data").is_in(["Total Labor Cost", "Total Cost Gross"]))
        .with_columns(pl.col("Value").cast(pl.Float64, strict=False))
        .pivot(on="Data", index=["VIN", "Claim_ID"], values="Value", aggregate_function="first")
        .rename(
            {
                "VIN": "vin",
                "Claim_ID": "claim_id",
                "Total Labor Cost": WarrantyClaim.labor_cost,
                "Total Cost Gross": WarrantyClaim.total_cost,
            }
        )
    )

    # 4b. Part Cost: aggregate per claim (sum of line-level values)
    part_costs = (
        cost_df.filter(pl.col("Data") == "Part Cost")
        .with_columns(pl.col("Value").cast(pl.Float64, strict=False))
        .group_by(["VIN", "Claim_ID"])
        .agg(pl.col("Value").sum().alias(WarrantyClaim.part_cost))
        .rename({"VIN": "vin", "Claim_ID": "claim_id"})
    )

    # -----------------------------------------------------------
    # 5. Join claims with cost data
    # -----------------------------------------------------------
    result = (
        claims.join(claim_totals, on=["vin", "claim_id"], how="left")
        .join(part_costs, on=["vin", "claim_id"], how="left")
        .with_columns(
            pl.col(WarrantyClaim.labor_cost).fill_null(0.0),
            pl.col(WarrantyClaim.part_cost).fill_null(0.0),
            pl.lit(0.0).alias(WarrantyClaim.extra_cost),
            pl.col(WarrantyClaim.total_cost).fill_null(0.0),
        )
    )

    # -----------------------------------------------------------
    # 6. Assign customer_id and repair_event_pk
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.lit(Customer.FORD).alias(WarrantyClaim.customer_id),
    )

    result = assign_repair_event_groups(
        result,
        customer_id=Customer.FORD,
        date_tolerance_days=REPAIR_EVENT_DATE_TOLERANCE_DAYS,
        mileage_tolerance=REPAIR_EVENT_MILEAGE_TOLERANCE,
    )

    # -----------------------------------------------------------
    # 7. Generate claim_pk and final select
    # -----------------------------------------------------------
    result = result.with_columns(
        generate_claim_pk(WarrantyClaim.customer_id, "vin", "claim_id").alias(WarrantyClaim.claim_pk),
    )

    result = result.select(
        pl.col(WarrantyClaim.claim_pk),
        pl.col("claim_id").alias(WarrantyClaim.claim_id),
        pl.col("vin").alias(WarrantyClaim.vin),
        pl.col(WarrantyClaim.customer_id),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.claim_category),
        pl.col(WarrantyClaim.repair_event_pk),
        pl.col(WarrantyClaim.mileage),
        pl.col(WarrantyClaim.mileage_type),
        pl.col(WarrantyClaim.repair_date),
        pl.col(WarrantyClaim.occurrence_date),
        pl.col(WarrantyClaim.received_date),
        pl.col(WarrantyClaim.country),
        pl.col(WarrantyClaim.market),
        pl.col(WarrantyClaim.invoice_id),
        pl.col(WarrantyClaim.invoice_date),
        pl.col(WarrantyClaim.project),
        pl.col(WarrantyClaim.labor_cost),
        pl.col(WarrantyClaim.part_cost),
        pl.col(WarrantyClaim.extra_cost),
        pl.col(WarrantyClaim.total_cost),
        pl.lit("USD").alias(WarrantyClaim.currency_code),
        pl.lit(1.0).alias(WarrantyClaim.exchange_rate_to_usd),
        pl.col(WarrantyClaim.labor_cost).alias(WarrantyClaim.labor_cost_usd),
        pl.col(WarrantyClaim.part_cost).alias(WarrantyClaim.part_cost_usd),
        pl.col(WarrantyClaim.extra_cost).alias(WarrantyClaim.extra_cost_usd),
        pl.col(WarrantyClaim.total_cost).alias(WarrantyClaim.total_cost_usd),
        # C727: TF율 = 1.0 (100%) 고정 적용
        (pl.col(WarrantyClaim.labor_cost) * pl.lit(1.0)).alias(WarrantyClaim.labor_cost_tf),
        (pl.col(WarrantyClaim.part_cost) * pl.lit(1.0)).alias(WarrantyClaim.part_cost_tf),
        (pl.col(WarrantyClaim.extra_cost) * pl.lit(1.0)).alias(WarrantyClaim.extra_cost_tf),
        (pl.col(WarrantyClaim.total_cost) * pl.lit(1.0)).alias(WarrantyClaim.total_cost_tf),
        (pl.col(WarrantyClaim.labor_cost) * pl.lit(1.0)).alias(WarrantyClaim.labor_cost_usd_tf),
        (pl.col(WarrantyClaim.part_cost) * pl.lit(1.0)).alias(WarrantyClaim.part_cost_usd_tf),
        (pl.col(WarrantyClaim.extra_cost) * pl.lit(1.0)).alias(WarrantyClaim.extra_cost_usd_tf),
        (pl.col(WarrantyClaim.total_cost) * pl.lit(1.0)).alias(WarrantyClaim.total_cost_usd_tf),
        pl.col(WarrantyClaim.serial_number),
        pl.col(WarrantyClaim.dtc),
        pl.col(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.invoice_filename),
    )

    result = result.with_columns(
        pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP)
    )

    output_dataset.write_table(result)
