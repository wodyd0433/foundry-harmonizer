from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..fca.utils import generate_claim_pk, assign_repair_event_groups

REPAIR_EVENT_DATE_TOLERANCE_DAYS = 7  # days tolerance for grouping repair events
REPAIR_EVENT_MILEAGE_TOLERANCE = 50  # mileage tolerance for grouping repair events


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.3e261f0c-354d-471f-82be-129b4cb454d4",
        checks=WarrantyClaim.checks(),
    ),
    # Unified TFT_1 inputs (48V + C727 already merged)
    basic_info=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_1/TFT_1 Ford Basic Info",
    ),
    cost_table=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_1/TFT_1 Ford Cost Table",
    ),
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
    # -----------------------------------------------------------
    claims = claims.with_columns(
        pl.col("Repair_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.repair_date),
        pl.col("Occurrence_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.occurrence_date),
        pl.col("Vechicle_Received_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.received_date),
        pl.col("Invoice_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.invoice_date),
        pl.col("Mileage").cast(pl.Int64, strict=False).alias(WarrantyClaim.mileage),
        # Convert DTC from string to list - handle null/empty strings
        pl.when(pl.col("DTC").is_not_null() & (pl.col("DTC").str.strip_chars() != ""))
        .then(pl.col("DTC").str.strip_chars().str.split(",").list.eval(pl.element().str.strip_chars()))
        .otherwise(pl.lit(None))
        .alias("dtc_list"),
    )

    # -----------------------------------------------------------
    # 3. Select and rename basic info columns (including new fields)
    #    Convert serial_number to List(String)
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
        pl.col("Invoice_Id").alias(WarrantyClaim.invoice_id),
        pl.col(WarrantyClaim.invoice_date),
        pl.col("Project_Name").alias(WarrantyClaim.project),
        # Convert serial_number to List(String)
        pl.when(pl.col("S/N").is_not_null() & (pl.col("S/N").str.strip_chars() != ""))
        .then(pl.col("S/N").str.strip_chars().str.split(",").list.eval(pl.element().str.strip_chars()))
        .otherwise(pl.lit(None))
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
        cost_df.filter(pl.col("Data").is_in(["Total Labor Cost", "Total Cost Gross", "Misc Expense", "VAT"]))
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
        .with_columns(
            (pl.col("Misc Expense").fill_null(0.0) - pl.col("VAT").fill_null(0.0))
            .alias(WarrantyClaim.extra_cost),
        )
        .drop(["Misc Expense", "VAT"])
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
            pl.col(WarrantyClaim.extra_cost).fill_null(0.0),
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
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.exchange_rate_to_usd),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.labor_cost_usd),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.part_cost_usd),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.extra_cost_usd),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.total_cost_usd),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.labor_cost_tf),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.part_cost_tf),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.extra_cost_tf),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.total_cost_tf),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.labor_cost_usd_tf),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.part_cost_usd_tf),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.extra_cost_usd_tf),
        pl.lit(None).cast(pl.Float64).alias(WarrantyClaim.total_cost_usd_tf),
        pl.col(WarrantyClaim.serial_number),
        pl.col(WarrantyClaim.dtc),
        pl.col(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
    )

    # Map mileage type codes to full display names for consistent display
    MILEAGE_TYPE_MAP = {"M": "Miles", "K": "Kilometer", "km": "Kilometer"}
    result = result.with_columns(
        pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP)
    )

    output_dataset.write_table(result)
