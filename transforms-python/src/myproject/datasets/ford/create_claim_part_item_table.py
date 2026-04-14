from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.132ea433-428f-49c7-b6f7-768759cea35f",
        checks=ClaimPartItem.checks(),
    ),
    # Unified TFT_1 inputs (48V + C727 already merged)
    cost_table=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_1/TFT_1 Ford Cost Table",
    ),
    basic_info=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_1/TFT_1 Ford Basic Info",
    ),
)
def compute(
    output_dataset: LightweightOutput,
    cost_table: LightweightInput,
    basic_info: LightweightInput,
):
    cost_df = cost_table.polars()
    basic_df = basic_info.polars()

    # Build project lookup from basic_info (VIN+Claim_ID → Project_Name)
    project_lookup = (
        basic_df
        .select(
            pl.col("VIN"),
            pl.col("Claim_ID"),
            pl.col("Project_Name").alias("_project"),
        )
        .unique(subset=["VIN", "Claim_ID"])
    )

    # -----------------------------------------------------------
    # 1. Filter for Part-related rows with Line_No (line-level only)
    # -----------------------------------------------------------
    part_fields = ["Part Code", "Part Description", "Part Cost", "Part QTY"]
    parts_raw = cost_df.filter(
        pl.col("Data").is_in(part_fields) & pl.col("Line_No").is_not_null()
    )

    # -----------------------------------------------------------
    # 2. Pivot EAV → columnar per (VIN, Claim_ID, Line_No)
    # -----------------------------------------------------------
    parts_pivot = parts_raw.pivot(
        on="Data",
        index=["VIN", "Claim_ID", "Line_No"],
        values="Value",
        aggregate_function="first",
    )

    # -----------------------------------------------------------
    # 3. Join with project lookup, rename and type-convert
    # -----------------------------------------------------------
    result = (
        parts_pivot
        .join(project_lookup, on=["VIN", "Claim_ID"], how="left")
        .select(
            pl.col("VIN").alias("vin"),
            pl.col("Claim_ID").alias("claim_id"),
            pl.col("Line_No").alias("line_no"),
            pl.col("Part Code").alias(ClaimPartItem.part_number),
            pl.col("Part Description").alias(ClaimPartItem.part_description),
            pl.col("Part Cost").cast(pl.Float64, strict=False).alias(ClaimPartItem.part_cost),
            pl.col("Part QTY").cast(pl.Int64, strict=False).alias(ClaimPartItem.quantity),
            pl.col("_project"),
        )
    )

    # -----------------------------------------------------------
    # 4. Generate PKs
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.lit(Customer.FORD).alias(ClaimPartItem.customer_id),
        pl.concat_str(
            [pl.lit(Customer.FORD), pl.col("vin"), pl.col("claim_id"),
             pl.col(ClaimPartItem.part_number), pl.col("line_no")],
            separator="-",
        ).alias(ClaimPartItem.claim_part_item_pk),
        pl.concat_str(
            [pl.lit(Customer.FORD), pl.col("vin"), pl.col("claim_id")],
            separator="-",
        ).alias(ClaimPartItem.claim_pk),
    )

    # -----------------------------------------------------------
    # 5. Final select matching schema
    # -----------------------------------------------------------
    result = result.select(
        pl.col(ClaimPartItem.claim_part_item_pk),
        pl.col(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.col(ClaimPartItem.customer_id),
        pl.col(ClaimPartItem.part_number),
        pl.col(ClaimPartItem.part_description),
        pl.col(ClaimPartItem.quantity),
        pl.col(ClaimPartItem.part_cost),
        pl.lit(None).cast(pl.Utf8).alias(ClaimPartItem.currency_code),
        pl.lit(None).cast(pl.Float64).alias(ClaimPartItem.exchange_rate_to_usd),
        pl.lit(None).cast(pl.Float64).alias(ClaimPartItem.part_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
        pl.lit(None).cast(pl.Float64).alias(ClaimPartItem.technical_factor),
        pl.lit(None).cast(pl.Float64).alias(ClaimPartItem.part_cost_tf),
        pl.lit(None).cast(pl.Float64).alias(ClaimPartItem.part_cost_usd_tf),
        pl.col("_project").alias(ClaimPartItem.project),
    )

    output_dataset.write_table(result)
