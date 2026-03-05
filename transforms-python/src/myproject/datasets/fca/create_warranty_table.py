from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim


COUNTRY_MAP = {"USA": "UNITED STATES", "undefined": None, "": None}


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e",
        checks=WarrantyClaim.checks(Customer.FCA),
    ),
    vin_details=Input("ri.foundry.main.dataset.00fb46e1-4492-4e32-8845-454ac4e68712"),
    lop_expense=Input("ri.foundry.main.dataset.ea530fec-9032-4d96-a107-4271ffe7fc01"),
    part_expense=Input("ri.foundry.main.dataset.42169e22-b502-40e3-ac93-472f1f6e8247"),
)
def compute(
    output_dataset: LightweightOutput,
    vin_details: LightweightInput,
    lop_expense: LightweightInput,
    part_expense: LightweightInput,
):
    vin_df = vin_details.polars()
    lop_df = lop_expense.polars()
    part_df = part_expense.polars()

    # -----------------------------------------------------------
    # 1. GCS VIN Details → 1 row per (vin, claim_id)
    # -----------------------------------------------------------
    claims_gcs = (
        vin_df.with_columns(
            pl.col("repair_date").str.to_date("%m/%d/%Y", strict=False).alias(WarrantyClaim.repair_date),
            pl.col("dealerCountry").str.strip_chars().replace(COUNTRY_MAP).alias(WarrantyClaim.country),
        )
        .group_by("vin", "claim_id")
        .agg(
            pl.col(WarrantyClaim.repair_date).drop_nulls().first(),
            pl.col("mileage_km").drop_nulls().first().alias(WarrantyClaim.odometer_km),
            pl.col("narrative").drop_nulls().first().alias(WarrantyClaim.narrative),
            pl.col(WarrantyClaim.country).drop_nulls().first(),
            pl.col("totExpense").cast(pl.Float64, strict=False).drop_nulls().first().alias(WarrantyClaim.total_expense),
        )
    )

    # -----------------------------------------------------------
    # 2. SWRS LOP Expense → aggregate labor costs per claim
    # -----------------------------------------------------------
    labor_by_claim = (
        lop_df.group_by("Vin#", "Claim#")
        .agg(
            pl.col("Claim_Labor_Expense__$_").sum().alias(WarrantyClaim.total_labor_cost),
            pl.col("Total_Adj_LOP_Expense__$_").sum().alias("adj_labor"),
        )
        .rename({"Vin#": "vin", "Claim#": "claim_id"})
    )

    # -----------------------------------------------------------
    # 3. SWRS Part Expense → aggregate part costs per claim
    # -----------------------------------------------------------
    parts_by_claim = (
        part_df.group_by("Vin#", "Claim#")
        .agg(
            pl.col("Claim_Part_Expense_$_").sum().alias(WarrantyClaim.total_part_cost),
            pl.col("Total_Adj_Part_Expense_$_").sum().alias("adj_parts"),
        )
        .rename({"Vin#": "vin", "Claim#": "claim_id"})
    )

    # -----------------------------------------------------------
    # 4. Join all three on (vin, claim_id)
    # -----------------------------------------------------------
    joined = claims_gcs.join(labor_by_claim, on=["vin", "claim_id"], how="left", suffix="_labor").join(
        parts_by_claim, on=["vin", "claim_id"], how="left", suffix="_parts"
    )

    # -----------------------------------------------------------
    # 5. Final select with derived fields
    # -----------------------------------------------------------
    result = joined.with_columns(
        pl.lit(Customer.FCA).alias(WarrantyClaim.customer_id),
    ).select(
        (pl.col(WarrantyClaim.customer_id) + pl.lit("-") + pl.col("claim_id")).alias(WarrantyClaim.claim_id),
        pl.col("claim_id").alias(WarrantyClaim.claim_number),
        pl.col("vin").alias(WarrantyClaim.vin),
        pl.col(WarrantyClaim.customer_id),
        pl.col(WarrantyClaim.odometer_km),
        pl.col(WarrantyClaim.repair_date),
        (
            (pl.col("adj_labor") + pl.col("adj_parts"))
            / (pl.col(WarrantyClaim.total_labor_cost) + pl.col(WarrantyClaim.total_part_cost))
        ).alias(WarrantyClaim.technical_factor),
        pl.col(WarrantyClaim.total_labor_cost),
        pl.col(WarrantyClaim.total_part_cost),
        pl.col(WarrantyClaim.narrative),
        pl.col(WarrantyClaim.country),
        pl.col(WarrantyClaim.total_expense),
        (pl.col("adj_labor") + pl.col("adj_parts")).alias(WarrantyClaim.total_cost_after_tf),
    )

    output_dataset.write_dataframe(result)
