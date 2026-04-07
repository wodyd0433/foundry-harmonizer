from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.814a0852-e1b0-478f-89b4-580ca1673dbb",
        checks=ClaimLaborItem.checks(),
    ),
    # 48V inputs
    basic_info=Input("ri.foundry.main.dataset.eace898a-5260-481c-ba9a-4a178b0b3265"),
    cost_table=Input("ri.foundry.main.dataset.1574d1fe-d0bb-499f-adc2-d429ba51778a"),
    # C727 inputs
    basic_info_c727=Input("ri.foundry.main.dataset.be51093d-cbb6-4ed2-ae17-3fdc6be089c6"),
    cost_table_c727=Input("ri.foundry.main.dataset.f9322af6-d801-4b35-9ee4-a519f5d2fc6e"),
)
def compute(
    output_dataset: LightweightOutput,
    basic_info: LightweightInput,
    cost_table: LightweightInput,
    basic_info_c727: LightweightInput,
    cost_table_c727: LightweightInput,
):
    # -----------------------------------------------------------
    # 0. Concat 48V + C727 inputs
    # -----------------------------------------------------------
    cost_df = pl.concat([cost_table.polars(), cost_table_c727.polars()], how="diagonal_relaxed")
    basic_df = pl.concat([basic_info.polars(), basic_info_c727.polars()], how="diagonal_relaxed")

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
    # 1. Filter labor lines from Cost Table (line-level only)
    # -----------------------------------------------------------
    labor_lines = (
        cost_df
        .filter(
            pl.col("Data").is_in(["Labor Code", "Labor Description", "Labor Cost"]),
            pl.col("Line_No").is_not_null(),
        )
        .pivot(on="Data", index=["VIN", "Claim_ID", "Line_No"], values="Value", aggregate_function="first")
    )

    # -----------------------------------------------------------
    # 2. Extract claim-level Total Labor Hours from Cost Table
    # -----------------------------------------------------------
    total_labor_hours = (
        cost_df
        .filter(pl.col("Data") == "Total Labor Hours")
        .with_columns(pl.col("Value").cast(pl.Float64, strict=False).alias("total_labor_hours"))
        .select(["VIN", "Claim_ID", "total_labor_hours"])
    )

    # -----------------------------------------------------------
    # 3. Type conversions, join total hours + project, and column mapping
    # -----------------------------------------------------------
    labor_items = (
        labor_lines
        .join(total_labor_hours, on=["VIN", "Claim_ID"], how="left")
        .join(project_lookup, on=["VIN", "Claim_ID"], how="left")
        .with_columns(
            pl.col("Labor Cost").cast(pl.Float64, strict=False).alias(ClaimLaborItem.labor_cost),
            pl.col("Labor Code").alias(ClaimLaborItem.labor_code),
            pl.col("Labor Description").alias(ClaimLaborItem.labor_description),
            pl.col("total_labor_hours").alias(ClaimLaborItem.labor_hours),
            pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.cost_per_hour),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.lit(Customer.FORD).alias(ClaimLaborItem.customer_id),
        )
    )

    # -----------------------------------------------------------
    # 4. Generate PKs
    #    claim_labor_item_pk: FORD-{VIN}-{Claim_ID}-{Line_No}
    #    claim_pk:            FORD-{VIN}-{Claim_ID}
    # -----------------------------------------------------------
    labor_items = labor_items.with_columns(
        pl.concat_str(
            [pl.col(ClaimLaborItem.customer_id), pl.col("VIN"), pl.col("Claim_ID"), pl.col("Line_No")],
            separator="-",
        ).alias(ClaimLaborItem.claim_labor_item_pk),
        pl.concat_str(
            [pl.col(ClaimLaborItem.customer_id), pl.col("VIN"), pl.col("Claim_ID")],
            separator="-",
        ).alias(ClaimLaborItem.claim_pk),
        pl.col("VIN").alias(ClaimLaborItem.vin),
    )

    # -----------------------------------------------------------
    # 5. Final select
    # -----------------------------------------------------------
    result = labor_items.select(
        pl.col(ClaimLaborItem.claim_labor_item_pk),
        pl.col(ClaimLaborItem.claim_pk),
        pl.col(ClaimLaborItem.vin),
        pl.col(ClaimLaborItem.customer_id),
        pl.col(ClaimLaborItem.labor_code),
        pl.col(ClaimLaborItem.labor_description),
        pl.col(ClaimLaborItem.labor_hours),
        pl.col(ClaimLaborItem.labor_cost),
        pl.col(ClaimLaborItem.cost_per_hour),
        pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.labor_cost_usd),
        pl.col(ClaimLaborItem.paid_date),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.technical_factor),
        pl.col("_project").alias(ClaimLaborItem.project),
    )

    output_dataset.write_table(result)
