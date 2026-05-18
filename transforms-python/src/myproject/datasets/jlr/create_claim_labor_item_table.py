"""JLR Claim Labor Item — Merge Quarterly + Sample Market labor cost items."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.008fdc8d-2863-4a08-9b29-9fa0ebf660b6",
        checks=ClaimLaborItem.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"),  # quarterly_enriched,
    sm_enriched=Input("ri.foundry.main.dataset.d9721cdb-6a31-424b-9eb7-f691f7b5464c"),  # samplemarket_enriched,
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly: Claim_ID-based labor items
    # LOP_Code / LOP_Description are not available in the JLR invoice;
    # labor_code defaults to "labor" as a standard placeholder.
    # -----------------------------------------------------------
    qtr_df = (
        qtr_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Hour").cast(pl.Float64, strict=False),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
        )
        .group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("vehicle_name"),
            pl.first("Labor_Hour"),
            pl.first("Labor_Cost"),
            pl.first("technical_factor"),
            pl.first("Replacement_Type"),
        )
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null() & pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
            (pl.col("technical_factor") / 100.0).alias("_tf"),
            # JLR invoices have no labor code; use "labor" as a standard placeholder
            pl.lit("labor").alias(ClaimLaborItem.labor_code),
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID"), pl.col(ClaimLaborItem.labor_code)],
                separator="-",
            ).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID")],
                separator="-",
            ).alias(ClaimLaborItem.claim_pk),
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col(ClaimLaborItem.labor_code),
            pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.col("_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("Labor_Cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("Labor_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimLaborItem.project),
            pl.col("Replacement_Type").alias(ClaimLaborItem.component),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market: Wr_Label-based labor items
    # -----------------------------------------------------------
    sm_df = (
        sm_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Hour").cast(pl.Float64, strict=False),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
        )
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null() & pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
            (pl.col("technical_factor") / 100.0).alias("_tf"),
            # JLR invoices have no labor code; use "labor" as a standard placeholder
            pl.lit("labor").alias(ClaimLaborItem.labor_code),
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Wr_Label"), pl.col(ClaimLaborItem.labor_code)],
                separator="-",
            ).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Wr_Label")],
                separator="-",
            ).alias(ClaimLaborItem.claim_pk),
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col(ClaimLaborItem.labor_code),
            pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.col("_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("Labor_Cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("Labor_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.col("issue_vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimLaborItem.project),
            pl.col("Replacement_Type").alias(ClaimLaborItem.component),
        )
    )

    # -----------------------------------------------------------
    # 3. Merge QTR + SM
    # -----------------------------------------------------------
    sm_collected = sm_enriched.polars()
    result = pl.concat([qtr_df.collect(), sm_df.collect()]) if not sm_collected.is_empty() else qtr_df.collect()
    output_dataset.write_table(result)
