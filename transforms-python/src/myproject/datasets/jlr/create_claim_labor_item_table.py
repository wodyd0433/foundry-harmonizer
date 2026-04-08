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
    qtr_enriched=Input("ri.foundry.main.dataset.c0a124bf-12f2-4694-99e8-05cb2bcc68dd"),
    qtr_quarterly=Input("ri.foundry.main.dataset.65f00a5c-d4e5-4146-aeee-520aed82daa1"),
    sm_enriched=Input("ri.foundry.main.dataset.af7ae0e0-6642-49a7-8388-6736adedb60a"),
    sm_samplemarket=Input("ri.foundry.main.dataset.929645a0-be26-4532-aa34-f32f146d9f1d"),
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    qtr_quarterly: LightweightInput,
    sm_enriched: LightweightInput,
    sm_samplemarket: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly: Claim_ID-based labor items
    # -----------------------------------------------------------
    qtr_lop = (
        qtr_quarterly.polars(lazy=True)
        .select("Claim_ID", "LOP_Code", "LOP_Description")
        .unique(subset=["Claim_ID"])
    )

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
        )
        .join(qtr_lop, on="Claim_ID", how="left")
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null()
                & pl.col("Labor_Cost").is_not_null()
                & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
        )
        .select(
            pl.concat_str([pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID"), pl.lit("-labor")])
            .alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str([pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID")])
            .alias(ClaimLaborItem.claim_pk),
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col("LOP_Code").fill_null("Empty").alias(ClaimLaborItem.labor_code),
            pl.col("LOP_Description").fill_null("Empty").alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.lit(88.37).cast(pl.Float64).alias(ClaimLaborItem.technical_factor),
            pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimLaborItem.project),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market: Wr_Label-based labor items
    # -----------------------------------------------------------
    sm_lop = (
        sm_samplemarket.polars(lazy=True)
        .select("Wr_Label", "LOP_Code", "LOP_Description")
        .unique(subset=["Wr_Label"])
    )

    sm_df = (
        sm_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Hour").cast(pl.Float64, strict=False),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
        )
        .join(sm_lop, on="Wr_Label", how="left")
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null()
                & pl.col("Labor_Cost").is_not_null()
                & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
        )
        .select(
            pl.concat_str([pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Wr_Label"), pl.lit("-labor")])
            .alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str([pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Wr_Label")])
            .alias(ClaimLaborItem.claim_pk),
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col("LOP_Code").fill_null("Empty").alias(ClaimLaborItem.labor_code),
            pl.col("LOP_Description").fill_null("Empty").alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.lit(88.37).cast(pl.Float64).alias(ClaimLaborItem.technical_factor),
            pl.col("issue_vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimLaborItem.project),
        )
    )

    # -----------------------------------------------------------
    # 3. Merge QTR + SM
    # -----------------------------------------------------------
    result = pl.concat([qtr_df.collect(), sm_df.collect()])
    output_dataset.write_table(result)
