from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.c8625903-0d5d-4905-8c9f-cda745887282",
        checks=RepairEvent.checks(),
    ),
    fca_warranty_claim=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
    validation_results=Input("ri.foundry.main.dataset.f6343fe3-21bd-4cd6-adc2-5542fbd40176"),
)
def compute(
    output_dataset: LightweightOutput,
    fca_warranty_claim: LightweightInput,
    validation_results: LightweightInput,
):
    claims_df = fca_warranty_claim.polars()

    # -----------------------------------------------------------
    # 1. Group claims by repair_event_pk
    # -----------------------------------------------------------
    repair_events = (
        claims_df.group_by("repair_event_pk")
        .agg(
            pl.col("vin").first(),
            pl.col("customer_id").first(),
            pl.col("repair_date").min().alias("event_date"),
            pl.count().cast(pl.Int64).alias("claim_count"),
            pl.col("labor_cost").sum().alias("labor_cost"),
            pl.col("part_cost").sum().alias("part_cost"),
            pl.col("total_cost").sum().alias("total_cost"),
        )
    )

    # -----------------------------------------------------------
    # 2. Count flagged validation results per repair event
    # -----------------------------------------------------------
    flag_counts = (
        validation_results.polars()
        .filter(pl.col("is_flagged") == True)
        .group_by("repair_event_pk")
        .agg(pl.count().cast(pl.Int64).alias("flag_count"))
    )

    repair_events = (
        repair_events
        .join(flag_counts, on="repair_event_pk", how="left")
        .with_columns(
            pl.col("flag_count").fill_null(0),
            pl.when(pl.col("flag_count").fill_null(0) == 0)
            .then(pl.lit("No Warning"))
            .when(pl.col("flag_count").fill_null(0) == 1)
            .then(pl.lit("1 Warning"))
            .when(pl.col("flag_count").fill_null(0) == 2)
            .then(pl.lit("2 Warnings"))
            .otherwise(pl.lit("3+ Warnings"))
            .alias("validation_status"),
        )
    )

    # -----------------------------------------------------------
    # 3. Final select
    # -----------------------------------------------------------
    repair_events = repair_events.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("customer_id").alias(RepairEvent.customer_id),
        pl.col("event_date").alias(RepairEvent.event_date),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        pl.col("labor_cost").alias(RepairEvent.labor_cost),
        pl.col("part_cost").alias(RepairEvent.part_cost),
        pl.col("total_cost").alias(RepairEvent.total_cost),
        pl.col("flag_count").alias(RepairEvent.flag_count),
        pl.col("validation_status").alias(RepairEvent.validation_status),
    )

    output_dataset.write_table(repair_events)
