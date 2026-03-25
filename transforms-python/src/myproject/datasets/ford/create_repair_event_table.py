from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Ford/Harmonized/Ford Repair Event",
        checks=RepairEvent.checks(),
    ),
    ford_warranty_claim=Input("ri.foundry.main.dataset.3e261f0c-354d-471f-82be-129b4cb454d4"),
    validation_results=Input("ri.foundry.main.dataset.f6343fe3-21bd-4cd6-adc2-5542fbd40176"),
    validation_rules=Input("ri.foundry.main.dataset.ecb3c57c-bede-4920-863d-96eaaf119e05"),
)
def compute(
    output_dataset: LightweightOutput,
    ford_warranty_claim: LightweightInput,
    validation_results: LightweightInput,
    validation_rules: LightweightInput,
):
    claims_df = ford_warranty_claim.polars()

    # -----------------------------------------------------------
    # 1. Group claims by repair_event_pk
    # -----------------------------------------------------------
    repair_events = claims_df.group_by("repair_event_pk").agg(
        pl.col("vin").first(),
        pl.col("customer_id").first(),
        pl.col("repair_date").min().alias("event_date"),
        pl.col("mileage").min().alias("mileage"),
        pl.col("mileage_type").first().alias("mileage_type"),
        pl.count().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost").sum().alias("labor_cost"),
        pl.col("part_cost").sum().alias("part_cost"),
        pl.col("total_cost").sum().alias("total_cost"),
    )

    # -----------------------------------------------------------
    # 2. Count validation results per repair event by severity
    # -----------------------------------------------------------
    validation_with_severity = (
        validation_results.polars()
        .filter(pl.col("is_flagged") == True)
        .join(validation_rules.polars(), on="validation_type", how="left")
    )

    flag_counts = validation_with_severity.group_by("repair_event_pk").agg(
        pl.count().cast(pl.Int64).alias("flag_count"),
        pl.col("severity").filter(pl.col("severity") == "warning").count().cast(pl.Int64).alias("warning_count"),
        pl.col("severity").filter(pl.col("severity") == "info").count().cast(pl.Int64).alias("info_count"),
    )

    repair_events = repair_events.join(flag_counts, on="repair_event_pk", how="left").with_columns(
        pl.col("flag_count").fill_null(0),
        pl.col("warning_count").fill_null(0),
        pl.col("info_count").fill_null(0),
        pl.when(pl.col("warning_count").fill_null(0) == 0)
        .then(pl.lit("No Warnings"))
        .when(pl.col("warning_count").fill_null(0) == 1)
        .then(pl.lit("1 Warning"))
        .when(pl.col("warning_count").fill_null(0) == 2)
        .then(pl.lit("2 Warnings"))
        .otherwise(pl.lit("3+ Warnings"))
        .alias("warning_status"),
    )

    # -----------------------------------------------------------
    # 3. Final select
    # -----------------------------------------------------------
    repair_events = repair_events.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("customer_id").alias(RepairEvent.customer_id),
        pl.col("event_date").alias(RepairEvent.event_date),
        pl.col("mileage").alias(RepairEvent.mileage),
        pl.col("mileage_type").alias(RepairEvent.mileage_type),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        pl.col("labor_cost").alias(RepairEvent.labor_cost),
        pl.col("part_cost").alias(RepairEvent.part_cost),
        pl.col("total_cost").alias(RepairEvent.total_cost),
        pl.col("flag_count").alias(RepairEvent.flag_count),
        pl.col("warning_count").alias(RepairEvent.warning_count),
        pl.col("info_count").alias(RepairEvent.info_count),
        pl.col("warning_status").alias(RepairEvent.warning_status),
    )

    output_dataset.write_table(repair_events)
