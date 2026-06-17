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
)
def compute(
    output_dataset: LightweightOutput,
    fca_warranty_claim: LightweightInput,
):
    claims_df = fca_warranty_claim.polars()

    # -----------------------------------------------------------
    # 1. Group claims by repair_event_pk AND claim_category
    #    If a repair_event has both "General" and "Action" claims,
    #    they become two separate rows with suffixed PKs.
    # -----------------------------------------------------------
    repair_events = claims_df.group_by("repair_event_pk", "claim_category").agg(
        pl.col("vin").first(),
        pl.col("customer_id").first(),
        pl.col("project").first(),
        pl.col("repair_date").max().alias("repair_date"),
        pl.col("received_date").min().alias("received_date"),
        pl.col("mileage").min().alias("mileage"),
        pl.col("mileage_type").first().alias("mileage_type"),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost").sum().alias("labor_cost"),
        pl.col("part_cost").sum().alias("part_cost"),
        pl.col("extra_cost").sum().alias("extra_cost"),
        pl.col("total_cost").sum().alias("total_cost"),
        pl.col("currency_code").drop_nulls().mode().first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").mean().alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd").sum().alias("labor_cost_usd"),
        pl.col("part_cost_usd").sum().alias("part_cost_usd"),
        pl.col("extra_cost_usd").sum().alias("extra_cost_usd"),
        pl.col("total_cost_usd").sum().alias("total_cost_usd"),
        pl.col("labor_cost_tf").sum().alias("labor_cost_tf"),
        pl.col("part_cost_tf").sum().alias("part_cost_tf"),
        pl.col("extra_cost_tf").sum().alias("extra_cost_tf"),
        pl.col("total_cost_tf").sum().alias("total_cost_tf"),
        pl.col("labor_cost_usd_tf").sum().alias("labor_cost_usd_tf"),
        pl.col("part_cost_usd_tf").sum().alias("part_cost_usd_tf"),
        pl.col("extra_cost_usd_tf").sum().alias("extra_cost_usd_tf"),
        pl.col("total_cost_usd_tf").sum().alias("total_cost_usd_tf"),
        pl.col("invoice_date").max().alias("latest_invoice_date"),
    )

    # Determine which repair_event_pks have multiple categories
    category_counts = repair_events.group_by("repair_event_pk").agg(
        pl.col("claim_category").n_unique().alias("n_categories")
    )
    repair_events = repair_events.join(category_counts, on="repair_event_pk", how="left")

    # If a repair_event_pk has both categories, append _action / _general suffix
    repair_events = repair_events.with_columns(
        pl.when(pl.col("n_categories") > 1)
        .then(pl.col("repair_event_pk") + pl.lit("_") + pl.col("claim_category").str.to_lowercase())
        .otherwise(pl.col("repair_event_pk"))
        .alias("repair_event_pk"),
    ).drop("n_categories")

    # -----------------------------------------------------------
    # 2. Final select
    # -----------------------------------------------------------
    repair_events = repair_events.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("customer_id").alias(RepairEvent.customer_id),
        pl.col("claim_category").alias(RepairEvent.claim_category),
        pl.col("project").alias(RepairEvent.project),
        (pl.col("customer_id") + pl.lit("-") + pl.col("project")).alias(RepairEvent.project_pk),
        pl.col("received_date").alias(RepairEvent.received_date),
        pl.col("repair_date").alias(RepairEvent.repair_date),
        pl.col("mileage").alias(RepairEvent.mileage),
        pl.col("mileage_type").alias(RepairEvent.mileage_type),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        pl.col("labor_cost").alias(RepairEvent.labor_cost),
        pl.col("part_cost").alias(RepairEvent.part_cost),
        pl.col("extra_cost").alias(RepairEvent.extra_cost),
        pl.col("total_cost").alias(RepairEvent.total_cost),
        pl.col("currency_code").alias(RepairEvent.currency_code),
        pl.col("exchange_rate_to_usd").alias(RepairEvent.exchange_rate_to_usd),
        pl.col("labor_cost_usd").alias(RepairEvent.labor_cost_usd),
        pl.col("part_cost_usd").alias(RepairEvent.part_cost_usd),
        pl.col("extra_cost_usd").alias(RepairEvent.extra_cost_usd),
        pl.col("total_cost_usd").alias(RepairEvent.total_cost_usd),
        pl.col("labor_cost_tf").alias(RepairEvent.labor_cost_tf),
        pl.col("part_cost_tf").alias(RepairEvent.part_cost_tf),
        pl.col("extra_cost_tf").alias(RepairEvent.extra_cost_tf),
        pl.col("total_cost_tf").alias(RepairEvent.total_cost_tf),
        pl.col("labor_cost_usd_tf").alias(RepairEvent.labor_cost_usd_tf),
        pl.col("part_cost_usd_tf").alias(RepairEvent.part_cost_usd_tf),
        pl.col("extra_cost_usd_tf").alias(RepairEvent.extra_cost_usd_tf),
        pl.col("total_cost_usd_tf").alias(RepairEvent.total_cost_usd_tf),
        pl.col("latest_invoice_date").alias(RepairEvent.latest_invoice_date),
    )

    repair_events = repair_events.with_columns(
        (pl.col("vin") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")")).alias("title")
    )

    output_dataset.write_table(repair_events)
