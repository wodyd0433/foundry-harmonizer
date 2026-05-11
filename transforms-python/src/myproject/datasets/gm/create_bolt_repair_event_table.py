"""GM Bolt Repair Event — Build repair event table from Bolt Warranty Claim."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.repair_event import RepairEvent
from ...schemas.customer import Customer


_INPUT_RID = "ri.foundry.main.dataset.9976c9f2-cee5-408b-838d-7f2db646f04f"
_OUTPUT_RID = "ri.foundry.main.dataset.05a61560-3e51-4ce7-9925-a14148ee7fe2"


@transform.using(
    output_dataset=Output(_OUTPUT_RID, checks=RepairEvent.checks()),
    source=Input(_INPUT_RID),
)
def compute(output_dataset, source):
    df = source.polars()

    df = df.filter(pl.col("repair_event_pk").is_not_null())

    agg = df.group_by("repair_event_pk").agg(
        pl.col("vin").first(),
        pl.col("received_date").max(),
        pl.col("repair_date").first(),
        pl.col("mileage").max(),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost").sum(),
        pl.col("part_cost").sum(),
        pl.col("extra_cost").sum(),
        pl.col("total_cost").sum(),
        pl.col("labor_cost_usd").sum(),
        pl.col("part_cost_usd").sum(),
        pl.col("extra_cost_usd").sum(),
        pl.col("total_cost_usd").sum(),
        pl.col("labor_cost_tf").sum(),
        pl.col("part_cost_tf").sum(),
        pl.col("extra_cost_tf").sum(),
        pl.col("total_cost_tf").sum(),
        pl.col("labor_cost_usd_tf").sum(),
        pl.col("part_cost_usd_tf").sum(),
        pl.col("extra_cost_usd_tf").sum(),
        pl.col("total_cost_usd_tf").sum(),
        pl.col("invoice_date").max().alias("latest_invoice_date"),
    )

    result = agg.select(
        pl.col("repair_event_pk"),
        pl.col("vin"),
        pl.lit(Customer.GM).alias("customer_id"),
        pl.lit("Field General").alias("project"),
        (pl.lit("GM-") + pl.lit("Field General")).alias("project_pk"),
        pl.col("received_date"),
        pl.col("repair_date"),
        pl.col("mileage"),
        pl.lit("mile").alias("mileage_type"),
        pl.col("claim_count"),
        pl.col("labor_cost"),
        pl.col("part_cost"),
        pl.col("extra_cost"),
        pl.col("total_cost"),
        pl.lit("USD").alias("currency_code"),
        pl.lit(1.0).alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd"),
        pl.col("part_cost_usd"),
        pl.col("extra_cost_usd"),
        pl.col("total_cost_usd"),
        pl.col("labor_cost_tf"),
        pl.col("part_cost_tf"),
        pl.col("extra_cost_tf"),
        pl.col("total_cost_tf"),
        pl.col("labor_cost_usd_tf"),
        pl.col("part_cost_usd_tf"),
        pl.col("extra_cost_usd_tf"),
        pl.col("total_cost_usd_tf"),
        pl.col("latest_invoice_date"),
        pl.lit(None).cast(pl.Utf8).alias("title"),
    )

    output_dataset.write_table(result)
