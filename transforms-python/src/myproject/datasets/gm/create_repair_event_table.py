"""GM Repair Event — Build repair event table from unified GM Warranty Claim."""

import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.repair_event import RepairEvent
from ...schemas.customer import Customer


_OUTPUT_RID = "ri.foundry.main.dataset.e8e8f8aa-b68c-4194-b46d-bfd307f458fb"

# Input: unified GM Warranty Claim (output of create_warranty_table.py in this folder)
_WARRANTY_CLAIM_RID = "ri.foundry.main.dataset.8233b34d-27d7-41f1-8641-12ddd8961b9d"


@transform.using(
    output_dataset=Output(_OUTPUT_RID, checks=RepairEvent.checks()),
    source=Input(_WARRANTY_CLAIM_RID),
)
def compute(output_dataset, source):
    df = source.polars()

    df = df.filter(pl.col("repair_event_pk").is_not_null())

    agg = df.group_by("repair_event_pk").agg(
        pl.col("vin").first(),
        pl.col("project").first(),
        pl.col("received_date").max(),
        pl.col("occurrence_date").first(),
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
        pl.lit("General").alias("claim_category"),
        pl.col("project"),
        (pl.lit("GM-") + pl.col("project")).alias("project_pk"),
        pl.col("received_date"),
        pl.col("occurrence_date"),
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
        (pl.col("vin") + pl.lit(" (") + pl.col("occurrence_date").cast(pl.Utf8) + pl.lit(")")).alias("title"),
    )

    output_dataset.write_table(result)
