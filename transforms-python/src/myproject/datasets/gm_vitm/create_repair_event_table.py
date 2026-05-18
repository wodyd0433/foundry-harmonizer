"""GM VITM Repair Event — Build repair event table from VITM Warranty Claim."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.repair_event import RepairEvent
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/GM/Field General/Harmonized/GM VITM Repair Event",
        checks=RepairEvent.checks(),
    ),
    source=Input("/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/GM/Field General/Harmonized/GM VITM Warranty Claim"),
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
        pl.lit("VITM").alias("project"),
        pl.lit("GM-VITM").alias("project_pk"),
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
        (pl.col("vin") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")")).alias("title"),
    )

    output_dataset.write_table(result)
