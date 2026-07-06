from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.dc66d3e1-5c1d-42df-b4da-a3c0a337a94a",
    ),
    part_expense=Input("ri.foundry.main.dataset.42169e22-b502-40e3-ac93-472f1f6e8247"),
)
def compute(
    output_dataset: LightweightOutput,
    part_expense: LightweightInput,
):
    part_df = part_expense.polars()

    # Fallback: if Failed_Part_# is null, use Other_Part_#
    part_df = part_df.with_columns(
        pl.col("Failed_Part_#").fill_null(pl.col("Other_Part_#")).alias("_resolved_part_number"),
    )

    result = part_df.with_columns(
        pl.lit("FCA").alias("_customer_id"),
        pl.cum_count("_resolved_part_number").over("Vin#", "Claim#", "_resolved_part_number").alias("_group_idx"),
    ).with_columns(
        (
            pl.col("_customer_id")
            + pl.lit("-")
            + pl.col("Vin#")
            + pl.lit("-")
            + pl.col("Claim#")
            + pl.lit("-")
            + pl.col("_resolved_part_number").fill_null("UNKNOWN")
            + pl.lit("-")
            + pl.col("_group_idx").cast(pl.Utf8)
        ).alias("claim_part_item_pk"),
    ).drop("_customer_id", "_group_idx", "_resolved_part_number")

    output_dataset.write_table(result)
