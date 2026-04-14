from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem
from .utils import generate_claim_pk


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.4899a0c7-5f09-401a-9852-2f0e656eaf26",
        checks=ClaimPartItem.checks(),
    ),
    part_expense=Input("ri.foundry.main.dataset.42169e22-b502-40e3-ac93-472f1f6e8247"),
    gcs_parts=Input("ri.foundry.main.dataset.5785e754-eea8-44ce-bbab-cd8b1b775200"),
    lop_cost_recovery=Input("ri.foundry.main.dataset.243c801b-3372-42e4-bfb3-2d8cf86c4275"),
)
def compute(
    output_dataset: LightweightOutput,
    part_expense: LightweightInput,
    gcs_parts: LightweightInput,
    lop_cost_recovery: LightweightInput,
):
    part_df = part_expense.polars()

    # Build a deduplicated part_number -> description lookup from GCS parts
    parts_lookup = (
        gcs_parts.polars(lazy=True)
        .select(
            pl.col("part_number"),
            pl.col("description"),
        )
        .unique(subset=["part_number"])
        .collect()
    )

    result = (
        part_df.with_columns(
            pl.lit(Customer.FCA).alias(ClaimPartItem.customer_id),
            pl.cum_count("Failed_Part_#").over("Vin#", "Claim#", "Failed_Part_#").alias("_group_idx"),
        )
        .select(
            (
                pl.col(ClaimPartItem.customer_id)
                + pl.lit("-")
                + pl.col("Vin#")
                + pl.lit("-")
                + pl.col("Claim#")
                + pl.lit("-")
                + pl.col("Failed_Part_#")
                + pl.lit("-")
                + pl.col("_group_idx").cast(pl.Utf8)
            ).alias(ClaimPartItem.claim_part_item_pk),
            generate_claim_pk(ClaimPartItem.customer_id, "Vin#", "Claim#").alias(ClaimPartItem.claim_pk),
            pl.col("Vin#").alias(ClaimPartItem.vin),
            pl.col(ClaimPartItem.customer_id),
            pl.col("Failed_Part_#").alias(ClaimPartItem.part_number),
            pl.col("Part_Quantity").alias(ClaimPartItem.quantity),
            pl.col("Total_Adj_Part_Expense_$_").alias(ClaimPartItem.part_cost),
            pl.lit("USD").alias(ClaimPartItem.currency_code),
            pl.lit(1.0).alias(ClaimPartItem.exchange_rate_to_usd),
            pl.col("Total_Adj_Part_Expense_$_").alias(ClaimPartItem.part_cost_usd),
            pl.col("Claim_Paid_Date/Chargeback_Date").alias(ClaimPartItem.paid_date),
            pl.col("project").alias(ClaimPartItem.project),
            pl.col("case_number"),
            pl.col("invoice_date"),
        )
        .join(
            parts_lookup,
            left_on=ClaimPartItem.part_number,
            right_on="part_number",
            how="left",
        )
        .with_columns(
            # Replace "undefined" descriptions with null for cleanliness
            pl.when(pl.col("description") == "undefined")
            .then(None)
            .otherwise(pl.col("description"))
            .cast(pl.Utf8)
            .alias(ClaimPartItem.part_description),
        )
        .join(
            lop_cost_recovery.polars()
            .select(
                "case_number",
                "invoice_date",
                (pl.col("Supplier_Resp__%_") / 100.0).alias(ClaimPartItem.technical_factor),
            )
            .unique(subset=["case_number", "invoice_date"]),
            on=["case_number", "invoice_date"],
            how="left",
        )
        .with_columns(
            (pl.col(ClaimPartItem.part_cost) * pl.col(ClaimPartItem.technical_factor)).alias(ClaimPartItem.part_cost_tf),
            (pl.col(ClaimPartItem.part_cost_usd) * pl.col(ClaimPartItem.technical_factor)).alias(ClaimPartItem.part_cost_usd_tf),
        )
        .select(ClaimPartItem.SCHEMA.names())
    )

    output_dataset.write_table(result)
