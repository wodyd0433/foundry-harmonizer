from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem
from .utils import generate_claim_pk


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.4899a0c7-5f09-401a-9852-2f0e656eaf26",
        checks=ClaimPartItem.checks(Customer.FCA),
    ),
    part_expense=Input("ri.foundry.main.dataset.42169e22-b502-40e3-ac93-472f1f6e8247"),
)
def compute(output_dataset: LightweightOutput, part_expense: LightweightInput):
    part_df = part_expense.polars()

    result = part_df.with_columns(
        pl.lit(Customer.FCA).alias(ClaimPartItem.customer_id),
        pl.cum_count("Failed_Part_#").over("Vin#", "Claim#", "Failed_Part_#").alias("_group_idx"),
    ).select(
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
        pl.lit(None).cast(pl.Utf8).alias(ClaimPartItem.part_description),
        pl.col("Part_Quantity").alias(ClaimPartItem.quantity),
        pl.col("Total_Adj_Part_Expense_$_").alias(ClaimPartItem.part_cost),
        pl.col("Claim_Paid_Date/Chargeback_Date").alias(ClaimPartItem.paid_date),
    )

    output_dataset.write_dataframe(result)
