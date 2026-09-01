from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from .utils import (
    add_deterministic_group_index,
    add_invoice_aware_claim_identity,
    build_project_lookup,
    override_project,
)


def _add_item_pk(part_df: pl.DataFrame, project_lookup: pl.DataFrame) -> pl.DataFrame:
    """Add invoice-aware part item PKs while preserving the source row grain."""
    part_df = override_project(part_df, project_lookup).with_row_index("_row_idx")
    part_df = add_invoice_aware_claim_identity(
        part_df,
        customer_id=Customer.FCA,
        customer_id_col="_customer_id",
        vin_col="Vin#",
        claim_col="Claim#",
        debit_col="Debit#",
        filename_col="path",
        project_col="project",
        invoice_date_col="invoice_date",
        claim_pk_col="_claim_pk",
    ).with_columns(
        pl.col("Failed_Part_#").fill_null(pl.col("Other_Part_#")).alias("_resolved_part_number"),
    )

    # Partition and order exactly as the harmonized FCA Claim Part Item transform does.
    result = add_deterministic_group_index(
        part_df,
        value_col="_resolved_part_number",
        group_cols=["_claim_pk", "_resolved_part_number"],
        order_cols=[
            "Claim_Paid_Date/Chargeback_Date",
            "Part_Quantity",
            "Total_Adj_Part_Expense_$_",
            "Supplier_Resp_ID",
            "case_number",
            "invoice_date",
            "path",
        ],
        index_col="_group_idx",
    ).with_columns(
        pl.concat_str(
            ["_claim_pk", pl.col("_resolved_part_number").fill_null("UNKNOWN"), "_group_idx"],
            separator="-",
        ).alias("claim_part_item_pk"),
    )

    return result.sort("_row_idx").drop(
        "_row_idx",
        "_customer_id",
        "_resolved_invoice_id",
        "_canonical_invoice_key",
        "_claim_pk",
        "_group_idx",
        "_resolved_part_number",
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.dc66d3e1-5c1d-42df-b4da-a3c0a337a94a",
    ),
    part_expense=Input("ri.foundry.main.dataset.42169e22-b502-40e3-ac93-472f1f6e8247"),
    case_project_map=Input("ri.foundry.main.dataset.1b4147c0-0532-4c06-ad53-eae752da61b0"),
    manual_excel_map=Input("ri.foundry.main.dataset.79a3fdac-09fd-42e9-83b0-2df1c149bbc8"),
)
def compute(
    output_dataset: LightweightOutput,
    part_expense: LightweightInput,
    case_project_map: LightweightInput,
    manual_excel_map: LightweightInput,
):
    project_lookup = build_project_lookup(case_project_map.polars(), manual_excel_map.polars())
    result = _add_item_pk(part_expense.polars(), project_lookup)
    output_dataset.write_table(result)
