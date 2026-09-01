from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from .utils import (
    add_deterministic_group_index,
    add_invoice_aware_claim_identity,
    build_project_lookup,
    override_project,
)


def _add_item_pks(lop_df: pl.DataFrame, project_lookup: pl.DataFrame) -> pl.DataFrame:
    """Add invoice-aware labor/extra item PKs while preserving the source row grain."""
    lop_df = override_project(lop_df, project_lookup).with_row_index("_row_idx")
    lop_df = add_invoice_aware_claim_identity(
        lop_df,
        customer_id=Customer.FCA,
        customer_id_col="_customer_id",
        vin_col="Vin#",
        claim_col="Claim#",
        debit_col="Debit_#",
        filename_col="path",
        project_col="project",
        invoice_date_col="invoice_date",
        claim_pk_col="_claim_pk",
    )

    # Labor items use non-zero LOP hours. Partition and order exactly as the
    # harmonized FCA Claim Labor Item transform does.
    labor_with_pk = add_deterministic_group_index(
        lop_df.filter(pl.col("LOP__Hours_") > 0),
        value_col="LOP",
        group_cols=["_claim_pk", "LOP"],
        order_cols=[
            "Claim_Paid_Date/Chargeback_Date",
            "LOP__Hours_",
            "Total_Adj_LOP_Expense__$_",
            "Supplier_Resp_ID",
            "case_number",
            "invoice_date",
            "path",
        ],
        index_col="_group_idx",
    ).select(
        "_row_idx",
        pl.concat_str(["_claim_pk", "LOP", "_group_idx"], separator="-").alias("claim_labor_item_pk"),
    )

    # Extra items use zero LOP hours. Partition and order exactly as the
    # harmonized FCA Claim Extra Item transform does.
    extra_with_pk = add_deterministic_group_index(
        lop_df.filter(pl.col("LOP__Hours_") == 0),
        value_col="LOP",
        group_cols=["_claim_pk", "LOP"],
        order_cols=[
            "Claim_Paid_Date/Chargeback_Date",
            "Claim_Labor_Expense__$_",
            "Supplier_Resp_ID",
            "case_number",
            "invoice_date",
            "path",
        ],
        index_col="_group_idx",
    ).select(
        "_row_idx",
        pl.concat_str(["_claim_pk", "LOP", "_group_idx"], separator="-").alias("claim_extra_item_pk"),
    )

    return (
        lop_df.join(labor_with_pk, on="_row_idx", how="left")
        .join(extra_with_pk, on="_row_idx", how="left")
        .sort("_row_idx")
        .drop(
            "_row_idx",
            "_customer_id",
            "_resolved_invoice_id",
            "_canonical_invoice_key",
            "_claim_pk",
        )
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.296d4818-1708-410d-a896-98c24973f264",
    ),
    lop_expense=Input("ri.foundry.main.dataset.ea530fec-9032-4d96-a107-4271ffe7fc01"),
    case_project_map=Input("ri.foundry.main.dataset.1b4147c0-0532-4c06-ad53-eae752da61b0"),
    manual_excel_map=Input("ri.foundry.main.dataset.79a3fdac-09fd-42e9-83b0-2df1c149bbc8"),
)
def compute(
    output_dataset: LightweightOutput,
    lop_expense: LightweightInput,
    case_project_map: LightweightInput,
    manual_excel_map: LightweightInput,
):
    project_lookup = build_project_lookup(case_project_map.polars(), manual_excel_map.polars())
    result = _add_item_pks(lop_expense.polars(), project_lookup)
    output_dataset.write_table(result)
