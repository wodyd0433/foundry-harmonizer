from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem
from .utils import add_deterministic_group_index, add_invoice_aware_claim_identity, build_project_lookup, override_project


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.4899a0c7-5f09-401a-9852-2f0e656eaf26",
        checks=ClaimPartItem.checks(),
    ),
    part_expense=Input("ri.foundry.main.dataset.42169e22-b502-40e3-ac93-472f1f6e8247"),
    gcs_parts=Input("ri.foundry.main.dataset.5785e754-eea8-44ce-bbab-cd8b1b775200"),
    lop_cost_recovery=Input("ri.foundry.main.dataset.243c801b-3372-42e4-bfb3-2d8cf86c4275"),
    case_project_map=Input("ri.foundry.main.dataset.1b4147c0-0532-4c06-ad53-eae752da61b0"),
    manual_excel_map=Input("ri.foundry.main.dataset.79a3fdac-09fd-42e9-83b0-2df1c149bbc8"),
)
def compute(
    output_dataset: LightweightOutput,
    part_expense: LightweightInput,
    gcs_parts: LightweightInput,
    lop_cost_recovery: LightweightInput,
    case_project_map: LightweightInput,
    manual_excel_map: LightweightInput,
):
    project_lookup = build_project_lookup(case_project_map.polars(), manual_excel_map.polars())

    part_df = part_expense.polars()
    part_df = override_project(part_df, project_lookup)
    part_df = add_invoice_aware_claim_identity(
        part_df,
        customer_id=Customer.FCA,
        customer_id_col=ClaimPartItem.customer_id,
        vin_col="Vin#",
        claim_col="Claim#",
        debit_col="Debit#",
        filename_col="path",
        project_col=ClaimPartItem.project,
        invoice_date_col="invoice_date",
        claim_pk_col=ClaimPartItem.claim_pk,
    )

    # Fallback: if Failed_Part_# is null, use Other_Part_#
    part_df = part_df.with_columns(
        pl.col("Failed_Part_#").fill_null(pl.col("Other_Part_#")).alias("_resolved_part_number"),
    )

    # Prepare technical factor lookups from cost recovery
    cost_recovery_df = lop_cost_recovery.polars()

    # Count distinct Supplier_Resp__%_ per invoice
    resp_count = (
        cost_recovery_df
        .group_by("case_number", "invoice_date")
        .agg(pl.col("Supplier_Resp__%_").n_unique().alias("_resp_count"))
    )

    # Single TF: one Supplier_Resp__%_ per invoice → join on case_number + invoice_date
    single_tf = (
        cost_recovery_df
        .join(resp_count.filter(pl.col("_resp_count") == 1), on=["case_number", "invoice_date"])
        .select(
            "case_number",
            "invoice_date",
            (pl.col("Supplier_Resp__%_") / 100.0).alias(ClaimPartItem.technical_factor),
        )
        .unique(subset=["case_number", "invoice_date"])
    )

    # Multi TF: multiple Supplier_Resp__%_ per invoice → join on case_number + invoice_date + Supplier_Resp_ID
    multi_tf = (
        cost_recovery_df
        .join(resp_count.filter(pl.col("_resp_count") > 1), on=["case_number", "invoice_date"])
        .select(
            "case_number",
            "invoice_date",
            pl.col("Supplier_Resp_ID").cast(pl.Int64).alias("_supplier_resp_id"),
            (pl.col("Supplier_Resp__%_") / 100.0).alias("_tf_multi"),
        )
        .unique(subset=["case_number", "invoice_date", "_supplier_resp_id"])
    )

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

    part_df = add_deterministic_group_index(
        part_df,
        value_col="_resolved_part_number",
        group_cols=[ClaimPartItem.claim_pk, "_resolved_part_number"],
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
    )

    result = (
        part_df.select(
            (
                pl.col(ClaimPartItem.claim_pk)
                + pl.lit("-")
                + pl.col("_resolved_part_number").fill_null("UNKNOWN")
                + pl.lit("-")
                + pl.col("_group_idx").cast(pl.Utf8)
            ).alias(ClaimPartItem.claim_part_item_pk),
            pl.col(ClaimPartItem.claim_pk),
            pl.col("Vin#").alias(ClaimPartItem.vin),
            pl.col(ClaimPartItem.customer_id),
            pl.col("_resolved_part_number").alias(ClaimPartItem.part_number),
            pl.col("Part_Quantity").alias(ClaimPartItem.quantity),
            pl.col("Total_Adj_Part_Expense_$_").alias(ClaimPartItem.part_cost),
            pl.lit("USD").alias(ClaimPartItem.currency_code),
            pl.lit(1.0).alias(ClaimPartItem.exchange_rate_to_usd),
            pl.col("Total_Adj_Part_Expense_$_").alias(ClaimPartItem.part_cost_usd),
            pl.col("Claim_Paid_Date/Chargeback_Date").alias(ClaimPartItem.paid_date),
            pl.col("project").alias(ClaimPartItem.project),
            pl.col("case_number"),
            pl.col("invoice_date"),
            pl.col("Supplier_Resp_ID").cast(pl.Int64).alias("_supplier_resp_id"),
            pl.col("_resolved_invoice_id").alias("source_invoice_id"),
            pl.col("path").alias("source_file_name"),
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
        # Join single-resp TF (case_number + invoice_date only)
        .join(single_tf, on=["case_number", "invoice_date"], how="left")
        # Join multi-resp TF (case_number + invoice_date + Supplier_Resp_ID)
        .join(multi_tf, on=["case_number", "invoice_date", "_supplier_resp_id"], how="left")
        # Coalesce: prefer multi-resp TF when available, otherwise use single-resp TF
        .with_columns(
            pl.coalesce(pl.col("_tf_multi"), pl.col(ClaimPartItem.technical_factor)).alias(ClaimPartItem.technical_factor),
        )
        .drop("_tf_multi", "_supplier_resp_id")
        .with_columns(
            (pl.col(ClaimPartItem.part_cost) * pl.col(ClaimPartItem.technical_factor)).alias(ClaimPartItem.part_cost_tf),
            (pl.col(ClaimPartItem.part_cost_usd) * pl.col(ClaimPartItem.technical_factor)).alias(ClaimPartItem.part_cost_usd_tf),
        )
        .with_columns(pl.lit("Pack").alias(ClaimPartItem.component))
        .select(ClaimPartItem.SCHEMA.names())
    )

    output_dataset.write_table(result)