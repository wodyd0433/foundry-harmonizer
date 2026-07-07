from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem
from .utils import generate_claim_pk, build_project_lookup, override_project


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.fa1c7c41-07d9-49cd-a0df-8f9eb93c4d49",
        checks=ClaimLaborItem.checks(),
    ),
    lop_expense=Input("ri.foundry.main.dataset.ea530fec-9032-4d96-a107-4271ffe7fc01"),
    lop_details=Input("ri.foundry.main.dataset.edcab69a-7b8d-4fcf-8140-3f42df9d227c"),
    lop_cost_recovery=Input("ri.foundry.main.dataset.243c801b-3372-42e4-bfb3-2d8cf86c4275"),
    case_project_map=Input("ri.foundry.main.dataset.1b4147c0-0532-4c06-ad53-eae752da61b0"),
    manual_excel_map=Input("ri.foundry.main.dataset.79a3fdac-09fd-42e9-83b0-2df1c149bbc8"),
)
def compute(
    output_dataset: LightweightOutput,
    lop_expense: LightweightInput,
    lop_details: LightweightInput,
    lop_cost_recovery: LightweightInput,
    case_project_map: LightweightInput,
    manual_excel_map: LightweightInput,
):
    project_lookup = build_project_lookup(case_project_map.polars(), manual_excel_map.polars())

    lop_df = lop_expense.polars().filter(pl.col("LOP__Hours_") > 0)  # Labor Items have non-zero lop hours
    lop_df = override_project(lop_df, project_lookup)
    lop_ref = lop_details.polars()

    # -----------------------------------------------------------
    # 1. Deduplicate LOP reference (some lop_ids have duplicate rows)
    # -----------------------------------------------------------
    lop_ref_deduped = (
        lop_ref
        .sort("description", nulls_last=True)  # prefer non-null descriptions
        .unique(subset=["lop_id"], keep="first")
        .select(
            pl.col("lop_id"),
            pl.col("description").alias(ClaimLaborItem.labor_description),
        )
    )

    # -----------------------------------------------------------
    # 2. Filter out cancelled rows, join with LOP descriptions,
    #    join with lop_cost_recovery to get technical_factor,
    #    generate PK with within-group rank for duplicates
    # -----------------------------------------------------------
    result = (
        lop_df.join(lop_ref_deduped, left_on="LOP", right_on="lop_id", how="left")
        .with_columns(
            pl.lit(Customer.FCA).alias(ClaimLaborItem.customer_id),
            pl.cum_count("LOP").over("Vin#", "Claim#", "LOP").alias("_group_idx"),
        )
        .select(
            (
                pl.col(ClaimLaborItem.customer_id)
                + pl.lit("-")
                + pl.col("Vin#")
                + pl.lit("-")
                + pl.col("Claim#")
                + pl.lit("-")
                + pl.col("LOP")
                + pl.lit("-")
                + pl.col("_group_idx").cast(pl.Utf8)
            ).alias(ClaimLaborItem.claim_labor_item_pk),
            generate_claim_pk(ClaimLaborItem.customer_id, "Vin#", "Claim#").alias(ClaimLaborItem.claim_pk),
            pl.col("Vin#").alias(ClaimLaborItem.vin),
            pl.col(ClaimLaborItem.customer_id),
            pl.col("LOP").alias(ClaimLaborItem.labor_code),
            pl.col(ClaimLaborItem.labor_description),
            pl.col("LOP__Hours_").alias(ClaimLaborItem.labor_hours),
            pl.col("Total_Adj_LOP_Expense__$_").alias(ClaimLaborItem.labor_cost),
            pl.when(pl.col("LOP__Hours_") != 0)
            .then(pl.col("Total_Adj_LOP_Expense__$_") / pl.col("LOP__Hours_"))
            .otherwise(None)
            .alias(ClaimLaborItem.cost_per_hour),
            pl.lit("USD").alias(ClaimLaborItem.currency_code),
            pl.lit(1.0).alias(ClaimLaborItem.exchange_rate_to_usd),
            pl.col("Total_Adj_LOP_Expense__$_").alias(ClaimLaborItem.labor_cost_usd),
            pl.col("Claim_Paid_Date/Chargeback_Date").alias(ClaimLaborItem.paid_date),
            pl.col("project").alias(ClaimLaborItem.project),
            pl.col("case_number"),
            pl.col("invoice_date"),
            pl.coalesce(pl.col("Debit_#"), pl.col("case_number")).alias("source_invoice_id"),
            pl.col("path").alias("source_file_name"),
        )
        .join(
            lop_cost_recovery.polars()
            .select(
                "case_number",
                "invoice_date",
                (pl.col("Supplier_Resp__%_") / 100.0).alias(ClaimLaborItem.technical_factor),
            )
            .unique(subset=["case_number", "invoice_date"]),
            on=["case_number", "invoice_date"],
            how="left",
        )
        .with_columns(
            (pl.col(ClaimLaborItem.labor_cost) * pl.col(ClaimLaborItem.technical_factor)).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col(ClaimLaborItem.labor_cost_usd) * pl.col(ClaimLaborItem.technical_factor)).alias(ClaimLaborItem.labor_cost_usd_tf),
        )
        .with_columns(pl.lit("Pack").alias(ClaimLaborItem.component))
        .select(ClaimLaborItem.SCHEMA.names())
    )

    output_dataset.write_table(result)