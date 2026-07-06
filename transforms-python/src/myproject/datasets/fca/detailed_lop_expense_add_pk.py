from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.296d4818-1708-410d-a896-98c24973f264",
    ),
    lop_expense=Input("ri.foundry.main.dataset.ea530fec-9032-4d96-a107-4271ffe7fc01"),
)
def compute(
    output_dataset: LightweightOutput,
    lop_expense: LightweightInput,
):
    lop_df = lop_expense.polars()

    # Add row index to preserve original order for join-back
    lop_df = lop_df.with_row_index("_row_idx")

    # ---------------------------------------------------------------
    # 1. Claim Labor Item PK (LOP__Hours_ > 0)
    #    Matches create_claim_labor_item_table.py logic exactly
    # ---------------------------------------------------------------
    labor_filtered = lop_df.filter(pl.col("LOP__Hours_") > 0)
    labor_with_pk = (
        labor_filtered.with_columns(
            pl.cum_count("LOP").over("Vin#", "Claim#", "LOP").alias("_group_idx"),
        )
        .with_columns(
            (
                pl.lit("FCA")
                + pl.lit("-")
                + pl.col("Vin#")
                + pl.lit("-")
                + pl.col("Claim#")
                + pl.lit("-")
                + pl.col("LOP")
                + pl.lit("-")
                + pl.col("_group_idx").cast(pl.Utf8)
            ).alias("claim_labor_item_pk"),
        )
        .select("_row_idx", "claim_labor_item_pk")
    )

    # ---------------------------------------------------------------
    # 2. Claim Extra Item PK (LOP__Hours_ == 0)
    #    Matches create_claim_extra_item_table.py logic exactly
    # ---------------------------------------------------------------
    extra_filtered = lop_df.filter(pl.col("LOP__Hours_") == 0)
    extra_with_pk = (
        extra_filtered.with_columns(
            pl.cum_count("LOP").over("Vin#", "Claim#", "LOP").alias("_group_idx"),
        )
        .with_columns(
            (
                pl.lit("FCA")
                + pl.lit("-")
                + pl.col("Vin#")
                + pl.lit("-")
                + pl.col("Claim#")
                + pl.lit("-")
                + pl.col("LOP")
                + pl.lit("-")
                + pl.col("_group_idx").cast(pl.Utf8)
            ).alias("claim_extra_item_pk"),
        )
        .select("_row_idx", "claim_extra_item_pk")
    )

    # ---------------------------------------------------------------
    # 3. Join both PKs back to original data
    #    - Rows with LOP__Hours_ > 0: claim_labor_item_pk populated, claim_extra_item_pk null
    #    - Rows with LOP__Hours_ == 0: claim_extra_item_pk populated, claim_labor_item_pk null
    # ---------------------------------------------------------------
    result = (
        lop_df
        .join(labor_with_pk, on="_row_idx", how="left")
        .join(extra_with_pk, on="_row_idx", how="left")
        .drop("_row_idx")
    )

    output_dataset.write_table(result)
