"""PAG Claim Labor Item — Common table joined with Job Documentation + Job Labor."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem

_ZERO_VIN = "0" * 17
_FINAL_COLS = [
    "claim_labor_item_pk", "claim_pk", "vin", "customer_id",
    "labor_code", "labor_description", "labor_hours",
    "labor_cost", "cost_per_hour", "currency_code",
    "exchange_rate_to_usd", "labor_cost_usd",
    "paid_date", "technical_factor", "labor_cost_tf", "labor_cost_usd_tf", "project",
    "component",
]


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f05e2752-7c63-4715-9c05-1404b7633473",
        checks=ClaimLaborItem.checks(),
    ),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
    doc_j1=Input("ri.foundry.main.dataset.0faf420b-80dc-41c8-91d8-251f067aacfa"),
    doc_12v=Input("ri.foundry.main.dataset.c1d72ff3-f71f-4190-9894-fc53fe400030"),
    labor_j1=Input("ri.foundry.main.dataset.9514bac9-b526-4d58-80ff-5b0d14c26803"),
    labor_12v=Input("ri.foundry.main.dataset.8f0f75c7-8c84-4cb9-aaef-c936857d6d2a"),
    labor_master=Input("ri.foundry.main.dataset.964fe77a-6c35-4621-87b0-e86ed8cd01ff"),
)
def compute(output_dataset, common, doc_j1, doc_12v, labor_j1, labor_12v, labor_master):
    # ══════════════════════════════════════════════════════════════
    # 1. Build doc_labor (Job Doc INNER JOIN Job Labor)
    # ══════════════════════════════════════════════════════════════
    doc = pl.concat([
        doc_j1.polars().select("debit_note_number", "customerStatementId", "warrantyFlag"),
        doc_12v.polars().select("debit_note_number", "customerStatementId", "warrantyFlag"),
    ]).filter(
        pl.col("warrantyFlag").is_in(["RELEVANT_CREDITED", "RELEVANT"])
    ).select("debit_note_number", "customerStatementId").unique()

    labor = pl.concat([
        labor_j1.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId",
                                  "cor_labor_labrOpNo", "cor_labor_text", "cor_labor_calcTuWoSublabo"),
        labor_12v.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId",
                                   "cor_labor_labrOpNo", "cor_labor_text", "cor_labor_calcTuWoSublabo"),
    ])

    doc_labor = labor.join(doc, on=["debit_note_number", "customerStatementId"], how="inner")

    # Filter out rows where cor_labor_calcTuWoSublabo == 0
    doc_labor = doc_labor.filter(pl.col('cor_labor_calcTuWoSublabo') != 0)

    # No group_by — keep all individual rows, drop customerStatementId
    doc_labor = doc_labor.drop("customerStatementId")

    # labor_ratio = individual / total per (vin, claimNo, dbn) using window function
    doc_labor = doc_labor.with_columns(
        pl.col("cor_labor_calcTuWoSublabo").sum().over(["vin", "claimNo", "debit_note_number"]).alias("_labor_total"),
    )
    doc_labor = doc_labor.with_columns(
        pl.when(pl.col("_labor_total") == 0).then(0.0)
          .otherwise(pl.col("cor_labor_calcTuWoSublabo") / pl.col("_labor_total"))
          .fill_nan(0.0).alias("_labor_ratio"),
    )

    # ══════════════════════════════════════════════════════════════
    # 2. Load common table
    # ══════════════════════════════════════════════════════════════
    cm = common.polars().select(
        "vin", "claimNo", "debit_note_number",
        "repairStartDate", "currency", "exchange_rate_to_usd",
        "wage_origin", "wage_sum", "technical_factor",
        "project", "customer_id", "service_date",
    ).rename({"currency": "currency_code", "service_date": "paid_date"})

    # ══════════════════════════════════════════════════════════════
    # 3. INNER JOIN common + doc_labor
    # ══════════════════════════════════════════════════════════════
    joined = cm.join(
        doc_labor,
        on=["vin", "claimNo", "debit_note_number"],
        how="inner",
    )

    # ══════════════════════════════════════════════════════════════
    # 4. Compute columns
    # ══════════════════════════════════════════════════════════════
    joined = joined.with_columns(
        pl.when(pl.col("vin").is_not_null()).then(pl.col("vin")).otherwise(pl.lit('NoVIN')).alias("_pk_vin"),
        pl.when(pl.col("vin").is_not_null()).then(pl.col("repairStartDate"))
          .when(pl.col("claimNo").is_not_null()).then(pl.col("claimNo"))
          .otherwise(pl.col("debit_note_number")).alias("_pk_id"),
    )

    joined = joined.with_columns(
        # labor_cost = wage_origin_avg * labor_ratio
        (pl.col("wage_origin") * pl.col("_labor_ratio")).fill_nan(None).alias("labor_cost"),
        # labor_hours = calcTuWoSublabo / 60
        (pl.col("cor_labor_calcTuWoSublabo").cast(pl.Float64) / 60.0).alias("labor_hours"),
        # labor_cost_tf = wage_sum * labor_ratio
        (pl.col("wage_sum") * pl.col("_labor_ratio")).fill_nan(None).alias("labor_cost_tf"),
        # labor_code, labor_description
        pl.col("cor_labor_labrOpNo").alias("labor_code"),
    )

    # Join with labor_master to get labor_text for labor_description
    lm = labor_master.polars().select("labor_op_no", "labor_text")
    joined = joined.join(lm, left_on="labor_code", right_on="labor_op_no", how="left")
    joined = joined.with_columns(
        pl.col("labor_text").alias("labor_description"),
    )

    # Assign row number within each (vin, claimNo, dbn, labor_code) group for unique PK
    joined = joined.with_columns(
        pl.col("labor_code").cum_count().over(["_pk_vin", "claimNo", "debit_note_number", "labor_code"]).cast(pl.Utf8).alias("_row_num"),
    )

    # PK: PAG-{vin or NoVIN}-{claimNo}-{debit_note_number}-{labor_code}-{row_number}
    joined = joined.with_columns(
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_pk_vin") + pl.lit("-")
         + pl.col("claimNo").fill_null("") + pl.lit("-")
         + pl.col("debit_note_number").fill_null("") + pl.lit("-")
         + pl.col("labor_code").fill_null("") + pl.lit("-")
         + pl.col("_row_num")).alias("claim_labor_item_pk"),
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_pk_vin") + pl.lit("-")
         + pl.col("claimNo").fill_null("") + pl.lit("-")
         + pl.col("debit_note_number").fill_null("")).alias("claim_pk"),
    )

    # ══════════════════════════════════════════════════════════════
    # 5. USD conversions + cost_per_hour
    # ══════════════════════════════════════════════════════════════
    joined = joined.with_columns(
        (pl.col("labor_cost") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("labor_cost_usd"),
        (pl.col("labor_cost_tf") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("labor_cost_usd_tf"),
    )
    joined = joined.with_columns(
        pl.when(pl.col("labor_hours") == 0)
          .then(0.0)
          .otherwise(pl.col("labor_cost_usd") / pl.col("labor_hours"))
          .fill_nan(None).alias("cost_per_hour"),
    )

    # ══════════════════════════════════════════════════════════════
    # 6. Rounding
    # ══════════════════════════════════════════════════════════════
    joined = joined.with_columns(
        pl.col("labor_hours").round(4),
        pl.col("labor_cost").round(4),
        pl.col("cost_per_hour").round(4),
        pl.col("labor_cost_usd").round(4),
        pl.col("labor_cost_tf").round(4),
        pl.col("labor_cost_usd_tf").round(4),
        pl.col("technical_factor").round(4),
        pl.col("exchange_rate_to_usd").round(10),
    )

    # ══════════════════════════════════════════════════════════════
    # 7. Final select + sort
    # ══════════════════════════════════════════════════════════════
    joined = joined.with_columns(pl.lit("Pack").alias("component"))
    result = joined.select(_FINAL_COLS).unique(subset=["claim_labor_item_pk"], keep="first").sort(["claim_pk", "claim_labor_item_pk"])
    output_dataset.write_table(result)
