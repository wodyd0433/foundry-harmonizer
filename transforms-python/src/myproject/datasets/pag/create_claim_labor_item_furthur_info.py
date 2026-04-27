"""PAG Claim Labor Item (Further Info) — Common table + Job Doc/Labor with additional doc columns."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.customer import Customer

_ZERO_VIN = "0" * 17

_DL_EXTRA_RENAME = {
    "docuTypeCluster": "docType",
    "breakdownRelevant": "breakdown",
    "location_fes5Id": "complaint_location_code",
    "location_locationTextBezeichnung": "complaint_location_text",
    "symptom_schadensArtId": "complaint_symptom_code",
    "symptom_symptomTextBezeichnung": "complaint_symptom_text",
    "additionalInformation": "complaint_furthur_information",
    "cau_location_fes5Id": "cause_location_code",
    "cau_location_locationTextBezeichnung": "cause_location_text",
    "cau_symptom_schadensArtId": "cause_symptom_code",
    "cau_symptom_symptomTextBezeichnung": "cause_symptom_text",
    "cau_additionalInformation": "cause_furthur_information",
    "cor_description": "repair_furthur_information",
}

_DOC_EXTRA_COLS = list(_DL_EXTRA_RENAME.keys())

_FINAL_COLS = [
    "claim_labor_item_pk", "claim_pk", "vin", "customer_id",
    "customerStatementId", "docType", "warrantyFlag", "breakdown",
    "complaint_location_code", "complaint_location_text",
    "complaint_symptom_code", "complaint_symptom_text", "complaint_furthur_information",
    "cause_location_code", "cause_location_text",
    "cause_symptom_code", "cause_symptom_text", "cause_furthur_information",
    "repair_furthur_information",
    "labor_code", "labor_description", "labor_hours",
    "labor_cost", "cost_per_hour", "currency_code",
    "exchange_rate_to_usd", "labor_cost_usd",
    "paid_date", "technical_factor", "labor_cost_tf", "labor_cost_usd_tf", "project",
]


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.76b494e2-8fbf-4d09-a122-7d3b2c735eed"),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
    doc_j1=Input("ri.foundry.main.dataset.0faf420b-80dc-41c8-91d8-251f067aacfa"),
    doc_12v=Input("ri.foundry.main.dataset.c1d72ff3-f71f-4190-9894-fc53fe400030"),
    labor_j1=Input("ri.foundry.main.dataset.9514bac9-b526-4d58-80ff-5b0d14c26803"),
    labor_12v=Input("ri.foundry.main.dataset.8f0f75c7-8c84-4cb9-aaef-c936857d6d2a"),
    labor_master=Input("ri.foundry.main.dataset.964fe77a-6c35-4621-87b0-e86ed8cd01ff"),
)
def compute(output_dataset, common, doc_j1, doc_12v, labor_j1, labor_12v, labor_master):
    # ── 1. Build doc_labor with extra doc columns ──
    _doc_select = ["debit_note_number", "customerStatementId", "warrantyFlag"] + _DOC_EXTRA_COLS
    doc = pl.concat([
        doc_j1.polars().select(_doc_select),
        doc_12v.polars().select(_doc_select),
    ]).filter(pl.col("warrantyFlag").is_in(["RELEVANT_CREDITED", "RELEVANT"]))

    doc_unique = doc.select("debit_note_number", "customerStatementId").unique()

    labor = pl.concat([
        labor_j1.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId",
                                  "cor_labor_labrOpNo", "cor_labor_text", "cor_labor_calcTuWoSublabo"),
        labor_12v.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId",
                                   "cor_labor_labrOpNo", "cor_labor_text", "cor_labor_calcTuWoSublabo"),
    ])

    doc_labor = labor.join(doc_unique, on=["debit_note_number", "customerStatementId"], how="inner")

    # Filter out rows where cor_labor_calcTuWoSublabo == 0
    doc_labor = doc_labor.filter(pl.col('cor_labor_calcTuWoSublabo') != 0)

    # Group by (vin, claimNo, cor_labor_labrOpNo, dbn, customerStatementId)
    doc_labor = doc_labor.group_by(["vin", "claimNo", "cor_labor_labrOpNo", "debit_note_number", "customerStatementId"]).agg(
        pl.col("cor_labor_text").first(),
        pl.col("cor_labor_calcTuWoSublabo").sum(),
    )

    # labor_ratio
    labor_total = doc_labor.group_by(["vin", "claimNo", "debit_note_number"]).agg(
        pl.col("cor_labor_calcTuWoSublabo").sum().alias("_labor_total"),
    )
    doc_labor = doc_labor.join(labor_total, on=["vin", "claimNo", "debit_note_number"], how="left")
    doc_labor = doc_labor.with_columns(
        pl.when(pl.col("_labor_total") == 0).then(0.0)
          .otherwise(pl.col("cor_labor_calcTuWoSublabo") / pl.col("_labor_total"))
          .fill_nan(0.0).alias("_labor_ratio"),
    )

    # Join extra doc columns back
    doc_extra = doc.unique(subset=["debit_note_number", "customerStatementId"], keep="first")
    doc_labor = doc_labor.join(doc_extra, on=["debit_note_number", "customerStatementId"], how="left")

    # ── 2. Load common table ──
    cm = common.polars().select(
        "vin", "claimNo", "debit_note_number",
        "repairStartDate", "currency", "exchange_rate_to_usd",
        "wage_origin", "wage_sum", "technical_factor",
        "project", "customer_id", "service_date",
    ).rename({"currency": "currency_code", "service_date": "paid_date"})

    # ── 3. INNER JOIN common + doc_labor ──
    joined = cm.join(doc_labor, on=["vin", "claimNo", "debit_note_number"], how="inner")

    # ── 4. Compute columns ──
    joined = joined.with_columns(
        pl.when(pl.col("vin").is_not_null()).then(pl.col("vin")).otherwise(pl.lit('NoVIN')).alias("_pk_vin"),
        pl.when(pl.col("vin").is_not_null()).then(pl.col("repairStartDate"))
          .when(pl.col("claimNo").is_not_null()).then(pl.col("claimNo"))
          .otherwise(pl.col("debit_note_number")).alias("_pk_id"),
    )
    joined = joined.with_columns(
        (pl.col("wage_origin") * pl.col("_labor_ratio")).fill_nan(None).alias("labor_cost"),
        (pl.col("cor_labor_calcTuWoSublabo").cast(pl.Float64) / 60.0).alias("labor_hours"),
        (pl.col("wage_sum") * pl.col("_labor_ratio")).fill_nan(None).alias("labor_cost_tf"),
        pl.col("cor_labor_labrOpNo").alias("labor_code"),
    )

    # Join with labor_master to get labor_text for labor_description
    lm = labor_master.polars().select("labor_op_no", "labor_text")
    joined = joined.join(lm, left_on="labor_code", right_on="labor_op_no", how="left")
    joined = joined.with_columns(
        pl.col("labor_text").alias("labor_description"),
    )

    # Rename doc extra columns
    for src, dst in _DL_EXTRA_RENAME.items():
        if src in joined.columns:
            joined = joined.rename({src: dst})

    # PK: PAG-{vin or NoVIN}-{claimNo}-{debit_note_number}-{labor_code}
    joined = joined.with_columns(
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_pk_vin") + pl.lit("-")
         + pl.col("claimNo").fill_null("") + pl.lit("-")
         + pl.col("debit_note_number").fill_null("") + pl.lit("-")
         + pl.col("labor_code").fill_null("")).alias("claim_labor_item_pk"),
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_pk_vin") + pl.lit("-")
         + pl.col("claimNo").fill_null("") + pl.lit("-")
         + pl.col("debit_note_number").fill_null("")).alias("claim_pk"),
    )

    # ── 5. USD conversions + cost_per_hour ──
    joined = joined.with_columns(
        (pl.col("labor_cost") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("labor_cost_usd"),
        (pl.col("labor_cost_tf") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("labor_cost_usd_tf"),
    )
    joined = joined.with_columns(
        pl.when(pl.col("labor_hours") == 0).then(0.0)
          .otherwise(pl.col("labor_cost_usd") / pl.col("labor_hours"))
          .fill_nan(None).alias("cost_per_hour"),
    )

    # ── 6. Rounding ──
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

    # ── 7. Final select + sort ──
    result = joined.select(_FINAL_COLS).sort(["claim_pk", "claim_labor_item_pk"])
    output_dataset.write_table(result)
