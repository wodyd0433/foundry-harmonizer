"""GM VITM Warranty Claim — Harmonize from VITM Warranty Invoice Processed."""

import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.warranty_claim import WarrantyClaim
from ...schemas.customer import Customer


def _safe_float(col_name: str) -> pl.Expr:
    return (
        pl.when(pl.col(col_name).is_null() | (pl.col(col_name) == ""))
        .then(None)
        .otherwise(pl.col(col_name))
        .cast(pl.Float64, strict=False)
        .alias(col_name)
    )


def _safe_date(col_name: str, alias: str) -> pl.Expr:
    return (
        pl.when(pl.col(col_name).is_null() | (pl.col(col_name) == ""))
        .then(None)
        .otherwise(pl.col(col_name).str.slice(0, 10))
        .str.to_date("%Y-%m-%d", strict=False)
        .alias(alias)
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.8fad465e-315e-4418-b64c-73158dabe896",
        checks=WarrantyClaim.checks(),
    ),
    source=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
)
def compute(output_dataset, source):
    df = source.polars()

    # 비용 컬럼 Float64 캐스트
    cost_cols = [
        "Labor_Cost_USD",
        "Part_Cost_USD",
        "Total_Cost_USD",
        "Misc_Cost_USD",
        "Towing_Cost_USD",
        "Alt_Transportation_Cost_USD",
        "Admin_Cost_USD",
        "Tax_Cost_USD",
        "OWT_Adjusted_Claim_Total",
        "Technical_Factor_pct",
    ]
    df = df.with_columns([_safe_float(c) for c in cost_cols if c in df.columns])

    # Mileage
    df = df.with_columns(
        pl.when(pl.col("Vehicle_Odometer_-_Miles").is_null() | (pl.col("Vehicle_Odometer_-_Miles") == ""))
        .then(None)
        .otherwise(pl.col("Vehicle_Odometer_-_Miles"))
        .cast(pl.Float64, strict=False)
        .round(0)
        .cast(pl.Int64, strict=False)
        .alias("_mileage"),
    )

    # Extra cost 합산
    df = df.with_columns(
        (
            pl.col("Misc_Cost_USD").fill_null(0.0)
            + pl.col("Towing_Cost_USD").fill_null(0.0)
            + pl.col("Alt_Transportation_Cost_USD").fill_null(0.0)
            + pl.col("Admin_Cost_USD").fill_null(0.0)
            + pl.col("Tax_Cost_USD").fill_null(0.0)
        ).alias("_extra_cost")
    )

    # TF 적용 비용
    tf_ratio = pl.col("Technical_Factor_pct").fill_null(100.0) / 100.0
    df = df.with_columns(
        (pl.col("Labor_Cost_USD").fill_null(0.0) * tf_ratio).alias("_labor_cost_tf"),
        (pl.col("Part_Cost_USD").fill_null(0.0) * tf_ratio).alias("_part_cost_tf"),
        (pl.col("_extra_cost") * tf_ratio).alias("_extra_cost_tf"),
        pl.coalesce(
            pl.col("OWT_Adjusted_Claim_Total"),
            pl.col("Total_Cost_USD").fill_null(0.0) * tf_ratio,
        ).alias("_total_cost_tf"),
    )

    # Verbatim → voc 합산 (NULL 항목은 스킵, \n으로 구분)
    _verbatim_parts = [
        ("Customer_Verbatim", "Customer"),
        ("Causal_Verbatim", "Causal"),
        ("Correction_Verbatim", "Correction"),
        ("General_Verbatim", "General"),
        ("Causal_Part_Verbatim", "Causal Part"),
    ]
    _voc_sections = [
        pl.when(pl.col(col).is_not_null() & (pl.col(col) != ""))
        .then(pl.lit(f"[{label}] ") + pl.col(col))
        .otherwise(None)
        for col, label in _verbatim_parts
        if col in df.columns
    ]
    if _voc_sections:
        df = df.with_columns(
            pl.concat_str(_voc_sections, separator="\n", ignore_nulls=True).alias("_voc"),
        )
    else:
        df = df.with_columns(pl.lit(None).cast(pl.Utf8).alias("_voc"))

    # 날짜 파싱
    df = df.with_columns(
        _safe_date("Repair_Date", "repair_date"),
        _safe_date("Proc_Date", "received_date"),
        _safe_date("Bill_Approval_Date", "invoice_date"),
    )

    # 표준 스키마 매핑
    result = df.select(
        (pl.lit("GM-") + pl.col("bill_number") + pl.lit("-") + pl.col("Transaction_Id")).alias("claim_pk"),
        pl.col("Transaction_Id").alias("claim_id"),
        pl.col("VIN").alias("vin"),
        pl.lit(Customer.GM).alias("customer_id"),
        pl.lit("General").alias("claim_category"),
        (
            pl.lit("GM-")
            + pl.col("VIN").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-")
            + pl.col("Repair_Date").fill_null(pl.lit("")).str.slice(0, 10)
        ).alias("repair_event_pk"),
        pl.col("_mileage").alias("mileage"),
        pl.lit("mile").alias("mileage_type"),
        pl.col("repair_date"),
        pl.lit(None).cast(pl.Date).alias("occurrence_date"),
        pl.col("received_date"),
        pl.col("Repair_Dealer_Country").alias("country"),
        pl.col("Repair_Dealer_Region").alias("market"),
        pl.col("bill_number").alias("invoice_id"),
        pl.col("invoice_date"),
        pl.lit("VITM").alias("project"),
        pl.col("Labor_Cost_USD").alias("labor_cost"),
        pl.col("Part_Cost_USD").alias("part_cost"),
        pl.col("_extra_cost").alias("extra_cost"),
        pl.col("Total_Cost_USD").alias("total_cost"),
        pl.lit("USD").alias("currency_code"),
        pl.lit(1.0).alias("exchange_rate_to_usd"),
        pl.col("Labor_Cost_USD").alias("labor_cost_usd"),
        pl.col("Part_Cost_USD").alias("part_cost_usd"),
        pl.col("_extra_cost").alias("extra_cost_usd"),
        pl.col("Total_Cost_USD").alias("total_cost_usd"),
        pl.col("_labor_cost_tf").alias("labor_cost_tf"),
        pl.col("_part_cost_tf").alias("part_cost_tf"),
        pl.col("_extra_cost_tf").alias("extra_cost_tf"),
        pl.col("_total_cost_tf").alias("total_cost_tf"),
        pl.col("_labor_cost_tf").alias("labor_cost_usd_tf"),
        pl.col("_part_cost_tf").alias("part_cost_usd_tf"),
        pl.col("_extra_cost_tf").alias("extra_cost_usd_tf"),
        pl.col("_total_cost_tf").alias("total_cost_usd_tf"),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias("serial_number"),
        pl.col("dtc_codes").alias("dtc"),
        pl.col("_voc").alias("voc"),
        pl.col("Repair_Dealer_City").alias("city"),
        pl.col("Repair_Dealer_State").alias("state"),
        pl.col("source_file").alias(WarrantyClaim.invoice_filename),
    )

    output_dataset.write_table(result)
