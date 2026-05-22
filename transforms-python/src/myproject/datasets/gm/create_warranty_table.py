"""GM Warranty Claim — Unified harmonizer for BOLT + VITM invoices (QDAP joined).

변경:
- Input: Invoice-QDAP Join 데이터셋 사용 (qdap_repair_date 포함)
- Repair_Date → occurrence_date (발생일)
- qdap_repair_date → repair_date (실제 수리일)
- repair_event_pk: GM-{VIN}-{occurrence_date}
"""

import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.warranty_claim import WarrantyClaim
from ...schemas.customer import Customer


_OUTPUT_RID = "ri.foundry.main.dataset.8233b34d-27d7-41f1-8641-12ddd8961b9d"

# Input RIDs (Invoice-QDAP Join datasets)
_BOLT_SOURCE_RID = "ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"
_VITM_SOURCE_RID = "ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"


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


def _harmonize(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Harmonize a single GM invoice source into standard WarrantyClaim schema."""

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

    # Verbatim → voc 합산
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
    # Repair_Date → occurrence_date (발생/접수일, 항상 존재)
    # repair_date = COALESCE(qdap_repair_date, Repair_Date) — QDAP 우선, 없으면 Invoice 날짜 fallback
    df = df.with_columns(
        _safe_date("Repair_Date", "occurrence_date"),
        _safe_date("Proc_Date", "received_date"),
        _safe_date("Bill_Approval_Date", "invoice_date"),
    )
    if "qdap_repair_date" in df.columns:
        df = df.with_columns(
            _safe_date("qdap_repair_date", "_qdap_repair_date"),
        )
        df = df.with_columns(
            pl.coalesce(pl.col("_qdap_repair_date"), pl.col("occurrence_date")).alias("repair_date"),
        )
    else:
        df = df.with_columns(
            pl.col("occurrence_date").alias("repair_date"),
        )

    # serial_number — BOLT만 old_serial_number 컬럼 보유
    if "old_serial_number" in df.columns:
        serial_expr = pl.col("old_serial_number").alias("serial_number")
    else:
        serial_expr = pl.lit(None).cast(pl.List(pl.Utf8)).alias("serial_number")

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
        pl.col("occurrence_date"),
        pl.col("received_date"),
        pl.col("Repair_Dealer_Country").alias("country"),
        pl.col("Repair_Dealer_Region").alias("market"),
        pl.col("bill_number").alias("invoice_id"),
        pl.col("invoice_date"),
        pl.lit(project).alias("project"),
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
        serial_expr,
        pl.col("dtc_codes").alias("dtc"),
        pl.col("_voc").alias("voc"),
        pl.col("Repair_Dealer_City").alias("city"),
        pl.col("Repair_Dealer_State").alias("state"),
        pl.col("source_file").alias(WarrantyClaim.invoice_filename),
    )

    return result


@transform.using(
    output_dataset=Output(_OUTPUT_RID, checks=WarrantyClaim.checks()),
    bolt_source=Input(_BOLT_SOURCE_RID),
    vitm_source=Input(_VITM_SOURCE_RID),
)
def compute(output_dataset, bolt_source, vitm_source):
    bolt_df = _harmonize(bolt_source.polars(), project="BOLT")
    vitm_df = _harmonize(vitm_source.polars(), project="VITM")

    result = pl.concat([bolt_df, vitm_df], how="diagonal")
    output_dataset.write_table(result)
