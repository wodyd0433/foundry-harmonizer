"""GM Warranty Claim — Unified harmonizer for BOLT + VITM invoices (QDAP joined).

변경:
- Input: Invoice-QDAP Join 데이터셋 사용
- Job_Card_Date → occurrence_date (접수/발생일, 항상 존재)
- Repair_Date → repair_date (QDAP 실제 수리일, NULL 가능)
- repair_event_pk: GM-{VIN}-{occurrence_date}-{claim_category}
"""

import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.warranty_claim import WarrantyClaim
from ...schemas.customer import Customer





def _extract_invoice_id_from_filename(col: str = "source_file") -> pl.Expr:
    """Extract invoice_id (e.g. '2024-Q1') from the invoice filename.

    Supported filename patterns:
      - Q{quarter}'{2-digit year}  →  e.g. Q2'24 → 2024-Q2
      - Q{quarter}{4-digit year}   →  e.g. Q12022 → 2022-Q1
      - ThruDec{4-digit year}      →  e.g. ThruDec2021 → 2021-Q4
    """
    src = pl.col(col)

    # Pattern 1: Q{d}'{dd} — e.g. "Q2'24"
    quarter_short = src.str.extract(r"Q(\d)'(\d{2})", 1)
    year_short = src.str.extract(r"Q(\d)'(\d{2})", 2)
    pat1 = (
        pl.lit("20") + year_short + pl.lit("-Q") + quarter_short
    )

    # Pattern 2: Q{d}{dddd} — e.g. "Q12022"
    quarter_long = src.str.extract(r"Q(\d)(20\d{2})", 1)
    year_long = src.str.extract(r"Q(\d)(20\d{2})", 2)
    pat2 = (
        year_long + pl.lit("-Q") + quarter_long
    )

    # Pattern 3: ThruDec{dddd} — e.g. "ThruDec2021" → treat as Q4 of that year
    year_thru = src.str.extract(r"ThruDec(\d{4})", 1)
    pat3 = (
        year_thru + pl.lit("-Q4")
    )

    return (
        pl.when(quarter_short.is_not_null())
        .then(pat1)
        .when(quarter_long.is_not_null())
        .then(pat2)
        .when(year_thru.is_not_null())
        .then(pat3)
        .otherwise(pl.lit(None).cast(pl.Utf8))
        .alias("invoice_id")
    )


def _safe_float(col_name: str) -> pl.Expr:
    return (
        pl.when(pl.col(col_name).is_null() | (pl.col(col_name) == ""))
        .then(None)
        .otherwise(pl.col(col_name))
        .cast(pl.Float64, strict=False)
        .alias(col_name)
    )


def _invoice_id_to_quarter_end_date() -> pl.Expr:
    """Convert invoice_id (e.g. '2023-Q2') to quarter end date (e.g. 2023-06-30)."""
    year = pl.col("invoice_id").str.slice(0, 4).cast(pl.Int32, strict=False)
    quarter = pl.col("invoice_id").str.slice(6, 1).cast(pl.Int32, strict=False)

    # Quarter end months: Q1→3, Q2→6, Q3→9, Q4→12
    month = quarter * 3
    # Quarter end days: Q1→31, Q2→30, Q3→30, Q4→31
    day = (
        pl.when(quarter == 1).then(pl.lit(31))
        .when(quarter == 2).then(pl.lit(30))
        .when(quarter == 3).then(pl.lit(30))
        .when(quarter == 4).then(pl.lit(31))
        .otherwise(pl.lit(30))
    )

    date_str = (
        year.cast(pl.Utf8)
        + pl.lit("-")
        + month.cast(pl.Utf8).str.pad_start(2, "0")
        + pl.lit("-")
        + day.cast(pl.Utf8).str.pad_start(2, "0")
    )

    return (
        pl.when(pl.col("invoice_id").is_not_null())
        .then(date_str.str.to_date("%Y-%m-%d", strict=False))
        .otherwise(pl.lit(None).cast(pl.Date))
        .alias("_quarter_end_date")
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
        "OWT_Claim_Total",
        "Misc_Cost_USD",
        "Towing_Cost_USD",
        "Alt_Transportation_Cost_USD",
        "Admin_Cost_USD",
        "Tax_Cost_USD",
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

    # TF × 50% 적용 비용 (= LG 최종 분담분)
    # TF NULL → 96% (역산 확인: BOLT 초기 빌 186989/190088/193166)
    tf_50pct = pl.col("Technical_Factor_pct").fill_null(96.0) / 100.0 * 0.5
    df = df.with_columns(
        (pl.col("Labor_Cost_USD").fill_null(0.0) * tf_50pct).alias("_labor_cost_tf"),
        (pl.col("Part_Cost_USD").fill_null(0.0) * tf_50pct).alias("_part_cost_tf"),
        (pl.col("_extra_cost") * tf_50pct).alias("_extra_cost_tf"),
        (pl.coalesce(pl.col("OWT_Claim_Total"), pl.col("Total_Cost_USD")).fill_null(0.0) * tf_50pct).alias("_total_cost_tf"),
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
    # Job_Card_Date → occurrence_date (접수/발생일, 항상 존재)
    # Repair_Date → repair_date (QDAP 실제 수리일, NULL 가능 — NO COALESCE)
    df = df.with_columns(
        _safe_date("Job_Card_Date", "occurrence_date"),
        _safe_date("Repair_Date", "repair_date") if "Repair_Date" in df.columns else pl.lit(None).cast(pl.Date).alias("repair_date"),
        _safe_date("Proc_Date", "received_date"),
        _safe_date("Bill_Approval_Date", "invoice_date"),
    )

    # serial_number — BOLT만 old_serial_number 컬럼 보유
    if "old_serial_number" in df.columns:
        serial_expr = pl.col("old_serial_number").alias("serial_number")
    else:
        serial_expr = pl.lit(None).cast(pl.List(pl.Utf8)).alias("serial_number")

    # 표준 스키마 매핑
    result = df.select(
        (pl.lit("GM-") + pl.col("bill_number") + pl.lit("-") + pl.col("Transaction_Id") + pl.lit("-General")).alias("claim_pk"),
        pl.col("Transaction_Id").alias("claim_id"),
        pl.col("VIN").alias("vin"),
        pl.lit(Customer.GM).alias("customer_id"),
        pl.lit("General").alias("claim_category"),
        (
            pl.lit("GM-")
            + pl.col("VIN").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-")
            + pl.col("Job_Card_Date").fill_null(pl.lit("")).str.slice(0, 10)
            + pl.lit("-General")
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
        pl.coalesce(pl.col("OWT_Claim_Total"), pl.col("Total_Cost_USD")).alias("total_cost"),
        pl.lit("USD").alias("currency_code"),
        pl.lit(1.0).alias("exchange_rate_to_usd"),
        pl.col("Labor_Cost_USD").alias("labor_cost_usd"),
        pl.col("Part_Cost_USD").alias("part_cost_usd"),
        pl.col("_extra_cost").alias("extra_cost_usd"),
        pl.coalesce(pl.col("OWT_Claim_Total"), pl.col("Total_Cost_USD")).alias("total_cost_usd"),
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


def _harmonize_action_battery(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Harmonize Battery Part Replacement (Field Action) into WarrantyClaim schema."""

    # VIN null 제거
    df = df.filter(pl.col("vin").is_not_null())

    # 비용 컬럼 Float64 캐스트
    cost_cols = ["battery_cost", "processing_fee", "freight", "middle_east_tax",
                 "total_costs", "total_labor_amt"]
    df = df.with_columns([_safe_float(c) for c in cost_cols if c in df.columns])

    # Extra cost 합산 (freight + processing_fee + middle_east_tax)
    df = df.with_columns(
        (
            pl.col("freight").fill_null(0.0)
            + pl.col("processing_fee").fill_null(0.0)
            + pl.col("middle_east_tax").fill_null(0.0)
        ).alias("_extra_cost")
    )

    # 날짜 파싱
    df = df.with_columns(
        _safe_date("job_card_date", "occurrence_date"),
        _safe_date("process_date", "received_date"),
    )

    # invoice_id 추출 from filename → quarter end date for invoice_date
    df = df.with_columns(_extract_invoice_id_from_filename("source_file"))
    df = df.with_columns(_invoice_id_to_quarter_end_date())

    # VIN + job_card_date 기준 seq 부여 (중복 청구 구분)
    df = df.with_columns(
        pl.col("job_card_date").fill_null(pl.lit("")).str.slice(0, 10).alias("_jcd_key"),
    )
    # row_index를 사용하여 완전 동일 행(exact duplicate)에서도 고유 순번 보장
    df = df.with_row_index("_row_idx")
    df = df.with_columns(
        (pl.col("_row_idx") - pl.col("_row_idx").min().over(["vin", "_jcd_key"]) + 1)
        .cast(pl.Int64)
        .alias("_seq"),
    )
    df = df.drop("_row_idx")

    result = df.select(
        (
            pl.lit("GM-")
            + pl.col("vin")
            + pl.lit("-")
            + pl.col("_jcd_key")
            + pl.lit("-Action-Battery")
            + pl.when(pl.col("_seq") > 1)
            .then(pl.lit("-") + pl.col("_seq").cast(pl.Utf8))
            .otherwise(pl.lit(""))
        ).alias("claim_pk"),
        pl.lit(None).cast(pl.Utf8).alias("claim_id"),
        pl.col("vin"),
        pl.lit(Customer.GM).alias("customer_id"),
        pl.lit("Action-Battery").alias("claim_category"),
        (
            pl.lit("GM-")
            + pl.col("vin").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-")
            + pl.col("job_card_date").fill_null(pl.lit("")).str.slice(0, 10)
            + pl.lit("-Action-Battery")
        ).alias("repair_event_pk"),
        pl.lit(None).cast(pl.Int64).alias("mileage"),
        pl.lit("mile").alias("mileage_type"),
        pl.lit(None).cast(pl.Date).alias("repair_date"),
        pl.col("occurrence_date"),
        pl.col("received_date"),
        pl.lit(None).cast(pl.Utf8).alias("country"),
        pl.col("business_unit_desc").alias("market"),
        pl.col("invoice_id"),
        pl.col("_quarter_end_date").alias("invoice_date"),
        pl.lit(project).alias("project"),
        pl.col("total_labor_amt").alias("labor_cost"),
        pl.col("battery_cost").alias("part_cost"),
        pl.col("_extra_cost").alias("extra_cost"),
        pl.col("total_costs").alias("total_cost"),
        pl.lit("USD").alias("currency_code"),
        pl.lit(1.0).alias("exchange_rate_to_usd"),
        pl.col("total_labor_amt").alias("labor_cost_usd"),
        pl.col("battery_cost").alias("part_cost_usd"),
        pl.col("_extra_cost").alias("extra_cost_usd"),
        pl.col("total_costs").alias("total_cost_usd"),
        # TF 없음 — 원가 동일
        pl.col("total_labor_amt").alias("labor_cost_tf"),
        pl.col("battery_cost").alias("part_cost_tf"),
        pl.col("_extra_cost").alias("extra_cost_tf"),
        pl.col("total_costs").alias("total_cost_tf"),
        pl.col("total_labor_amt").alias("labor_cost_usd_tf"),
        pl.col("battery_cost").alias("part_cost_usd_tf"),
        pl.col("_extra_cost").alias("extra_cost_usd_tf"),
        pl.col("total_costs").alias("total_cost_usd_tf"),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias("serial_number"),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias("dtc"),
        pl.lit(None).cast(pl.Utf8).alias("voc"),
        pl.lit(None).cast(pl.Utf8).alias("city"),
        pl.lit(None).cast(pl.Utf8).alias("state"),
        pl.col("source_file").alias("invoice_filename"),
    )

    return result


def _harmonize_action_dealer(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Harmonize Dealership Costs (Field Action Exhibit D) into WarrantyClaim schema.

    Dealership Costs = 배터리 교체 시 딜러에서 발생하는 부대비용
    (인건비, 부품비(소모품), 견인, 대체교통, 관리비 등)
    1개 VIN에 여러 transaction 가능. transaction_id가 유니크 키.
    """

    # VIN null 제거
    df = df.filter(pl.col("vin").is_not_null())

    # 비용 컬럼 Float64 캐스트
    cost_cols = ["totalcost", "lbrcost", "partcost",
                 "misc_cost", "towing_cost", "alt_transportation_cost", "admin_cost"]
    df = df.with_columns([_safe_float(c) for c in cost_cols if c in df.columns])

    # Extra cost 합산 (misc + towing + alt_transport + admin)
    df = df.with_columns(
        (
            pl.col("misc_cost").fill_null(0.0)
            + pl.col("towing_cost").fill_null(0.0)
            + pl.col("alt_transportation_cost").fill_null(0.0)
            + pl.col("admin_cost").fill_null(0.0)
        ).alias("_extra_cost")
    )

    # 날짜 파싱
    df = df.with_columns(
        _safe_date("repair_date", "occurrence_date"),
    )

    # invoice_id 추출 from filename → quarter end date as received_date
    df = df.with_columns(_extract_invoice_id_from_filename("source_file"))
    df = df.with_columns(_invoice_id_to_quarter_end_date())

    # transaction_id 기준 seq 부여 (미래 중복 청구 대비)
    df = df.with_columns(
        pl.lit(1).cum_sum().over("transaction_id").alias("_seq"),
    )

    result = df.select(
        (
            pl.lit("GM-")
            + pl.col("transaction_id").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-Action-Dealer")
            + pl.when(pl.col("_seq") > 1)
            .then(pl.lit("-") + pl.col("_seq").cast(pl.Utf8))
            .otherwise(pl.lit(""))
        ).alias("claim_pk"),
        pl.col("transaction_id").alias("claim_id"),
        pl.col("vin"),
        pl.lit(Customer.GM).alias("customer_id"),
        pl.lit("Action-Dealer").alias("claim_category"),
        (
            pl.lit("GM-")
            + pl.col("vin").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-")
            + pl.col("repair_date").fill_null(pl.lit("")).str.slice(0, 10)
            + pl.lit("-Action-Dealer")
        ).alias("repair_event_pk"),
        pl.lit(None).cast(pl.Int64).alias("mileage"),
        pl.lit("mile").alias("mileage_type"),
        pl.col("occurrence_date").alias("repair_date"),
        pl.col("occurrence_date"),
        pl.col("_quarter_end_date").alias("received_date"),
        pl.col("country"),
        pl.col("make").alias("market"),
        pl.col("invoice_id"),
        pl.col("_quarter_end_date").alias("invoice_date"),
        pl.lit(project).alias("project"),
        pl.col("lbrcost").alias("labor_cost"),
        pl.col("partcost").alias("part_cost"),
        pl.col("_extra_cost").alias("extra_cost"),
        pl.col("totalcost").alias("total_cost"),
        pl.col("currency_type").alias("currency_code"),
        pl.lit(1.0).alias("exchange_rate_to_usd"),
        pl.col("lbrcost").alias("labor_cost_usd"),
        pl.col("partcost").alias("part_cost_usd"),
        pl.col("_extra_cost").alias("extra_cost_usd"),
        pl.col("totalcost").alias("total_cost_usd"),
        # TF 없음 — 원가 동일
        pl.col("lbrcost").alias("labor_cost_tf"),
        pl.col("partcost").alias("part_cost_tf"),
        pl.col("_extra_cost").alias("extra_cost_tf"),
        pl.col("totalcost").alias("total_cost_tf"),
        pl.col("lbrcost").alias("labor_cost_usd_tf"),
        pl.col("partcost").alias("part_cost_usd_tf"),
        pl.col("_extra_cost").alias("extra_cost_usd_tf"),
        pl.col("totalcost").alias("total_cost_usd_tf"),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias("serial_number"),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias("dtc"),
        pl.lit(None).cast(pl.Utf8).alias("voc"),
        pl.lit(None).cast(pl.Utf8).alias("city"),
        pl.lit(None).cast(pl.Utf8).alias("state"),
        pl.col("source_file").alias("invoice_filename"),
    )

    return result


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.8233b34d-27d7-41f1-8641-12ddd8961b9d", checks=WarrantyClaim.checks()),
    bolt_source=Input("ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"),
    vitm_source=Input("ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"),
    bolt_battery=Input("ri.foundry.main.dataset.86e92046-9448-4a98-a4dd-9b0fd892b3c7"),
    bolt_dealer=Input("ri.foundry.main.dataset.21a6149e-291a-453d-bd5b-f03360d6d38f"),
)
def compute(output_dataset, bolt_source, vitm_source, bolt_battery, bolt_dealer):
    bolt_df = _harmonize(bolt_source.polars(), project="BOLT")
    vitm_df = _harmonize(vitm_source.polars(), project="VITM")
    battery_df = _harmonize_action_battery(bolt_battery.polars(), project="BOLT")
    dealer_df = _harmonize_action_dealer(bolt_dealer.polars(), project="BOLT")

    result = pl.concat([bolt_df, vitm_df, battery_df, dealer_df], how="diagonal")
    output_dataset.write_table(result)
