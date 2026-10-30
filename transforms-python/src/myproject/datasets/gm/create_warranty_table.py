"""GM Warranty Claim — Unified harmonizer for BOLT + VITM invoices (QDAP joined).

변경:
- Input: Invoice-QDAP Join 데이터셋 사용
- job_card_date → occurrence_date (접수/발생일, 항상 존재)
- repair_date → repair_date (QDAP 실제 수리일, NULL 가능)
- repair_event_pk: GM-{VIN}-{occurrence_date}-{claim_category}
- 모든 입력 컬럼명 자동 정규화 (소문자 snake_case)
"""

import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.warranty_claim import WarrantyClaim
from ...schemas.customer import Customer
from ..shared import repair_shop_pk_expr
from ._repair_shop import gm_repair_shop_id_expr

# Field Action(Battery/Dealer)은 TF 미적용(전액) → claim TF 1.0
ACTION_TECHNICAL_FACTOR = 1.0
# E101A는 TF 미확정으로 비용을 100% placeholder 로 두고 있다 → claim TF 1.0
E101A_TECHNICAL_FACTOR = 1.0


# ---------------------------------------------------------------------------
# 컬럼명 정규화
# ---------------------------------------------------------------------------
_SPECIAL_COL_MAP = {
    'Vehicle_Odometer_-_Miles': 'vehicle_odometer_miles',
    'Vehicle_Odometer_-_Kilometer': 'vehicle_odometer_km',
    'Non-Causal_Part_Number': 'non_causal_part_number',
    'Non-Causal_Part_Number_Description': 'non_causal_part_number_description',
    'Non-Causal_Part_Qty': 'non_causal_part_qty',
    '50pct_Supplier_Allocation_Amount': 'supplier_allocation_amount_50pct',
    'Module/pack': 'module_pack',
}


def _normalize_col_name(name: str) -> str:
    """Convert any column name to lowercase snake_case."""
    if name in _SPECIAL_COL_MAP:
        return _SPECIAL_COL_MAP[name]
    return name.lower().replace('-', '_').replace(' ', '_').replace('/', '_')


def _normalize_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize all column names to lowercase snake_case."""
    rename_map = {}
    for c in df.columns:
        new_name = _normalize_col_name(c)
        if new_name != c:
            rename_map[c] = new_name
    if rename_map:
        return df.rename(rename_map)
    return df


def _optional_utf8(df: pl.DataFrame, col_name: str, alias: str | None = None) -> pl.Expr:
    """Read an optional standardized string column, or emit a typed null."""
    output_name = alias or col_name
    if col_name in df.columns:
        return pl.col(col_name).cast(pl.Utf8, strict=False).alias(output_name)
    return pl.lit(None).cast(pl.Utf8).alias(output_name)


def _gm_repair_shop_id(df: pl.DataFrame, col_name: str) -> pl.Expr:
    """GM 정비소 식별자 = BAC. 소스에 코드 컬럼이 없으면 null이다.

    BAC 추출 규칙은 gm/_repair_shop.py가 소유한다(정비소 마스터도 같은 규칙을 쓴다).
    """
    if col_name not in df.columns:
        return pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id)
    return gm_repair_shop_id_expr(col_name).alias(WarrantyClaim.repair_shop_id)


def _optional_iso_alpha2(df: pl.DataFrame, col_name: str) -> pl.Expr:
    """Normalize optional ISO alpha-2 values; invalid placeholders become null."""
    if col_name not in df.columns:
        return pl.lit(None).cast(pl.Utf8).alias("country_ISO_alpha2")
    normalized = pl.col(col_name).cast(pl.Utf8, strict=False).str.strip_chars().str.to_uppercase()
    return (
        pl.when(normalized.str.len_chars() == 2)
        .then(normalized)
        .otherwise(None)
        .alias("country_ISO_alpha2")
    )


# ---------------------------------------------------------------------------
# 유틸리티
# ---------------------------------------------------------------------------
def _extract_invoice_id_from_filename(col: str = "source_file") -> pl.Expr:
    """Extract invoice_id (e.g. '2024-Q1') from the invoice filename."""
    src = pl.col(col)

    quarter_short = src.str.extract(r"Q(\d)'(\d{2})", 1)
    year_short = src.str.extract(r"Q(\d)'(\d{2})", 2)
    pat1 = pl.lit("20") + year_short + pl.lit("-Q") + quarter_short

    quarter_long = src.str.extract(r"Q(\d)(20\d{2})", 1)
    year_long = src.str.extract(r"Q(\d)(20\d{2})", 2)
    pat2 = year_long + pl.lit("-Q") + quarter_long

    year_thru = src.str.extract(r"ThruDec(\d{4})", 1)
    pat3 = year_thru + pl.lit("-Q4")

    return (
        pl.when(quarter_short.is_not_null()).then(pat1)
        .when(quarter_long.is_not_null()).then(pat2)
        .when(year_thru.is_not_null()).then(pat3)
        .otherwise(pl.lit(None).cast(pl.Utf8))
        .alias("invoice_id")
    )


def _safe_float(col_name: str) -> pl.Expr:
    """Safely cast to Float64. Works with both String and numeric inputs."""
    return pl.col(col_name).cast(pl.Float64, strict=False).alias(col_name)


def _invoice_id_to_quarter_end_date() -> pl.Expr:
    """Convert invoice_id (e.g. '2023-Q2') to quarter end date."""
    year = pl.col("invoice_id").str.slice(0, 4).cast(pl.Int32, strict=False)
    quarter = pl.col("invoice_id").str.slice(6, 1).cast(pl.Int32, strict=False)
    month = quarter * 3
    day = (
        pl.when(quarter == 1).then(pl.lit(31))
        .when(quarter == 2).then(pl.lit(30))
        .when(quarter == 3).then(pl.lit(30))
        .when(quarter == 4).then(pl.lit(31))
        .otherwise(pl.lit(30))
    )
    date_str = (
        year.cast(pl.Utf8) + pl.lit("-")
        + month.cast(pl.Utf8).str.pad_start(2, "0") + pl.lit("-")
        + day.cast(pl.Utf8).str.pad_start(2, "0")
    )
    return (
        pl.when(pl.col("invoice_id").is_not_null())
        .then(date_str.str.to_date("%Y-%m-%d", strict=False))
        .otherwise(pl.lit(None).cast(pl.Date))
        .alias("_quarter_end_date")
    )


def _safe_date(col_name: str, alias: str) -> pl.Expr:
    """Safely convert to Date. Works with both String and Date inputs."""
    return (
        pl.col(col_name).cast(pl.Utf8).str.slice(0, 10)
        .str.to_date("%Y-%m-%d", strict=False)
        .alias(alias)
    )


# ---------------------------------------------------------------------------
# General Claims (Bolt / VITM Invoice)
# ---------------------------------------------------------------------------
def _general_repair_event_pk() -> pl.Expr:
    """Build the shared BOLT/VITM General event key from job-card date."""
    job_card_date = (
        pl.col("job_card_date").cast(pl.Utf8).fill_null(pl.lit(""))
        .str.slice(0, 10)
    )
    return (
        pl.lit("GM-")
        + pl.col("vin").fill_null(pl.lit("UNKNOWN"))
        + pl.lit("-")
        + job_card_date
        + pl.lit("-General")
    )


def _harmonize(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Harmonize a single GM invoice source into standard WarrantyClaim schema."""

    # 컬럼명 정규화 (소문자)
    df = _normalize_columns(df)

    # 비용 컬럼 Float64 캐스트
    cost_cols = [
        "labor_cost_usd", "part_cost_usd", "total_cost_usd", "owt_claim_total",
        "misc_cost_usd", "towing_cost_usd", "alt_transportation_cost_usd",
        "admin_cost_usd", "tax_cost_usd", "technical_factor_pct",
    ]
    df = df.with_columns([_safe_float(c) for c in cost_cols if c in df.columns])

    # Mileage
    df = df.with_columns(
        pl.col("vehicle_odometer_miles").cast(pl.Float64, strict=False)
        .round(0).cast(pl.Int64, strict=False)
        .alias("_mileage"),
    )

    # Extra cost 합산
    df = df.with_columns(
        (
            pl.col("misc_cost_usd").fill_null(0.0)
            + pl.col("towing_cost_usd").fill_null(0.0)
            + pl.col("alt_transportation_cost_usd").fill_null(0.0)
            + pl.col("admin_cost_usd").fill_null(0.0)
            + pl.col("tax_cost_usd").fill_null(0.0)
        ).alias("_extra_cost")
    )

    # TF × 50% 적용 비용
    tf_50pct = pl.col("technical_factor_pct").fill_null(96.0) / 100.0 * 0.5
    df = df.with_columns(
        (pl.col("labor_cost_usd").fill_null(0.0) * tf_50pct).alias("_labor_cost_tf"),
        (pl.col("part_cost_usd").fill_null(0.0) * tf_50pct).alias("_part_cost_tf"),
        (pl.col("_extra_cost") * tf_50pct).alias("_extra_cost_tf"),
        (pl.coalesce(pl.col("owt_claim_total"), pl.col("total_cost_usd")).fill_null(0.0) * tf_50pct).alias("_total_cost_tf"),
    )

    # Verbatim → voc 합산
    _verbatim_parts = [
        ("customer_verbatim", "Customer"),
        ("causal_verbatim", "Causal"),
        ("correction_verbatim", "Correction"),
        ("general_verbatim", "General"),
        ("causal_part_verbatim", "Causal Part"),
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
        _safe_date("job_card_date", "occurrence_date"),
        _safe_date("repair_date", "repair_date_parsed") if "repair_date" in df.columns else pl.lit(None).cast(pl.Date).alias("repair_date_parsed"),
        _safe_date("proc_date", "received_date"),
        _safe_date("statement_date", "invoice_date"),
    )
    df = df.with_columns(
        pl.when(
            (pl.col("invoice_id") == "299000")
            & pl.col("invoice_date").is_null()
        )
        .then(pl.lit("2025-12-31").str.to_date("%Y-%m-%d", strict=False))
        .otherwise(pl.col("invoice_date"))
        .alias("invoice_date")
    )

    # serial_number — BOLT만 old_serial_number 컬럼 보유
    if "old_serial_number" in df.columns:
        serial_expr = pl.col("old_serial_number").alias("serial_number")
    else:
        serial_expr = pl.lit(None).cast(pl.List(pl.Utf8)).alias("serial_number")

    # 표준 스키마 매핑
    result = df.select(
        (pl.lit("GM-") + pl.col("invoice_id") + pl.lit("-") + pl.col("transaction_number").cast(pl.Int64).cast(pl.Utf8) + pl.lit("-General")).alias("claim_pk"),
        pl.col("transaction_number").cast(pl.Int64).cast(pl.Utf8).alias("claim_id"),
        pl.col("vin"),
        pl.lit(Customer.GM).alias("customer_id"),
        pl.lit("General").alias("claim_category"),
        _general_repair_event_pk().alias("repair_event_pk"),
        pl.col("_mileage").alias("mileage"),
        pl.lit("mile").alias("mileage_type"),
        pl.col("repair_date_parsed").alias("repair_date"),
        pl.col("occurrence_date"),
        pl.col("received_date"),
        _optional_utf8(df, "country_name"),
        _optional_iso_alpha2(df, "country_iso_alpha2"),
        pl.col("repair_dealer_region").alias("market"),
        pl.col("invoice_id"),
        pl.col("invoice_date"),
        pl.lit(project).alias("project"),
        pl.col("labor_cost_usd").alias("labor_cost"),
        pl.col("part_cost_usd").alias("part_cost"),
        pl.col("_extra_cost").alias("extra_cost"),
        pl.coalesce(pl.col("owt_claim_total"), pl.col("total_cost_usd")).alias("total_cost"),
        pl.lit("USD").alias("currency_code"),
        pl.lit(1.0).alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd"),
        pl.col("part_cost_usd"),
        pl.col("_extra_cost").alias("extra_cost_usd"),
        pl.coalesce(pl.col("owt_claim_total"), pl.col("total_cost_usd")).alias("total_cost_usd"),
        # claim 단위 TF = 비용에 실제 곱한 값 (TF × 50% supplier allocation)
        tf_50pct.cast(pl.Float64).alias("technical_factor"),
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
        pl.col("repair_dealer_city").alias("city"),
        pl.col("repair_dealer_state").alias("state"),
        _gm_repair_shop_id(df, "repairing_dealer_code"),
        pl.col("source_file").alias(WarrantyClaim.invoice_filename),
    )

    return result


# ---------------------------------------------------------------------------
# Action-Battery Claims
# ---------------------------------------------------------------------------
def _harmonize_action_battery(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Harmonize Battery Part Replacement (Field Action) into WarrantyClaim schema."""

    df = _normalize_columns(df)
    df = df.filter(pl.col("vin").is_not_null())

    cost_cols = ["battery_cost", "processing_fee", "freight", "middle_east_tax",
                 "total_costs", "total_labor_amt"]
    df = df.with_columns([_safe_float(c) for c in cost_cols if c in df.columns])

    df = df.with_columns(
        (
            pl.col("freight").fill_null(0.0)
            + pl.col("processing_fee").fill_null(0.0)
            + pl.col("middle_east_tax").fill_null(0.0)
        ).alias("_extra_cost")
    )

    df = df.with_columns(
        _safe_date("job_card_date", "occurrence_date"),
        _safe_date("process_date", "received_date"),
    )

    df = df.with_columns(_extract_invoice_id_from_filename("source_file"))
    df = df.with_columns(_invoice_id_to_quarter_end_date())

    df = df.with_columns(
        pl.col("job_card_date").cast(pl.Utf8).fill_null(pl.lit("")).str.slice(0, 10).alias("_jcd_key"),
    )
    df = df.with_row_index("_row_idx")
    df = df.with_columns(
        (pl.col("_row_idx") - pl.col("_row_idx").min().over(["vin", "_jcd_key"]) + 1)
        .cast(pl.Int64).alias("_seq"),
    )
    df = df.drop("_row_idx")

    result = df.select(
        (
            pl.lit("GM-") + pl.col("vin") + pl.lit("-") + pl.col("_jcd_key")
            + pl.lit("-Action-Battery")
            + pl.when(pl.col("_seq") > 1).then(pl.lit("-") + pl.col("_seq").cast(pl.Utf8)).otherwise(pl.lit(""))
        ).alias("claim_pk"),
        pl.col("transaction_number").alias("claim_id"),
        pl.col("vin"),
        pl.lit(Customer.GM).alias("customer_id"),
        pl.lit("Action-Battery").alias("claim_category"),
        (
            pl.lit("GM-") + pl.col("vin").fill_null(pl.lit("UNKNOWN")) + pl.lit("-")
            + pl.col("job_card_date").cast(pl.Utf8).fill_null(pl.lit("")).str.slice(0, 10)
            + pl.lit("-Action-Battery")
        ).alias("repair_event_pk"),
        pl.lit(None).cast(pl.Int64).alias("mileage"),
        pl.lit("mile").alias("mileage_type"),
        pl.lit(None).cast(pl.Date).alias("repair_date"),
        pl.col("occurrence_date"),
        pl.col("received_date"),
        _optional_utf8(df, "country_name"),
        _optional_iso_alpha2(df, "country_iso_alpha2"),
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
        pl.lit(ACTION_TECHNICAL_FACTOR, dtype=pl.Float64).alias("technical_factor"),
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
        # Battery Replacement(Field Action) 원천에는 정비소 식별자가 없다.
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.col("source_file").alias("invoice_filename"),
    )

    return result


# ---------------------------------------------------------------------------
# Action-Dealer Claims
# ---------------------------------------------------------------------------
def _harmonize_action_dealer(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Harmonize Dealership Costs (Field Action Exhibit D) into WarrantyClaim schema."""

    df = _normalize_columns(df)
    df = df.filter(pl.col("vin").is_not_null())

    cost_cols = ["totalcost", "lbrcost", "partcost",
                 "misc_cost", "towing_cost", "alt_transportation_cost", "admin_cost"]
    df = df.with_columns([_safe_float(c) for c in cost_cols if c in df.columns])

    df = df.with_columns(
        (
            pl.col("misc_cost").fill_null(0.0)
            + pl.col("towing_cost").fill_null(0.0)
            + pl.col("alt_transportation_cost").fill_null(0.0)
            + pl.col("admin_cost").fill_null(0.0)
        ).alias("_extra_cost")
    )

    df = df.with_columns(
        _safe_date("repair_date", "_repair_date_parsed"),
    )

    df = df.with_columns(_extract_invoice_id_from_filename("source_file"))
    df = df.with_columns(_invoice_id_to_quarter_end_date())

    # src_txn_id는 upstream에서 transaction_number로 rename+leading zeros 제거됨

    df = df.with_row_index("_row_idx")
    df = df.with_columns(
        (pl.col("_row_idx") - pl.col("_row_idx").min().over("transaction_number") + 1)
        .cast(pl.Int64).alias("_seq"),
    )
    df = df.drop("_row_idx")

    result = df.select(
        (
            pl.lit("GM-") + pl.col("transaction_number").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-Action-Dealer")
            + pl.when(pl.col("_seq") > 1).then(pl.lit("-") + pl.col("_seq").cast(pl.Utf8)).otherwise(pl.lit(""))
        ).alias("claim_pk"),
        pl.col("transaction_number").alias("claim_id"),
        pl.col("vin"),
        pl.lit(Customer.GM).alias("customer_id"),
        pl.lit("Action-Dealer").alias("claim_category"),
        (
            pl.lit("GM-") + pl.col("vin").fill_null(pl.lit("UNKNOWN")) + pl.lit("-")
            + pl.col("repair_date").cast(pl.Utf8).fill_null(pl.lit("")).str.slice(0, 10)
            + pl.lit("-Action-Dealer")
        ).alias("repair_event_pk"),
        pl.lit(None).cast(pl.Int64).alias("mileage"),
        pl.lit("mile").alias("mileage_type"),
        pl.col("_repair_date_parsed").alias("repair_date"),
        pl.lit(None).cast(pl.Date).alias("occurrence_date"),
        pl.lit(None).cast(pl.Date).alias("received_date"),
        # country_name/country_ISO_alpha2는 업스트림(normalize_exhibit_d)에서
        # Country Code (NEW) 조인으로 생성됨. 다른 GM 소스와 동일하게 pass-through.
        _optional_utf8(df, "country_name"),
        _optional_iso_alpha2(df, "country_iso_alpha2"),
        pl.lit(None).cast(pl.Utf8).alias("market"),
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
        pl.lit(ACTION_TECHNICAL_FACTOR, dtype=pl.Float64).alias("technical_factor"),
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
        # Exhibit D(Dealership Costs)는 집계 리콜 비용이라 정비소 식별자가 없다.
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.col("source_file").alias("invoice_filename"),
    )

    return result


# ---------------------------------------------------------------------------
# E101A General Claims
# ---------------------------------------------------------------------------
def _with_e101a_occurrence_date_fallback(df: pl.DataFrame) -> pl.DataFrame:
    """Use invoice job-card date when QDAP did not supply occurrence date."""
    if "job_card_date" not in df.columns:
        return df
    if "occurrence_date" not in df.columns:
        return df.with_columns(pl.col("job_card_date").alias("occurrence_date"))
    return df.with_columns(
        pl.coalesce(pl.col("occurrence_date"), pl.col("job_card_date"))
        .alias("occurrence_date")
    )


def _harmonize_e101a(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Harmonize E101A Invoice-QDAP Join into standard WarrantyClaim schema.

    E101A differences from BOLT/VITM:
    - Cost columns don't have _usd suffix (already in original currency)
    - occurrence_date / received_date / invoice_date already pre-computed
    - No technical_factor_pct yet (TF=100% placeholder)
    - serial_number from battery_bin (single value)
    - No dtc_codes column yet
    """
    df = _normalize_columns(df)

    # 비용 컬럼 Float64 캐스팅
    cost_cols = [
        "labor_cost", "part_cost", "qdap_totalcost", "claim_total_global_amt",
        "misc_cost", "deductible_cost", "towing_cost",
        "alt_transportation_cost", "admin_cost", "buyback_admin_cost", "tax_cost",
    ]
    df = df.with_columns([_safe_float(c) for c in cost_cols if c in df.columns])

    # Mileage
    mileage_col = "vehicle_odometer_mileage" if "vehicle_odometer_mileage" in df.columns else "qdap_mileage"
    if mileage_col in df.columns:
        df = df.with_columns(
            pl.col(mileage_col).cast(pl.Float64, strict=False)
            .round(0).cast(pl.Int64, strict=False)
            .alias("_mileage"),
        )
    else:
        df = df.with_columns(pl.lit(None).cast(pl.Int64).alias("_mileage"))

    # Extra cost 합산 (TAX 제외, LOGISTIC/CRATE/PACK 포함)
    # QDAP 미매칭 행: claim_total_global_amt를 UNCLASSIFIED로 추가 (비용 정합성)
    extra_parts = [
        "misc_cost", "deductible_cost", "towing_cost",
        "alt_transportation_cost", "admin_cost", "buyback_admin_cost",
        "logistics_inbound", "crate_costs", "pack_cost_once_per_vin",
    ]
    extra_expr = pl.lit(0.0)
    for ep in extra_parts:
        if ep in df.columns:
            extra_expr = extra_expr + pl.col(ep).cast(pl.Float64, strict=False).fill_null(0.0)
    # QDAP 미매칭 시 claim_total_global_amt를 UNCLASSIFIED로 extra에 포함
    unclassified_expr = pl.when(pl.col("labor_cost").is_null()).then(
        pl.col("claim_total_global_amt").cast(pl.Float64, strict=False).fill_null(0.0)
    ).otherwise(pl.lit(0.0))
    df = df.with_columns((extra_expr + unclassified_expr).alias("_extra_cost"))

    # Total cost = claim_total_global_amt + logistics + crate + pack
    e101a_addon_cols = ["logistics_inbound", "crate_costs", "pack_cost_once_per_vin"]
    addon_expr = pl.lit(0.0)
    for ac in e101a_addon_cols:
        if ac in df.columns:
            addon_expr = addon_expr + pl.col(ac).cast(pl.Float64, strict=False).fill_null(0.0)
    df = df.with_columns(
        (pl.col("claim_total_global_amt").fill_null(0.0) + addon_expr).alias("_total_cost"),
    )

    # TF: 아직 없음 → 100% (원본과 동일)
    df = df.with_columns(
        pl.col("labor_cost").fill_null(0.0).alias("_labor_cost_tf"),
        pl.col("part_cost").fill_null(0.0).alias("_part_cost_tf"),
        pl.col("_extra_cost").alias("_extra_cost_tf"),
        pl.col("_total_cost").alias("_total_cost_tf"),
    )

    # Verbatim → voc
    _verbatim_parts = [
        ("customer_verbatim", "Customer"),
        ("causal_verbatim", "Causal"),
        ("correction_verbatim", "Correction"),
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

    # 날짜 파싱 — E101A Join은 이미 Date 타입이므로 safe_date로 한 번 더 보정
    for date_col in ["job_card_date", "occurrence_date", "received_date", "repair_date", "invoice_date"]:
        if date_col in df.columns:
            df = df.with_columns(
                pl.col(date_col).cast(pl.Utf8).str.slice(0, 10)
                .str.to_date("%Y-%m-%d", strict=False).alias(date_col)
            )

    # QDAP가 매칭되지 않으면 occurrence_date가 null일 수 있지만 Invoice의
    # job_card_date는 남아 있다. GM General repair-event identity는
    # occurrence date (= job-card date)를 사용하므로 이를 canonical fallback으로 쓴다.
    df = _with_e101a_occurrence_date_fallback(df)

    # serial_number: battery_bin → Array[Utf8]
    if "battery_bin" in df.columns:
        serial_expr = (
            pl.when(pl.col("battery_bin").is_not_null() & (pl.col("battery_bin") != ""))
            .then(pl.concat_list(pl.col("battery_bin")))
            .otherwise(pl.lit(None).cast(pl.List(pl.Utf8)))
            .alias("serial_number")
        )
    else:
        serial_expr = pl.lit(None).cast(pl.List(pl.Utf8)).alias("serial_number")

    # occurrence_date를 문자열로 (PK 생성용)
    ocd_str = pl.col("occurrence_date").cast(pl.Utf8).fill_null(pl.lit("")).str.slice(0, 10)

    result = df.select(
        (
            pl.lit("GM-") + pl.col("invoice_id").fill_null(pl.lit("E101A")) + pl.lit("-")
            + pl.col("transaction_number").cast(pl.Utf8)
            + pl.when(pl.col("transaction_seq").cast(pl.Int64, strict=False) > 1)
              .then(pl.lit("-") + pl.col("transaction_seq").cast(pl.Utf8))
              .otherwise(pl.lit(""))
            + pl.lit("-General")
        ).alias("claim_pk"),
        pl.col("transaction_number").cast(pl.Utf8).alias("claim_id"),
        pl.col("vin"),
        pl.lit(Customer.GM).alias("customer_id"),
        pl.lit("General").alias("claim_category"),
        (pl.lit("GM-") + pl.col("vin").fill_null(pl.lit("UNKNOWN")) + pl.lit("-") + ocd_str + pl.lit("-General")).alias("repair_event_pk"),
        pl.col("_mileage").alias("mileage"),
        pl.lit("mile").alias("mileage_type"),
        pl.col("repair_date"),
        pl.col("occurrence_date"),
        pl.col("received_date"),
        _optional_utf8(df, "country_name"),
        _optional_iso_alpha2(df, "country_iso_alpha2"),
        pl.lit(None).cast(pl.Utf8).alias("market"),
        pl.col("invoice_id") if "invoice_id" in df.columns else pl.lit(None).cast(pl.Utf8).alias("invoice_id"),
        pl.col("invoice_date"),
        pl.lit(project).alias("project"),
        pl.col("labor_cost").fill_null(0.0).alias("labor_cost"),
        pl.col("part_cost").fill_null(0.0).alias("part_cost"),
        pl.col("_extra_cost").alias("extra_cost"),
        pl.col("_total_cost").alias("total_cost"),
        pl.col("currency_code") if "currency_code" in df.columns else pl.lit("USD").alias("currency_code"),
        pl.lit(1.0).alias("exchange_rate_to_usd"),
        pl.col("labor_cost").fill_null(0.0).alias("labor_cost_usd"),
        pl.col("part_cost").fill_null(0.0).alias("part_cost_usd"),
        pl.col("_extra_cost").alias("extra_cost_usd"),
        pl.col("_total_cost").alias("total_cost_usd"),
        pl.lit(E101A_TECHNICAL_FACTOR, dtype=pl.Float64).alias("technical_factor"),
        pl.col("_labor_cost_tf").alias("labor_cost_tf"),
        pl.col("_part_cost_tf").alias("part_cost_tf"),
        pl.col("_extra_cost_tf").alias("extra_cost_tf"),
        pl.col("_total_cost_tf").alias("total_cost_tf"),
        pl.col("_labor_cost_tf").alias("labor_cost_usd_tf"),
        pl.col("_part_cost_tf").alias("part_cost_usd_tf"),
        pl.col("_extra_cost_tf").alias("extra_cost_usd_tf"),
        pl.col("_total_cost_tf").alias("total_cost_usd_tf"),
        serial_expr,
        pl.lit(None).cast(pl.List(pl.Utf8)).alias("dtc"),
        pl.col("_voc").alias("voc"),
        _optional_utf8(df, "city"),
        _optional_utf8(df, "state"),
        _gm_repair_shop_id(df, "repair_dealer_bac"),
        pl.col("source_file").alias(WarrantyClaim.invoice_filename),
    )

    return result


# ---------------------------------------------------------------------------
# Main Transform
# ---------------------------------------------------------------------------
@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.8233b34d-27d7-41f1-8641-12ddd8961b9d", checks=WarrantyClaim.checks()),
    bolt_source=Input("ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"),
    vitm_source=Input("ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"),
    bolt_battery=Input("ri.foundry.main.dataset.86e92046-9448-4a98-a4dd-9b0fd892b3c7"),
    bolt_dealer=Input("ri.foundry.main.dataset.21a6149e-291a-453d-bd5b-f03360d6d38f"),
    e101a_source=Input("ri.foundry.main.dataset.28fcc50d-a31d-4c4a-9fa2-446c7e62ab57"),
)
def compute(output_dataset, bolt_source, vitm_source, bolt_battery, bolt_dealer, e101a_source):
    bolt_df = _harmonize(bolt_source.polars(), project="BOLT")
    vitm_df = _harmonize(vitm_source.polars(), project="VITM")
    battery_df = _harmonize_action_battery(bolt_battery.polars(), project="BOLT")
    dealer_df = _harmonize_action_dealer(bolt_dealer.polars(), project="BOLT")
    e101a_df = _harmonize_e101a(e101a_source.polars(), project="E101A")

    result = pl.concat([bolt_df, vitm_df, battery_df, dealer_df, e101a_df], how="diagonal")
    # voc_code: GM 원본에 VOC 코드 없음 → null (voc는 verbatim 합성 텍스트)
    result = result.with_columns(
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        # Repair Shop FK. repair_shop_id가 null인 Field Action claim은 FK도 null이 된다.
        repair_shop_pk_expr(Customer.GM).alias(WarrantyClaim.repair_shop_pk),
    )
    # Dedup on claim_pk: defensive against any remaining duplicates
    result = result.unique(subset=["claim_pk"], keep="first")
    output_dataset.write_table(result)
