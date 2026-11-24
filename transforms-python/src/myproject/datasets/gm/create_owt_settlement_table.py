"""GM OWT Settlement harmonization (v5).

BOLT/VITM keep their existing OWT cost-sharing semantics:
    adjusted amount × TF% × 50%

E101A uses invoice-revision outcome semantics:
    Original v1 is the immutable ClaimGuard validation baseline.
    The highest available version for each invoice is the current comparison version.
    adjustment = latest - v1 (negative means a reduction).
    When E101A TF is configured, payable amount = latest amount × TF% only.
    The 50% supplier allocation is never applied to E101A.

Until a version later than v1 is uploaded, no E101A outcome rows are emitted.
Every intermediate version remains in invoice history and automatically becomes the
comparison version while it is the highest available version.

BOLT_ACTION reuses E101A's invoice-revision outcome semantics (whole quarterly
Exhibit A-D resubmission = a new invoice_version), but has two independent claim
populations per quarter — Battery (Exhibit B, keyed by vin + job_card_date) and
Dealer (Exhibit D, keyed by transaction_number) — each with a single amount
metric (no claim/logistics/crate/pack sub-split). No technical factor applies;
the full latest amount is the payable/shareable basis.
"""

import logging

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


logger = logging.getLogger(__name__)

OUTPUT_RID = "ri.foundry.main.dataset.f9b80669-e1fe-44d9-ad0c-8c13a49d4fcc"
E101A_BASELINE_VERSION = 1
E101A_LEGACY_BASELINE_VERSION = 0
BOLT_ACTION_BASELINE_VERSION = 1
AMOUNT_TOLERANCE = 0.01

# Columns to select from the existing BOLT/VITM settlement sources.
SELECT_COLS = [
    "transaction_id",
    "transaction_number",
    "invoice_id",
    "bill_status",
    "bill_approval_date",
    "adjustment_reason",
    "total_cost_usd",
    "owt_claim_total",
    "adjustment",
    "owt_adjusted_claim_total",
    "technical_factor_pct",
    "shareable_amount",
    "supplier_allocation_amount_50pct",
]

NUMERIC_COLS = [
    "total_cost_usd",
    "owt_claim_total",
    "adjustment",
    "owt_adjusted_claim_total",
    "technical_factor_pct",
    "shareable_amount",
    "supplier_allocation_50pct",
    "baseline_amount",
    "baseline_claim_amount",
    "baseline_logistics",
    "baseline_crate",
    "baseline_pack",
    "latest_amount",
    "latest_claim_amount",
    "latest_logistics",
    "latest_crate",
    "latest_pack",
    "gross_reduction",
    "reduction_after_tf",
    "claim_amount_reduction",
    "logistics_reduction",
    "crate_cost_reduction",
    "pack_cost_reduction",
]

REVISION_COLS = [
    "baseline_version",
    "latest_version",
    "revision_status",
    "baseline_amount",
    "baseline_claim_amount",
    "baseline_logistics",
    "baseline_crate",
    "baseline_pack",
    "latest_amount",
    "latest_claim_amount",
    "latest_logistics",
    "latest_crate",
    "latest_pack",
    "gross_reduction",
    "reduction_after_tf",
    "claim_amount_reduction",
    "logistics_reduction",
    "crate_cost_reduction",
    "pack_cost_reduction",
    "baseline_source_file",
    "latest_source_file",
    "match_method",
    "allocation_method",
]

E101A_REQUIRED_COLUMNS: dict[str, pl.DataType] = {
    "invoice_id": pl.Utf8,
    "invoice_version": pl.Int64,
    "transaction_number": pl.Utf8,
    "transaction_seq": pl.Int64,
    "transaction_id": pl.Utf8,
    "vin": pl.Utf8,
    "battery_bin": pl.Utf8,
    "svc_labor_operation_cd": pl.Utf8,
    "prts": pl.Utf8,
    "claim_total_global_amt": pl.Float64,
    "logistics_inbound": pl.Float64,
    "crate_costs": pl.Float64,
    "pack_cost_once_per_vin": pl.Float64,
    "technical_factor_pct": pl.Float64,
    "source_file": pl.Utf8,
}


def _typed_null(dtype: pl.DataType, name: str) -> pl.Expr:
    return pl.lit(None).cast(dtype).alias(name)


def _add_regular_revision_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Add nullable revision columns to BOLT/VITM without changing semantics."""
    expressions: list[pl.Expr] = [
        pl.lit("ADJUSTED_X_TF_X_50PCT").alias("allocation_method"),
    ]
    for column in REVISION_COLS:
        if column == "allocation_method":
            continue
        if column in {"baseline_version", "latest_version"}:
            expressions.append(_typed_null(pl.Int64, column))
        elif column in {
            "baseline_amount",
            "baseline_claim_amount",
            "baseline_logistics",
            "baseline_crate",
            "baseline_pack",
            "latest_amount",
            "latest_claim_amount",
            "latest_logistics",
            "latest_crate",
            "latest_pack",
            "gross_reduction",
            "reduction_after_tf",
            "claim_amount_reduction",
            "logistics_reduction",
            "crate_cost_reduction",
            "pack_cost_reduction",
        }:
            expressions.append(_typed_null(pl.Float64, column))
        else:
            expressions.append(_typed_null(pl.Utf8, column))
    return df.with_columns(expressions)


def _prepare_regular_settlement(source: LightweightInput, project: str) -> pl.DataFrame:
    source_df = source.polars()
    available = [column for column in SELECT_COLS if column in source_df.columns]
    result = source_df.select(available).with_columns(pl.lit(project).alias("project"))

    if "supplier_allocation_amount_50pct" in result.columns:
        result = result.rename(
            {"supplier_allocation_amount_50pct": "supplier_allocation_50pct"}
        )

    result = result.filter(
        pl.col("transaction_id").is_not_null() & (pl.col("transaction_id") != "")
    )

    for column in NUMERIC_COLS:
        if column in result.columns:
            result = result.with_columns(
                pl.col(column).cast(pl.Float64, strict=False).alias(column)
            )

    result = result.with_columns(
        (
            pl.lit("GM-")
            + pl.col("invoice_id")
            + pl.lit("-")
            + pl.col("transaction_number").cast(pl.Int64).cast(pl.Utf8)
            + pl.lit("-General")
        ).alias("claim_pk")
    )

    result = (
        result.sort("invoice_id", descending=True)
        .unique(subset=["claim_pk"], keep="first")
    )
    return _add_regular_revision_columns(result)


def _apply_bolt_general_rebilling(
    settlement: pl.DataFrame,
    rebilling: pl.DataFrame,
) -> pl.DataFrame:
    """BOLT General 재청구(재발행) 결과를 Settlement 에 반영한다.

    E101A / BOLT_ACTION 은 재청구본과 원본이 같은 invoice history 데이터셋에 버전으로
    쌓이지만 BOLT General 은 구조가 다르다. 원본은 QDAP 조인 경로로 들어오고 재청구본은
    별도 미디어셋으로 수신되어 ``Bolt Warranty Invoice Rebilling Parsed`` 로 파싱된다.
    그래서 비교 기준을 다음과 같이 잡는다.

        baseline = 원본 (이 함수에 들어온 settlement 행)
        latest   = 재청구 파싱 결과 중 invoice 별 최신 version_number

    재청구본이 있는 invoice_id 에 한해서만 판정하고 다른 invoice 는 건드리지 않는다.
    금액 비교는 공급자 배분액(50%) 기준으로, 실제 분담액 변화를 그대로 나타낸다.

    이 경로가 없어서 재청구 파일이 수신·분류·파싱까지 정상 처리되어도 Settlement 숫자는
    계속 원본 그대로였다 (#321819: 원본 115건 / $81,054.66, 재청구 108건 / $73,460.12).
    """
    if rebilling.height == 0:
        return settlement

    required = {
        "invoice_id",
        "transaction_id",
        "version_number",
        "owt_claim_total",
        "supplier_allocation_amount_50pct",
    }
    missing = required.difference(rebilling.columns)
    if missing:
        logger.warning("Rebilling input missing columns %s; skipping", sorted(missing))
        return settlement

    latest = (
        rebilling.with_columns(
            pl.col("invoice_id").cast(pl.Utf8).str.strip_chars().alias("invoice_id"),
            pl.col("transaction_id").cast(pl.Utf8).str.strip_chars().alias("transaction_id"),
            pl.col("version_number").cast(pl.Int64, strict=False).alias("version_number"),
        )
        .filter(pl.col("invoice_id").is_not_null() & (pl.col("invoice_id") != ""))
        .filter(pl.col("version_number") == pl.col("version_number").max().over("invoice_id"))
        .unique(subset=["invoice_id", "transaction_id"], keep="first")
    )

    revised_invoice_ids = latest.get_column("invoice_id").unique().to_list()

    keyed = latest.select(
        pl.col("invoice_id").alias("_rb_invoice_id"),
        pl.col("transaction_id").alias("_rb_transaction_id"),
        pl.col("version_number").alias("_rb_version"),
        pl.col("owt_claim_total").cast(pl.Float64, strict=False).alias("_rb_owt"),
        pl.col("supplier_allocation_amount_50pct").cast(pl.Float64, strict=False).alias("_rb_alloc"),
        pl.col("source_attachment_name").cast(pl.Utf8).alias("_rb_file"),
    )

    joined = settlement.with_columns(
        pl.col("invoice_id").cast(pl.Utf8).str.strip_chars().alias("_rb_invoice_id"),
        pl.col("transaction_id").cast(pl.Utf8).str.strip_chars().alias("_rb_transaction_id"),
    ).join(keyed, on=["_rb_invoice_id", "_rb_transaction_id"], how="left")

    in_revised = pl.col("_rb_invoice_id").is_in(revised_invoice_ids)
    # 재청구 대상 invoice 인데 해당 거래가 최신 버전에 없으면 삭제된 청구건이다.
    kept = pl.col("_rb_alloc").is_not_null()
    baseline_alloc = pl.col("supplier_allocation_50pct")
    latest_alloc = pl.when(kept).then(pl.col("_rb_alloc")).otherwise(pl.lit(0.0))
    # 이의제기 크레딧으로 이미 판정된 행은 덮어쓰지 않는다 (그 경로가 더 구체적인 결과).
    target = in_revised & pl.col("match_method").is_null()

    joined = joined.with_columns(
        pl.when(target & ~kept)
        .then(pl.lit("REMOVED"))
        .when(target & ((latest_alloc - baseline_alloc).abs() <= AMOUNT_TOLERANCE))
        .then(pl.lit("UNCHANGED"))
        .when(target & (latest_alloc < baseline_alloc))
        .then(pl.lit("REDUCED"))
        .when(target)
        .then(pl.lit("INCREASED"))
        .otherwise(pl.col("revision_status"))
        .alias("revision_status"),
        pl.when(target).then(baseline_alloc).otherwise(pl.col("baseline_amount")).alias("baseline_amount"),
        pl.when(target).then(latest_alloc).otherwise(pl.col("latest_amount")).alias("latest_amount"),
        pl.when(target)
        .then(pl.col("owt_claim_total") - pl.col("_rb_owt").fill_null(0.0))
        .otherwise(pl.col("gross_reduction"))
        .alias("gross_reduction"),
        pl.when(target)
        .then(baseline_alloc - latest_alloc)
        .otherwise(pl.col("reduction_after_tf"))
        .alias("reduction_after_tf"),
        pl.when(target).then(pl.lit(1, dtype=pl.Int64)).otherwise(pl.col("baseline_version")).alias("baseline_version"),
        pl.when(target).then(pl.col("_rb_version") + 1).otherwise(pl.col("latest_version")).alias("latest_version"),
        pl.when(target).then(pl.lit("REBILLING_TRANSACTION_ID")).otherwise(pl.col("match_method")).alias("match_method"),
        pl.when(target).then(pl.col("_rb_file")).otherwise(pl.col("latest_source_file")).alias("latest_source_file"),
    )

    marked = joined.filter(target).height
    removed = joined.filter(target & ~kept).height
    logger.info(
        "BOLT General rebilling applied: %d rows over %d invoice(s), %d removed line(s); "
        "rebilling latest rows=%d",
        marked,
        len(revised_invoice_ids),
        removed,
        keyed.height,
    )

    return joined.drop(
        "_rb_invoice_id", "_rb_transaction_id", "_rb_version", "_rb_owt", "_rb_alloc", "_rb_file"
    )


def _apply_dispute_credit(
    settlement: pl.DataFrame,
    credit: pl.DataFrame,
) -> pl.DataFrame:
    """BOLT General 에 이의제기 크레딧 수령 결과를 표시한다.

    BOLT General 은 재청구 차수(baseline -> latest) 개념이 없고, 대신 여러 인보이스에
    걸친 중복청구를 모아 이의제기한 뒤 크레딧으로 환급받는다. 그 결과를 QDAP 의
    ``bill_status`` 로는 알 수 없다 (크레딧 수령 10,109 건 중 QDAP 이 Disputed 로
    표시한 건은 1 건뿐이었다). 그래서 수령 내역을 별도 입력으로 받아 표시한다.

    기존 BOLT/VITM revision 컬럼은 ``_add_regular_revision_columns`` 가 전부 NULL 로
    채워두므로, 매칭된 행에만 값을 넣어 E101A/BOLT_ACTION 과 동일한 방식으로
    Settlement 에 노출된다. ``match_method`` 로 재청구 기반 감액과 구분한다.

    금액은 크레딧 파일에서 가져오지 않고 **이미 산출된 값을 그대로 사용**한다.
    10,109 건 전수 대조에서 ``supplier_allocation_50pct`` 합계가 실제 수령액
    $4,783,297.47 과 센트 단위까지 일치함을 확인했다.
    """
    if credit.height == 0:
        return settlement

    credit_keyed = (
        credit.select(
            pl.col("transaction_id").cast(pl.Utf8).str.strip_chars(),
            pl.col("owt_claim_total").cast(pl.Float64, strict=False).alias("_credit_owt_total"),
            pl.col("credit_amount_usd").cast(pl.Float64, strict=False).alias("_credit_amount"),
            pl.col("duplicate_type").alias("_credit_duplicate_type"),
            pl.col("action_period").alias("_credit_action_period"),
            pl.col("source_file").alias("_credit_source_file"),
        )
        .filter(pl.col("transaction_id").is_not_null() & (pl.col("transaction_id") != ""))
        .unique(subset=["transaction_id"], keep="first")
    )

    joined = settlement.with_columns(
        pl.col("transaction_id").cast(pl.Utf8).str.strip_chars().alias("_join_key")
    ).join(
        credit_keyed.rename({"transaction_id": "_join_key"}),
        on="_join_key",
        how="left",
    )

    credited = pl.col("_credit_amount").is_not_null()

    joined = joined.with_columns(
        # 재청구 차수가 아니라 이의제기 결과이므로 상태는 REDUCED 고정.
        pl.when(credited).then(pl.lit("REDUCED")).otherwise(pl.col("revision_status")).alias("revision_status"),
        # gross = 중복으로 인정된 General 청구 원금, after_tf = 실제 회수액(TF x 50% 반영).
        pl.when(credited).then(pl.col("_credit_owt_total")).otherwise(pl.col("gross_reduction")).alias("gross_reduction"),
        pl.when(credited).then(pl.col("supplier_allocation_50pct")).otherwise(pl.col("reduction_after_tf")).alias("reduction_after_tf"),
        pl.when(credited).then(pl.lit("DISPUTE_CREDIT_UPLOAD")).otherwise(pl.col("match_method")).alias("match_method"),
        pl.when(credited).then(pl.col("_credit_source_file")).otherwise(pl.col("latest_source_file")).alias("latest_source_file"),
        pl.col("_credit_duplicate_type").alias("credit_duplicate_type"),
        pl.col("_credit_action_period").alias("credit_action_period"),
        # 산출값과 실제 수령액의 차이. 0 이 정상이며, 어긋나면 계산 로직 점검 신호.
        pl.when(credited)
        .then(pl.col("_credit_amount") - pl.col("supplier_allocation_50pct"))
        .otherwise(None)
        .alias("credit_vs_allocation_diff"),
    )

    matched = joined.filter(credited).height
    logger.info(
        "Dispute credit applied: %d/%d settlement rows marked REDUCED "
        "(credit file rows=%d, unmatched=%d)",
        matched,
        joined.height,
        credit_keyed.height,
        credit_keyed.height - matched,
    )

    return joined.drop(
        "_join_key",
        "_credit_owt_total",
        "_credit_amount",
        "_credit_duplicate_type",
        "_credit_action_period",
        "_credit_source_file",
    )


def _ensure_e101a_columns(history: pl.DataFrame) -> pl.DataFrame:
    missing = [
        _typed_null(dtype, column)
        for column, dtype in E101A_REQUIRED_COLUMNS.items()
        if column not in history.columns
    ]
    if missing:
        history = history.with_columns(missing)

    return history.with_columns(
        pl.col("invoice_version").cast(pl.Int64, strict=False),
        pl.col("transaction_seq").cast(pl.Int64, strict=False),
        pl.col("technical_factor_pct").cast(pl.Float64, strict=False),
        *[
            pl.col(column).cast(pl.Float64, strict=False).alias(column)
            for column in [
                "claim_total_global_amt",
                "logistics_inbound",
                "crate_costs",
                "pack_cost_once_per_vin",
            ]
        ],
        *[
            pl.col(column).cast(pl.Utf8, strict=False).str.strip_chars().alias(column)
            for column in [
                "invoice_id",
                "transaction_number",
                "transaction_id",
                "vin",
                "battery_bin",
                "svc_labor_operation_cd",
                "prts",
                "source_file",
            ]
        ],
    )


def _prepare_e101a_match_keys(history: pl.DataFrame) -> pl.DataFrame:
    """Create a stable line key across v1 and the latest available version.

    transaction_id is sufficient when it is unique within both versions. For
    multi-line transactions, stable non-cost attributes disambiguate the rows so
    an amount change does not itself break the match.
    """
    history = history.with_columns(
        pl.coalesce(
            pl.col("transaction_id").replace("", None),
            pl.col("transaction_number").replace("", None),
        ).alias("_base_transaction_key")
    )
    history = history.with_columns(
        pl.len()
        .over(["invoice_id", "invoice_version", "_base_transaction_key"])
        .alias("_line_count_in_version")
    )
    history = history.with_columns(
        pl.col("_line_count_in_version")
        .max()
        .over(["invoice_id", "_base_transaction_key"])
        .alias("_max_line_count")
    )

    stable_suffix = pl.concat_str(
        [
            pl.col("battery_bin").fill_null(""),
            pl.col("svc_labor_operation_cd").fill_null(""),
            pl.col("prts").fill_null(""),
            pl.col("vin").fill_null(""),
        ],
        separator="|",
    )
    history = history.with_columns(
        pl.when(pl.col("_max_line_count") == 1)
        .then(
            pl.col("invoice_id").fill_null("")
            + pl.lit("|")
            + pl.col("_base_transaction_key").fill_null("")
        )
        .otherwise(
            pl.col("invoice_id").fill_null("")
            + pl.lit("|")
            + pl.col("_base_transaction_key").fill_null("")
            + pl.lit("|")
            + stable_suffix
        )
        .alias("_raw_match_key"),
        pl.when(pl.col("_max_line_count") == 1)
        .then(pl.lit("TRANSACTION_ID"))
        .otherwise(pl.lit("TRANSACTION_ID_COMPOSITE"))
        .alias("_match_method"),
    )

    # Defensive fallback for an unexpected duplicate composite key. This keeps
    # the output deterministic and surfaces lower confidence in the result.
    history = history.with_columns(
        pl.len()
        .over(["invoice_id", "invoice_version", "_raw_match_key"])
        .alias("_raw_key_count")
    )
    return history.with_columns(
        pl.when(pl.col("_raw_key_count") == 1)
        .then(pl.col("_raw_match_key"))
        .otherwise(
            pl.col("_raw_match_key")
            + pl.lit("|SEQ-")
            + pl.col("transaction_seq").cast(pl.Utf8)
        )
        .alias("_match_key"),
        pl.when(pl.col("_raw_key_count") == 1)
        .then(pl.col("_match_method"))
        .otherwise(pl.lit("COMPOSITE_WITH_SEQUENCE"))
        .alias("_match_method"),
    )


def _total_amount_expr() -> pl.Expr:
    return (
        pl.col("claim_total_global_amt").fill_null(0.0)
        + pl.col("logistics_inbound").fill_null(0.0)
        + pl.col("crate_costs").fill_null(0.0)
        + pl.col("pack_cost_once_per_vin").fill_null(0.0)
    )


def _build_e101a_revision_settlement(history: pl.DataFrame) -> pl.DataFrame:
    """Compare immutable Original v1 with each invoice's highest available version."""
    history = _ensure_e101a_columns(history)
    available_versions = set(history["invoice_version"].drop_nulls().to_list())
    if (
        E101A_BASELINE_VERSION not in available_versions
        and E101A_LEGACY_BASELINE_VERSION in available_versions
    ):
        logger.warning(
            "Normalizing legacy E101A invoice_version=0 to Original v1 for comparison."
        )
        history = history.with_columns(
            pl.when(pl.col("invoice_version") == E101A_LEGACY_BASELINE_VERSION)
            .then(pl.lit(E101A_BASELINE_VERSION))
            .otherwise(pl.col("invoice_version"))
            .alias("invoice_version")
        )

    history = history.with_columns(
        pl.col("invoice_version").max().over("invoice_id").alias("_latest_version"),
        (pl.col("invoice_version") == E101A_BASELINE_VERSION)
        .any()
        .over("invoice_id")
        .alias("_has_baseline"),
    )

    missing_baseline_invoices = (
        history.filter(
            (~pl.col("_has_baseline"))
            & (pl.col("_latest_version") > E101A_BASELINE_VERSION)
        )
        .select("invoice_id")
        .unique()
    )
    if missing_baseline_invoices.height:
        raise ValueError(
            "E101A Original v1 is required for every invoice comparison: "
            f"{missing_baseline_invoices['invoice_id'].to_list()}"
        )

    selected = history.filter(
        pl.col("_has_baseline")
        & (pl.col("_latest_version") > E101A_BASELINE_VERSION)
        & (
            (pl.col("invoice_version") == E101A_BASELINE_VERSION)
            | (pl.col("invoice_version") == pl.col("_latest_version"))
        )
    )
    if selected.is_empty():
        logger.warning(
            "E101A has no version later than Original v1; outcome comparison is waiting."
        )
        return pl.DataFrame()

    selected = _prepare_e101a_match_keys(selected).with_columns(
        _total_amount_expr().alias("_total_amount")
    )

    baseline = selected.filter(
        pl.col("invoice_version") == E101A_BASELINE_VERSION
    ).select(
        "_match_key",
        pl.col("_match_method").alias("match_method"),
        pl.col("_latest_version").alias("_comparison_version"),
        pl.col("invoice_id"),
        pl.col("transaction_id"),
        pl.col("transaction_number"),
        pl.col("transaction_seq"),
        # Kept so an unmatched outcome (ADDED/REMOVED lines that have no
        # Warranty Claim record) can still show which vehicle it belongs to.
        pl.col("vin"),
        pl.col("source_file").alias("baseline_source_file"),
        pl.col("claim_total_global_amt").fill_null(0.0).alias("baseline_claim_amount"),
        pl.col("logistics_inbound").fill_null(0.0).alias("baseline_logistics"),
        pl.col("crate_costs").fill_null(0.0).alias("baseline_crate"),
        pl.col("pack_cost_once_per_vin").fill_null(0.0).alias("baseline_pack"),
        pl.col("_total_amount").alias("baseline_amount"),
    )

    latest = selected.filter(
        pl.col("invoice_version") == pl.col("_latest_version")
    ).select(
        "_match_key",
        pl.col("invoice_version").alias("latest_version"),
        pl.col("_match_method").alias("latest_match_method"),
        pl.col("invoice_id").alias("latest_invoice_id"),
        pl.col("transaction_id").alias("latest_transaction_id"),
        pl.col("transaction_number").alias("latest_transaction_number"),
        pl.col("transaction_seq").alias("latest_transaction_seq"),
        pl.col("vin").alias("latest_vin"),
        pl.lit(True).alias("_latest_present"),
        pl.col("source_file").alias("latest_source_file"),
        pl.col("claim_total_global_amt").fill_null(0.0).alias("latest_claim_amount"),
        pl.col("logistics_inbound").fill_null(0.0).alias("latest_logistics"),
        pl.col("crate_costs").fill_null(0.0).alias("latest_crate"),
        pl.col("pack_cost_once_per_vin").fill_null(0.0).alias("latest_pack"),
        pl.col("technical_factor_pct").alias("technical_factor_pct"),
        pl.col("_total_amount").alias("latest_amount_raw"),
    )

    duplicate_baseline = baseline.height - baseline["_match_key"].n_unique()
    duplicate_latest = latest.height - latest["_match_key"].n_unique()
    if duplicate_baseline or duplicate_latest:
        raise ValueError(
            "E101A comparison keys are not unique: "
            f"v1 duplicates={duplicate_baseline}, latest duplicates={duplicate_latest}"
        )

    baseline_comparison = baseline.join(latest, on="_match_key", how="left").with_columns(
        pl.lit(False).alias("_is_added")
    )

    # Preserve latest-version-only claims as ADDED audit rows. Their synthetic
    # claim_pk does not link to the immutable v1 Warranty Claim, but including
    # them makes the invoice-level latest amount reconcile exactly.
    latest_only = latest.join(
        baseline.select("_match_key"),
        on="_match_key",
        how="anti",
    ).select(
        "_match_key",
        pl.col("latest_match_method").alias("match_method"),
        pl.col("latest_version").alias("_comparison_version"),
        pl.col("latest_invoice_id").alias("invoice_id"),
        pl.col("latest_transaction_id").alias("transaction_id"),
        pl.col("latest_transaction_number").alias("transaction_number"),
        pl.col("latest_transaction_seq").alias("transaction_seq"),
        pl.col("latest_vin").alias("vin"),
        _typed_null(pl.Utf8, "baseline_source_file"),
        pl.lit(0.0).alias("baseline_claim_amount"),
        pl.lit(0.0).alias("baseline_logistics"),
        pl.lit(0.0).alias("baseline_crate"),
        pl.lit(0.0).alias("baseline_pack"),
        pl.lit(0.0).alias("baseline_amount"),
        "latest_match_method",
        "latest_version",
        "latest_invoice_id",
        "latest_transaction_id",
        "latest_transaction_number",
        "latest_transaction_seq",
        "_latest_present",
        "latest_source_file",
        "latest_claim_amount",
        "latest_logistics",
        "latest_crate",
        "latest_pack",
        "technical_factor_pct",
        "latest_amount_raw",
        pl.lit(True).alias("_is_added"),
    )

    result = pl.concat([baseline_comparison, latest_only], how="diagonal_relaxed")
    result = result.with_columns(
        pl.col("_latest_present").fill_null(False).alias("_latest_present"),
        pl.coalesce(pl.col("latest_version"), pl.col("_comparison_version"))
        .cast(pl.Int64)
        .alias("latest_version"),
        pl.col("latest_amount_raw").fill_null(0.0).alias("latest_amount"),
        pl.col("latest_claim_amount").fill_null(0.0),
        pl.col("latest_logistics").fill_null(0.0),
        pl.col("latest_crate").fill_null(0.0),
        pl.col("latest_pack").fill_null(0.0),
    )
    result = result.with_columns(
        pl.when(pl.col("_is_added"))
        .then(pl.lit("ADDED"))
        .when(~pl.col("_latest_present"))
        .then(pl.lit("REMOVED"))
        .when(pl.col("latest_amount") < pl.col("baseline_amount") - AMOUNT_TOLERANCE)
        .then(pl.lit("REDUCED"))
        .when(pl.col("latest_amount") > pl.col("baseline_amount") + AMOUNT_TOLERANCE)
        .then(pl.lit("INCREASED"))
        .otherwise(pl.lit("UNCHANGED"))
        .alias("revision_status"),
        (pl.col("latest_amount") - pl.col("baseline_amount")).alias("adjustment"),
        (pl.col("baseline_amount") - pl.col("latest_amount"))
        .clip(lower_bound=0.0)
        .alias("gross_reduction"),
        (pl.col("baseline_claim_amount") - pl.col("latest_claim_amount"))
        .clip(lower_bound=0.0)
        .alias("claim_amount_reduction"),
        (pl.col("baseline_logistics") - pl.col("latest_logistics"))
        .clip(lower_bound=0.0)
        .alias("logistics_reduction"),
        (pl.col("baseline_crate") - pl.col("latest_crate"))
        .clip(lower_bound=0.0)
        .alias("crate_cost_reduction"),
        (pl.col("baseline_pack") - pl.col("latest_pack"))
        .clip(lower_bound=0.0)
        .alias("pack_cost_reduction"),
    )

    sequence_suffix = (
        pl.when(pl.col("transaction_seq") > 1)
        .then(pl.lit("-") + pl.col("transaction_seq").cast(pl.Utf8))
        .otherwise(pl.lit(""))
    )
    result = result.with_columns(
        (
            pl.lit("GM-")
            + pl.col("invoice_id")
            + pl.lit("-")
            + pl.col("transaction_number")
            + sequence_suffix
            + pl.when(pl.col("_is_added"))
              .then(
                  pl.lit("-V")
                  + pl.col("latest_version").cast(pl.Utf8)
                  + pl.lit("-ADDED")
              )
              .otherwise(pl.lit(""))
            + pl.lit("-General")
        ).alias("claim_pk"),
        pl.lit("E101A").alias("project"),
        pl.lit(E101A_BASELINE_VERSION).cast(pl.Int64).alias("baseline_version"),
        pl.col("latest_version").cast(pl.Int64).alias("latest_version"),
        pl.col("revision_status").alias("bill_status"),
        _typed_null(pl.Date, "bill_approval_date"),
        (
            pl.lit("E101A invoice v1 to v")
            + pl.col("latest_version").cast(pl.Utf8)
            + pl.lit(" comparison: ")
            + pl.col("revision_status")
        ).alias("adjustment_reason"),
        pl.col("baseline_amount").alias("total_cost_usd"),
        pl.col("baseline_amount").alias("owt_claim_total"),
        pl.col("latest_amount").alias("owt_adjusted_claim_total"),
        (
            pl.col("latest_amount")
            * pl.col("technical_factor_pct")
            / 100.0
        ).alias("shareable_amount"),
        _typed_null(pl.Float64, "supplier_allocation_50pct"),
        (
            pl.col("gross_reduction")
            * pl.col("technical_factor_pct")
            / 100.0
        ).alias("reduction_after_tf"),
        pl.lit("FINAL_AMOUNT_X_TF_NO_50PCT").alias("allocation_method"),
    )

    matched = result.filter(pl.col("_latest_present") & ~pl.col("_is_added")).height
    removed = result.filter(pl.col("revision_status") == "REMOVED").height
    reduced = result.filter(pl.col("revision_status") == "REDUCED").height
    added = result.filter(pl.col("revision_status") == "ADDED").height
    latest_versions = sorted(result["latest_version"].drop_nulls().unique().to_list())
    logger.info(
        "E101A v1→latest outcome: latest_versions=%s rows=%s matched=%s removed=%s reduced=%s added=%s gross_reduction=%s",
        latest_versions,
        result.height,
        matched,
        removed,
        reduced,
        added,
        result["gross_reduction"].sum(),
    )
    return result


def _build_bolt_action_category_settlement(
    history: pl.DataFrame,
    amount_col: str,
    key_col: str,
    date_col: str | None,
    claim_category: str,
    source_item_category: str,
) -> pl.DataFrame:
    """Compare BOLT Action v1 baseline vs latest quarterly revision, one claim
    population (Battery or Dealer) at a time.

    Mirrors `_build_e101a_revision_settlement`'s v1-vs-latest-version outcome
    semantics, but BOLT Action has a single amount metric per claim (no
    claim/logistics/crate/pack sub-split) and two independent claim
    populations per quarter: Battery (Exhibit B, keyed by vin + job_card_date)
    and Dealer (Exhibit D, keyed by transaction_number).
    """
    if history.is_empty():
        return pl.DataFrame()

    df = history.with_columns(
        pl.col("invoice_id").cast(pl.Utf8),
        pl.col("invoice_version").cast(pl.Int64, strict=False),
        pl.col(amount_col).cast(pl.Float64, strict=False).alias("_amount"),
        pl.col("vin").cast(pl.Utf8),
        pl.col("source_file").cast(pl.Utf8),
    )

    if date_col is not None:
        df = df.with_columns(
            pl.col(date_col).cast(pl.Utf8).fill_null("").str.slice(0, 10).alias("_date_key"),
            pl.col(key_col).fill_null("UNKNOWN").alias("_key_value"),
        )
    else:
        df = df.with_columns(
            pl.col(key_col)
            .cast(pl.Int64, strict=False)
            .cast(pl.Utf8)
            .fill_null("UNKNOWN")
            .alias("_key_value"),
            pl.lit("").alias("_date_key"),
        )

    df = df.with_row_index("_row_idx")
    df = df.with_columns(
        (
            pl.col("_row_idx")
            - pl.col("_row_idx")
            .min()
            .over(["invoice_id", "invoice_version", "_key_value", "_date_key"])
            + 1
        )
        .cast(pl.Int64)
        .alias("_seq")
    )
    df = df.drop("_row_idx")

    df = df.with_columns(
        pl.col("invoice_version").max().over("invoice_id").alias("_latest_version"),
        (pl.col("invoice_version") == BOLT_ACTION_BASELINE_VERSION)
        .any()
        .over("invoice_id")
        .alias("_has_baseline"),
    )

    selected = df.filter(
        pl.col("_has_baseline")
        & (pl.col("_latest_version") > BOLT_ACTION_BASELINE_VERSION)
        & (
            (pl.col("invoice_version") == BOLT_ACTION_BASELINE_VERSION)
            | (pl.col("invoice_version") == pl.col("_latest_version"))
        )
    )
    if selected.is_empty():
        return pl.DataFrame()

    join_keys = ["invoice_id", "_key_value", "_date_key", "_seq"]

    baseline = selected.filter(pl.col("invoice_version") == BOLT_ACTION_BASELINE_VERSION).select(
        *join_keys,
        pl.col("_latest_version").alias("_comparison_version"),
        pl.col("source_file").alias("baseline_source_file"),
        pl.col("_amount").fill_null(0.0).alias("baseline_amount"),
        # A line that exists only in v1 (REMOVED) has no Warranty Claim record to
        # borrow identity from, so the invoice's own VIN is the only place a
        # reviewer can see which vehicle the removed line belonged to.
        pl.col("vin").alias("_baseline_vin"),
    )
    latest = selected.filter(pl.col("invoice_version") == pl.col("_latest_version")).select(
        *join_keys,
        pl.col("invoice_version").alias("latest_version"),
        pl.lit(True).alias("_latest_present"),
        pl.col("source_file").alias("latest_source_file"),
        pl.col("_amount").fill_null(0.0).alias("latest_amount_raw"),
        pl.col("vin").alias("_latest_vin"),
    )

    duplicate_baseline = baseline.height - baseline.select(join_keys).unique().height
    duplicate_latest = latest.height - latest.select(join_keys).unique().height
    if duplicate_baseline or duplicate_latest:
        raise ValueError(
            f"BOLT Action {claim_category} comparison keys are not unique: "
            f"v1 duplicates={duplicate_baseline}, latest duplicates={duplicate_latest}"
        )

    baseline_comparison = baseline.join(latest, on=join_keys, how="left").with_columns(
        pl.lit(False).alias("_is_added")
    )

    latest_only = latest.join(baseline.select(join_keys), on=join_keys, how="anti").with_columns(
        _typed_null(pl.Utf8, "baseline_source_file"),
        pl.lit(0.0).alias("baseline_amount"),
        pl.lit(True).alias("_is_added"),
    )

    result = pl.concat([baseline_comparison, latest_only], how="diagonal_relaxed")
    result = result.with_columns(
        pl.col("_latest_present").fill_null(False).alias("_latest_present"),
        pl.coalesce(pl.col("latest_version"), pl.col("_comparison_version"))
        .cast(pl.Int64)
        .alias("latest_version"),
        pl.col("latest_amount_raw").fill_null(0.0).alias("latest_amount"),
        pl.coalesce(pl.col("_baseline_vin"), pl.col("_latest_vin")).cast(pl.Utf8).alias("vin"),
    )
    result = result.with_columns(
        pl.when(pl.col("_is_added"))
        .then(pl.lit("ADDED"))
        .when(~pl.col("_latest_present"))
        .then(pl.lit("REMOVED"))
        .when(pl.col("latest_amount") < pl.col("baseline_amount") - AMOUNT_TOLERANCE)
        .then(pl.lit("REDUCED"))
        .when(pl.col("latest_amount") > pl.col("baseline_amount") + AMOUNT_TOLERANCE)
        .then(pl.lit("INCREASED"))
        .otherwise(pl.lit("UNCHANGED"))
        .alias("revision_status"),
        (pl.col("latest_amount") - pl.col("baseline_amount")).alias("adjustment"),
        (pl.col("baseline_amount") - pl.col("latest_amount"))
        .clip(lower_bound=0.0)
        .alias("gross_reduction"),
    )

    seq_suffix = (
        pl.when(pl.col("_seq") > 1)
        .then(pl.lit("-") + pl.col("_seq").cast(pl.Utf8))
        .otherwise(pl.lit(""))
    )
    if date_col is not None:
        claim_pk_expr = (
            pl.lit("GM-")
            + pl.col("_key_value")
            + pl.lit("-")
            + pl.col("_date_key")
            + pl.lit(f"-{claim_category}")
            + seq_suffix
        )
    else:
        claim_pk_expr = (
            pl.lit("GM-")
            + pl.col("_key_value")
            + pl.lit(f"-{claim_category}")
            + seq_suffix
        )

    result = result.with_columns(
        claim_pk_expr.alias("claim_pk"),
        pl.col("_key_value").alias("transaction_number"),
        # Exhibit D's transaction number is GM's Claim ID (it equals
        # Warranty Claim.claim_id for every line that still exists in the
        # current invoice), so publish it as transaction_id. The adapter maps
        # transaction_id to source_item_id, which is what ClaimGuard shows as
        # the Claim ID; without it a REMOVED line falls back to printing the
        # internal claim_pk. Battery lines are keyed by VIN + job card date and
        # carry no claim id in the exhibit, so they stay null.
        (
            _typed_null(pl.Utf8, "transaction_id")
            if date_col is not None
            else pl.col("_key_value").cast(pl.Utf8).alias("transaction_id")
        ),
        pl.lit("BOLT_ACTION").alias("project"),
        # Explicit Adapter-facing classification. This is the Item's business
        # population within the Settlement, not an amount component such as
        # E101A's QDAP/LOGISTICS/CRATE/PACK categories.
        pl.lit(source_item_category).alias("source_item_category"),
        pl.col("invoice_id"),
        pl.lit(BOLT_ACTION_BASELINE_VERSION).cast(pl.Int64).alias("baseline_version"),
        pl.col("latest_version").cast(pl.Int64).alias("latest_version"),
        pl.col("revision_status").alias("bill_status"),
        _typed_null(pl.Date, "bill_approval_date"),
        (
            pl.lit(f"BOLT Action {claim_category} v1 to v")
            + pl.col("latest_version").cast(pl.Utf8)
            + pl.lit(" comparison: ")
            + pl.col("revision_status")
        ).alias("adjustment_reason"),
        pl.col("baseline_amount").alias("total_cost_usd"),
        pl.col("baseline_amount").alias("owt_claim_total"),
        pl.col("latest_amount").alias("owt_adjusted_claim_total"),
        pl.col("latest_amount").alias("shareable_amount"),
        _typed_null(pl.Float64, "supplier_allocation_50pct"),
        pl.col("gross_reduction").alias("reduction_after_tf"),
        pl.lit("FULL_AMOUNT_NO_TF").alias("allocation_method"),
        pl.col("baseline_amount").alias("baseline_claim_amount"),
        pl.lit(0.0).alias("baseline_logistics"),
        pl.lit(0.0).alias("baseline_crate"),
        pl.lit(0.0).alias("baseline_pack"),
        pl.col("latest_amount").alias("latest_claim_amount"),
        pl.lit(0.0).alias("latest_logistics"),
        pl.lit(0.0).alias("latest_crate"),
        pl.lit(0.0).alias("latest_pack"),
        pl.col("gross_reduction").alias("claim_amount_reduction"),
        pl.lit(0.0).alias("logistics_reduction"),
        pl.lit(0.0).alias("crate_cost_reduction"),
        pl.lit(0.0).alias("pack_cost_reduction"),
        pl.lit("KEY_MATCH").alias("match_method"),
    )

    matched = result.filter(pl.col("_latest_present") & ~pl.col("_is_added")).height
    removed = result.filter(pl.col("revision_status") == "REMOVED").height
    reduced = result.filter(pl.col("revision_status") == "REDUCED").height
    added = result.filter(pl.col("revision_status") == "ADDED").height
    logger.info(
        "BOLT Action %s v1->latest outcome: rows=%s matched=%s removed=%s reduced=%s added=%s gross_reduction=%s",
        claim_category,
        result.height,
        matched,
        removed,
        reduced,
        added,
        result["gross_reduction"].sum(),
    )
    return result


def _build_bolt_action_revision_settlement(
    battery_history: pl.DataFrame, dealer_history: pl.DataFrame
) -> pl.DataFrame:
    battery = _build_bolt_action_category_settlement(
        battery_history,
        amount_col="total_costs",
        key_col="vin",
        date_col="job_card_date",
        claim_category="Action-Battery",
        source_item_category="BATTERY",
    )
    dealer = _build_bolt_action_category_settlement(
        dealer_history,
        amount_col="totalcost",
        key_col="src_txn_id",
        date_col=None,
        claim_category="Action-Dealer",
        source_item_category="DEALER",
    )
    frames = [frame for frame in (battery, dealer) if frame.height > 0]
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


@transform.using(
    output_dataset=Output(OUTPUT_RID),
    bolt_invoice=Input("ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"),
    vitm_invoice=Input("ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"),
    e101a_invoice_history=Input("ri.foundry.main.dataset.7ccf7fd6-dacf-43e5-9971-ecdac0996a7e"),
    bolt_action_battery_history=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/GM/1) Bolt/Rebilling History/Bolt Action Battery Invoice History"
    ),
    bolt_action_dealer_history=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/GM/1) Bolt/Rebilling History/Bolt Action Dealer Invoice History"
    ),
    bolt_dispute_credit=Input("ri.foundry.main.dataset.b824efac-5f5a-4b46-a4ed-9de79222a8f7"),
    bolt_general_rebilling=Input("ri.foundry.main.dataset.5e33b346-d9bb-418b-8b92-2fdb038d5b71"),
)
def compute(
    output_dataset: LightweightOutput,
    bolt_invoice: LightweightInput,
    vitm_invoice: LightweightInput,
    e101a_invoice_history: LightweightInput,
    bolt_action_battery_history: LightweightInput,
    bolt_action_dealer_history: LightweightInput,
    bolt_dispute_credit: LightweightInput,
    bolt_general_rebilling: LightweightInput,
) -> None:
    # BOLT General 에만 적용한다 (VITM 은 두 내역 모두 없음).
    # 순서 주의: 이의제기 크레딧이 더 구체적인 결과이므로 먼저 표시하고,
    # 재청구는 아직 판정되지 않은 행에만 적용한다.
    bolt = _apply_bolt_general_rebilling(
        _apply_dispute_credit(
            _prepare_regular_settlement(bolt_invoice, "BOLT"),
            bolt_dispute_credit.polars(),
        ),
        bolt_general_rebilling.polars(),
    )
    vitm = _prepare_regular_settlement(vitm_invoice, "VITM")
    e101a = _build_e101a_revision_settlement(e101a_invoice_history.polars())
    bolt_action = _build_bolt_action_revision_settlement(
        bolt_action_battery_history.polars(), bolt_action_dealer_history.polars()
    )

    frames = [bolt, vitm]
    if e101a.width > 0:
        frames.append(e101a)
    if bolt_action.width > 0:
        frames.append(bolt_action)
    combined = pl.concat(frames, how="diagonal_relaxed")

    for column in NUMERIC_COLS:
        if column in combined.columns:
            combined = combined.with_columns(
                pl.col(column).cast(pl.Float64, strict=False).alias(column)
            )

    combined = combined.unique(subset=["claim_pk"], keep="first")

    final_cols = [
        "claim_pk",
        "transaction_id",
        # Carried so ClaimGuard can identify an outcome whose Warranty Claim no
        # longer exists (REMOVED lines) or does not exist yet (ADDED lines).
        "vin",
        "project",
        "source_item_category",
        "invoice_id",
        "bill_status",
        "bill_approval_date",
        "adjustment_reason",
        "total_cost_usd",
        "owt_claim_total",
        "adjustment",
        "owt_adjusted_claim_total",
        "technical_factor_pct",
        "shareable_amount",
        "supplier_allocation_50pct",
        "allocation_method",
        "baseline_version",
        "latest_version",
        "revision_status",
        "baseline_amount",
        "baseline_claim_amount",
        "baseline_logistics",
        "baseline_crate",
        "baseline_pack",
        "latest_amount",
        "latest_claim_amount",
        "latest_logistics",
        "latest_crate",
        "latest_pack",
        "gross_reduction",
        "reduction_after_tf",
        "claim_amount_reduction",
        "logistics_reduction",
        "crate_cost_reduction",
        "pack_cost_reduction",
        "baseline_source_file",
        "latest_source_file",
        "match_method",
        # BOLT General 이의제기 크레딧 수령 결과 (match_method='DISPUTE_CREDIT_UPLOAD').
        "credit_duplicate_type",
        "credit_action_period",
        "credit_vs_allocation_diff",
    ]
    combined = combined.select([column for column in final_cols if column in combined.columns])
    combined = combined.sort("project", "transaction_id")
    output_dataset.write_table(combined)
