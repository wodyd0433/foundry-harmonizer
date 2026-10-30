"""VW Field Action (FA) 공통 상수 — FS(vw/_constants.py) 재사용 + category="Action".

[FS 대비 차이점]
- ``CLAIM_CATEGORY = "Action"`` → 모든 PK 에 ``-Action`` suffix (Option X: FS/FG 와 별도
  repair event). PK 빌더는 FS 함수에 ``category="Action"`` 을 넘겨 재사용.
- 협의 TF 도 category="Action" 으로 마스터 조회 (FS 는 "Specific"). Negotiated TF 마스터에
  ``category='Action'`` 요율행 추가 필요.
- invoice: ``invoice_id`` 는 실제 Belastungsnummer만 보존(없으면 null), invoice는 full
  ``invoice_group_key``로 묶는다. ``ID-<normalized-id>``는 기존 actual-ID PK 형식
  ``{customer_id}-<normalized-id>-Action``을 유지하고, missing-ID 그룹은
  ``{customer_id}-FILE-<sha256>-Action``을 쓴다. 날짜는 PK에서 제외한다.
- 헤더 집계 키 = ``claim_key``(Antragsnummer) — FS 대리점 분기 그대로 (KTSL = dealership).
"""

from datetime import date

import polars as pl

from myproject.datasets.vw import _constants as FS

# ── 분류 ──────────────────────────────────────────────────────────────────────
CLAIM_CATEGORY = "Action"

# ── invoice_date (placeholder, 단일 정의) ─────────────────────────────────────
# FA invoice_date 는 본래 외부 CS(이메일 발송 시각) 값이라 후행·가변이다. 아직 외부
# Send Log 연동 전이라, downstream(병합 Warranty Claim → 검증 vw_history_duplicate 등)
# 이 invoice_date 를 정상적으로 쓸 수 있도록 여기 상수 한 곳에서 임시 고정한다.
# 이 값은 create_warranty_table(WC.invoice_date) 와 create_repair_event_table
# (latest_invoice_date) 가 참조하고, create_invoice_table 은 WC.invoice_date 를
# 승계하므로 자동 전파된다. 외부 Send Log 연동 시 이 상수 대신 실제 값으로 교체.
INVOICE_DATE = date(2026, 8, 4)

# ── FS 와 동일한 상수 재노출 ──────────────────────────────────────────────────
DEFAULT_CURRENCY = FS.DEFAULT_CURRENCY
DEFAULT_EXCHANGE_RATE_TO_USD = FS.DEFAULT_EXCHANGE_RATE_TO_USD
DEFAULT_MILEAGE_TYPE = FS.DEFAULT_MILEAGE_TYPE
COMPONENT = FS.COMPONENT
LABOR_CODE = FS.LABOR_CODE
EXTRA_CODE = FS.EXTRA_CODE
NON_LGES_PROJECT = FS.NON_LGES_PROJECT
UNMATCHED_PROJECT = FS.UNMATCHED_PROJECT

# ── 데이터셋 RID ──────────────────────────────────────────────────────────────
# 데이터셋 RID 는 팀 규칙에 따라 각 transform 데코레이터의 Input()/Output() 에 리터럴로 직접 적는다.
# Vehicle 은 별도 FA 데이터셋을 만들지 않고 vw/create_vehicle_table 의 VW 그룹 VIN
# 통합(keep-first dedup)에 FA Harmonized(VW_FA_Harmonized)를 소스로 추가한다(Vehicle
# PK=VIN, 카테고리 무관; merge_vehicle 은 dedup 하지 않으므로 상류에서 통합).

# ── category-agnostic 헬퍼는 FS 그대로 재사용 ────────────────────────────────
customer_id_expr = FS.customer_id_expr
clean_project_expr = FS.clean_project_expr
add_pk_columns = FS.add_pk_columns
apply_project_mapping = FS.apply_project_mapping
add_demounted_mounted_pjt = FS.add_demounted_mounted_pjt
# 협의 TF 조회 헬퍼 (category 인자로 "Action" 을 넘겨 재사용; create_warranty/repair_event 용)
warranty_year_bucket_expr = FS.warranty_year_bucket_expr
resolve_negotiated_tf = FS.resolve_negotiated_tf


# ── PK 빌더 (category="Action") ──────────────────────────────────────────────
def repair_event_pk_expr(customer_id_col: str = "customer_id") -> pl.Expr:
    """FA repair_event_pk = '{customer_id}-{vin}-{repair_date}-Action'."""
    return FS.repair_event_pk_expr(customer_id_col, category=CLAIM_CATEGORY)


def claim_pk_expr(customer_id_col: str = "customer_id") -> pl.Expr:
    """FA claim_pk (대리점=claim_key 집계, 본사=행): '...-{claim_key|_row_seq}-Action'.

    KTSL_93SJ 는 is_dealership=True → claim_key(Antragsnummer) 단위 집계.
    """
    return FS.claim_pk_expr(customer_id_col, category=CLAIM_CATEGORY)


def line_seq_pk_expr(customer_id_col: str = "customer_id") -> pl.Expr:
    """FA 라인 고유 PK = '{customer_id}-{vin}-{repair_date}-{_row_seq}-Action'."""
    return FS.line_seq_pk_expr(customer_id_col, category=CLAIM_CATEGORY)


def invoice_pk_expr(
    customer_id_col: str = "customer_id", group_key_col: str = "invoice_group_key"
) -> pl.Expr:
    """Return the compatible actual-ID PK or the opaque FILE-hash PK.

    Grouping still uses the complete ``invoice_group_key``. Only the PK rendering removes
    the contract's ``ID-`` discriminator so existing actual-ID invoices are not rekeyed.
    ``FILE-`` is retained and is validated upstream as a SHA-256 value, preventing a raw
    or path-like source identity from leaking into an ontology key.
    """
    group_key = pl.col(group_key_col)
    pk_identity = pl.when(group_key.str.starts_with("ID-")).then(
        group_key.str.slice(3)
    ).otherwise(group_key)
    return pl.concat_str(
        [
            pl.col(customer_id_col),
            pl.lit("-"),
            pk_identity,
            pl.lit("-" + CLAIM_CATEGORY),
        ]
    )


def add_negotiated_effective_tf(
    line_frame: pl.LazyFrame,
    master: pl.LazyFrame,
    *,
    brand_col: str = "brand",
    project_col: str = "project",
    tf_decimal_col: str = "_tf_decimal",
    out_col: str = "_effective_tf",
) -> pl.LazyFrame:
    """FS add_negotiated_effective_tf 와 동일하되 category="Action" 으로 마스터 조회.

    ``_effective_tf = coalesce(negotiated_tf(brand, project, 'Action', bucket), tf_decimal)``
    (1-2년 0.6 / 3-4년 0.215 / 5년+·미상 raw). 선결: brand/project/duration_in_days/
    warranty_start_date/repair_date/tf_decimal_col 컬럼.
    """
    enriched = line_frame.with_columns(
        FS.warranty_year_bucket_expr(
            "duration_in_days", "warranty_start_date", "repair_date"
        ).alias("_wty_bucket"),
        pl.lit(CLAIM_CATEGORY).alias("_claim_category"),
        pl.col(brand_col).fill_null("VW").alias("_brand_key"),
    )
    resolved = FS.resolve_negotiated_tf(
        enriched,
        master,
        brand_col="_brand_key",
        project_col=project_col,
        category_col="_claim_category",
        bucket_col="_wty_bucket",
        out_col="_negotiated_tf",
    )
    return resolved.with_columns(
        pl.coalesce(pl.col("_negotiated_tf"), pl.col(tf_decimal_col)).alias(out_col)
    )
