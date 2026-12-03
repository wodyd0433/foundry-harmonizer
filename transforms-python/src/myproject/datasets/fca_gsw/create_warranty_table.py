"""
FCA GSW Warranty Claim — Harmonizer Stage 6
============================================
Creates WarrantyClaim schema from GSW_Invoice_Harmonizer_Ready
and FCA GSW item tables (Labor / Part / Extra).

Input  : GSW_Invoice_Harmonizer_Ready  (ri.foundry.main.dataset.15a48b44-...)
         FCA GSW Claim Labor Item       (ri.foundry.main.dataset.b37c44e9-...)
         FCA GSW Claim Part Item        (ri.foundry.main.dataset.f1d7ca2a-...)
         FCA GSW Claim Extra Item       (ri.foundry.main.dataset.761943cd-...)
Output : FCA GSW Warranty Claim         (ri.foundry.main.dataset.f8e3d108-...)

Key differences from FCA DT/RU Warranty Claim:
  - DT/RU: VIN Details + LOP Expense → base claims; item tables → costs
  - GSW:   GSW Harmonizer Ready → base claims; item tables → costs (동일 패턴)
  - currency_code: "EUR" (DT/RU: "USD") — mode from item tables
  - mileage: km (DT/RU: miles from odometer)
  - received_date: null (GSW 인보이스에 없음)
  - serial_number: pack_id (DT/RU: battery_serial_number from VSR join)
  - dtc / voc: Stage 5 VSR 매칭 완료 (DT/RU: VSR join 필요)

Confirmed mapping (2026-04-07):
  (1)  claim_pk             = harmonizer_claim_pk  (Stage 5 생성, PK)
  (2)  claim_id             = incident_number      (non-unique 허용)
  (3)  vin                  = harmonizer_vin       (COALESCE vin/chassis)
  (4)  customer_id          = customer_id          ("FCA")
  (5)  repair_event_pk      = assign_repair_event_groups(customer_id=Customer.FCA, 7일, 50km)
  (6)  mileage              = km                   (Int64, 인보이스 기준)
  (7)  mileage_type         = harmonizer_mileage_type ("km")
  (8)  repair_date          = repair_date
  (9)  occurrence_date      = occurrence_date      (null 허용)
  (10) received_date        = null 고정            (GSW에 없음)
  (11) country              = harmonizer_market    (Finland typo 수정 포함)
  (12) market               = market_code
  (13) invoice_id           = 1) path 파일명에서 월/월 범위 파싱
                              2) 실패 시 파일 내 최신 accounting_date 년-월
                              3) 실패 시 메일 수신일(source_email_date) - 1개월
  (14) invoice_date         = harmonizer_invoice_date (월초 기준일, 100% non-null)
  (15) project              = project              ("GSW")
  (16) labor_cost           = SUM(labor_cost)      from FCA GSW Claim Labor Item
  (17) part_cost            = SUM(part_cost)       from FCA GSW Claim Part Item
  (18) extra_cost           = SUM(extra_cost)      from FCA GSW Claim Extra Item
  (19) total_cost           = labor + part + extra (null→0 처리)
  (20) currency_code        = mode(currency_code)  from Labor+Part+Extra concat
  (21) exchange_rate_to_usd = mean(exchange_rate)  from Labor+Part+Extra concat
  (22) labor_cost_usd       = SUM(labor_cost_usd)  from FCA GSW Claim Labor Item
  (23) part_cost_usd        = SUM(part_cost_usd)   from FCA GSW Claim Part Item
  (24) extra_cost_usd       = SUM(extra_cost_usd)  from FCA GSW Claim Extra Item
  (25) total_cost_usd       = labor_usd + part_usd + extra_usd (null→0 처리)
  (26) serial_number        = pack_id              (LG 내부 Pack ID)
  (27) dtc                  = dtc                  (List[String], Stage 5 VSR)
  (28) voc                  = voc                  (Stage 5 VSR)
  (29) city                 = city_pamir           (PAMIR 시스템 도시 정보)
  (30) state                = null 고정            (GSW는 유럽 인보이스, 미국 주 코드 없음)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...common.technical_factor import (
    LINE_TF_MAX,
    LINE_TF_MIN,
    item_tf_bounds,
    uniform_or_effective_tf_expr,
)
from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..fca.utils import assign_repair_event_groups
from ..shared import MILEAGE_TYPE_MAP, repair_shop_id_expr, repair_shop_pk_expr


# ---------------------------------------------------------------------------
# I/O (RID only — path 사용 금지)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPAIR_EVENT_DATE_TOLERANCE_DAYS = 7
REPAIR_EVENT_MILEAGE_TOLERANCE = 80  # km 단위 (DT/RU 50 miles ≈ 80 km)
# "_<Month> <YYYY>" 또는 "_<Month>-<Month> <YYYY>" 뒤에 숫자가 아닌 문자(또는 끝)가 오면 매칭.
# 예: "_May 2026_SV.xlsx", "_October 2026_SV(v.2).xlsx", "_November 2026 - SV.xlsx"
INVOICE_ID_PATTERN = r"_([A-Za-z]+(?:[-_][A-Za-z]+)* \d{4})(?:\D|$)"
INVOICE_ID_DATE_FORMAT = "%B %Y"  # "November 2026"
EMAIL_DATE_LENGTH = 10  # ISO "YYYY-MM-DD"
EMAIL_TO_INVOICE_MONTH_OFFSET = "-1mo"  # 인보이스는 해당 월 마감 후 다음 달 메일로 수신


def _invoice_id_expr(
    path_column: str = "path",
    accounting_date_column: str = "accounting_date",
    email_date_column: str = "source_email_date",
) -> pl.Expr:
    """파일(path) 단위로 invoice_id("<Month> <YYYY>")를 정한다.

    1순위: 파일명에서 추출
    2순위: 같은 파일 내 가장 최신 accounting_date의 년-월
    3순위: 메일 수신일 - 1개월의 년-월
    """
    from_filename = pl.col(path_column).cast(pl.Utf8).str.extract(INVOICE_ID_PATTERN, 1)
    from_accounting_date = (
        pl.col(accounting_date_column)
        .cast(pl.Date, strict=False)
        .max()
        .over(path_column)
        .dt.strftime(INVOICE_ID_DATE_FORMAT)
    )
    from_email_date = (
        pl.col(email_date_column)
        .cast(pl.Utf8)
        .str.slice(0, EMAIL_DATE_LENGTH)
        .str.to_date("%Y-%m-%d", strict=False)
        .dt.offset_by(EMAIL_TO_INVOICE_MONTH_OFFSET)
        .max()
        .over(path_column)
        .dt.strftime(INVOICE_ID_DATE_FORMAT)
    )
    return pl.coalesce(from_filename, from_accounting_date, from_email_date)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f8e3d108-d407-4ca3-8fc5-74807d552c04",
        checks=WarrantyClaim.checks(),
    ),
    gsw_ready=Input("ri.foundry.main.dataset.15a48b44-7b01-4f2e-82c4-ba93b7bbdff7"),
    labor_items=Input("ri.foundry.main.dataset.b37c44e9-67a7-40a2-81e9-06f83613b118"),
    part_items=Input("ri.foundry.main.dataset.f1d7ca2a-07f3-437e-a4c6-21fa3507721f"),
    extra_items=Input("ri.foundry.main.dataset.761943cd-ff81-460d-bbad-42e9aaac244b"),
)
def compute(
    output_dataset: LightweightOutput,
    gsw_ready: LightweightInput,
    labor_items: LightweightInput,
    part_items: LightweightInput,
    extra_items: LightweightInput,
):
    df = gsw_ready.polars()
    labor_df = labor_items.polars()
    part_df = part_items.polars()
    extra_df = extra_items.polars()

    # -----------------------------------------------------------
    # 1. Base claims from GSW Harmonizer Ready
    #    비용 열 제외 — 아래 item 테이블에서 집계
    # -----------------------------------------------------------
    result = df.select(
        # (1) claim_pk: Stage 5에서 사전 생성된 PK
        pl.col("harmonizer_claim_pk").alias(WarrantyClaim.claim_pk),
        # (2) claim_id: harmonizer_claim_id (incident_number zero-padded to 6 digits)
        #     - incident_number is mixed format in source Excel (number vs text)
        #     - harmonizer_claim_id = lpad(incident_number, 6, "0") from Stage 5
        #     - "30475" → "030475", "1893" → "001893" (non-unique 허용)
        pl.col("harmonizer_claim_id").alias(WarrantyClaim.claim_id),
        # (3) vin: COALESCE(vin, chassis) — Stage 5 처리 완료
        pl.col("harmonizer_vin").alias(WarrantyClaim.vin),
        # (4) customer_id: "FCA" — Stage 5 설정
        pl.col("customer_id").alias(WarrantyClaim.customer_id),
        # (6) mileage: km (인보이스 기준, Int64)
        pl.col("km").alias(WarrantyClaim.mileage),
        # (7) mileage_type: "km" — Stage 5 설정, NO_VIN null 처리 완료
        pl.col("harmonizer_mileage_type").alias(WarrantyClaim.mileage_type),
        # (8) repair_date: 실제 수리 완료일
        pl.col("repair_date").alias(WarrantyClaim.repair_date),
        # (9) occurrence_date: 접수 등록일 (repair_date 이후 허용, null 허용)
        pl.col("occurrence_date").alias(WarrantyClaim.occurrence_date),
        # (10) received_date: null 고정 — GSW 인보이스에 없음
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
        # (11-12) standardized country fields propagated by Stage 5
        pl.col("country_name").alias(WarrantyClaim.country_name),
        pl.col("Country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
        # (13) market: 숫자형 시장 코드
        pl.col("market_code").alias(WarrantyClaim.market),
        # (13) invoice_id: 파일명 → 최신 accounting_date 년-월 → 메일일-1개월 순으로 결정
        #      e.g. "LG ES _Batteries HV_May 2026_SV.xlsx" → "May 2026"
        _invoice_id_expr().alias(WarrantyClaim.invoice_id),
        # (14) invoice_date: 전처리에서 월초로 정규화한 기준일
        #      - harmonizer_invoice_date: accounting_date와 같은 연월의 1일
        pl.col("harmonizer_invoice_date").alias(WarrantyClaim.invoice_date),
        # (15) project: "GSW" — Stage 5 설정
        pl.col("project").alias(WarrantyClaim.project),
        # (26) serial_number: pack_id (LG 내부 Pack ID)
        #       WarrantyClaim.SCHEMA expects List[String] — wrap single pack_id in list
        #       (DT/RU pattern: str.split(",") with strip_chars)
        pl.when(pl.col("pack_id").is_not_null())
        .then(pl.col("pack_id").str.split(",").list.eval(pl.element().str.strip_chars()))
        .otherwise(pl.lit(None).cast(pl.List(pl.Utf8)))
        .alias(WarrantyClaim.serial_number),
        # (27) dtc: List[String] — Stage 5 VSR 매칭 완료
        pl.col("dtc").alias(WarrantyClaim.dtc),
        # (27a) voc_code: GSW 원본에 VOC 코드 없음 → null
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        # (28) voc: Stage 5 VSR 매칭 완료
        pl.col("voc").alias(WarrantyClaim.voc),
        # (29) city: PAMIR 시스템 도시 정보
        pl.col("city_pamir").alias(WarrantyClaim.city),
        # (30) state: null 고정 — GSW는 유럽 인보이스, 미국 주 코드 없음
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        # (30a) repair_shop_id: dealer_id_number (GSW 인보이스 100% 보유, 464개 코드).
        #       정비소명은 repair_workshop 컬럼에 있으나 Warranty Claim 스키마에는
        #       코드만 싣고 이름/좌표는 Repair Shop 마스터에서 조회한다.
        repair_shop_id_expr("dealer_id_number").alias(WarrantyClaim.repair_shop_id),
        # (31) invoice_filename: 원본 Excel 파일명
        pl.col("path").alias(WarrantyClaim.invoice_filename),
    )

    # -----------------------------------------------------------
    # 2. repair_event_pk: fuzzy session grouping by VIN
    #    동일 VIN의 클레임을 날짜/마일리지 허용치 내에서 그룹핑
    #    FCA DT/RU와 동일 함수 사용 (fca.utils 공유)
    # -----------------------------------------------------------
    result = assign_repair_event_groups(
        result,
        customer_id=Customer.FCA,
        date_tolerance_days=REPAIR_EVENT_DATE_TOLERANCE_DAYS,
        mileage_tolerance=REPAIR_EVENT_MILEAGE_TOLERANCE,
    )

    # -----------------------------------------------------------
    # 3. 비용 집계: item 테이블에서 claim_pk 기준 SUM
    #    FCA DT/RU 동일 패턴
    # -----------------------------------------------------------
    labor_costs = labor_df.group_by(WarrantyClaim.claim_pk).agg(
        pl.col("labor_cost").sum().alias(WarrantyClaim.labor_cost),
        pl.col("labor_cost_usd").sum().alias(WarrantyClaim.labor_cost_usd),
        pl.col("labor_cost_tf").sum().alias(WarrantyClaim.labor_cost_tf),
        pl.col("labor_cost_usd_tf").sum().alias(WarrantyClaim.labor_cost_usd_tf),
    )

    part_costs = part_df.group_by(WarrantyClaim.claim_pk).agg(
        pl.col("part_cost").sum().alias(WarrantyClaim.part_cost),
        pl.col("part_cost_usd").sum().alias(WarrantyClaim.part_cost_usd),
        pl.col("part_cost_tf").sum().alias(WarrantyClaim.part_cost_tf),
        pl.col("part_cost_usd_tf").sum().alias(WarrantyClaim.part_cost_usd_tf),
    )

    extra_costs = extra_df.group_by(WarrantyClaim.claim_pk).agg(
        pl.col("extra_cost").sum().alias(WarrantyClaim.extra_cost),
        pl.col("extra_cost_usd").sum().alias(WarrantyClaim.extra_cost_usd),
        pl.col("extra_cost_tf").sum().alias(WarrantyClaim.extra_cost_tf),
        pl.col("extra_cost_usd_tf").sum().alias(WarrantyClaim.extra_cost_usd_tf),
    )

    # -----------------------------------------------------------
    # 4. 통화 정보: 3개 item 테이블 concat → claim_pk 기준 집계
    #    currency_code: mode (최빈값), exchange_rate: mean
    #    FCA DT/RU 동일 패턴
    # -----------------------------------------------------------
    currency_by_claim = (
        pl.concat(
            [
                labor_df.select(WarrantyClaim.claim_pk, "currency_code", "exchange_rate_to_usd"),
                part_df.select(WarrantyClaim.claim_pk, "currency_code", "exchange_rate_to_usd"),
                extra_df.select(WarrantyClaim.claim_pk, "currency_code", "exchange_rate_to_usd"),
            ]
        )
        .filter(pl.col("currency_code").is_not_null())
        .group_by(WarrantyClaim.claim_pk)
        .agg(
            pl.col("currency_code").mode().first().alias(WarrantyClaim.currency_code),
            pl.col("exchange_rate_to_usd").mean().alias(WarrantyClaim.exchange_rate_to_usd),
        )
    )

    # -----------------------------------------------------------
    # 5. 비용 + 통화 정보를 base claims에 JOIN
    # -----------------------------------------------------------
    result = (
        result.join(labor_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(part_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(extra_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(currency_by_claim, on=WarrantyClaim.claim_pk, how="left")
        .join(
            item_tf_bounds([labor_df, part_df, extra_df]),
            on=WarrantyClaim.claim_pk,
            how="left",
        )
    )

    # -----------------------------------------------------------
    # 6. null → 0 처리 후 total 합산
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.col(WarrantyClaim.labor_cost).fill_null(0.0),
        pl.col(WarrantyClaim.part_cost).fill_null(0.0),
        pl.col(WarrantyClaim.extra_cost).fill_null(0.0),
        pl.col(WarrantyClaim.labor_cost_usd).fill_null(0.0),
        pl.col(WarrantyClaim.part_cost_usd).fill_null(0.0),
        pl.col(WarrantyClaim.extra_cost_usd).fill_null(0.0),
        pl.col(WarrantyClaim.labor_cost_tf).fill_null(0.0),
        pl.col(WarrantyClaim.part_cost_tf).fill_null(0.0),
        pl.col(WarrantyClaim.extra_cost_tf).fill_null(0.0),
        pl.col(WarrantyClaim.labor_cost_usd_tf).fill_null(0.0),
        pl.col(WarrantyClaim.part_cost_usd_tf).fill_null(0.0),
        pl.col(WarrantyClaim.extra_cost_usd_tf).fill_null(0.0),
    ).with_columns(
        (pl.col(WarrantyClaim.labor_cost) + pl.col(WarrantyClaim.part_cost) + pl.col(WarrantyClaim.extra_cost)).alias(
            WarrantyClaim.total_cost
        ),
        (
            pl.col(WarrantyClaim.labor_cost_usd)
            + pl.col(WarrantyClaim.part_cost_usd)
            + pl.col(WarrantyClaim.extra_cost_usd)
        ).alias(WarrantyClaim.total_cost_usd),
        (
            pl.col(WarrantyClaim.labor_cost_tf)
            + pl.col(WarrantyClaim.part_cost_tf)
            + pl.col(WarrantyClaim.extra_cost_tf)
        ).alias(WarrantyClaim.total_cost_tf),
        (
            pl.col(WarrantyClaim.labor_cost_usd_tf)
            + pl.col(WarrantyClaim.part_cost_usd_tf)
            + pl.col(WarrantyClaim.extra_cost_usd_tf)
        ).alias(WarrantyClaim.total_cost_usd_tf),
    )

    # -----------------------------------------------------------
    # 7. 최종 select — WarrantyClaim.SCHEMA 열 순서 준수
    # -----------------------------------------------------------
    result = result.select(
        pl.col(WarrantyClaim.claim_pk),
        pl.col(WarrantyClaim.claim_id),
        pl.col(WarrantyClaim.vin),
        pl.col(WarrantyClaim.customer_id),
        pl.lit("General").alias(WarrantyClaim.claim_category),
        pl.col(WarrantyClaim.repair_event_pk),
        pl.col(WarrantyClaim.mileage),
        pl.col(WarrantyClaim.mileage_type),
        pl.col(WarrantyClaim.repair_date),
        pl.col(WarrantyClaim.occurrence_date),
        pl.col(WarrantyClaim.received_date),
        pl.col(WarrantyClaim.country_name),
        pl.col(WarrantyClaim.country_ISO_alpha2),
        pl.col(WarrantyClaim.market),
        pl.col(WarrantyClaim.invoice_id),
        pl.col(WarrantyClaim.invoice_date),
        pl.col(WarrantyClaim.project),
        pl.col(WarrantyClaim.labor_cost),
        pl.col(WarrantyClaim.part_cost),
        pl.col(WarrantyClaim.extra_cost),
        pl.col(WarrantyClaim.total_cost),
        pl.col(WarrantyClaim.currency_code),
        pl.col(WarrantyClaim.exchange_rate_to_usd),
        pl.col(WarrantyClaim.labor_cost_usd),
        pl.col(WarrantyClaim.part_cost_usd),
        pl.col(WarrantyClaim.extra_cost_usd),
        pl.col(WarrantyClaim.total_cost_usd),
        # claim 단위 TF: 라인아이템 TF 가 단일값이면 그 값, 혼재 시 실효 TF
        uniform_or_effective_tf_expr(
            pl.col(LINE_TF_MIN),
            pl.col(LINE_TF_MAX),
            pl.col(WarrantyClaim.total_cost_tf),
            pl.col(WarrantyClaim.total_cost),
        ).alias(WarrantyClaim.technical_factor),
        pl.col(WarrantyClaim.labor_cost_tf),
        pl.col(WarrantyClaim.part_cost_tf),
        pl.col(WarrantyClaim.extra_cost_tf),
        pl.col(WarrantyClaim.total_cost_tf),
        pl.col(WarrantyClaim.labor_cost_usd_tf),
        pl.col(WarrantyClaim.part_cost_usd_tf),
        pl.col(WarrantyClaim.extra_cost_usd_tf),
        pl.col(WarrantyClaim.total_cost_usd_tf),
        pl.col(WarrantyClaim.serial_number),
        pl.col(WarrantyClaim.dtc),
        pl.col(WarrantyClaim.voc_code),
        pl.col(WarrantyClaim.voc),
        pl.col(WarrantyClaim.city),
        pl.col(WarrantyClaim.state),
        pl.col(WarrantyClaim.repair_shop_id),
        repair_shop_pk_expr(Customer.FCA).alias(WarrantyClaim.repair_shop_pk),
        pl.col(WarrantyClaim.invoice_filename),
    )

    result = result.with_columns(pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP))

    output_dataset.write_table(result)
