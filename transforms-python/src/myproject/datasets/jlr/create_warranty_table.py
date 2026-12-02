"""JLR Warranty Claim — Merge Quarterly + Sample Market claim cost summary.

v2 변경사항 (2026-06-15): repair_event_pk에 claim_category 포함
  - repair_event_pk: JLR-VIN-DATE → JLR-VIN-DATE-{category}
  - GM과 동일한 구조로 Repair Event category 분리 가능
  - QTR, SM, Pack 모두 적용
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...common.technical_factor import effective_tf_expr
from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..shared import MILEAGE_TYPE_MAP

# Quarterly extra cost columns
_QTR_EXTRA_COLS = [
    "Logistic",
    "Landing",
    "Handling",
    "Sundry",
    "Market_Specific_VAT",
    "Associate",
    "Mark_up",
]
# Sample Market extra cost columns
# 2026-10: "Sundry" 추가 — SM 인보이스는 포맷마다 Sundry(MRMASM241231, MRMASM260604) 또는
# Miscellaneous(MRMASM251203) 중 한쪽 컬럼만 값이 있어(동시에 값이 있는 행 0건 실측) 이중 집계 위험 없음.
# 기존에는 Sundry가 합산에서 빠져 SM1 2026이 협상 시트 Original Total보다 £1,413.55 적었음(2024 SM1은 £94.22).
_SM_EXTRA_COLS = ["Handling", "Miscellaneous", "Sundry"]

# 2026-11: vehicle_name의 "(X761)" 같은 프로젝트 코드를 쓰되, X761(F-Pace, 전체 11건/8개 인보이스)은
# CS가 X590과 합쳐서 운용하므로 X590으로 통합한다. 검증 룰이 customer_id="JLR" AND project="X590"만
# 구독하고 있어, 통합하지 않으면 X761 클레임은 검증 대상에서 빠진다(Q3 MQT OOW £667.35 차이의 원인).
_PROJECT_MERGE = {"X761": "X590"}


def _project_expr() -> pl.Expr:
    raw = pl.coalesce([pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1), pl.lit("X590")])
    expr = raw
    for src, dst in _PROJECT_MERGE.items():
        expr = pl.when(raw == src).then(pl.lit(dst)).otherwise(expr)
    return expr


# 2026-12-02 (사용자 결정): Rejected 클레임은 ClaimGuard/KPI 공식 계산(project="X590")에서 빼고 Excel 표에서만 보이게 한다.
# project를 "X590-REJECTED"로 분리하고, Excel에 필요한 일부 룰만 validation_configs/jlr.py에서 이 project에 구독한다.
# (과거 "X590-PENDING" 분리와 같은 방식. 되돌리려면 이 함수의 rejected 조건을 제거.)
_REJECTED_PROJECT = "X590-REJECTED"


def _project_expr_with_rejected(rejected: pl.Expr) -> pl.Expr:
    return pl.when(rejected).then(pl.lit(_REJECTED_PROJECT)).otherwise(_project_expr())


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.b6938b84-01bb-4e32-a575-94cae12f777e",
        checks=WarrantyClaim.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"),  # quarterly_enriched
    sm_enriched=Input("ri.foundry.main.dataset.d9721cdb-6a31-424b-9eb7-f691f7b5464c"),  # samplemarket_enriched
    pack_enriched=Input("ri.foundry.main.dataset.8a97528e-967b-4731-ae91-3b47c91fe8d7"),  # pack_enriched
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),  # 일별 환율 테이블 (GBP_USD, PSA/PAG 공유)
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
    pack_enriched: LightweightInput,
    exchange_rate: LightweightInput,
):
    # ── 환율 테이블 준비 (GBP → USD, 일별 asof join용) ─────────────────────
    # PSA/PAG와 동일한 환율 데이터셋 사용. 환율 미발견 시 1.30 fallback.
    fx_df = (
        exchange_rate.polars()
        .select([
            pl.col("date").alias("_fx_date"),
            pl.col("GBP_USD").alias("_fx_rate"),
        ])
        .filter(pl.col("_fx_rate").is_not_null())
        .sort("_fx_date")
    )

    # -----------------------------------------------------------
    # 1. Quarterly warranty claims
    # -----------------------------------------------------------
    qtr_extra_sum = sum(pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _QTR_EXTRA_COLS)

    qtr_lazy = qtr_enriched.polars(lazy=True)

    qtr_df = (
        qtr_lazy
        .with_columns(
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
            pl.col("Part_Cost").cast(pl.Float64, strict=False),
            pl.col("Total").cast(pl.Float64, strict=False),
            # 2026-09: technical_factor가 null이면(예: TF Rate Conditions 테이블이
            # 커버하지 않는 날짜 범위의 인보이스 — 실측: 2021~2023년 옛 인보이스를
            # 처음 넣었을 때 발생, tf_conditions 최초 effective_date가 2024-01-01만
            # 있었음) _tf도 null이 되고, 그 결과 labor/part/extra_cost_tf가 전부
            # null → group_by 집계 후 total_cost_tf가 조용히 £0으로 떨어져 ClaimGuard
            # 상에서 해당 인보이스 전체가 "비용 없음"으로 보이는 심각한 버그가 있었음.
            # TF를 몰라도 최소한 원가(100%, 무감액)는 항상 보이도록 폴백 처리 —
            # "모름=0원"보다 "모름=원가 그대로"가 훨씬 안전한 기본값(과소 대신 과다
            # 노출이 검증 관점에서 안전).
            (pl.col("technical_factor").fill_null(100.0) / 100.0).alias("_tf"),
            *[pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _QTR_EXTRA_COLS],
        )
        .with_columns(
            (pl.col("Labor_Cost") * pl.col("_tf")).alias("labor_cost_tf"),
            (pl.col("Part_Cost") * pl.col("_tf")).alias("part_cost_tf"),
            (qtr_extra_sum * pl.col("_tf")).alias("extra_cost_tf"),
        )
        .group_by(["Claim_ID", "claim_category"])  # Phase 4: Mixed Claim 분리
        .agg(
            pl.first("VIN"),
            pl.first("repair_date"),
            pl.first("occurrence_date"),
            pl.first("market"),
            pl.first("country_name"),
            pl.first("country_ISO_alpha2"),
            pl.first("invoice_date"),
            pl.first("vehicle_name"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False).fill_null(0.0).sum().alias("labor_cost"),
            pl.col("Part_Cost").sum().alias("part_cost"),
            (qtr_extra_sum).sum().alias("extra_cost"),
            pl.col("Total").cast(pl.Float64, strict=False).fill_null(0.0).sum().alias("total_cost"),
            pl.col("labor_cost_tf").sum(),
            pl.col("part_cost_tf").sum(),
            pl.col("extra_cost_tf").sum(),
            pl.first("serial_number"),
            pl.first("dtc"),
            pl.first("voc"),
            pl.first("path").alias("invoice_filename"),
            pl.first("inv_invoice_id"),  # ClaimGuard Invoice ID 필터용
            pl.first("inv_country"),     # 인보이스 Country (ISO 3자리, e.g. GBR/FRA/ITA) → country 1순위
        )
        .with_columns(
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False),
            pl.col("occurrence_date").str.to_date("%Y-%m-%d", strict=False),
            pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False),
            pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
            # country 우선순위: 1. 인보이스 Country (GBR/FRA/ITA 등) → 2. market 추출값 폴백
            pl.coalesce([
                pl.col("inv_country"),
                pl.col("market").str.replace(r"\s*\([A-Z]{2,3}\)\s*$", ""),
            ]).alias("country"),
            # v2: repair_event_pk에 claim_category 포함 → JLR-VIN-DATE-General / JLR-VIN-DATE-Action
            pl.when(pl.col("repair_date").is_not_null())
            .then(
                pl.concat_str(
                    [pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("repair_date").cast(pl.Utf8), pl.lit("-"), pl.col("claim_category")]
                )
            )
            .otherwise(None)
            .alias(WarrantyClaim.repair_event_pk),
            pl.when(pl.col("dtc").is_not_null() & (pl.col("dtc") != ""))
            .then(pl.col("dtc").str.split(", "))
            .otherwise(pl.lit(None))
            .alias("dtc_list"),
            # Convert serial_number to List(String)
            pl.when(pl.col("serial_number").is_not_null() & (pl.col("serial_number") != ""))
            .then(pl.col("serial_number").str.split(",").list.eval(pl.element().str.strip_chars()))
            .otherwise(pl.lit(None))
            .alias("serial_number_list"),
        )
        .select(
            pl.concat_str([pl.lit("JLR-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID"), pl.lit("-"), pl.col("claim_category")]).alias(
                WarrantyClaim.claim_pk
            ),  # Phase 4: claim_pk에 claim_category suffix 추가
            pl.col("Claim_ID").alias(WarrantyClaim.claim_id),
            pl.col("VIN").alias(WarrantyClaim.vin),
            pl.lit(Customer.JLR).alias(WarrantyClaim.customer_id),
            pl.col("claim_category").alias(WarrantyClaim.claim_category),
            pl.col(WarrantyClaim.repair_event_pk),
            pl.col("mileage").alias(WarrantyClaim.mileage),
            pl.col("mileage_type").alias(WarrantyClaim.mileage_type),
            pl.col("repair_date").alias(WarrantyClaim.repair_date),
            pl.col("occurrence_date").alias(WarrantyClaim.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
            pl.col("country_name").alias(WarrantyClaim.country_name),
            pl.col("country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
            pl.col("market").str.extract(r"\(([A-Z]{2,3})\)", 1).alias(WarrantyClaim.market),
            pl.col("inv_invoice_id").alias(WarrantyClaim.invoice_id),  # 수정: null 고정 → inv_invoice_id 사용 (MRMAQTR...)
            pl.col("invoice_date").alias(WarrantyClaim.invoice_date),
            _project_expr().alias(WarrantyClaim.project),  # X590 fallback (미등록 VIN 대비), X761은 X590으로 통합
            pl.col("labor_cost").alias(WarrantyClaim.labor_cost),
            pl.col("part_cost").alias(WarrantyClaim.part_cost),
            pl.col("extra_cost").alias(WarrantyClaim.extra_cost),
            pl.col("total_cost").alias(WarrantyClaim.total_cost),
            pl.lit("GBP").cast(pl.Utf8).alias(WarrantyClaim.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(WarrantyClaim.exchange_rate_to_usd),
            (pl.col("labor_cost") * 1.30).alias(WarrantyClaim.labor_cost_usd),
            (pl.col("part_cost") * 1.30).alias(WarrantyClaim.part_cost_usd),
            (pl.col("extra_cost") * 1.30).alias(WarrantyClaim.extra_cost_usd),
            (pl.col("total_cost") * 1.30).alias(WarrantyClaim.total_cost_usd),
            pl.col("labor_cost_tf").alias(WarrantyClaim.labor_cost_tf),
            pl.col("part_cost_tf").alias(WarrantyClaim.part_cost_tf),
            pl.col("extra_cost_tf").alias(WarrantyClaim.extra_cost_tf),
            # v3: fill_null(0.0) 추가 — labor/part/extra_cost_tf 중 하나라도 null이면
            # (Polars null 전파로) 합계 전체가 null이 되고, 이게 다시 인보이스 레벨
            # group_by 집계에서 0으로 뭉개져 실제 비용이 있는데도 인보이스 총액이
            # 조용히 £0으로 표시되는 버그가 있었음(MRMASM241231/MRMASM260604에서
            # 실측 확인 — Labor_Cost 소스 컬럼이 없는 파일에서 재현). 이미 total_cost
            # (non-TF)에 적용된 것과 동일한 null 방어 패턴을 total_cost_tf에도 적용.
            (pl.col("labor_cost_tf").fill_null(0.0) + pl.col("part_cost_tf").fill_null(0.0) + pl.col("extra_cost_tf").fill_null(0.0)).alias(
                WarrantyClaim.total_cost_tf
            ),
            (pl.col("labor_cost_tf") * 1.30).alias(WarrantyClaim.labor_cost_usd_tf),
            (pl.col("part_cost_tf") * 1.30).alias(WarrantyClaim.part_cost_usd_tf),
            (pl.col("extra_cost_tf") * 1.30).alias(WarrantyClaim.extra_cost_usd_tf),
            ((pl.col("labor_cost_tf").fill_null(0.0) + pl.col("part_cost_tf").fill_null(0.0) + pl.col("extra_cost_tf").fill_null(0.0)) * 1.30).alias(
                WarrantyClaim.total_cost_usd_tf
            ),
            pl.col("serial_number_list").alias(WarrantyClaim.serial_number),
            pl.col("dtc_list").alias(WarrantyClaim.dtc),
            pl.col("voc").alias(WarrantyClaim.voc),
            pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
            pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
            pl.col("invoice_filename").alias(WarrantyClaim.invoice_filename),

        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market warranty claims
    # -----------------------------------------------------------
    sm_extra_sum = sum(pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _SM_EXTRA_COLS)

    sm_df = (
        sm_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
            pl.col("Part_Cost").cast(pl.Float64, strict=False),
            pl.col("Total").cast(pl.Float64, strict=False),
            pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
            # 2026-09: QTR 섹션과 동일한 이유로 technical_factor null 폴백 적용
            # (TF Rate Conditions 범위 밖 날짜 → total_cost_tf가 조용히 £0으로 떨어지는
            # 버그 방지 — "모름=0원" 대신 "모름=원가 그대로"로 안전하게 폴백).
            (pl.col("technical_factor").fill_null(100.0) / 100.0).alias("_tf"),
            *[pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _SM_EXTRA_COLS],
        )
        .with_columns(
            sm_extra_sum.alias("extra_cost"),
            (pl.col("Labor_Cost") * pl.col("_tf")).alias("labor_cost_tf"),
            (pl.col("Part_Cost") * pl.col("_tf")).alias("part_cost_tf"),
            (sm_extra_sum * pl.col("_tf")).alias("extra_cost_tf"),
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
            pl.col("occurrence_date").str.to_date("%Y-%m-%d", strict=False).alias("occurrence_date"),
            # SM invoice_date: issue_table JOIN 실패(Claim_ID=null)로 null → inv_invoice_id 파싱
            # 예: MRMASM251203 → 마지막 6자리 "251203" → 2025-12-03
            pl.coalesce([
                pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False),
                pl.col("inv_invoice_id").str.slice(-6).str.to_date("%y%m%d", strict=False),
            ]).alias("invoice_date"),
            pl.col("market").str.replace(r"\s*\([A-Z]{2,3}\)\s*$", "").alias("country"),
            # v2: SM repair_event_pk에도 claim_category 포함
            pl.when(pl.col("repair_date").is_not_null())
            .then(
                pl.concat_str(
                    [pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("repair_date").cast(pl.Utf8), pl.lit("-"), pl.col("claim_category")]
                )
            )
            .otherwise(None)
            .alias(WarrantyClaim.repair_event_pk),
            pl.when(pl.col("dtc").is_not_null() & (pl.col("dtc") != ""))
            .then(pl.col("dtc").str.split(", "))
            .otherwise(pl.lit(None))
            .alias("dtc_list"),
            # Convert serial_number to List(String)
            pl.when(pl.col("serial_number").is_not_null() & (pl.col("serial_number") != ""))
            .then(pl.col("serial_number").str.split(",").list.eval(pl.element().str.strip_chars()))
            .otherwise(pl.lit(None))
            .alias("serial_number_list"),
        )
        .select(
            pl.concat_str([pl.lit("JLR-"), pl.col("VIN"), pl.lit("-"), pl.col("Wr_Label"), pl.lit("-"), pl.col("claim_category")]).alias(
                WarrantyClaim.claim_pk
            ),  # Phase 4: SM claim_pk에 claim_category suffix 추가
            pl.col("Wr_Label").alias(WarrantyClaim.claim_id),
            pl.col("VIN").alias(WarrantyClaim.vin),
            pl.lit(Customer.JLR).alias(WarrantyClaim.customer_id),
            pl.col("claim_category").alias(WarrantyClaim.claim_category),
            pl.col(WarrantyClaim.repair_event_pk),
            pl.col("mileage").alias(WarrantyClaim.mileage),
            pl.col("mileage_type").alias(WarrantyClaim.mileage_type),
            pl.col("repair_date").alias(WarrantyClaim.repair_date),
            pl.col("occurrence_date").alias(WarrantyClaim.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
            # 2026-09: SM은 원본에 별도 Country 컬럼이 없어 country_codes JOIN을
            # 적용할 수 없지만, market 필드 자체가 이미 "Name (XX)" 형식(예:
            # "United Kingdom (GB)")이라 위에서 괄호를 뗀 "country" 컬럼(국가명)이
            # 이미 계산되어 있었음에도 아래에서 계속 null로 버려지고 있었음
            # (2026-07-26 전체 고객사 country→country_name/country_ISO_alpha2
            # 스키마 마이그레이션 시 SM/Pack만 후속 lookup 미비로 임시 null 처리된 채
            # 방치된 기술 부채). country 컬럼을 country_name으로, market의 괄호 안
            # 코드를 country_ISO_alpha2로 연결.
            pl.col("country").alias(WarrantyClaim.country_name),
            pl.col("market").str.extract(r"\(([A-Z]{2,3})\)", 1).alias(WarrantyClaim.country_ISO_alpha2),
            pl.col("market").str.extract(r"\(([A-Z]{2,3})\)", 1).alias(WarrantyClaim.market),
            pl.col("inv_invoice_id").alias(WarrantyClaim.invoice_id),
            pl.col("invoice_date").alias(WarrantyClaim.invoice_date),
            # v4.0: SM도 X590으로 통합 (ClaimGuard 표시 통일)
            # SM 전용 룰 제외(part_cost_duplicate, extra_cost_duplicate)는 각 룰 코드에서 처리
            # 2026-12-02: 새 SM 인보이스(832)의 Final_Decision=Rejected는 project를 X590-REJECTED로 분리
            _project_expr_with_rejected(pl.col("Final_Decision") == "Rejected").alias(WarrantyClaim.project),
            pl.col("Labor_Cost").alias(WarrantyClaim.labor_cost),
            pl.col("Part_Cost").alias(WarrantyClaim.part_cost),
            pl.col("extra_cost").alias(WarrantyClaim.extra_cost),
            # SM H441(Action) 클레임은 Total 컬럼이 null → Labor+Part+Extra 합산으로 계산
            # SM General 클레임은 Total이 채워져 있으나 동일 공식으로 통일 (검증 완료)
            pl.coalesce([
                pl.col("Total").cast(pl.Float64, strict=False),
                pl.col("Labor_Cost").fill_null(0.0) + pl.col("Part_Cost").fill_null(0.0) + pl.col("extra_cost").fill_null(0.0),
            ]).alias(WarrantyClaim.total_cost),
            pl.lit("GBP").cast(pl.Utf8).alias(WarrantyClaim.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(WarrantyClaim.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * 1.30).alias(WarrantyClaim.labor_cost_usd),
            (pl.col("Part_Cost") * 1.30).alias(WarrantyClaim.part_cost_usd),
            (pl.col("extra_cost") * 1.30).alias(WarrantyClaim.extra_cost_usd),
            (pl.coalesce([
                pl.col("Total").cast(pl.Float64, strict=False),
                pl.col("Labor_Cost").fill_null(0.0) + pl.col("Part_Cost").fill_null(0.0) + pl.col("extra_cost").fill_null(0.0),
            ]) * 1.30).alias(WarrantyClaim.total_cost_usd),
            pl.col("labor_cost_tf").alias(WarrantyClaim.labor_cost_tf),
            pl.col("part_cost_tf").alias(WarrantyClaim.part_cost_tf),
            pl.col("extra_cost_tf").alias(WarrantyClaim.extra_cost_tf),
            # v3: fill_null(0.0) 추가 (QTR 섹션과 동일 사유 — 위 total_cost 필드에
            # 이미 적용된 null 방어 패턴을 total_cost_tf에도 동일 적용).
            (pl.col("labor_cost_tf").fill_null(0.0) + pl.col("part_cost_tf").fill_null(0.0) + pl.col("extra_cost_tf").fill_null(0.0)).alias(
                WarrantyClaim.total_cost_tf
            ),
            (pl.col("labor_cost_tf") * 1.30).alias(WarrantyClaim.labor_cost_usd_tf),
            (pl.col("part_cost_tf") * 1.30).alias(WarrantyClaim.part_cost_usd_tf),
            (pl.col("extra_cost_tf") * 1.30).alias(WarrantyClaim.extra_cost_usd_tf),
            ((pl.col("labor_cost_tf").fill_null(0.0) + pl.col("part_cost_tf").fill_null(0.0) + pl.col("extra_cost_tf").fill_null(0.0)) * 1.30).alias(
                WarrantyClaim.total_cost_usd_tf
            ),
            pl.col("serial_number_list").alias(WarrantyClaim.serial_number),
            pl.col("dtc_list").alias(WarrantyClaim.dtc),
            pl.col("voc").alias(WarrantyClaim.voc),
            pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
            pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
            pl.col("path").alias(WarrantyClaim.invoice_filename),

        )
    )

    # -----------------------------------------------------------
    # 3. Pack warranty claims (same extra cols as QTR)
    # -----------------------------------------------------------
    pack_extra_sum = sum(pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _QTR_EXTRA_COLS)

    pack_df = (
        pack_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
            pl.col("Part_Cost").cast(pl.Float64, strict=False),
            pl.col("Total").cast(pl.Float64, strict=False),
            # 2026-09: QTR/SM 섹션과 동일한 이유로 technical_factor null 폴백 적용
            # (Pack은 현재 로직상 technical_factor가 항상 50/100으로 채워져 null이
            # 발생하지 않지만, 향후 로직 변경에 대비한 방어적 일관성 적용).
            (pl.col("technical_factor").fill_null(100.0) / 100.0).alias("_tf"),
            *[pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _QTR_EXTRA_COLS],
        )
        .with_columns(
            (pl.col("Labor_Cost") * pl.col("_tf")).alias("labor_cost_tf"),
            (pl.col("Part_Cost") * pl.col("_tf")).alias("part_cost_tf"),
            (pack_extra_sum * pl.col("_tf")).alias("extra_cost_tf"),
        )
        .group_by(["Claim_ID", "claim_category"])  # Phase 4: Mixed Claim 분리
        .agg(
            pl.first("VIN"),
            pl.first("repair_date"),
            pl.first("occurrence_date"),
            pl.first("market"),
            pl.first("country_name"),
            pl.first("country_ISO_alpha2"),
            pl.first("invoice_date"),
            pl.first("vehicle_name"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False).fill_null(0.0).sum().alias("labor_cost"),
            pl.col("Part_Cost").sum().alias("part_cost"),
            (pack_extra_sum).sum().alias("extra_cost"),
            pl.col("Total").cast(pl.Float64, strict=False).fill_null(0.0).sum().alias("total_cost"),
            pl.col("labor_cost_tf").sum(),
            pl.col("part_cost_tf").sum(),
            pl.col("extra_cost_tf").sum(),
            pl.first("serial_number"),
            pl.first("dtc"),
            pl.first("voc"),
            pl.first("path").alias("invoice_filename"),
            pl.first("inv_invoice_id"),
            pl.first("inv_country"),
            # 2026-09: JLR 귀책 미확정 건(Cost_category 미분류/Rejected) 여부.
            # pack_enriched.py에서 status='Pending Liability'인 건에 False로 표시됨.
            pl.first("_liability_confirmed"),
            # 2026-12-02: Pack1(Claims 2026) 분류표의 Rejected → project X590-REJECTED 분리용
            pl.first("status"),
        )
        .with_columns(
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False),
            pl.col("occurrence_date").str.to_date("%Y-%m-%d", strict=False),
            pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False),
            pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
            pl.coalesce([
                pl.col("inv_country"),
                pl.col("market").str.replace(r"\s*\([A-Z]{2,3}\)\s*$", ""),
            ]).alias("country"),
            # v2: Pack repair_event_pk에도 claim_category 포함
            pl.when(pl.col("repair_date").is_not_null())
            .then(
                pl.concat_str(
                    [pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("repair_date").cast(pl.Utf8), pl.lit("-"), pl.col("claim_category")]
                )
            )
            .otherwise(None)
            .alias(WarrantyClaim.repair_event_pk),
            pl.when(pl.col("dtc").is_not_null() & (pl.col("dtc") != ""))
            .then(pl.col("dtc").str.split(", "))
            .otherwise(pl.lit(None))
            .alias("dtc_list"),
            pl.when(pl.col("serial_number").is_not_null() & (pl.col("serial_number") != ""))
            .then(pl.col("serial_number").str.split(",").list.eval(pl.element().str.strip_chars()))
            .otherwise(pl.lit(None))
            .alias("serial_number_list"),
        )
        .select(
            pl.concat_str([pl.lit("JLR-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID"), pl.lit("-"), pl.col("claim_category")]).alias(
                WarrantyClaim.claim_pk
            ),  # Phase 4: Pack claim_pk에 claim_category suffix 추가
            pl.col("Claim_ID").alias(WarrantyClaim.claim_id),
            pl.col("VIN").alias(WarrantyClaim.vin),
            pl.lit(Customer.JLR).alias(WarrantyClaim.customer_id),
            pl.col("claim_category").alias(WarrantyClaim.claim_category),
            pl.col(WarrantyClaim.repair_event_pk),
            pl.col("mileage").alias(WarrantyClaim.mileage),
            pl.col("mileage_type").alias(WarrantyClaim.mileage_type),
            pl.col("repair_date").alias(WarrantyClaim.repair_date),
            pl.col("occurrence_date").alias(WarrantyClaim.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
            # 2026-09: pack_enriched.py에 country_codes JOIN 추가로 country_name/
            # country_ISO_alpha2가 채워짐(이전엔 Pack만 무조건 null 처리되어
            # Handling Cost Reduction Pack JLR(USA 클레임 대상) 규칙이 실제 USA
            # 클레임이 있어도 전혀 발동하지 못했음). Pack의 market은 이미 순수
            # ISO alpha2 코드(예: "US")이고 QTR처럼 "Name (XX)" 포맷이 아니므로
            # regex 추출 없이 직접 alias.
            pl.col("country_name").alias(WarrantyClaim.country_name),
            pl.col("country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
            pl.col("market").alias(WarrantyClaim.market),
            pl.col("inv_invoice_id").alias(WarrantyClaim.invoice_id),
            pl.col("invoice_date").alias(WarrantyClaim.invoice_date),
            # 2026-09: JLR 귀책 미확정 건(_liability_confirmed=False)은 project를
            # "X590-PENDING"으로 분리 표시. 기존 CVR 검증 규칙은 전부
            # customer_id="JLR" AND project="X590" 기준으로 구독되어 있어
            # project="X590-PENDING"인 건은 공식 CRITICAL/WARNING 계산에서
            # 자동으로 제외되면서도 Warranty Claim에는 존재해 참조 가능(예:
            # JLR Claim Liability Analyzer). JLR 판정이 확정되면 project를
            # "X590"으로 되돌려 정식 편입.
            # 2026-11-05(사용자 결정): Pending 분리 불필요 — 귀책 미확정 건도 X590으로 정식 편입한다.
            # (이전: _liability_confirmed == False → "X590-PENDING". 되돌리려면 이 PR을 revert.)
            # 2026-12-02: status == "Rejected"(PRMAPACK260706 분류표)는 project를 X590-REJECTED로 분리
            _project_expr_with_rejected(pl.col("status") == "Rejected").alias(WarrantyClaim.project),
            pl.col("labor_cost").alias(WarrantyClaim.labor_cost),
            pl.col("part_cost").alias(WarrantyClaim.part_cost),
            pl.col("extra_cost").alias(WarrantyClaim.extra_cost),
            pl.col("total_cost").alias(WarrantyClaim.total_cost),
            pl.lit("GBP").cast(pl.Utf8).alias(WarrantyClaim.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(WarrantyClaim.exchange_rate_to_usd),
            (pl.col("labor_cost") * 1.30).alias(WarrantyClaim.labor_cost_usd),
            (pl.col("part_cost") * 1.30).alias(WarrantyClaim.part_cost_usd),
            (pl.col("extra_cost") * 1.30).alias(WarrantyClaim.extra_cost_usd),
            (pl.col("total_cost") * 1.30).alias(WarrantyClaim.total_cost_usd),
            pl.col("labor_cost_tf").alias(WarrantyClaim.labor_cost_tf),
            pl.col("part_cost_tf").alias(WarrantyClaim.part_cost_tf),
            pl.col("extra_cost_tf").alias(WarrantyClaim.extra_cost_tf),
            # v3: fill_null(0.0) 추가 (QTR 섹션과 동일 사유).
            (pl.col("labor_cost_tf").fill_null(0.0) + pl.col("part_cost_tf").fill_null(0.0) + pl.col("extra_cost_tf").fill_null(0.0)).alias(
                WarrantyClaim.total_cost_tf
            ),
            (pl.col("labor_cost_tf") * 1.30).alias(WarrantyClaim.labor_cost_usd_tf),
            (pl.col("part_cost_tf") * 1.30).alias(WarrantyClaim.part_cost_usd_tf),
            (pl.col("extra_cost_tf") * 1.30).alias(WarrantyClaim.extra_cost_usd_tf),
            ((pl.col("labor_cost_tf").fill_null(0.0) + pl.col("part_cost_tf").fill_null(0.0) + pl.col("extra_cost_tf").fill_null(0.0)) * 1.30).alias(
                WarrantyClaim.total_cost_usd_tf
            ),
            pl.col("serial_number_list").alias(WarrantyClaim.serial_number),
            pl.col("dtc_list").alias(WarrantyClaim.dtc),
            pl.col("voc").alias(WarrantyClaim.voc),
            pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
            pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
            pl.col("invoice_filename").alias(WarrantyClaim.invoice_filename),

        )
    )

    # -----------------------------------------------------------
    # 4. Merge QTR + SM + Pack (Pack takes priority for overlapping claim_pks)
    # -----------------------------------------------------------
    pack_collected = pack_enriched.polars()
    if not pack_collected.is_empty():
        pack_df_collected = pack_df.collect()
        # Pack 우선 처리: QTR에서 Pack과 동일한 Claim_ID 제거
        # Phase 4: claim_pk에 category suffix가 붙으므로 claim_id 기준으로 비교
        # (2024 QTR 추가 후 PRMAPACK250101과 5건 Claim_ID 충돌 방지)
        pack_claim_ids = pack_df_collected[WarrantyClaim.claim_id].to_list()
        # 2026-09: null-safe 수정 — claim_id가 null인 QTR 클레임(예: Claim_Number와
        # Document_Number 모두 없는 옛 포맷)에 대해 `null.is_in([...])`은 Polars에서
        # null을 반환하고, `~null`도 null이 되며, `.filter()`는 null을 False로 취급해
        # 실제로 Pack과 겹치는지 여부와 무관하게 해당 행이 통째로 조용히 유실됨
        # (MRMAQTR230331 실측 확인 — Claim_ID가 null이던 시절 이 필터에서 전량 소실).
        # claim_id가 null이면 애초에 Pack과 동일할 수 없으므로 무조건 보존하도록 수정.
        qtr_deduped = qtr_df.collect().filter(
            pl.col(WarrantyClaim.claim_id).is_null()
            | ~pl.col(WarrantyClaim.claim_id).is_in(pack_claim_ids)
        )
        frames = [qtr_deduped, pack_df_collected]
    else:
        frames = [qtr_df.collect()]

    sm_collected = sm_enriched.polars()
    if not sm_collected.is_empty():
        # 2026-10-30 HOTFIX: SM은 QTR/Pack과 달리 claim 단위 group_by 없이 enriched 행을 그대로
        # 쓰므로, samplemarket_enriched에 동일 행이 복제되면(voc_cache 중복 키로 인한 조인 복제,
        # 실측 MRMASM260604 6,024행/고유 3,012) claim_pk가 중복되어 PK 체크로 빌드가 실패함.
        # 복제 행은 값이 동일하므로 claim_pk당 1행만 유지(금액 영향 없음).
        frames.append(
            sm_df.collect().unique(subset=[WarrantyClaim.claim_pk], keep="first", maintain_order=True)
        )

    result = pl.concat(frames) if len(frames) > 1 else frames[0]
    result = result.with_columns(pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP))
    # voc_code: JLR 원본(QTR/SM/Pack)에 VOC 코드 없음 → null (voc 텍스트만 존재)
    # repair_shop_*: JLR 인보이스의 Supplier_Site_Code 는 자사(LG Energy Solution
    # Wroclaw) 코드라 정비소가 아니고, 별도 정비소 식별자도 제공되지 않는다.
    result = result.with_columns(
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_pk),
    )

    # ── 환율 적용: invoice_date 기준 GBP_USD asof join → USD 컬럼 재계산 ──
    # 1.30 하드코딩을 일별 실제 환율로 대체. null invoice_date는 1.30 fallback.
    result = (
        result
        .sort(WarrantyClaim.invoice_date, nulls_last=True)
        .join_asof(fx_df, left_on=WarrantyClaim.invoice_date, right_on="_fx_date", strategy="backward")
        .with_columns([
            pl.col("_fx_rate").fill_null(1.30).alias(WarrantyClaim.exchange_rate_to_usd),
            (pl.col(WarrantyClaim.labor_cost) * pl.col("_fx_rate").fill_null(1.30)).alias(WarrantyClaim.labor_cost_usd),
            (pl.col(WarrantyClaim.part_cost) * pl.col("_fx_rate").fill_null(1.30)).alias(WarrantyClaim.part_cost_usd),
            (pl.col(WarrantyClaim.extra_cost) * pl.col("_fx_rate").fill_null(1.30)).alias(WarrantyClaim.extra_cost_usd),
            (pl.col(WarrantyClaim.total_cost) * pl.col("_fx_rate").fill_null(1.30)).alias(WarrantyClaim.total_cost_usd),
            (pl.col(WarrantyClaim.labor_cost_tf) * pl.col("_fx_rate").fill_null(1.30)).alias(WarrantyClaim.labor_cost_usd_tf),
            (pl.col(WarrantyClaim.part_cost_tf) * pl.col("_fx_rate").fill_null(1.30)).alias(WarrantyClaim.part_cost_usd_tf),
            (pl.col(WarrantyClaim.extra_cost_tf) * pl.col("_fx_rate").fill_null(1.30)).alias(WarrantyClaim.extra_cost_usd_tf),
            (
                (pl.col(WarrantyClaim.labor_cost_tf) + pl.col(WarrantyClaim.part_cost_tf) + pl.col(WarrantyClaim.extra_cost_tf))
                * pl.col("_fx_rate").fill_null(1.30)
            ).alias(WarrantyClaim.total_cost_usd_tf),
        ])
        .drop(["_fx_rate", "_fx_date"])
    )

    # claim 단위 TF: 라인별 TF 가 혼재하므로 실효 TF = total_cost_tf / (labor+part+extra).
    # 원본 'Total' 컬럼(total_cost)은 세 항목 합과 다를 수 있어 분모로 쓰지 않는다.
    result = result.with_columns(
        effective_tf_expr(
            pl.col(WarrantyClaim.total_cost_tf),
            pl.sum_horizontal(
                pl.col(WarrantyClaim.labor_cost),
                pl.col(WarrantyClaim.part_cost),
                pl.col(WarrantyClaim.extra_cost),
            ),
        ).alias(WarrantyClaim.technical_factor)
    )
    output_dataset.write_table(result)
