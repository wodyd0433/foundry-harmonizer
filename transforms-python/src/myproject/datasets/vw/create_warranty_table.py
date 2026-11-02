"""VW Warranty Claim — 1 row per **claim (영수증=claim_key)**.

대리점(KTSL) 은 한 claim 을 라인 ~30개로 쪼개 보내므로 ``claim_key`` 단위로 집계하여
1 claim = 1 row 로 만든다 (다른 제조사와 동일한 claim 단위 → ClaimGuard claim 단위 표시).
본사(BatterieModule/LGP_TPI) 는 이미 claim 단위이고 LGP_TPI 취소/재청구(reversal) 이력
보존을 위해 행 단위로 그대로 통과시킨다.

집계/통과 구분은 ``_constants.claim_pk_expr`` 의 하이브리드 PK 로 일원화한다:
  - 대리점: ``VW-{vin}-{repair_date}-{claim_key}`` → 같은 claim 의 라인들이 동일 PK →
    ``group_by(claim_pk)`` 시 1 row 로 집계.
  - 본사: ``VW-{vin}-{repair_date}-{_row_seq}`` → 행마다 고유 PK → group_by 해도 1 row
    그대로 통과 (reversal 행 보존). group_by 결과 claim_pk 는 항상 고유.

[Cost 컬럼 매핑]
  - schema.``*_cost`` (no suffix) = TF=100 raw   ← VW Harmonized ``*_cost_tf100``
  - schema.``*_cost_tf``           = **협의(negotiated) TF 적용액** = gross(TF=100) ×
    negotiated_tf. 협의율은 ``VW Negotiated TF Rate`` 마스터에서 (brand·project·
    category·보증연차버킷) 으로 조회 (1-2년차 0.6 / 3-4년차 0.215). 5년차(OOW)·보증연차
    미상은 협의 미적용 → raw post-TF(``VW Harmonized *_cost``) 를 그대로 사용.
    (기존에는 raw post-TF 였으나, LGES↔VW 협의 요율을 contestable 및 표시에 일괄
    적용하기 위해 재정의됨. contestable 룰들은 이 ``*_cost_tf`` 를 그대로 사용.)
  - ``*_usd*`` = 위 값 × ``DEFAULT_EXCHANGE_RATE_TO_USD`` (현재 고정 1.08)
  - 비용은 claim 단위 SUM (대리점 라인 합산 / 본사 1행이라 그대로).

[참고] line item (ClaimPart/Labor/ExtraItem) 은 VW Harmonized(라인) 기준으로 별도 생성되며,
이 claim_pk 를 FK 로 참조한다 (헤더 1 : 라인 N).
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...common.technical_factor import negotiated_or_effective_tf_expr
from ...schemas.warranty_claim import WarrantyClaim
from ..shared import repair_shop_id_expr, repair_shop_pk_expr
from . import _constants as C


def _eff_tf_cost(kind: str) -> pl.Expr:
    """``*_cost_tf`` 값: 버킷 매칭 시 gross(TF=100) × negotiated_tf, 아니면 raw post-TF.

    - ``{kind}_cost_tf100`` = TF=100 gross (aggregated).
    - ``{kind}_cost``       = raw post-TF 실제청구 (aggregated).
    - ``_negotiated_tf``    = 협의 TF율 (버킷 1-2/3-4 매칭 시 non-null; 5년+·미상은 null).
    """
    return (
        pl.when(pl.col("_negotiated_tf").is_not_null())
        .then(pl.col(f"{kind}_cost_tf100") * pl.col("_negotiated_tf"))
        .otherwise(pl.col(f"{kind}_cost"))
    )


@transform.using(
    # VW Warranty Claim
    output_dataset=Output(
        "ri.foundry.main.dataset.2627055c-0676-423d-bfa3-c519573dfbea",
        checks=WarrantyClaim.checks(),
    ),
    # VW Harmonized
    vw_harmonized=Input(
        "ri.foundry.main.dataset.df64217a-2f97-4389-879e-0a426ed52298"
    ),
    module_pn_master=Input("ri.foundry.main.dataset.73164a57-a637-44e7-ba0c-8f1b7d63fad5"),
    # VW Negotiated TF Rate (협의 TF율 마스터)
    negotiated_tf_master=Input("ri.foundry.main.dataset.90efb738-4dea-4b69-bdd5-ea1bf26d7bbf"),
)
def compute(
    output_dataset: LightweightOutput,
    vw_harmonized: LightweightInput,
    module_pn_master: LightweightInput,
    negotiated_tf_master: LightweightInput,
) -> None:
    fx = pl.lit(C.DEFAULT_EXCHANGE_RATE_TO_USD)

    # 신규 유입분 invoice_date override 컬럼(VW_combined→VW Harmonized 전파). 구 VW
    # Harmonized 로 폴백되어 컬럼이 없을 수도 있으므로 없으면 null 컬럼으로 보강한다.
    harmonized_lazy = vw_harmonized.polars(lazy=True)
    if "invoice_date_override" not in harmonized_lazy.collect_schema().names():
        harmonized_lazy = harmonized_lazy.with_columns(
            pl.lit(None, dtype=pl.Date).alias("invoice_date_override")
        )
    # 수신 인보이스 파일명(2차 SDD 최종본만 non-null) — 없으면 null 로 보강.
    if "invoice_id_override" not in harmonized_lazy.collect_schema().names():
        harmonized_lazy = harmonized_lazy.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("invoice_id_override")
        )

    # 하이브리드 claim_pk (대리점 claim_key / 본사 _row_seq) 부여 후 claim 단위 집계.
    enriched = (
        C.apply_project_mapping(
            C.add_pk_columns(harmonized_lazy),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .with_columns(
            C.claim_pk_expr(invoice_scope_col="invoice_id_override").alias("_claim_pk")
        )
    )

    # claim_pk 단위 집계: 단일 값 컬럼은 first(), 비용은 SUM.
    # (본사 행은 claim_pk 가 행마다 고유 → 1행 group = 그대로 통과)
    aggregated = enriched.group_by("_claim_pk").agg(
        pl.first("customer_id").alias("customer_id"),
        pl.first("claim_key").alias("claim_key"),
        pl.first("vin").alias("vin"),
        pl.first("repair_event_pk").alias("repair_event_pk"),
        pl.first("mileage").alias("mileage"),
        pl.first("repair_date").alias("repair_date"),
        pl.first("country_name").alias("country_name"),
        pl.first("country_ISO_alpha2").alias("country_ISO_alpha2"),
        pl.first("country_code").alias("country_code"),
        pl.first("project").alias("project"),
        # 정비소 코드. 한 claim 의 라인들은 같은 대리점에서 나온다. dealer_number 가
        # 아예 없는 원천(BatterieModule, SEAT_SDD 등)이 섞여 있어 first() 대신
        # 첫 non-null 을 쓴다.
        pl.col("dealer_number").drop_nulls().first().alias("dealer_number"),
        # 협의 TF율 조회 키 (brand) + 보증연차 산출용 warranty_start_date. claim 단위 대표값.
        pl.first("brand").alias("brand"),
        pl.first("warranty_start_date").alias("warranty_start_date"),
        pl.sum("labor_cost_tf100").alias("labor_cost_tf100"),
        pl.sum("part_cost_tf100").alias("part_cost_tf100"),
        pl.sum("extra_cost_tf100").alias("extra_cost_tf100"),
        pl.sum("total_cost_tf100").alias("total_cost_tf100"),
        pl.sum("labor_cost").alias("labor_cost"),
        pl.sum("part_cost").alias("part_cost"),
        pl.sum("extra_cost").alias("extra_cost"),
        pl.sum("total_cost").alias("total_cost"),
        # VW 원천 authoritative 보증 경과 일수(일). claim 단위 대표값(first).
        # 표준 WarrantyClaim 스키마 외 VW 전용 추가 컬럼 — OOW 판정(detect_vw_warranty_out)용.
        pl.first("duration_in_days").alias("warranty_duration_days"),
        # 신규 유입분 합성 invoice_date override (신규 SKODA 포털=2026-07-16, 그 외 null).
        # claim 단위 대표값(first). 아래 select 에서 coalesce(override, brand식) 로 사용.
        pl.first("invoice_date_override").alias("invoice_date_override"),
        # 수신 인보이스 파일명 → invoice_id / invoice_filename (claim_pk 에 포함되어 claim 내 단일값).
        pl.first("invoice_id_override").alias("invoice_id_override"),
    )

    # ── 협의 TF율 적용 ─────────────────────────────────────────────────────────
    # 보증연차 버킷 산출 → VW Negotiated TF Rate 마스터 조회 → negotiated_tf.
    # *_cost_tf / *_usd_tf 를 gross(TF=100) × negotiated_tf 로 재정의한다
    # (버킷 1-2/3-4 만; 5년+·보증연차 미상은 negotiated_tf=null → raw post-TF 유지).
    with_bucket = aggregated.with_columns(
        C.warranty_year_bucket_expr().alias("_wty_bucket"),
        pl.lit(C.CLAIM_CATEGORY).alias("_claim_category"),
        pl.col("brand").fill_null("VW").alias("_brand_key"),
    )
    priced = C.resolve_negotiated_tf(
        with_bucket,
        negotiated_tf_master.polars(lazy=True),
        brand_col="_brand_key",
        project_col="project",
        category_col="_claim_category",
        bucket_col="_wty_bucket",
        out_col="_negotiated_tf",
    ).with_columns(
        _eff_tf_cost("labor").alias("_labor_cost_tf"),
        _eff_tf_cost("part").alias("_part_cost_tf"),
        _eff_tf_cost("extra").alias("_extra_cost_tf"),
        _eff_tf_cost("total").alias("_total_cost_tf"),
        # claim 단위 TF: 협의 TF율, 협의 미적용(5년+·미상)은 실효 TF(post-TF / TF=100).
        negotiated_or_effective_tf_expr(
            pl.col("_negotiated_tf"), pl.col("total_cost"), pl.col("total_cost_tf100")
        ).alias("_technical_factor"),
        # 정비소 코드는 VW 그룹 공통 체계지만 claim 의 customer_id 가 브랜드별이라
        # Repair Shop FK 도 브랜드별로 갈린다(VW_VW-... / VW_SKODA-...).
        repair_shop_id_expr("dealer_number").alias(WarrantyClaim.repair_shop_id),
    )

    result = priced.select(
        pl.col("_claim_pk").alias(WarrantyClaim.claim_pk),
        pl.col("claim_key").alias(WarrantyClaim.claim_id),
        pl.col("vin").alias(WarrantyClaim.vin),
        pl.col("customer_id").alias(WarrantyClaim.customer_id),
        pl.lit(C.CLAIM_CATEGORY).alias(WarrantyClaim.claim_category),
        pl.col("repair_event_pk").alias(WarrantyClaim.repair_event_pk),
        pl.col("mileage").alias(WarrantyClaim.mileage),
        pl.lit(C.DEFAULT_MILEAGE_TYPE).alias(WarrantyClaim.mileage_type),
        pl.col("repair_date").alias(WarrantyClaim.repair_date),
        pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.received_date),
        pl.col("country_name").alias(WarrantyClaim.country_name),
        pl.col("country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
        pl.col("country_code").alias(WarrantyClaim.market),
        # 원천에 인보이스 번호가 없어 null. 2차 SDD 최종본은 수신 파일명을 사용한다.
        pl.col("invoice_id_override").alias(WarrantyClaim.invoice_id),
        # VW 원천에 청구일이 없어 invoice_date 를 합성 고정값으로 사용한다.
        # 단일 상수 C.INVOICE_DATE 를 참조 (VW Repair Event latest_invoice_date 와 동일 값).
        # 이 값은 공통 Warranty Claim·Invoice(VW-{project}-{invoice_date}) 등
        # invoice_date 를 사용하는 모든 다운스트림으로 전파된다.
        # brand 별 합성 invoice date (Phase 2: project 접미사 제거 → brand 기준 판정).
        # 단, 신규 유입분(invoice_date_override non-null; 신규 SKODA 포털 2026-07-16)은
        # override 값을 우선 사용한다 → 이번에 들어온 데이터가 별도 invoice_date 로 전파.
        pl.coalesce(
            [pl.col("invoice_date_override"), C.invoice_date_expr("brand")]
        ).alias(WarrantyClaim.invoice_date),
        pl.col("project").alias(WarrantyClaim.project),
        # ─── Cost (TF=100 raw) ───────────────────────────────────────────
        pl.col("labor_cost_tf100").alias(WarrantyClaim.labor_cost),
        pl.col("part_cost_tf100").alias(WarrantyClaim.part_cost),
        pl.col("extra_cost_tf100").alias(WarrantyClaim.extra_cost),
        pl.col("total_cost_tf100").alias(WarrantyClaim.total_cost),
        pl.lit(C.DEFAULT_CURRENCY).alias(WarrantyClaim.currency_code),
        fx.alias(WarrantyClaim.exchange_rate_to_usd),
        (pl.col("labor_cost_tf100") * fx).alias(WarrantyClaim.labor_cost_usd),
        (pl.col("part_cost_tf100") * fx).alias(WarrantyClaim.part_cost_usd),
        (pl.col("extra_cost_tf100") * fx).alias(WarrantyClaim.extra_cost_usd),
        (pl.col("total_cost_tf100") * fx).alias(WarrantyClaim.total_cost_usd),
        pl.col("_technical_factor").alias(WarrantyClaim.technical_factor),
        # ─── Cost (협의 TF 적용; 5년+·보증연차 미상은 raw post-TF) ───────────
        pl.col("_labor_cost_tf").alias(WarrantyClaim.labor_cost_tf),
        pl.col("_part_cost_tf").alias(WarrantyClaim.part_cost_tf),
        pl.col("_extra_cost_tf").alias(WarrantyClaim.extra_cost_tf),
        pl.col("_total_cost_tf").alias(WarrantyClaim.total_cost_tf),
        (pl.col("_labor_cost_tf") * fx).alias(WarrantyClaim.labor_cost_usd_tf),
        (pl.col("_part_cost_tf") * fx).alias(WarrantyClaim.part_cost_usd_tf),
        (pl.col("_extra_cost_tf") * fx).alias(WarrantyClaim.extra_cost_usd_tf),
        (pl.col("_total_cost_tf") * fx).alias(WarrantyClaim.total_cost_usd_tf),
        pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.serial_number),
        pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.dtc),
        # voc_code: VW 원천에 VOC 코드 없음 → null
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc_code),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.state),
        pl.col(WarrantyClaim.repair_shop_id),
        repair_shop_pk_expr(pl.col("customer_id")).alias(WarrantyClaim.repair_shop_pk),
        pl.col("invoice_id_override").alias(WarrantyClaim.invoice_filename),
        # ── VW 전용 추가 컬럼 (표준 WarrantyClaim 스키마 외) ──────────────────
        # 원천 authoritative 보증 경과 일수(일). detect_vw_warranty_out 이 claim_pk 로
        # 조인해 OOW 판정에 사용한다. merge_warranty_claim 은 표준 스키마 컬럼만 select 하므로
        # 병합 Warranty Claim / 온톨로지에는 전파되지 않는다. (contains(SCHEMA) 체크는 통과)
        pl.col("warranty_duration_days").cast(pl.Int64).alias("warranty_duration_days"),
    ).collect()

    output_dataset.write_table(result)
