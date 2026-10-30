"""VW Repair Event — aggregated from VW Harmonized.

VW Harmonized 를 ``repair_event_pk`` 단위로 group_by 하여 1 event = 1 row 생성.
Cost 컬럼은 SUM 으로 집계. ``abs(tf)`` 로직 덕분에 reversal 행 (±) 이 자연스럽게
0 으로 cancel 되어 SUM 결과에 반영된다.

[Cost 컬럼 매핑]
- ``*_cost`` (no suffix) = TF=100 raw (gross)  ← SUM(VW Harmonized ``*_cost_tf100``)
- ``*_cost_tf``          = **협의(negotiated) TF 적용액** = gross × negotiated_tf.
  create_warranty_table 과 동일하게 VW Negotiated TF Rate 마스터에서 (brand·project·
  category·보증연차버킷) 으로 협의율 조회 (1-2년차 0.6 / 3-4년차 0.215). 5년차(OOW)·
  보증연차 미상은 협의 미적용 → raw post-TF(SUM(VW Harmonized ``*_cost``)) 유지.
  이 값이 Repair Event 객체 표시 및 Repair Event Validation Summary 의 total_cost_tf /
  contestable_cost_ratio 분모로 전파되므로, contestable(협의 기준) 과 동일 기준을 맞춘다.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.repair_event import RepairEvent
from . import _constants as C


def _eff_tf_cost(kind: str) -> pl.Expr:
    """``*_cost_tf`` (event 단위): 버킷 매칭 시 gross(TF=100) × negotiated_tf, 아니면 raw post-TF.

    - ``_{kind}_cost``    = SUM(TF=100 gross).
    - ``_{kind}_cost_tf`` = SUM(raw post-TF 실제청구).
    - ``_negotiated_tf``  = 협의 TF율 (버킷 1-2/3-4 매칭 시 non-null; 5년+·미상은 null).
    """
    return (
        pl.when(pl.col("_negotiated_tf").is_not_null())
        .then(pl.col(f"_{kind}_cost") * pl.col("_negotiated_tf"))
        .otherwise(pl.col(f"_{kind}_cost_tf"))
    )


@transform.using(
    # VW Repair Event
    output_dataset=Output(
        "ri.foundry.main.dataset.b7268c89-9711-4eb7-bd16-7a90cdb48ac7",
        checks=RepairEvent.checks(),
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

    aggregated = (
        C.apply_project_mapping(
            harmonized_lazy,
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        # ── 행(청구 라인) 단위 실효 invoice_date ────────────────────────────────
        # latest_invoice_date 를 정확히 구하려면 **집계 전에** 행마다 실효 invoice_date
        # (= 신규 유입분 override 우선, 없으면 브랜드별 합성 상수)를 확정한 뒤 max 를
        # 취해야 한다. 과거에는 override 를 first() 로 집계한 뒤 coalesce 했는데, 한
        # repair event 에 기존 배치 claim(override=null)과 신규 배치 claim(override 有)이
        # 섞이면 first() 가 null 을 집어 브랜드 상수로 폴백해 **최신이 아닌** 값이 됐다
        # (master 실측 38,888건 중 1,961건 오류: SEAT 1,692 / VW 268 / AUDI 1).
        .with_columns(
            pl.coalesce(
                [pl.col("invoice_date_override"), C.invoice_date_expr("brand")]
            ).alias("_row_invoice_date")
        )
        .group_by("repair_event_pk")
        .agg(
            # 동일 repair event 안에서는 vin / repair_date / project 가 같으므로 first().
            pl.first("customer_id").alias("_customer_id"),
            pl.first("vin"),
            pl.first("repair_date"),
            pl.first("mileage"),
            pl.first("project").alias("_project"),
            # 협의 TF율 조회 키(brand) + 보증연차 산출용(warranty_start_date / duration).
            # 동일 event(VIN+repair_date) 내에서 동일하므로 first().
            pl.first("brand").alias("_brand"),
            pl.first("warranty_start_date").alias("_warranty_start_date"),
            pl.first("duration_in_days").alias("_warranty_duration_days"),
            # 이 repair event 의 **최신** invoice_date. 여러 invoice 배치에 걸친 repair
            # event(예: 기존 2026-02-23 + 신규 2026-08-06)는 max 가 최신 배치를 가리킨다.
            # (first() 가 아니라 max() 여야 latest_invoice_date 의미에 부합)
            pl.max("_row_invoice_date").alias("_latest_invoice_date"),
            # 청구 라인 수
            pl.len().cast(pl.Int64).alias("claim_count"),
            # Cost SUM (reversal +/- 짝은 abs(tf) 로직 덕분에 cancel 됨)
            pl.col("labor_cost_tf100").sum().alias("_labor_cost"),
            pl.col("part_cost_tf100").sum().alias("_part_cost"),
            pl.col("extra_cost_tf100").sum().alias("_extra_cost"),
            pl.col("total_cost_tf100").sum().alias("_total_cost"),
            pl.col("labor_cost").sum().alias("_labor_cost_tf"),
            pl.col("part_cost").sum().alias("_part_cost_tf"),
            pl.col("extra_cost").sum().alias("_extra_cost_tf"),
            pl.col("total_cost").sum().alias("_total_cost_tf"),
        )
    )

    # ── 협의 TF율 적용 (create_warranty_table 과 동일 기준) ────────────────────
    # 보증연차 버킷 산출 → 마스터 조회 → negotiated_tf. *_cost_tf 를 gross × negotiated_tf
    # 로 재정의 (버킷 1-2/3-4 만; 5년+·미상은 raw post-TF 유지).
    with_bucket = aggregated.with_columns(
        C.warranty_year_bucket_expr(
            "_warranty_duration_days", "_warranty_start_date", "repair_date"
        ).alias("_wty_bucket"),
        pl.lit(C.CLAIM_CATEGORY).alias("_claim_category"),
        pl.col("_brand").fill_null("VW").alias("_brand_key"),
    )
    priced = C.resolve_negotiated_tf(
        with_bucket,
        negotiated_tf_master.polars(lazy=True),
        brand_col="_brand_key",
        project_col="_project",
        category_col="_claim_category",
        bucket_col="_wty_bucket",
        out_col="_negotiated_tf",
    ).with_columns(
        _eff_tf_cost("labor").alias("_labor_cost_tf_eff"),
        _eff_tf_cost("part").alias("_part_cost_tf_eff"),
        _eff_tf_cost("extra").alias("_extra_cost_tf_eff"),
        _eff_tf_cost("total").alias("_total_cost_tf_eff"),
    )

    result = priced.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("_customer_id").alias(RepairEvent.customer_id),
        pl.lit(C.CLAIM_CATEGORY).alias(RepairEvent.claim_category),
        pl.col("_project").alias(RepairEvent.project),
        # project_pk = "{customer_id}-{clean_project}" (예: VW_SKODA-MEB)
        (pl.col("_customer_id") + pl.lit("-") + pl.col("_project")).alias(
            RepairEvent.project_pk
        ),
        pl.lit(None, dtype=pl.Date).alias(RepairEvent.received_date),
        pl.col("repair_date").alias(RepairEvent.repair_date),
        pl.col("mileage").alias(RepairEvent.mileage),
        pl.lit(C.DEFAULT_MILEAGE_TYPE).alias(RepairEvent.mileage_type),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        # ─── Cost (TF=100 raw, sum across claim lines) ──────────────────────
        pl.col("_labor_cost").alias(RepairEvent.labor_cost),
        pl.col("_part_cost").alias(RepairEvent.part_cost),
        pl.col("_extra_cost").alias(RepairEvent.extra_cost),
        pl.col("_total_cost").alias(RepairEvent.total_cost),
        pl.lit(C.DEFAULT_CURRENCY).alias(RepairEvent.currency_code),
        fx.alias(RepairEvent.exchange_rate_to_usd),
        (pl.col("_labor_cost") * fx).alias(RepairEvent.labor_cost_usd),
        (pl.col("_part_cost") * fx).alias(RepairEvent.part_cost_usd),
        (pl.col("_extra_cost") * fx).alias(RepairEvent.extra_cost_usd),
        (pl.col("_total_cost") * fx).alias(RepairEvent.total_cost_usd),
        # ─── Cost (협의 TF 적용; 5년+·보증연차 미상은 raw post-TF) ───────────
        pl.col("_labor_cost_tf_eff").alias(RepairEvent.labor_cost_tf),
        pl.col("_part_cost_tf_eff").alias(RepairEvent.part_cost_tf),
        pl.col("_extra_cost_tf_eff").alias(RepairEvent.extra_cost_tf),
        pl.col("_total_cost_tf_eff").alias(RepairEvent.total_cost_tf),
        (pl.col("_labor_cost_tf_eff") * fx).alias(RepairEvent.labor_cost_usd_tf),
        (pl.col("_part_cost_tf_eff") * fx).alias(RepairEvent.part_cost_usd_tf),
        (pl.col("_extra_cost_tf_eff") * fx).alias(RepairEvent.extra_cost_usd_tf),
        (pl.col("_total_cost_tf_eff") * fx).alias(RepairEvent.total_cost_usd_tf),
        # VW 원천에 청구일이 없어 합성 고정값(C.INVOICE_DATE)을 사용한다.
        # 과거 이 값이 null 이라 ClaimGuard(Repair Event Validation Summary)까지
        # invoice_date 가 전파되지 않았다. Warranty Claim / Invoice 와 동일한 단일 상수.
        # brand 별 합성 invoice date (VW=2026-02-23, SKODA=2026-03-25, SEAT=2026-03-23, AUDI=2026-03-25).
        # 단, 신규 유입분(invoice_date_override non-null; 예: 신규 SKODA 포털 2026-07-16,
        # 신규 SEAT/AUDI 2026-07-20, 신규 VW 2026-08-06)은 override 값을 우선 사용한다
        # (create_warranty_table 와 동일 기준으로 전파). 실효 invoice_date 는 행 단위로
        # 확정한 뒤 event 단위 max 로 집계했다(위 _row_invoice_date 주석 참조).
        pl.col("_latest_invoice_date").alias(RepairEvent.latest_invoice_date),
        # title = "{VIN} ({repair_date})" (모든 customer 컨벤션 동일)
        (
            pl.col("vin")
            + pl.lit(" (")
            + pl.col("repair_date").cast(pl.Utf8)
            + pl.lit(")")
        ).alias(RepairEvent.title),
    ).collect()

    output_dataset.write_table(result)
