"""VW FG Repair Event — VW FG Warranty Claim → 표준 RepairEvent 스키마.

repair_event_pk 별 집계: 비용 합산, claim_count, latest_invoice_date 등.
엔진: Lightweight (Polars). Rule D-1.
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.repair_event import RepairEvent


@transform.using(
    source=Input("ri.foundry.main.dataset.47a97a8c-b772-4b22-ab84-3bde575e3b80"),
    output=Output("ri.foundry.main.dataset.385f4af6-0038-4be7-b7f5-506147f22893", checks=RepairEvent.checks("VW FG")),
)
def compute(source, output):
    df = source.polars(lazy=True)

    result = df.group_by(RepairEvent.repair_event_pk).agg(
        # 식별 정보 (그룹 내 동일값 → first)
        pl.col("vin").first(),
        pl.col("customer_id").first().alias(RepairEvent.customer_id),
        pl.lit(C.CLAIM_CATEGORY).first().alias(RepairEvent.claim_category),
        pl.col("project").first(),
        # 날짜/마일리지
        pl.col("repair_date").first(),
        pl.col("mileage").first(),
        pl.lit(C.DEFAULT_MILEAGE_TYPE).first().alias(RepairEvent.mileage_type),
        pl.lit(None, dtype=pl.Date).first().alias(RepairEvent.received_date),
        # 집계
        pl.len().cast(pl.Int64).alias(RepairEvent.claim_count),
        pl.col("invoice_date").max().alias(RepairEvent.latest_invoice_date),
        # 비용 합산 — TF=100 raw
        pl.col("part_cost").sum(),
        pl.col("labor_cost").sum(),
        pl.col("extra_cost").sum(),
        pl.col("total_cost").sum(),
        # 비용 합산 — post-TF
        pl.col("part_cost_tf").sum(),
        pl.col("labor_cost_tf").sum(),
        pl.col("extra_cost_tf").sum(),
        pl.col("total_cost_tf").sum(),
        # 비용 합산 — USD (환율 없는 claim 이 있으면 0 이 아니라 null)
        C.usd_sum_expr("part_cost_usd"),
        C.usd_sum_expr("labor_cost_usd"),
        C.usd_sum_expr("extra_cost_usd"),
        C.usd_sum_expr("total_cost_usd"),
        # 비용 합산 — USD post-TF
        C.usd_sum_expr("part_cost_usd_tf"),
        C.usd_sum_expr("labor_cost_usd_tf"),
        C.usd_sum_expr("extra_cost_usd_tf"),
        C.usd_sum_expr("total_cost_usd_tf"),
        # 통화/환율 (그룹 내 첫 번째 값 — VW FG 동일 통화)
        pl.col("currency_code").first(),
        pl.col("exchange_rate_to_usd").first(),
        # 기타
        pl.lit(None, dtype=pl.Utf8).first().alias(RepairEvent.title),
    ).with_columns(
        # project_pk 추가
        C.project_pk_expr().alias(RepairEvent.project_pk),
    )

    output.write_table(result)
