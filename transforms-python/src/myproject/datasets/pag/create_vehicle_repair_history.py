"""PAG Vehicle Repair History — Job Documentation 의 자유기술 항목을 report 단위 행으로 펼친다.

입력을 번역본([Master Data] PAG Job Docu Translation)에서 원본 Job Documentation
2종으로 교체했다. 번역본은 현재 어떤 하류에서도 쓰지 않기로 했고, 영어 번역이
필요한 요구사항이 생기면 그때 다시 연결한다. 따라서 comment 에는 딜러가 입력한
원문(독일어 등)이 그대로 들어간다.

행 구성과 PK 규칙은 바뀌지 않는다. 원본 2종은 번역본과 같은 행 집합이며
(J1=796710, 12V=890460 만 존재), 번역 대상이던 세 컬럼만 원문으로 바뀐다.
"""
# 1. import
import polars as pl
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput

from ...schemas.vehicle_repair_history import VehicleRepairHistory
from ._pk import pag_vehicle_repair_history_pk_expr

# 2. parameters
# 원본 Job Documentation 컬럼 → 이 트랜스폼이 쓰는 이름
SOURCE_RENAME_MAP = {
    "repairStartDateFormatted": "repair_date",
    "additionalInformation": "complaint_furthur_information",
    "cau_additionalInformation": "cause_furthur_information",
    "cor_description": "repair_furthur_information",
}
SOURCE_COLS = ["vin", "debit_note_number", "customerStatementId"] + list(SOURCE_RENAME_MAP)

# (report_id, 원문이 담긴 컬럼) — 한 행이 최대 3개의 report 행으로 펼쳐진다.
REPORT_TYPES = [
    ("complaint", "complaint_furthur_information"),
    ("cause", "cause_furthur_information"),
    ("repair", "repair_furthur_information"),
]


# 3. transform
@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.80be7b92-969d-47f9-ae83-bbe07d4eb5b4",
        checks=VehicleRepairHistory.checks(),
    ),
    source_j1=Input("ri.foundry.main.dataset.0faf420b-80dc-41c8-91d8-251f067aacfa"),
    source_12v=Input("ri.foundry.main.dataset.c1d72ff3-f71f-4190-9894-fc53fe400030"),
)
def compute(
    output_dataset: LightweightOutput,
    source_j1: LightweightInput,
    source_12v: LightweightInput,
) -> None:
    df = pl.concat(
        [_read_job_docu(source_j1), _read_job_docu(source_12v)],
        how="vertical_relaxed",
    )

    # ── 1. Unpivot: 한 행을 최대 3개의 report 행으로 펼친다 ──
    unpivoted = pl.concat([
        df.select(
            "vin",
            "debit_note_number",
            "customerStatementId",
            "repair_date",
            pl.lit(report_id).alias("report_id"),
            pl.col(comment_col).alias("comment"),
        ).filter(pl.col("comment").is_not_null())
        for report_id, comment_col in REPORT_TYPES
    ])

    # ── 2. 최종 컬럼 선택 + PK 조립 (규칙은 _pk 모듈이 소유한다) ──
    result = unpivoted.select(
        pag_vehicle_repair_history_pk_expr().alias(VehicleRepairHistory.vehicle_repair_history_pk),
        pl.col("vin").alias(VehicleRepairHistory.vin),
        pl.col("report_id").alias(VehicleRepairHistory.report_id),
        pl.lit(None).cast(pl.Int64).alias(VehicleRepairHistory.mileage),
        pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias(VehicleRepairHistory.date),
        pl.col("comment").alias(VehicleRepairHistory.comment),
    )

    output_dataset.write_table(result)


# 4. functions
def _read_job_docu(source: LightweightInput) -> pl.DataFrame:
    """원본 Job Documentation 에서 필요한 컬럼만 읽어 이름을 맞춘다."""
    return source.polars(lazy=True).select(SOURCE_COLS).rename(SOURCE_RENAME_MAP).collect()
