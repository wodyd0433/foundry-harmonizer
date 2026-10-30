"""PAG Warranty Claim — from Common Table, grouped by vin+claimNo+debit_note_number.

voc_code / voc / claim_category는 Common Table이 이미 확정한 값을 그대로 가져온다.
이 파일에서 다시 계산하지 않는 이유는 판정 규칙이 Common Table 한 곳에만 있어야
두 테이블이 어긋나지 않기 때문이다.

  - voc_code / voc: [Master Data] VOC Code Mapping과 cause_symptom_code로 조인한 값.
    예전에는 이 파일이 Job Documentation의 고장 위치/증상 텍스트를 직접 조립해 voc로
    내보냈지만, 그 텍스트는 고객의 목소리가 아니라 딜러의 정비 기록이라 Common
    Table에서 tech_comment로 분리되어 있다.
  - claim_category: project / dtc_name / SRS 위험 모듈 목록으로 판정한
    Field Action / Field Specific / Field General. 예전에는 "General" 하드코딩이었다.
"""

import polars as pl
from transforms.api import transform, Input, Output
from ...schemas.warranty_claim import WarrantyClaim
from ...schemas.customer import Customer
from ..shared import MILEAGE_TYPE_MAP, DEFAULT_MILEAGE_TYPE
from ._pk import pag_claim_pk_expr, pag_repair_event_pk_expr, pag_repair_shop_pk_expr


@transform.using(
    output=Output(
        "ri.foundry.main.dataset.7292073b-61db-47c8-bdac-41c2e9af1ece",
        checks=WarrantyClaim.checks(),
    ),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output, common):
    # ── 1. Load common table ──
    cm = common.polars()

    # ── 2. Group by vin + claimNo + debit_note_number ──
    #   Rows with the same vin+claimNo but different debit_note_number
    #   (e.g. analysed vs nonrequested) must remain separate warranty claims.
    agg = cm.group_by(["vin", "claimNo", "debit_note_number"]).agg(
        pl.col("project").first(),
        pl.col("repairStartDate").first(),
        pl.col("currency").first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").first(),
        pl.col("mileage").first(),
        pl.col("mileageType").first().replace(MILEAGE_TYPE_MAP).fill_null(DEFAULT_MILEAGE_TYPE).alias("mileage_type"),
        pl.col("dealId").first(),
        pl.col("country_name").first(),
        pl.col("country_ISO_alpha2").first(),
        pl.col("region").first().alias("market"),
        pl.col("service_date").first().alias("invoice_date"),
        pl.col("customerComplaintDate").first().alias("occurrence_date"),
        pl.col("vehicleAcceptanceDate").first().alias("received_date"),
        # costs: origin → labor/part/extra/total_cost
        # Extra Cost = handling + landing + third party(외주) 비용.
        pl.col("wage_origin").sum().alias("labor_cost"),
        pl.col("material_origin").sum().alias("part_cost"),
        (pl.col("handling_origin") + pl.col("landing_origin") + pl.col("third_party_origin"))
        .sum()
        .alias("extra_cost"),
        (
            pl.col("wage_origin")
            + pl.col("material_origin")
            + pl.col("handling_origin")
            + pl.col("landing_origin")
            + pl.col("third_party_origin")
        )
        .sum()
        .alias("total_cost"),
        # costs: sum → _tf columns
        # total_cost_tf는 PPN 원본 total(고객 청구 총액)을 그대로 쓴다.
        pl.col("wage_sum").sum().alias("labor_cost_tf"),
        pl.col("material_sum").sum().alias("part_cost_tf"),
        (pl.col("handling_sum") + pl.col("landing_sum") + pl.col("third_party_sum"))
        .sum()
        .alias("extra_cost_tf"),
        pl.col("total_sum").sum().alias("total_cost_tf"),
        # claim 단위 TF: Common Table 의 실효 TF(Σ *_sum / Σ *_origin)를 그대로 가져온다.
        # (vin, claimNo, debit_note_number) 는 Common Table 에서 1행이다.
        pl.col("technical_factor").first().cast(pl.Float64).alias(WarrantyClaim.technical_factor),
        # serial numbers / dtc from common
        # Common Table은 dtc_code로 바뀌었지만 이 데이터셋의 스키마 필드명은 dtc다.
        pl.col("serial_number").first(),
        pl.col("dtc_code").first().alias("dtc"),
        # city from common table
        pl.col("city").first(),
        # invoice filename from PDF invoice (via common table)
        pl.col("invoice_filename").first(),
        # VOC — Common Table이 cause_symptom_code로 VOC 마스터와 조인해 확정한 값이다.
        # 코드와 설명이 항상 한 쌍으로 움직이므로 여기서 다시 매핑하지 않는다.
        pl.col("voc_code").first(),
        pl.col("voc").first(),
        # claim_category — Common Table §8f가 project / dtc_name / SRS 위험 목록으로
        # 판정한 값(Field Action / Field Specific / Field General)을 그대로 쓴다.
        pl.col("claim_category").first(),
    )

    # ── 3. invoice_id ──
    # PAG의 청구 단위는 debit note이므로 invoice_id는 모든 claim에서 debit_note_number다.
    # 예전에는 transaction_number(PPN 청구서 번호)를 우선 쓰고 없을 때만 debit note로
    # 채웠는데, 그러면 같은 컬럼에 두 종류의 번호가 섞여 Invoice 식별자가 일관되지 않았다.
    # debit note와 transaction_number는 1:1이라 Invoice grain(87건)은 바뀌지 않는다.
    agg = agg.with_columns(
        pl.col("debit_note_number").alias("invoice_id"),
    )

    # ── 4. Compute derived columns ──
    agg = agg.with_columns(
        pl.col("repairStartDate").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
        pl.col("occurrence_date").str.to_date("%Y-%m-%d", strict=False).cast(pl.Date).alias("occurrence_date"),
        pl.col("received_date").str.to_date("%Y-%m-%d", strict=False).cast(pl.Date).alias("received_date"),
    )

    # USD conversions
    for base in ["labor_cost", "part_cost", "extra_cost", "total_cost"]:
        agg = agg.with_columns(
            (pl.col(base) * pl.col("exchange_rate_to_usd")).fill_nan(None).alias(f"{base}_usd"),
        )
    for base in ["labor_cost_tf", "part_cost_tf", "extra_cost_tf", "total_cost_tf"]:
        agg = agg.with_columns(
            (pl.col(base) * pl.col("exchange_rate_to_usd")).fill_nan(None).alias(f"{base.replace('_tf', '_usd_tf')}"),
        )

    # PK — 규칙은 _pk 모듈이 소유한다. vin이 null이면 null이 그대로 전파된다.
    agg = agg.with_columns(
        pl.col("claimNo").alias("claim_id"),
        pag_claim_pk_expr().alias("claim_pk"),
        pag_repair_event_pk_expr().alias("repair_event_pk"),
        pl.lit(None).cast(pl.Utf8).alias("state"),
    )

    # ── 5. Rounding ──
    _R4 = [
        "labor_cost",
        "part_cost",
        "extra_cost",
        "total_cost",
        "labor_cost_usd",
        "part_cost_usd",
        "extra_cost_usd",
        "total_cost_usd",
        "labor_cost_tf",
        "part_cost_tf",
        "extra_cost_tf",
        "total_cost_tf",
        "labor_cost_usd_tf",
        "part_cost_usd_tf",
        "extra_cost_usd_tf",
        "total_cost_usd_tf",
    ]
    agg = agg.with_columns([pl.col(c).round(4) for c in _R4])
    agg = agg.with_columns(pl.col("exchange_rate_to_usd").round(10))

    # Strip null elements from array columns (Ontology indexing rejects them)
    agg = agg.with_columns(
        pl.col("serial_number").list.eval(pl.element().drop_nulls()),
        pl.col("dtc").list.eval(pl.element().drop_nulls()),
    )

    # ── 6. Final select ──
    result = agg.select(
        "claim_pk",
        "claim_id",
        "vin",
        pl.lit(Customer.PAG).alias("customer_id"),
        # claim_category: Common Table에서 그대로 전달 (기존에는 "General" 하드코딩)
        WarrantyClaim.claim_category,
        "repair_event_pk",
        pl.col("mileage").cast(pl.Int64),
        "mileage_type",
        "repair_date",
        "occurrence_date",
        "received_date",
        "country_name",
        "country_ISO_alpha2",
        "market",
        "invoice_id",
        "invoice_date",
        "project",
        "labor_cost",
        "part_cost",
        "extra_cost",
        "total_cost",
        "currency_code",
        "exchange_rate_to_usd",
        "labor_cost_usd",
        "part_cost_usd",
        "extra_cost_usd",
        "total_cost_usd",
        WarrantyClaim.technical_factor,
        "labor_cost_tf",
        "part_cost_tf",
        "extra_cost_tf",
        "total_cost_tf",
        "labor_cost_usd_tf",
        "part_cost_usd_tf",
        "extra_cost_usd_tf",
        "total_cost_usd_tf",
        "serial_number",
        "dtc",
        # voc_code / voc: Common Table에서 그대로 전달 (VOC Code Mapping 기준)
        WarrantyClaim.voc_code,
        WarrantyClaim.voc,
        "city",
        "state",
        # 정비소: Common Table의 dealId를 그대로 쓴다. PAG Repair Shop 테이블도 같은
        # 값으로 repair_shop_pk를 만들므로 정규화를 끼우면 FK가 어긋난다.
        pl.col("dealId").alias(WarrantyClaim.repair_shop_id),
        pag_repair_shop_pk_expr().alias(WarrantyClaim.repair_shop_pk),
        "invoice_filename",
    ).sort("claim_pk")

    output.write_table(result)
