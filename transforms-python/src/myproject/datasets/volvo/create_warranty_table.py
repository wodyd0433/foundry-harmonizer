"""Volvo Warranty Claim — from EV + PHEV Warranty Claim Integrated.

Multiple rows per claim represent different modules replaced.
Group by (vin, claim_number, period, project, source, part_key) to aggregate:
  - serial_number: flatten into single list
      EV: module_id_cleaned
      PHEV 620D: serial_number, 중복 제거
      PHEV (620D 제외): bma_id, 중복 제거 (같은 BMA 내 CMA 복수 교체)
  - cost columns: sum
  - TF-applied costs: pre-computed at row level, then summed
  - total_cost: uses total_cost_source (원본 spec/aeki 값)
  - other columns: first()
Currency is USD → exchange_rate_to_usd = 1.0.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...common.technical_factor import line_tf_bounds_exprs, uniform_or_effective_tf_expr
from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..shared import MILEAGE_TYPE_MAP
from ._pk import (
    volvo_claim_pk_expr,
    volvo_invoice_date_expr,
    volvo_invoice_id_expr,
    volvo_repair_event_pk_expr,
)
from ._union_ev_phev import union_ev_phev


# Warranty Claim serial_number 원천: EV는 module_id_cleaned(union의 serial_number), PHEV는 bma_id
WARRANTY_SERIAL_COL = "_warranty_serial_number"
# PHEV 중 bma_id가 아닌 serial_number를 그대로 쓰는 프로젝트
PHEV_SERIAL_NUMBER_PROJECTS = ["620D"]


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.083dea00-52a5-42a4-81b3-090dca391efd",
        checks=WarrantyClaim.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput, volvo_phev: LightweightInput):
    exchange_rate = pl.lit(1.0)

    unified = union_ev_phev(volvo_ev, volvo_phev).with_columns(_warranty_serial_number_expr())

    # 1. Group by claim grain + source (each row = 1 module)
    # Including source prevents EV and PHEV provenance from being silently mixed.
    df = (
        unified
        .group_by("vin", "claim_number", "period", "project", "source", "part_key")
        .agg(
            pl.first("repair_date"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.first("country_name"),
            pl.first("country_ISO_alpha2"),
            pl.first("market"),
            pl.first("supplier_code"),
            pl.first("supplier_site"),
            pl.first("invoice_seg"),
            pl.first("document_number"),
            pl.first("media_item_rid_invoice"),
            pl.first("invoiceDate"),
            pl.first("currency"),
            pl.first("filename_invoice"),
            pl.first("claim_category"),
            pl.first("voc_code"),
            pl.first("voc"),
            pl.first("dtc_code"),
            pl.first("dtc").alias("dtc_raw"),
            # Sum costs (each row = per-module cost)
            pl.col("labor_cost").sum(),
            pl.col("material_cost").sum().alias("part_cost"),
            (pl.col("markup_cost").fill_null(0.0) + pl.col("handling_cost").fill_null(0.0)).sum().alias("extra_cost"),
            pl.col("total_cost_source").sum().alias("total_cost"),
            # Sum pre-computed TF costs (TF는 row-level에서 이미 적용됨)
            pl.col("labor_cost_tf").sum(),
            pl.col("material_cost_tf").sum().alias("part_cost_tf"),
            (pl.col("markup_cost_tf").fill_null(0.0) + pl.col("handling_cost_tf").fill_null(0.0)).sum().alias("extra_cost_tf"),
            pl.col("total_cost_source_tf").sum().alias("total_cost_tf"),
            # 라인 TF 범위 (union 단계와 동일하게 null TF 는 1.0 으로 본다)
            *line_tf_bounds_exprs(pl.col("tf").fill_null(1.0), "_line"),
            # Flatten arrays (append all serial_numbers into one list)
            pl.col(WARRANTY_SERIAL_COL).list.explode(keep_nulls=False, empty_as_null=False).alias("serial_number_agg"),
        )
    )

    # 2. Compute derived columns
    df = df.with_columns(
        # repair_date가 null이면 PK도 null이 된다.
        volvo_repair_event_pk_expr().alias(WarrantyClaim.repair_event_pk),
        # PHEV는 같은 BMA/모듈에서 부품 여러 개가 교체되면 ID가 반복되므로 중복 제거한다 (비용은 합산 유지).
        pl.when(pl.col("serial_number_agg").list.len() == 0)
        .then(pl.lit(None, dtype=pl.List(pl.Utf8)))
        .when(pl.col("source") == "PHEV")
        .then(pl.col("serial_number_agg").list.drop_nulls().list.unique(maintain_order=True))
        .otherwise(pl.col("serial_number_agg").list.drop_nulls())
        .alias("serial_number_final"),
    )

    # 3. Final select
    result = df.select(
        volvo_claim_pk_expr().alias(WarrantyClaim.claim_pk),
        pl.col("claim_number").alias(WarrantyClaim.claim_id),
        pl.col("vin").alias(WarrantyClaim.vin),
        pl.lit(Customer.VOLVO).alias(WarrantyClaim.customer_id),
        pl.col("claim_category").alias(WarrantyClaim.claim_category),
        pl.col(WarrantyClaim.repair_event_pk),
        pl.col("mileage").alias(WarrantyClaim.mileage),
        pl.col("mileage_type").alias(WarrantyClaim.mileage_type),
        pl.col("repair_date").alias(WarrantyClaim.repair_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
        pl.col("country_name").alias(WarrantyClaim.country_name),
        pl.col("country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
        pl.col("market").alias(WarrantyClaim.market),
        volvo_invoice_id_expr().alias(WarrantyClaim.invoice_id),
        volvo_invoice_date_expr().alias(WarrantyClaim.invoice_date),
        pl.col("project").alias(WarrantyClaim.project),
        pl.col("labor_cost").alias(WarrantyClaim.labor_cost),
        pl.col("part_cost").alias(WarrantyClaim.part_cost),
        pl.col("extra_cost").alias(WarrantyClaim.extra_cost),
        pl.col("total_cost").alias(WarrantyClaim.total_cost),
        pl.col("currency").alias(WarrantyClaim.currency_code),
        exchange_rate.alias(WarrantyClaim.exchange_rate_to_usd),
        (pl.col("labor_cost") * exchange_rate).alias(WarrantyClaim.labor_cost_usd),
        (pl.col("part_cost") * exchange_rate).alias(WarrantyClaim.part_cost_usd),
        (pl.col("extra_cost") * exchange_rate).alias(WarrantyClaim.extra_cost_usd),
        (pl.col("total_cost") * exchange_rate).alias(WarrantyClaim.total_cost_usd),
        # claim 단위 TF: 상류 tf 가 단일값이면 그 값, 모듈별 혼재 시 실효 TF
        uniform_or_effective_tf_expr(
            pl.col("_line_tf_min"), pl.col("_line_tf_max"), pl.col("total_cost_tf"), pl.col("total_cost")
        ).alias(WarrantyClaim.technical_factor),
        pl.col("labor_cost_tf").alias(WarrantyClaim.labor_cost_tf),
        pl.col("part_cost_tf").alias(WarrantyClaim.part_cost_tf),
        pl.col("extra_cost_tf").alias(WarrantyClaim.extra_cost_tf),
        pl.col("total_cost_tf").alias(WarrantyClaim.total_cost_tf),
        (pl.col("labor_cost_tf") * exchange_rate).alias(WarrantyClaim.labor_cost_usd_tf),
        (pl.col("part_cost_tf") * exchange_rate).alias(WarrantyClaim.part_cost_usd_tf),
        (pl.col("extra_cost_tf") * exchange_rate).alias(WarrantyClaim.extra_cost_usd_tf),
        (pl.col("total_cost_tf") * exchange_rate).alias(WarrantyClaim.total_cost_usd_tf),
        pl.col("serial_number_final").alias(WarrantyClaim.serial_number),
        pl.col("dtc_code").alias(WarrantyClaim.dtc),
        pl.col("voc_code").alias(WarrantyClaim.voc_code),
        pl.col("voc").alias(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        # 정비소: Volvo 원천의 supplier_* 는 자사(LGES) 코드이고 정비소 식별자는 없다.
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_pk),
        pl.col("filename_invoice").alias(WarrantyClaim.invoice_filename),
    ).collect()

    result = result.with_columns(
        pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP),
    )
    output_dataset.write_table(result)


def _uses_bma_id_expr() -> pl.Expr:
    """serial 대신 bma_id를 쓰는 행인지 여부. PHEV 중 BMA 미적용 프로젝트는 제외한다."""
    return (pl.col("source") == "PHEV") & ~pl.col("project").is_in(PHEV_SERIAL_NUMBER_PROJECTS)


def _warranty_serial_number_expr() -> pl.Expr:
    """Warranty Claim에 넣을 serial 목록. PHEV(620D 제외)는 bma_id, 나머지는 기존 serial_number를 사용한다."""
    bma_id_list = (
        pl.when(pl.col("bma_id").is_not_null())
        .then(pl.concat_list(pl.col("bma_id").cast(pl.Utf8)))
        .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
    )
    return (
        pl.when(_uses_bma_id_expr())
        .then(bma_id_list)
        .otherwise(pl.col("serial_number"))
        .alias(WARRANTY_SERIAL_COL)
    )
