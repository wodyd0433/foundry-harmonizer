"""VW FA Warranty Claim — FS create_warranty_table 재사용 (category="Action").

대리점(KTSL_93SJ, is_dealership=True) → claim_key(Antragsnummer) 단위 집계(1 claim=1 헤더).
FS 대비 차이:
  - invoice_id = 실제 전표번호(Belastungsnummer) 승계 (FS 는 null 합성).
  - invoice_date = 외부 CS 값(이메일 발송 시 확정) → 현재 null(후행). 외부 Send Log 연동 시 JOIN.
  - claim_category = "Action".
협의 TF(*_cost_tf) 는 FS 동일 기준(연차 버킷 1-2:0.6 / 3-4:0.215; 5년+·미상은 raw post-TF).
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ....common.technical_factor import negotiated_or_effective_tf_expr
from ....schemas.warranty_claim import WarrantyClaim
from ...shared import repair_shop_id_expr, repair_shop_pk_expr
from . import _constants as C


def _eff_tf_cost(kind: str) -> pl.Expr:
    return (
        pl.when(pl.col("_negotiated_tf").is_not_null())
        .then(pl.col(f"{kind}_cost_tf100") * pl.col("_negotiated_tf"))
        .otherwise(pl.col(f"{kind}_cost"))
    )


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.f5428f01-b19c-4b62-931a-453f75cb4658", checks=WarrantyClaim.checks()),
    vw_harmonized=Input("ri.foundry.main.dataset.0f8ade2a-344f-4c7d-bea2-90146830148d"),
    module_pn_master=Input("ri.foundry.main.dataset.73164a57-a637-44e7-ba0c-8f1b7d63fad5"),
    negotiated_tf_master=Input("ri.foundry.main.dataset.90efb738-4dea-4b69-bdd5-ea1bf26d7bbf"),
)
def compute(
    output_dataset: LightweightOutput,
    vw_harmonized: LightweightInput,
    module_pn_master: LightweightInput,
    negotiated_tf_master: LightweightInput,
) -> None:
    fx = pl.lit(C.DEFAULT_EXCHANGE_RATE_TO_USD)

    enriched = (
        C.apply_project_mapping(
            C.add_pk_columns(vw_harmonized.polars(lazy=True)),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .with_columns(C.claim_pk_expr().alias("_claim_pk"))
    )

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
        # 정비소 코드. FS 와 동일하게 dealer_number 가 없는 원천이 섞일 수 있어
        # first() 대신 첫 non-null 을 쓴다.
        pl.col("dealer_number").drop_nulls().first().alias("dealer_number"),
        pl.first("brand").alias("brand"),
        pl.first("warranty_start_date").alias("warranty_start_date"),
        pl.first("invoice_id").alias("invoice_id"),
        # Mail-sourced rows carry the attachment email date; legacy rows remain null
        # and use the historical fallback below.
        pl.max("invoice_date_override").alias("invoice_date_override"),
        pl.sum("labor_cost_tf100").alias("labor_cost_tf100"),
        pl.sum("part_cost_tf100").alias("part_cost_tf100"),
        pl.sum("extra_cost_tf100").alias("extra_cost_tf100"),
        pl.sum("total_cost_tf100").alias("total_cost_tf100"),
        pl.sum("labor_cost").alias("labor_cost"),
        pl.sum("part_cost").alias("part_cost"),
        pl.sum("extra_cost").alias("extra_cost"),
        pl.sum("total_cost").alias("total_cost"),
        pl.first("duration_in_days").alias("warranty_duration_days"),
    )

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
        # FS 와 동일 규약: Repair Shop FK 는 claim 의 브랜드별 customer_id 를 접두어로 쓴다.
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
        # 실제 전표번호(Belastungsnummer)
        pl.col("invoice_id").alias(WarrantyClaim.invoice_id),
        # Mail attachments use their email date. The constant remains only as a
        # backwards-compatible fallback for the current legacy singleton.
        pl.coalesce(
            pl.col("invoice_date_override"),
            pl.lit(C.INVOICE_DATE, dtype=pl.Date),
        ).alias(WarrantyClaim.invoice_date),
        pl.col("project").alias(WarrantyClaim.project),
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
        # voc_code: VW FA 원천에 VOC 코드 없음 → null
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc_code),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.state),
        pl.col(WarrantyClaim.repair_shop_id),
        repair_shop_pk_expr(pl.col("customer_id")).alias(WarrantyClaim.repair_shop_pk),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.invoice_filename),
        # NOTE: 원천 warranty_duration_days(LAUFZEIT) 는 표준 WarrantyClaim 스키마 외
        # 컬럼이므로 FA WC 출력에서는 제외한다. (위 협의 TF 버킷 계산은 aggregated 의
        # warranty_duration_days 집계를 그대로 사용하므로 집계 자체는 유지된다.)
        # FA warranty_out 은 FS WC 의 authoritative 값을 조회하며, FA 는 날짜 fallback 이
        # authoritative 와 동일(실측 확인)하므로 FA WC 에 이 컬럼이 없어도 OOW 판정 불변.
    ).collect()

    output_dataset.write_table(result)
