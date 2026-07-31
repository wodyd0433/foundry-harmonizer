"""VW FA Claim Labor Item — FS create_labor_item_table 재사용 (category="Action").

입력: VW FA Harmonized. 라인 단위(1행=1공임), vin/repair_date 있는 모든 행 포함
(zero labor 검증 대상). labor_code = 'labor' 합성. 협의 effective TF 적용.
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ....schemas.claim_labor_item import ClaimLaborItem
from . import _constants as C


@transform.using(
    output_dataset=Output(C.OUTPUT_CLAIM_LABOR_ITEM, checks=ClaimLaborItem.checks()),
    vw_harmonized=Input(C.OUTPUT_HARMONIZED),
    module_pn_master=Input(C.MODULE_PN_MASTER_PATH),
    negotiated_tf_master=Input(C.NEGOTIATED_TF_MASTER_PATH),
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
        .with_columns(
            C.claim_pk_expr().alias("_claim_pk"),
            C.line_seq_pk_expr().alias("_line_pk"),
            (pl.col("tf").cast(pl.Float64).abs() / 100.0).alias("_tf_decimal"),
            pl.col("project").alias("_project"),
            pl.when(pl.col("labor_hour") > 0)
            .then(pl.col("labor_cost_tf100") / pl.col("labor_hour"))
            .otherwise(None)
            .alias("_cost_per_hour"),
        )
    )
    result = (
        C.add_negotiated_effective_tf(enriched, negotiated_tf_master.polars(lazy=True))
        .select(
            (pl.col("_line_pk") + pl.lit("-LABOR")).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
            pl.col("vin").alias(ClaimLaborItem.vin),
            pl.col("customer_id").alias(ClaimLaborItem.customer_id),
            pl.lit(C.LABOR_CODE).alias(ClaimLaborItem.labor_code),
            pl.lit(None, dtype=pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("labor_hour").alias(ClaimLaborItem.labor_hours),
            pl.col("labor_cost_tf100").alias(ClaimLaborItem.labor_cost),
            pl.col("_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit(C.DEFAULT_CURRENCY).alias(ClaimLaborItem.currency_code),
            fx.alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("labor_cost_tf100") * fx).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None, dtype=pl.Date).alias(ClaimLaborItem.paid_date),
            pl.col("_effective_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("labor_cost_tf100") * pl.col("_effective_tf")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("labor_cost_tf100") * pl.col("_effective_tf") * fx).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.col("_project").alias(ClaimLaborItem.project),
            pl.lit(C.COMPONENT).alias(ClaimLaborItem.component),
        )
        .collect()
    )
    output_dataset.write_table(result)
