"""VW FA Claim Part Item — FS create_part_item_table 재사용 (category="Action").

입력: VW FA Harmonized. 로직 FS 동일 — 라인 단위(1행=1부품), part_cost/qty 0 포함,
협의 effective TF(부품: cost_tf = cost_tf100 × _effective_tf). PK 는 line_seq_pk(-Action)+-PART.
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ....schemas.claim_part_item import ClaimPartItem
from . import _constants as C


@transform.using(
    output_dataset=Output(C.OUTPUT_CLAIM_PART_ITEM, checks=ClaimPartItem.checks()),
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
        .filter(
            pl.col("vin").is_not_null()
            & pl.col("repair_date").is_not_null()
            & pl.col("mounted_part").is_not_null()
        )
        .with_columns(
            C.claim_pk_expr().alias("_claim_pk"),
            C.line_seq_pk_expr().alias("_line_pk"),
            (pl.col("tf").cast(pl.Float64).abs() / 100.0).alias("_tf_decimal"),
            pl.col("project").alias("_project"),
        )
    )
    result = (
        C.add_negotiated_effective_tf(enriched, negotiated_tf_master.polars(lazy=True))
        .select(
            (pl.col("_line_pk") + pl.lit("-PART")).alias(ClaimPartItem.claim_part_item_pk),
            pl.col("_claim_pk").alias(ClaimPartItem.claim_pk),
            pl.col("vin").alias(ClaimPartItem.vin),
            pl.col("customer_id").alias(ClaimPartItem.customer_id),
            pl.col("mounted_part").alias(ClaimPartItem.part_number),
            pl.lit(None, dtype=pl.Utf8).alias(ClaimPartItem.part_description),
            pl.col("part_qty").alias(ClaimPartItem.quantity),
            pl.col("part_cost_tf100").alias(ClaimPartItem.part_cost),
            pl.lit(C.DEFAULT_CURRENCY).alias(ClaimPartItem.currency_code),
            fx.alias(ClaimPartItem.exchange_rate_to_usd),
            (pl.col("part_cost_tf100") * fx).alias(ClaimPartItem.part_cost_usd),
            pl.lit(None, dtype=pl.Date).alias(ClaimPartItem.paid_date),
            pl.col("_effective_tf").alias(ClaimPartItem.technical_factor),
            (pl.col("part_cost_tf100") * pl.col("_effective_tf")).alias(ClaimPartItem.part_cost_tf),
            (pl.col("part_cost_tf100") * pl.col("_effective_tf") * fx).alias(ClaimPartItem.part_cost_usd_tf),
            pl.col("_project").alias(ClaimPartItem.project),
            pl.lit(C.COMPONENT).alias(ClaimPartItem.component),
        )
        .collect()
    )
    output_dataset.write_table(result)
