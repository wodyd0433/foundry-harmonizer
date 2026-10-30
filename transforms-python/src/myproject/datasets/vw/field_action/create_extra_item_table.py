"""VW FA Claim Extra Item — FS create_extra_item_table 재사용 (category="Action").

입력: VW FA Harmonized. extra_cost != 0 인 라인만 projection. extra_code='OTHER' 합성.
협의 effective TF 적용.
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ....schemas.claim_extra_item import ClaimExtraItem
from . import _constants as C


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.e5984412-96c3-4646-ae40-d7af894e3d1d", checks=ClaimExtraItem.checks()),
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
        .filter(
            pl.col("vin").is_not_null()
            & pl.col("repair_date").is_not_null()
            & (pl.col("extra_cost") != 0)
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
            (pl.col("_line_pk") + pl.lit("-EXTRA")).alias(ClaimExtraItem.claim_extra_item_pk),
            pl.col("_claim_pk").alias(ClaimExtraItem.claim_pk),
            pl.col("vin").alias(ClaimExtraItem.vin),
            pl.col("customer_id").alias(ClaimExtraItem.customer_id),
            pl.lit(C.EXTRA_CODE).alias(ClaimExtraItem.extra_code),
            pl.lit(None, dtype=pl.Utf8).alias(ClaimExtraItem.extra_description),
            pl.col("extra_cost_tf100").alias(ClaimExtraItem.extra_cost),
            pl.lit(C.DEFAULT_CURRENCY).alias(ClaimExtraItem.currency_code),
            fx.alias(ClaimExtraItem.exchange_rate_to_usd),
            (pl.col("extra_cost_tf100") * fx).alias(ClaimExtraItem.extra_cost_usd),
            pl.lit(None, dtype=pl.Date).alias(ClaimExtraItem.paid_date),
            pl.col("_effective_tf").alias(ClaimExtraItem.technical_factor),
            (pl.col("extra_cost_tf100") * pl.col("_effective_tf")).alias(ClaimExtraItem.extra_cost_tf),
            (pl.col("extra_cost_tf100") * pl.col("_effective_tf") * fx).alias(ClaimExtraItem.extra_cost_usd_tf),
            pl.col("_project").alias(ClaimExtraItem.project),
            pl.lit(C.COMPONENT).alias(ClaimExtraItem.component),
        )
        .collect()
    )
    output_dataset.write_table(result)
