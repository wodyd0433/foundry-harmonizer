"""VW FA Harmonized — VW_FA_Combined → Harmonizer 전처리 (category="Action").

FS ``vw/create_harmonized_table`` 와 동일 로직:
  1. PK 생성용 필수 키(vin/repair_date) null 행 제거
  2. customer_id = VW_{brand}
  3. TF=100 역산 cost (*_cost_tf100 = cost / (abs(tf)/100); tf null/0 → 100 간주)
  4. repair_event_pk = {customer_id}-{vin}-{repair_date}-Action
  5. demounted_pjt / mounted_pjt (PN→PJT 마스터 line 단위 조회)
차이: category="Action", 실제 전표번호(invoice_id) 통과 보존.
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from . import _constants as C

_DEFAULT_TF_PERCENT = 100.0


def _back_calculate_to_tf100(cost_col: str) -> pl.Expr:
    """cost(post-TF) → TF=100 기준 역산. reversal 상계를 위해 abs(tf) 사용, tf null/0→100."""
    safe_tf = (
        pl.when(pl.col("tf").is_null() | (pl.col("tf") == 0))
        .then(pl.lit(_DEFAULT_TF_PERCENT))
        .otherwise(pl.col("tf").cast(pl.Float64).abs())
    )
    return pl.col(cost_col).cast(pl.Float64) / (safe_tf / 100.0)


@transform.using(
    output_dataset=Output(C.OUTPUT_HARMONIZED),
    vw_fa_combined=Input(C.VW_FA_COMBINED_RID),
    module_pn_master=Input(C.MODULE_PN_MASTER_PATH),
)
def compute(
    vw_fa_combined: LightweightInput,
    module_pn_master: LightweightInput,
    output_dataset: LightweightOutput,
) -> None:
    base = vw_fa_combined.polars(lazy=True).filter(
        pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null()
    )
    df = base.with_columns(
        pl.col("country_ISO_alpha2").cast(pl.Utf8, strict=False).alias("country_ISO_alpha2"),
        pl.col("country_name").cast(pl.Utf8, strict=False).alias("country_name"),
        # customer_id = VW_{brand}
        C.customer_id_expr(base).alias("customer_id"),
        # TF=100 역산 cost
        _back_calculate_to_tf100("part_cost").alias("part_cost_tf100"),
        _back_calculate_to_tf100("labor_cost").alias("labor_cost_tf100"),
        _back_calculate_to_tf100("extra_cost").alias("extra_cost_tf100"),
        _back_calculate_to_tf100("total_cost").alias("total_cost_tf100"),
    ).with_columns(
        # repair_event_pk = {customer_id}-{vin}-{repair_date}-Action (Option X)
        C.repair_event_pk_expr().alias("repair_event_pk"),
    )
    # demounted_pjt / mounted_pjt (line 단위 PN→PJT)
    df = C.add_demounted_mounted_pjt(df, module_pn_master.polars(lazy=True))
    output_dataset.write_table(df)
