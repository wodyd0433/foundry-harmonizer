"""VW Claim Labor Item — 1 row per VW Harmonized line with labor info.

VW Harmonized 의 ``labor_hour`` 또는 ``labor_cost`` 가 0 이 아닌 행, 또는 0 이라도
오청구 의심으로 검증 대상 (Validation #12 / #23) 이 되어야 하므로 vin/repair_date
가 있는 모든 행을 항상 포함한다.

VW raw 에는 별도의 ``labor_code`` 가 없으므로 Volvo 컨벤션 (``"labor"`` literal) 을
따른다 — schema 의 ``labor_code`` non-null 체크를 만족하기 위한 합성값.

[TF 변환 — 협의(negotiated) TF]
- ``labor_cost`` (no suffix) = TF=100 gross ← ``labor_cost_tf100``.
- ``labor_cost_tf`` = gross × ``_effective_tf`` (= coalesce(협의 TF율, abs(tf)/100)).
  1-2년차 0.6 / 3-4년차 0.215; 5년+·미상은 raw (기존 post-TF 와 동일).
  ``technical_factor`` = ``_effective_tf``. cost_per_hour 는 gross 기준 유지.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.claim_labor_item import ClaimLaborItem
from . import _constants as C


@transform.using(
    # VW Claim Labor Item
    output_dataset=Output(
        "ri.foundry.main.dataset.168f3509-1c33-4648-86b6-c1abe9d3b116",
        checks=ClaimLaborItem.checks(),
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

    # PK 는 모든 item transform 에서 동일 source row 가 같은 값을 갖도록 filter
    # 이전에 부여 (create_warranty_table.py 의 동일 패턴 참조).
    enriched = (
        C.apply_project_mapping(
            C.add_pk_columns(vw_harmonized.polars(lazy=True)),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .with_columns(
            C.claim_pk_expr(invoice_scope_col="invoice_id_override").alias("_claim_pk"),
            C.line_seq_pk_expr().alias("_line_pk"),
            (pl.col("tf").cast(pl.Float64).abs() / 100.0).alias("_tf_decimal"),
            pl.col("project").alias("_project"),
            # cost_per_hour = labor_cost_tf100 / labor_hour (단, labor_hour > 0 일 때)
            pl.when(pl.col("labor_hour") > 0)
            .then(pl.col("labor_cost_tf100") / pl.col("labor_hour"))
            .otherwise(None)
            .alias("_cost_per_hour"),
        )
    )

    # 협의 effective TF 부여 (cost_tf = cost_tf100 × _effective_tf, technical_factor = _effective_tf).
    result = (
        C.add_negotiated_effective_tf(enriched, negotiated_tf_master.polars(lazy=True))
        .select(
            # item PK 는 라인 고유 키(_line_pk)+suffix (claim_pk 는 claim 단위라 라인 중복)
            (pl.col("_line_pk") + pl.lit("-LABOR")).alias(
                ClaimLaborItem.claim_labor_item_pk
            ),
            pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
            pl.col("vin").alias(ClaimLaborItem.vin),
            pl.col("customer_id").alias(ClaimLaborItem.customer_id),
            pl.lit(C.LABOR_CODE).alias(ClaimLaborItem.labor_code),
            # VW Harmonized 에 노동 설명 컬럼 없음 (raw 의 Bezeichnung 은 향후
            # Downloader 보강 시 채울 수 있음).
            pl.lit(None, dtype=pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("labor_hour").alias(ClaimLaborItem.labor_hours),
            pl.col("labor_cost_tf100").alias(ClaimLaborItem.labor_cost),
            pl.col("_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit(C.DEFAULT_CURRENCY).alias(ClaimLaborItem.currency_code),
            fx.alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("labor_cost_tf100") * fx).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None, dtype=pl.Date).alias(ClaimLaborItem.paid_date),
            # 협의 TF (5년+·미상은 raw abs(tf)/100)
            pl.col("_effective_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("labor_cost_tf100") * pl.col("_effective_tf")).alias(
                ClaimLaborItem.labor_cost_tf
            ),
            (pl.col("labor_cost_tf100") * pl.col("_effective_tf") * fx).alias(
                ClaimLaborItem.labor_cost_usd_tf
            ),
            pl.col("_project").alias(ClaimLaborItem.project),
            pl.lit(C.COMPONENT).alias(ClaimLaborItem.component),
        )
        .collect()
    )

    output_dataset.write_table(result)
