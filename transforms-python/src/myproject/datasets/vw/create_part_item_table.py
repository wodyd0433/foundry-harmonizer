"""VW Claim Part Item — 1 row per VW Harmonized line with a mounted part.

각 VW Harmonized row 가 부품 정보 (``mounted_part``) 를 갖는 경우 1개의
ClaimPartItem 행으로 projection. part_cost / part_qty 가 0 인 행도 포함 (정의서
Validation #10 / #11 의 검사 대상이 되어야 함).

[TF 변환 — 협의(negotiated) TF]
- ``part_cost`` (no suffix) = TF=100 gross ← ``part_cost_tf100``.
- ``part_cost_tf`` = gross × ``_effective_tf``. ``_effective_tf`` =
  coalesce(협의 TF율(brand·project·category·보증연차버킷), abs(tf)/100).
  1-2년차 0.6 / 3-4년차 0.215 (VW Negotiated TF Rate 마스터), 5년+·미상은 raw
  abs(tf)/100 (= 기존 post-TF 와 동일). ``technical_factor`` = ``_effective_tf``.
  → Warranty Claim / Repair Event 의 협의 TF 와 라인 단위까지 일관.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.claim_part_item import ClaimPartItem
from . import _constants as C


@transform.using(
    # VW Claim Part Item
    output_dataset=Output(
        "ri.foundry.main.dataset.178b8b2a-bc9d-4bea-b3d7-a81ff28f59ea",
        checks=ClaimPartItem.checks(),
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
        .filter(
            pl.col("vin").is_not_null()
            & pl.col("repair_date").is_not_null()
            & pl.col("mounted_part").is_not_null()
        )
        .with_columns(
            C.claim_pk_expr(invoice_scope_col="invoice_id_override").alias("_claim_pk"),
            C.line_seq_pk_expr().alias("_line_pk"),
            (pl.col("tf").cast(pl.Float64).abs() / 100.0).alias("_tf_decimal"),
            pl.col("project").alias("_project"),
        )
    )

    # 협의 effective TF 부여 (cost_tf = cost_tf100 × _effective_tf, technical_factor = _effective_tf).
    result = (
        C.add_negotiated_effective_tf(enriched, negotiated_tf_master.polars(lazy=True))
        .select(
            # item PK 는 라인 고유 키(_line_pk)+suffix. claim_pk 는 claim 단위(대리점)라
            # 한 claim 안에서 라인마다 중복되므로 item PK 로 쓸 수 없음.
            (pl.col("_line_pk") + pl.lit("-PART")).alias(
                ClaimPartItem.claim_part_item_pk
            ),
            pl.col("_claim_pk").alias(ClaimPartItem.claim_pk),
            pl.col("vin").alias(ClaimPartItem.vin),
            pl.col("customer_id").alias(ClaimPartItem.customer_id),
            pl.col("mounted_part").alias(ClaimPartItem.part_number),
            # VW Harmonized 에 부품 설명 컬럼 없음 (raw 의 Teilebezeichnung 은
            # 향후 Downloader 보강 시 채울 수 있음).
            pl.lit(None, dtype=pl.Utf8).alias(ClaimPartItem.part_description),
            pl.col("part_qty").alias(ClaimPartItem.quantity),
            pl.col("part_cost_tf100").alias(ClaimPartItem.part_cost),
            pl.lit(C.DEFAULT_CURRENCY).alias(ClaimPartItem.currency_code),
            fx.alias(ClaimPartItem.exchange_rate_to_usd),
            (pl.col("part_cost_tf100") * fx).alias(ClaimPartItem.part_cost_usd),
            # VW Harmonized 에 invoice_date 없음 → paid_date null
            pl.lit(None, dtype=pl.Date).alias(ClaimPartItem.paid_date),
            # 협의 TF (5년+·미상은 raw abs(tf)/100)
            pl.col("_effective_tf").alias(ClaimPartItem.technical_factor),
            (pl.col("part_cost_tf100") * pl.col("_effective_tf")).alias(
                ClaimPartItem.part_cost_tf
            ),
            (pl.col("part_cost_tf100") * pl.col("_effective_tf") * fx).alias(
                ClaimPartItem.part_cost_usd_tf
            ),
            pl.col("_project").alias(ClaimPartItem.project),
            pl.lit(C.COMPONENT).alias(ClaimPartItem.component),
        )
        .collect()
    )

    output_dataset.write_table(result)
