"""VW Claim Labor Item — 1 row per VW Harmonized line with labor info.

VW Harmonized 의 ``labor_hour`` 또는 ``labor_cost`` 가 0 이 아닌 행, 또는 0 이라도
오청구 의심으로 검증 대상 (Validation #12 / #23) 이 되어야 하므로 vin/repair_date
가 있는 모든 행을 항상 포함한다.

VW raw 에는 별도의 ``labor_code`` 가 없으므로 Volvo 컨벤션 (``"labor"`` literal) 을
따른다 — schema 의 ``labor_code`` non-null 체크를 만족하기 위한 합성값.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.claim_labor_item import ClaimLaborItem
from ...schemas.customer import Customer
from . import _constants as C


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Claim Labor Item",
        checks=ClaimLaborItem.checks(),
    ),
    vw_harmonized=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Harmonized"
    ),
    module_pn_master=Input(C.MODULE_PN_MASTER_PATH),
)
def compute(
    output_dataset: LightweightOutput,
    vw_harmonized: LightweightInput,
    module_pn_master: LightweightInput,
) -> None:
    fx = pl.lit(C.DEFAULT_EXCHANGE_RATE_TO_USD)

    # PK 는 모든 item transform 에서 동일 source row 가 같은 값을 갖도록 filter
    # 이전에 부여 (create_warranty_table.py 의 동일 패턴 참조).
    result = (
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
            # cost_per_hour = labor_cost_tf100 / labor_hour (단, labor_hour > 0 일 때)
            pl.when(pl.col("labor_hour") > 0)
            .then(pl.col("labor_cost_tf100") / pl.col("labor_hour"))
            .otherwise(None)
            .alias("_cost_per_hour"),
        )
        .select(
            # item PK 는 라인 고유 키(_line_pk)+suffix (claim_pk 는 claim 단위라 라인 중복)
            (pl.col("_line_pk") + pl.lit("-LABOR")).alias(
                ClaimLaborItem.claim_labor_item_pk
            ),
            pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
            pl.col("vin").alias(ClaimLaborItem.vin),
            pl.lit(Customer.VW).alias(ClaimLaborItem.customer_id),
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
            pl.col("_tf_decimal").alias(ClaimLaborItem.technical_factor),
            pl.col("labor_cost").alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("labor_cost") * fx).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.col("_project").alias(ClaimLaborItem.project),
            pl.lit(C.COMPONENT).alias(ClaimLaborItem.component),
        )
        .collect()
    )

    output_dataset.write_table(result)
