"""VW Harmonized Claim Grain — 대리점(KTSL) 라인을 claim 단위로 묶은 최종 데이터셋.

VW Harmonized 는 소스가 섞인 **혼합 grain** 이다:
  - 대리점(KTSL, ``is_dealership=true``): 한 claim 을 부품/공임 라인 ~30개로 분할(라인 단위).
  - 본사(BatterieModule / LGP_TPI, ``is_dealership=false``): 이미 claim 단위 1행.

이 transform 은 grain 을 **claim 단위로 일원화**하되, 다음 원칙을 지킨다.

규칙
-----
1. **대리점(KTSL) 행만** ``claim_group_key`` (="vin|repair_date|claim_key") 로 group_by.
   - 비용(post-TF) / 비용(tf100) / labor_hour / part_qty : SUM
   - 정적 컬럼(vin, model, 날짜, mileage, dealer 등) : first()
   - ``module_qty`` (= 모듈 라인 part_qty 합) 별도 보존 + 모듈 PN/PJT(demounted_pjt /
     mounted_pjt, demounted_part / mounted_part) 보존 → 추후 모듈 검증 룰이 사용.
   - tf : 라인마다 달라 집계 후 단일 값이 의미 없으므로 null (비용은 tf100 로 보존).

2. **본사(비대리점) 행은 절대 묶지 않고 row 단위 그대로 passthrough** 하여 downstream
   까지 전파한다. 특히 LGP_TPI 의 취소/재청구(reversal, ±) 행 이력을 끝까지 보존한다.

3. 결과 = (대리점 grouped) ∪ (본사 passthrough). VW Harmonized 는 라인 단위 그대로
   두고(비파괴) 이 데이터셋을 신규 산출 → 추후 검증 룰이 이 데이터셋을 입력으로 사용.

비고
-----
- ``claim_pk`` = "VW-{vin}-{repair_date}-{claim_key}" (claim 식별자).
  대리점 grouped 행은 claim_pk 가 유일하지만, 본사 reversal 행은 동일 claim_key 를
  공유하므로 claim_pk 가 중복될 수 있다(이력 보존 의도) → claim_pk 에 PK 제약을 두지 않음.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.customer import Customer

# claim 단위 최종 스키마 (claim_pk 는 마지막에 prepend).
_FINAL_COLUMNS = [
    "claim_group_key",
    "claim_key",
    "vin",
    "model",
    "production_date",
    "warranty_start_date",
    "repair_date",
    "duration_in_days",
    "used_car_warranty",
    "mileage",
    "tpi",
    "kdnr",
    "defect_type",
    "demounted_part",
    "mounted_part",
    "part_qty",
    "module_qty",
    "country_code",
    "dealer_number",
    "tf",
    "part_cost",
    "labor_cost",
    "extra_cost",
    "total_cost",
    "part_cost_tf100",
    "labor_cost_tf100",
    "extra_cost_tf100",
    "total_cost_tf100",
    "labor_hour",
    "data_source",
    "repair_event_pk",
    "demounted_pjt",
    "mounted_pjt",
    "is_dealership",
]


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/"
        "VW Harmonized Claim Grain"
    ),
    vw_harmonized=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Harmonized"
    ),
)
def compute(
    vw_harmonized: LightweightInput,
    output_dataset: LightweightOutput,
) -> None:
    """VW Harmonized → claim 단위 일원화 (대리점 group, 본사 passthrough)."""
    df = vw_harmonized.polars(lazy=True).with_columns(
        # 모듈 라인(demounted_pjt 매칭됨)의 part_qty → module_qty (그 외 0)
        pl.when(pl.col("demounted_pjt").is_not_null())
        .then(pl.col("part_qty").fill_null(0))
        .otherwise(0)
        .cast(pl.Int64)
        .alias("module_qty")
    )

    is_dealer = pl.col("is_dealership").fill_null(False)
    dealership = df.filter(is_dealer)
    head_office = df.filter(~is_dealer)

    # ---- 대리점(KTSL): claim_group_key 단위 집계 ----
    grouped = dealership.group_by("claim_group_key").agg(
        pl.first("claim_key").alias("claim_key"),
        pl.first("vin").alias("vin"),
        pl.first("model").alias("model"),
        pl.first("production_date").alias("production_date"),
        pl.first("warranty_start_date").alias("warranty_start_date"),
        pl.first("repair_date").alias("repair_date"),
        pl.first("duration_in_days").alias("duration_in_days"),
        pl.first("used_car_warranty").alias("used_car_warranty"),
        pl.first("mileage").alias("mileage"),
        pl.first("tpi").alias("tpi"),
        pl.first("kdnr").alias("kdnr"),
        pl.first("defect_type").alias("defect_type"),
        # 모듈 부품번호(모듈 라인의 것)만 보존
        pl.col("demounted_part")
        .filter(pl.col("demounted_pjt").is_not_null())
        .first()
        .alias("demounted_part"),
        pl.col("mounted_part")
        .filter(pl.col("mounted_pjt").is_not_null())
        .first()
        .alias("mounted_part"),
        pl.col("part_qty").sum().alias("part_qty"),
        pl.col("module_qty").sum().alias("module_qty"),
        pl.first("country_code").alias("country_code"),
        pl.first("dealer_number").alias("dealer_number"),
        # tf 는 라인마다 다를 수 있어 집계 후 의미 없음 → null (비용은 tf100 로 보존)
        pl.lit(None, dtype=pl.Int64).alias("tf"),
        pl.col("part_cost").sum().alias("part_cost"),
        pl.col("labor_cost").sum().alias("labor_cost"),
        pl.col("extra_cost").sum().alias("extra_cost"),
        pl.col("total_cost").sum().alias("total_cost"),
        pl.col("part_cost_tf100").sum().alias("part_cost_tf100"),
        pl.col("labor_cost_tf100").sum().alias("labor_cost_tf100"),
        pl.col("extra_cost_tf100").sum().alias("extra_cost_tf100"),
        pl.col("total_cost_tf100").sum().alias("total_cost_tf100"),
        pl.col("labor_hour").sum().alias("labor_hour"),
        pl.first("data_source").alias("data_source"),
        pl.first("repair_event_pk").alias("repair_event_pk"),
        # 모듈 PJT 쌍 보존 (invalid_module 룰용): 그룹 안 non-null 첫 값
        pl.col("demounted_pjt").drop_nulls().first().alias("demounted_pjt"),
        pl.col("mounted_pjt").drop_nulls().first().alias("mounted_pjt"),
        pl.first("is_dealership").alias("is_dealership"),
    ).select(_FINAL_COLUMNS)

    # ---- 본사(BatterieModule / LGP_TPI): row 단위 그대로 passthrough ----
    # reversal(±) 행 등 모든 이력을 보존한 채 downstream 으로 전파.
    head = head_office.select(_FINAL_COLUMNS)

    combined = (
        pl.concat([grouped, head], how="vertical")
        .with_columns(
            pl.concat_str(
                [
                    pl.lit(Customer.VW + "-"),
                    pl.col("vin"),
                    pl.lit("-"),
                    pl.col("repair_date").cast(pl.Utf8),
                    pl.lit("-"),
                    pl.col("claim_key"),
                ]
            ).alias("claim_pk")
        )
        .select(["claim_pk", *_FINAL_COLUMNS])
    )

    output_dataset.write_table(combined)
