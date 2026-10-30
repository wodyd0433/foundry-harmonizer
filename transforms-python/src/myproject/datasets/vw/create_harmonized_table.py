"""VW Harmonized Table — Harmonizer 온톨로지 연결 전처리.

VW Downloader 가 생성한 `VW_combined` (BatterieModule + KTSL_S435 + LGP_TPI 통합본)
을 입력으로 받아, 품질 AX 팀 파이프라인 정의서의 Harmonizer 단계 처리를 수행한다.

적용되는 규칙
---------------
1. **Unique ID (VIN + Repair Date) 생성**
   - 형식: `{Customer.VW}-{vin}-{repair_date}`  (Volvo / BMW 등 기존 고객사 PK 컨벤션 동일)
   - 딜러십 raw 데이터 / 상계 (reversal) 행을 같은 repair event 로 묶기 위한 키
   - vin / repair_date 가 null 인 행은 PK 생성 불가 → drop

2. **TF 적용 전으로 비용 역산 (TF=100 환산)**
   - 원본 VW Downloader 의 cost 컬럼 (`Materialkosten`/`Montagekosten`/`Nebenkosten`/`Belastungswert`) 은
     이미 Technischer Faktor 가 적용된 청구 금액이다.
   - 정의서 요건: TF=100 (전액 귀책) 시 비용으로 역산한 값을 별도 컬럼으로 보존.
   - 수식:  ``cost_tf100 = cost / (tf / 100)``
       - tf 가 null 또는 0 인 경우: 정의서 규칙에 따라 TF=100 으로 간주 (즉 cost 그대로 사용)
   - 추가되는 컬럼 (정의서 명명 그대로):
       * ``part_cost_tf100``
       * ``labor_cost_tf100``
       * ``extra_cost_tf100``   (정의서의 ``Other_Cost_TF100`` 에 대응)
       * ``total_cost_tf100``

4. **모듈 PN → PJT 조회 (demounted_pjt / mounted_pjt)**
   - 탈거/장착 부품 번호를 각각 PN→PJT 마스터로 조회하여 line 단위 PJT 두 컬럼 부여.
   - ``vw_invalid_module_claim`` validation rule 이 교체 전후 PJT 일치 여부 및
     비-LGES 부품 여부를 판정하는 근거.
   - part 가 null 이거나 master 에 없으면 해당 pjt 는 null.

3. 기존 컬럼은 그대로 보존하고, 위의 새 컬럼만 부가한다.
   - 원본 cost 컬럼은 "post-TF (실제 청구)" 의미를 그대로 유지한다.
   - 다운스트림 Harmonizer transform 들이 표준 스키마 (RepairEvent / WarrantyClaim /
     ClaimPartItem / ClaimLaborItem / ClaimExtraItem) 로 project 할 때,
     스키마 컨벤션상  ``cost`` (no suffix) = TF=100 raw → ``*_tf100`` 매핑,
     ``cost_tf`` = post-TF → 원본 cost 매핑.

다음 단계 (out of scope)
---------------------------
- repair_event 레벨 aggregation (group_by repair_event_pk)
- 통화 변환 (currency_code, exchange_rate_to_usd, *_usd)
- 표준 스키마 (RepairEvent / WarrantyClaim 등) 출력
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from . import _constants as C


# 정의서 규칙: TF 컬럼이 없거나 null/0 인 경우 100% 로 간주
_DEFAULT_TF_PERCENT = 100.0


def _back_calculate_to_tf100(cost_col: str) -> pl.Expr:
    """cost (post-TF) 를 TF=100 (TF 미적용) 기준으로 역산.

    공식: ``cost_tf100 = cost / (abs(tf) / 100)``

    *abs(tf)* 사용 이유 — reversal/상계 행 처리:
        VW(LGP_TPI) 데이터에는 동일 claim 의 양수 행과 음수 행이 짝을 이루는
        reversal/credit 패턴이 존재한다. 이 경우 cost 와 tf 가 **동시에**
        부호 반전 (예: tf=97 ↔ tf=-97, cost=2010 ↔ cost=-2010) 으로 인코딩되어 있다.
        단순히 ``cost / (tf/100)`` 로 나누면 두 행 모두 양수가 되어 합산 시 상쇄되지
        않는 문제가 있다. ``abs(tf)`` 를 사용하면 cost 의 부호를 그대로 보존하여
        원본 + reversal 행이 합산 시 0 으로 정확히 상쇄된다.

    tf null / 0 인 경우: 정의서 규칙에 따라 TF=100 으로 간주하여 cost 를 그대로 반환.
    """
    safe_tf = (
        pl.when(pl.col("tf").is_null() | (pl.col("tf") == 0))
        .then(pl.lit(_DEFAULT_TF_PERCENT))
        .otherwise(pl.col("tf").cast(pl.Float64).abs())
    )
    return pl.col(cost_col).cast(pl.Float64) / (safe_tf / 100.0)


@transform.using(
    # VW Harmonized
    output_dataset=Output(
        "ri.foundry.main.dataset.df64217a-2f97-4389-879e-0a426ed52298"
    ),
    # VW_combined
    vw_combined=Input(
        "ri.foundry.main.dataset.7b5c8bfa-f8cc-4436-a736-09d6b01b57d3"
    ),
    module_pn_master=Input("ri.foundry.main.dataset.73164a57-a637-44e7-ba0c-8f1b7d63fad5"),
)
def compute(
    vw_combined: LightweightInput,
    module_pn_master: LightweightInput,
    output_dataset: LightweightOutput,
) -> None:
    """VW_combined → VW Harmonized 변환."""
    base = vw_combined.polars(lazy=True).filter(
        # PK 생성을 위해 필수 키 컬럼 null 행 제거
        pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null()
    )
    df = base.with_columns(
        # Propagate the standardized country fields explicitly through this
        # intermediate; downstream Warranty Claim aggregates both columns.
        pl.col("country_ISO_alpha2").cast(pl.Utf8, strict=False).alias("country_ISO_alpha2"),
        pl.col("country_name").cast(pl.Utf8, strict=False).alias("country_name"),
        # ---- 1. Phase 2: customer_id = "VW_{brand}" (VW_VW/VW_AUDI/VW_SKODA/VW_SEAT) ----
        C.customer_id_expr(base).alias("customer_id"),
        # ---- 2. TF=100 으로 역산한 cost 컬럼들 ----
        _back_calculate_to_tf100("part_cost").alias("part_cost_tf100"),
        _back_calculate_to_tf100("labor_cost").alias("labor_cost_tf100"),
        _back_calculate_to_tf100("extra_cost").alias("extra_cost_tf100"),
        _back_calculate_to_tf100("total_cost").alias("total_cost_tf100"),
    ).with_columns(
        # ---- 3. Unique ID (PK): "{customer_id}-{vin}-{repair_date}-{category}" ----
        # category(FA=Specific) suffix 로 FA/FG 를 서로 다른 repair event 로 구분(Option X).
        C.repair_event_pk_expr().alias("repair_event_pk"),
    )

    # ---- 4. demounted_pjt / mounted_pjt (PN→PJT 마스터 line 단위 조회) ----
    df = C.add_demounted_mounted_pjt(df, module_pn_master.polars(lazy=True))

    output_dataset.write_table(df)
