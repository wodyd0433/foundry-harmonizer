"""VW 모듈 공통 상수.

VW Harmonized 의 cost 매핑 및 PK 구성에 관한 컨벤션을 한 곳에 모음.
모든 값은 다른 고객사 (`bmw/`, `fca/`, `jlr/`, `psa/`, `gm/`, `volvo/`, `rsa/`,
`pag/`, `hkmc/`) 의 기존 코드를 직접 grep 으로 검증한 컨벤션을 따른다.

[Cost 컬럼 매핑 — VW Harmonized → 표준 스키마]
- VW Harmonized 의 `part_cost`/`labor_cost`/`extra_cost`/`total_cost` 는 **post-TF
  실제 청구액** (= 표준 스키마의 `*_cost_tf` 에 대응).
- VW Harmonized 의 `part_cost_tf100`/.../`total_cost_tf100` 는 **TF=100 raw cost**
  (= 표준 스키마의 `*_cost` (no suffix) 에 대응).
- VW 의 `tf` 는 백분율 (예: 97), Volvo 의 `tf` 는 decimal (예: 0.97) 임에 주의.

[Currency / 환율]
- VW 는 European OEM 의 EUR 청구를 가정.
- ``exchange_rate_to_usd`` 는 JLR (GBP→USD 고정 1.30) 패턴을 따라 **고정 1.08**
  (2023~2024 EUR→USD 평균) 사용. 향후 `Common/Request Currency API` 연동 시
  동적 환율로 보강 예정.

[Claim Category]
- 다른 고객사 실제 출력값 (master 데이터 검증):
    * Ford: "General" / "Action"  (소스 ``category1`` → TitleCase. 주석상의
            "Field General / Field Specific" 은 예시일 뿐 실제 데이터에 없음)
    * GM: "General" / "Action-Battery" / "Action-Dealer"
    * Volvo / PAG / RSA: "General" 단일값
- 컨벤션: ``Field`` 접두어를 붙이지 않음. "Action" / "General" / 그 외 단순값.
- VW 데이터는 Field Action 유형이지만 컨벤션에 맞춰 ``"Action"`` 사용
  (향후 General 데이터가 추가되면 입력 데이터 기반으로 동적 분류 검토).

[Component]
- 다른 고객사 사용 값 (검증됨): "Pack" (FCA/PSA), "Module" (Volvo), 데이터
  기반 동적값 (JLR/GM).
- VW 데이터는 **배터리 모듈** 단위 청구이므로 Volvo 와 동일한 ``"Module"`` 채택.

[Item 코드 (스키마 non-null 체크 만족용)]
- ``labor_code`` 다른 고객사 literal: "labor" (Volvo), "LABOR" (PSA),
  "labor_pack" (JLR). → Volvo 와 동일한 ``"labor"`` 채택.
- ``extra_code`` 다른 고객사 literal: "COURTESY"/"HANDLING"/"OTHER" (PSA 의미별
  분류). VW 의 ``Nebenkosten`` 은 단일 "기타 비용" 카테고리이므로 PSA 의
  ``"OTHER"`` 와 일관되게 ``"OTHER"`` 채택.

[Project]
- VW 의 TPI 번호 (예: "2071065/3") 의 ``/`` 앞 부분을 project ID 로 사용.
- TPI 가 없는 데이터셋(KTSL_S435) 은 fallback 값 사용.
"""

import polars as pl

# 통화 / 환율 (FX 마스터 연동 시 동적 환율로 교체)
DEFAULT_CURRENCY = "EUR"
DEFAULT_EXCHANGE_RATE_TO_USD = 1.08  # JLR 컨벤션 (GBP 1.30) 과 동일한 고정 환율 방식

# Mileage 단위 (VW 유럽 OEM, km 사용)
DEFAULT_MILEAGE_TYPE = "kilometer"

# Claim 분류 (Ford "General"/"Action" 컨벤션 — "Field" 접두어 없음)
CLAIM_CATEGORY = "Action"

# Component (Volvo "Module" 컨벤션과 일치)
COMPONENT = "Module"

# Item 코드 (각 다른 고객사 컨벤션과 일치)
LABOR_CODE = "labor"      # Volvo 동일
EXTRA_CODE = "OTHER"      # PSA 동일

# Project: TPI 의 "{number}/{sub}" 중 number 부분을 project ID 로 사용.
PROJECT_FALLBACK = "FIELD_ACTION_UNKNOWN"


def project_expr() -> pl.Expr:
    """TPI 에서 project ID 추출. ``"2071065/3"`` → ``"2071065"``."""
    return (
        pl.when(pl.col("tpi").is_not_null())
        .then(pl.col("tpi").str.split("/").list.first())
        .otherwise(pl.lit(PROJECT_FALLBACK))
    )


# PK 생성에서 동일 (vin, repair_date) 안의 행을 정렬할 때 사용할 컬럼.
# 모든 stable cost / part / claim_key / data_source 값을 정렬에 포함하여
# build 간 row 순서가 결정론적이게 한다.
_PK_SORT_COLUMNS = [
    "vin",
    "repair_date",
    "claim_key",
    "data_source",
    "tf",
    "total_cost",
    "part_cost",
    "labor_cost",
    "extra_cost",
    "demounted_part",
    "mounted_part",
]


def add_pk_columns(df: pl.LazyFrame) -> pl.LazyFrame:
    """PK 생성에 필요한 ``_row_seq`` 컬럼을 추가한다.

    VW Harmonized 의 source data (특히 KTSL_S435) 에는 동일 claim 안에서
    **완전 동일한 row 가 최대 19개까지 중복** 으로 들어 있는 케이스가 존재.
    이는 정의서 Validation #7 (Unique ID 기준 Pivot 중복 검증) 의 검사 대상
    이므로 dedup 으로 제거하면 안 되고, 별도의 row 로 보존해야 한다.

    PK 의 충돌을 방지하기 위해 ``(vin, repair_date)`` 그룹 내에서 deterministic
    한 sequence number ``_row_seq`` (1 부터 시작) 를 부여한다. sort 컬럼을
    명시하여 build 간 stability 를 보장.

    다른 고객사는 자연키 (Volvo 의 ``claim_number + period``, JLR 의
    ``Claim_ID + claim_category``) 를 사용하지만 VW raw 에는 line-level
    자연키가 없어 sort + cum_count 패턴을 사용한다.
    """
    return df.sort(_PK_SORT_COLUMNS).with_columns(
        pl.cum_count("vin").over(["vin", "repair_date"]).alias("_row_seq")
    )


def claim_pk_expr() -> pl.Expr:
    """WarrantyClaim.claim_pk 생성: 각 VW Harmonized 행 1개 = 1 claim_pk.

    형식: ``"VW-{vin}-{repair_date}-{_row_seq}"``
    선결 조건: ``add_pk_columns(df)`` 로 ``_row_seq`` 컬럼이 추가되어 있어야 함.
    """
    return pl.concat_str(
        [
            pl.lit("VW-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("repair_date").cast(pl.Utf8),
            pl.lit("-"),
            pl.col("_row_seq").cast(pl.Utf8),
        ]
    )
