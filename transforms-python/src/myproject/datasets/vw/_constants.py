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

[Project — Master 기반 PN→PJT 매핑]
- VW Field Action 은 3 개 차종 프로젝트로 구성: ``eUp`` / ``MEB`` / ``EVO``
  (접미사 없는 클린값; 제조사 구분은 customer_id ``VW_{brand}`` 가 담당).
- 도메인 담당자 제공 lookup master (``VW Module PN Project Master``) 의
  ``module_pn → pjt`` 매핑으로 분류.
- 입력 ``demounted_part`` (탈거된 모듈, 원래 차량 PJT 판단 근거) 우선,
  null 일 경우 ``mounted_part`` 사용.
- BatterieModule data_source 의 PN 어순 (``XXXXXX0Z1Y``) 은 표준 어순
  (``0Z1XXXXXXY``) 으로 normalize 후 join.
- 매핑 단위: ``repair_event_pk`` — 동일 event 안 어느 한 line item 이라도
  module match 가 있으면 그 event 전체에 동일 PJT 부여 (broadcast, 매칭 우선).
- 매핑 실패한 repair event (어느 line item 도 module match 0) 는 조회 키 유무로 2분할:
  ``"non_lges"`` (부품번호는 있으나 master 미등재 = LG 부품 아님) / ``"unmatched"``
  (탈/부착 부품번호 자체 없음). drop 하지 않고 downstream 까지 전파해
  validation rule 들이 추적 가능.
"""

from datetime import date

import polars as pl

# 통화 / 환율 (FX 마스터 연동 시 동적 환율로 교체)
DEFAULT_CURRENCY = "EUR"
DEFAULT_EXCHANGE_RATE_TO_USD = 1.08  # JLR 컨벤션 (GBP 1.30) 과 동일한 고정 환율 방식

# Mileage 단위 (VW 유럽 OEM, km 사용)
DEFAULT_MILEAGE_TYPE = "kilometer"

# 합성 invoice date. VW 원천에는 청구일이 없어 고정값을 사용한다. invoice_date 를 쓰는
# 모든 다운스트림(VW Warranty Claim / VW Invoice / VW Repair Event 의 latest_invoice_date)
# 이 이 단일 상수를 참조한다 — 값 drift 및 Repair Event 가 null 로 남아 ClaimGuard 까지
# invoice_date 가 전파되지 않던 문제의 재발을 방지한다.
INVOICE_DATE = date(2026, 2, 23)
# SKODA 는 VW 와 구분하기 위해 별도의 합성 invoice date 를 사용한다 (요청사항).
INVOICE_DATE_SKODA = date(2026, 3, 25)
# SEAT 도 VW/SKODA 와 구분되는 별도의 합성 invoice date 를 사용한다 (SKODA 와 동일 취지).
INVOICE_DATE_SEAT = date(2026, 3, 23)
# AUDI 도 별도의 합성 invoice date 를 사용한다 (VW/SKODA/SEAT 와 구분).
INVOICE_DATE_AUDI = date(2026, 3, 25)


def invoice_date_expr(brand_col: str = "brand") -> pl.Expr:
    """brand 별 합성 invoice date expr (Phase 2: project 접미사가 아니라 brand 기준).

    ``SKODA`` → 2026-03-25, ``SEAT`` → 2026-03-23, ``AUDI`` → 2026-03-25,
    그 외 (VW) → 2026-02-23. project 가 접미사 없는 클린값(MEB 등)이 되었으므로
    판정 근거를 원천 ``brand`` 컬럼으로 이동한다.
    """
    return (
        pl.when(pl.col(brand_col) == "SKODA")
        .then(pl.lit(INVOICE_DATE_SKODA))
        .when(pl.col(brand_col) == "SEAT")
        .then(pl.lit(INVOICE_DATE_SEAT))
        .when(pl.col(brand_col) == "AUDI")
        .then(pl.lit(INVOICE_DATE_AUDI))
        .otherwise(pl.lit(INVOICE_DATE))
    )

# Claim 분류. 현행 VW 파이프라인(구 "Field Action_Specific")은 Specific 으로 재분류.
# (폴더 02. Field Specific 및 협의 TF 마스터 category='Specific' 행과 정합. Action 은
#  별도 데이터 유입 시 03. Field Action 으로 분리 예정. General 은 별도 FG repo.)
CLAIM_CATEGORY = "Specific"

# Component (Volvo "Module" 컨벤션과 일치)
COMPONENT = "Module"

# Item 코드 (각 다른 고객사 컨벤션과 일치)
LABOR_CODE = "labor"      # Volvo 동일
EXTRA_CODE = "OTHER"      # PSA 동일

# Module PN → PJT lookup master (VW Module PN Project Master 데이터셋 RID).
# 경로 대신 RID 를 사용하여 데이터셋 rename/이동 시에도 안정적으로 참조한다.
MODULE_PN_MASTER_PATH = "ri.foundry.main.dataset.73164a57-a637-44e7-ba0c-8f1b7d63fad5"

# Master 매칭 실패한 repair event 에 부여할 project 값 (2분할). downstream 까지 전파되어
# validation rule 들이 이 청구도 검증/추적할 수 있다. 두 값 모두 접미사 없는 클린값이라
# clean_project_expr 에 영향받지 않는다.
#   - NON_LGES_PROJECT : 조회 키(부품번호)는 있으나 PN→PJT master 에 없음 → LG 부품 아님.
#   - UNMATCHED_PROJECT: 조회 키(탈/부착 부품번호) 자체가 없음 → 매칭할 PJT 가 없음.
NON_LGES_PROJECT = "non_lges"
UNMATCHED_PROJECT = "unmatched"

# 부품번호(매칭 키)가 없는 AUDI Field Specific claim 의 임시 기본 project.
# 신규 AUDI(Kulanz Details) 원천은 아직 Demounted/Mounted_Part 컬럼이 없어 PN 매칭이
# 불가하나, 기존 AUDI FS 는 100% MEB(동일 Q4 e-tron 차종)이므로 향후 부품번호 유입
# 전까지 기존 2개 데이터셋과 동일하게 MEB 로 간주한다(요청사항). 부품번호가 유입되면
# 정상 PN 매칭 경로가 우선하여 자연히 대체된다.
AUDI_NO_KEY_PROJECT = "MEB"

# ── 제조사 브랜드별 PJT 접미사 (VW Group: VW / SKODA) ──────────────────────────
# VW Downloader 가 각 행에 부여한 ``brand`` 컬럼(VW/SKODA)에 따라 master PJT 의
# 접미사(``_VW``)를 해당 브랜드로 치환한다. SKODA 는 VW 파이프라인을 그대로 타되
# 프로젝트명(접미사)으로만 구분되며 customer 는 VW 로 동일하다.
#   - brand == 'VW'    → 원본 그대로 (기존 VW 동작 불변): ``MEB_VW``
#   - brand == 'SKODA' → 접미사 치환: ``MEB_VW`` → ``MEB_SKODA``,
#                                     ``Invalid_VW`` → ``Invalid_SKODA``
# brand 컬럼이 없는(과거) 입력도 안전하게 VW 로 간주한다.
_BRAND_COLUMN = "brand"
_DEFAULT_BRAND = "VW"


def _brand_expr(claims_lazy: pl.LazyFrame) -> pl.Expr:
    """``brand`` 컬럼이 있으면 그 값(null→'VW')을, 없으면 'VW' 리터럴을 반환."""
    if _BRAND_COLUMN in claims_lazy.collect_schema().names():
        return pl.col(_BRAND_COLUMN).fill_null(_DEFAULT_BRAND)
    return pl.lit(_DEFAULT_BRAND)


def _apply_brand_suffix(project_col: str, brand: pl.Expr) -> pl.Expr:
    """PJT 의 ``_VW`` 접미사를 brand 로 치환 (brand=='VW' 이면 원본 그대로).

    master PJT / ``INVALID_PROJECT`` 는 모두 ``_VW`` 로 끝난다. brand 가 VW 가
    아니면(현재 SKODA) 접미사만 교체: ``MEB_VW`` → ``MEB_SKODA``. null (part
    미매칭) 은 그대로 null 로 보존된다.
    """
    stripped = pl.col(project_col).str.replace(r"_VW$", "")
    return (
        pl.when(brand == pl.lit(_DEFAULT_BRAND))
        .then(pl.col(project_col))
        .otherwise(stripped + pl.lit("_") + brand)
    )


# ── Phase 2: customer_id / clean project / category-suffixed PK ──────────────
# customer_id = "VW_{brand}" (VW_VW / VW_AUDI / VW_SKODA / VW_SEAT). project 는
# 접미사 없는 클린값(MEB/EVO/eUp/non_lges/unmatched). FA/FG(카테고리) 구분은 claim_category
# 컬럼 + 충돌 우려 PK 끝의 category suffix 로 표현한다(Option X: 카테고리별 별도 이벤트).
def customer_id_expr(claims_lazy: pl.LazyFrame) -> pl.Expr:
    """customer_id = 'VW_{brand}'. brand 컬럼 없으면 'VW_VW'."""
    return pl.lit("VW_") + _brand_expr(claims_lazy)


def clean_project_expr(project_col: str) -> pl.Expr:
    """project 의 brand 접미사(_VW/_SKODA/_SEAT/_AUDI) 제거 → 클린값.

    ``MEB_VW`` → ``MEB``, ``Invalid_VW`` → ``Invalid``. null 은 그대로 보존.
    """
    return pl.col(project_col).str.replace(r"_(VW|SKODA|SEAT|AUDI)$", "")


def repair_event_pk_expr(
    customer_id_col: str = "customer_id", category: str | None = None
) -> pl.Expr:
    """repair_event_pk = '{customer_id}-{vin}-{repair_date}-{category}' (Phase 2).

    category(FA=Specific) suffix 로 FA/FG 를 서로 다른 repair event 로 구분(Option X).
    선결: ``customer_id`` 컬럼(= customer_id_expr) 존재.
    """
    cat = CLAIM_CATEGORY if category is None else category
    return pl.concat_str(
        [
            pl.col(customer_id_col),
            pl.lit("-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("repair_date").cast(pl.Utf8),
            pl.lit("-" + cat),
        ]
    )


def _normalize_part_number_expr(col_name: str) -> pl.Expr:
    """BatterieModule data_source 의 part number 어순을 표준 어순으로 normalize.

    BatterieModule 은 PN 을 ``XXXXXX0Z1Y`` 형태 (group + prefix + suffix) 로
    저장하지만 LGP_TPI / KTSL_S435 / master 는 ``0Z1XXXXXXY`` 형태 (prefix
    + group + suffix) 를 사용. 어느 데이터셋에서나 동일 부품이 동일 표기로
    매칭되도록 BatterieModule 의 swap-form 을 표준 form 으로 변환한다.

    현재 master 에 등재된 모듈 PN 의 BatterieModule swap-form 4 개:
        9155920Z1J, 9155990Z1J, 9155920Z1H, 9155990Z1H
            → 표준 form:
        0Z1915592J, 0Z1915599J, 0Z1915592H, 0Z1915599H

    규칙 (총 10 글자 swap-form):
        position 0..5 = group1+group2 (6 자리 숫자)
        position 6..8 = prefix "0Z1" (3 자리)
        position 9    = suffix (1 글자 알파벳)

    Future-proof 차원에서 "0Z1" 이 정확히 position 6..8 에 위치하는 경우만
    swap. 그 외 (예: master 형태 0Z1*) 는 그대로 유지.
    """
    col = pl.col(col_name)
    is_swap_form = (
        col.str.len_chars() == 10
    ) & (
        col.str.slice(6, 3) == "0Z1"
    )
    swapped = pl.lit("0Z1") + col.str.slice(0, 6) + col.str.slice(9, 1)
    return pl.when(is_swap_form).then(swapped).otherwise(col)


def apply_project_mapping(
    claims_lazy: pl.LazyFrame, master_lazy: pl.LazyFrame
) -> pl.LazyFrame:
    """VW Harmonized 의 각 row 에 PJT 컬럼 (``project``) 부여.

    절차:
      1. demounted_part 우선 normalize, 없으면 mounted_part normalize.
      2. master 와 join → line item 단위 PJT 매칭.
      3. ``repair_event_pk`` 단위로 PJT broadcast (매칭 우선) — event 안 매칭이 1 개라도
         있으면 그 event 의 모든 line items 에 동일 PJT 부여.
      4. event 전체 매칭 0 인 경우 조회 키(부품번호) 유무로 2분할:
         - 키 있음 → ``NON_LGES_PROJECT`` (``"non_lges"``): 부품번호는 있으나 master
           미등재 (LG 부품 아님).
         - 키 없음 → ``UNMATCHED_PROJECT`` (``"unmatched"``): 매칭할 부품번호 자체 없음.
         두 경우 모두 drop 하지 않고 downstream 까지 전파.

    Returns:
        ``claims_lazy`` 의 모든 원본 컬럼 + ``project`` 컬럼 (null 없음).
    """
    norm_demounted = _normalize_part_number_expr("demounted_part")
    norm_mounted = _normalize_part_number_expr("mounted_part")
    norm_pn = pl.coalesce(norm_demounted, norm_mounted).alias("_norm_pn")

    with_match = (
        claims_lazy.with_columns(norm_pn)
        .join(
            master_lazy.select(
                pl.col("module_pn").alias("_norm_pn"),
                pl.col("pjt").alias("_line_pjt"),
            ),
            on="_norm_pn",
            how="left",
        )
        .with_columns(
            # repair_event 단위 broadcast (매칭 우선): event 안의 첫 non-null PJT.
            # 한 event 안에 다른 모듈 PN 이 섞일 가능성은 거의 없지만, 그런 경우 첫 번째
            # non-null 을 사용 (deterministic). LG 모듈이 하나라도 매칭되면 그 PJT 가 이긴다.
            pl.col("_line_pjt")
            .drop_nulls()
            .first()
            .over("repair_event_pk")
            .alias("_event_pjt"),
            # event 안에 조회 키(정규화 부품번호)가 하나라도 있었는지 여부.
            pl.col("_norm_pn")
            .is_not_null()
            .any()
            .over("repair_event_pk")
            .alias("_event_has_key"),
        )
        .with_columns(
            # 매칭 실패(_event_pjt is null) 를 조회 키 유무 / brand 로 분류:
            #   - 키 있음 → NON_LGES_PROJECT (부품번호는 있으나 master 미등재 = 비-LGES)
            #   - 키 없음 + AUDI brand → AUDI_NO_KEY_PROJECT ("MEB", 아래 주석 참조)
            #   - 키 없음 + 그 외 brand → UNMATCHED_PROJECT (매칭할 부품번호 자체가 없음)
            #
            # [AUDI 예외/임시] 신규 AUDI Field Specific(Kulanz Details)은 현재 Demounted/
            # Mounted_Part 컬럼이 없어 전량 조회 키가 없다. 기존 AUDI FS 가 100% MEB 이므로
            # 향후 부품번호 유입 전까지 AUDI brand 의 키 없는 claim 을 기존 2개 데이터셋과
            # 동일하게 MEB 로 간주한다(요청사항). 부품번호가 유입되면 위 정상 PN 매칭
            # (_event_pjt / _event_has_key) 이 우선하여 자연히 대체된다.
            pl.when(pl.col("_event_pjt").is_not_null())
            .then(pl.col("_event_pjt"))
            .when(pl.col("_event_has_key"))
            .then(pl.lit(NON_LGES_PROJECT))
            .when(_brand_expr(claims_lazy) == pl.lit("AUDI"))
            .then(pl.lit(AUDI_NO_KEY_PROJECT))
            .otherwise(pl.lit(UNMATCHED_PROJECT))
            .alias("_base_project")
        )
        # Phase 2: project 는 접미사 없는 클린값(MEB/EVO/eUp/non_lges/unmatched). 제조사
        # 구분은 customer_id(VW_{brand}) 가 담당하므로 brand 접미사를 붙이지 않고 제거한다.
        # master pjt 는 이미 클린이라 clean_project_expr 은 사실상 no-op 이지만, FG 등
        # 다른 경로 재사용 안전성을 위해 유지한다.
        .with_columns(
            clean_project_expr("_base_project").alias("project")
        )
        .drop("_norm_pn", "_line_pjt", "_event_pjt", "_event_has_key", "_base_project")
    )
    return with_match


def add_demounted_mounted_pjt(
    claims_lazy: pl.LazyFrame, master_lazy: pl.LazyFrame
) -> pl.LazyFrame:
    """각 라인에 ``demounted_pjt`` / ``mounted_pjt`` 컬럼을 부여.

    ``apply_project_mapping`` (event 단위 단일 PJT broadcast) 과 달리, 이 함수는
    탈거 부품과 장착 부품 **각각** 을 PN→PJT 마스터로 조회하여 line 단위로 두 개의
    PJT 컬럼을 노출한다. ``vw_invalid_module_claim`` validation rule 이 교체 전후
    PJT 일치 여부 / 비-LGES 부품 여부를 판정하는 데 사용한다.

    조회 규칙:
      - ``demounted_part`` / ``mounted_part`` 를 각각
        ``_normalize_part_number_expr`` 로 정규화 (BatterieModule swap-form 보정).
      - 정규화된 PN 을 master (``module_pn → pjt``) 와 left join.
      - part 가 null 이거나 master 에 없으면 해당 ``*_pjt`` 는 null.

    validation rule 의 해석 (line 단위, 양쪽 부품이 모두 존재하는 라인만 평가):
      - 정상: ``demounted_pjt`` 와 ``mounted_pjt`` 가 둘 다 non-null 이고 동일.
      - 오청구: 한쪽이라도 null (비-LGES 부품) 또는 서로 다른 PJT (불가능한 교체).

    Returns:
        ``claims_lazy`` 의 모든 원본 컬럼 + ``demounted_pjt`` + ``mounted_pjt``.
    """
    master_lookup = master_lazy.select(
        pl.col("module_pn"),
        pl.col("pjt"),
    ).unique(subset=["module_pn"])

    return (
        claims_lazy.with_columns(
            _normalize_part_number_expr("demounted_part").alias("_demounted_norm"),
            _normalize_part_number_expr("mounted_part").alias("_mounted_norm"),
        )
        .join(
            master_lookup.select(
                pl.col("module_pn").alias("_demounted_norm"),
                pl.col("pjt").alias("demounted_pjt"),
            ),
            on="_demounted_norm",
            how="left",
        )
        .join(
            master_lookup.select(
                pl.col("module_pn").alias("_mounted_norm"),
                pl.col("pjt").alias("mounted_pjt"),
            ),
            on="_mounted_norm",
            how="left",
        )
        # Phase 2: demounted/mounted PJT 도 접미사 없는 클린값. validation rule 은 두 PJT
        # 의 일치/비-LGES 여부만 판정하므로 클린값끼리 비교해도 동일하게 동작한다.
        .with_columns(
            clean_project_expr("demounted_pjt").alias("demounted_pjt"),
            clean_project_expr("mounted_pjt").alias("mounted_pjt"),
        )
        .drop("_demounted_norm", "_mounted_norm")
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


def claim_pk_expr(
    customer_id_col: str = "customer_id", category: str | None = None
) -> pl.Expr:
    """WarrantyClaim.claim_pk — 대리점은 claim 단위, 본사는 행 단위 (하이브리드).

    - 대리점 (``is_dealership=True``, KTSL): ``"VW-{vin}-{repair_date}-{claim_key}"``
      → 한 claim_key(영수증) 의 모든 라인이 동일 claim_pk → 1 claim = 1 WarrantyClaim
      헤더로 집계되고, ClaimPart/Labor/ExtraItem 라인들이 이 claim_pk 를 FK 로 참조
      (다른 제조사와 동일한 헤더+라인 구조).
    - 본사 (``is_dealership=False``, BatterieModule/LGP_TPI): ``"VW-{vin}-{repair_date}-{_row_seq}"``
      → 행 단위 유지. LGP_TPI 취소/재청구(reversal) 행들은 같은 claim_key 를 공유하므로
      claim_key 기반이면 claim_pk 가 충돌한다. 행 단위(_row_seq)로 보존하여 이력을
      끝까지 유지하면서 PK 고유성도 확보.

    선결 조건: ``add_pk_columns(df)`` 로 ``_row_seq`` 컬럼, 그리고 ``is_dealership`` /
    ``claim_key`` 컬럼이 있어야 함.
    """
    cat = CLAIM_CATEGORY if category is None else category
    base = pl.concat_str(
        [
            pl.col(customer_id_col),
            pl.lit("-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("repair_date").cast(pl.Utf8),
            pl.lit("-"),
        ]
    )
    core = (
        pl.when(pl.col("is_dealership").fill_null(False))
        .then(base + pl.col("claim_key"))
        .otherwise(base + pl.col("_row_seq").cast(pl.Utf8))
    )
    # Phase 2: customer_id(VW_{brand}) prefix + category suffix.
    return core + pl.lit("-" + cat)


def line_seq_pk_expr(
    customer_id_col: str = "customer_id", category: str | None = None
) -> pl.Expr:
    """라인 단위 고유 PK (ClaimPart/Labor/ExtraItem 의 item PK 생성용).

    Phase 2 형식: ``"{customer_id}-{vin}-{repair_date}-{_row_seq}-{category}"`` — 항상
    행 단위 고유. item PK 는 이 라인 고유 키에 ``-PART`` / ``-LABOR`` / ``-EXTRA`` suffix
    를 붙인다. 선결: ``add_pk_columns(df)`` 로 ``_row_seq``, 그리고 ``customer_id`` 컬럼.
    """
    cat = CLAIM_CATEGORY if category is None else category
    return pl.concat_str(
        [
            pl.col(customer_id_col),
            pl.lit("-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("repair_date").cast(pl.Utf8),
            pl.lit("-"),
            pl.col("_row_seq").cast(pl.Utf8),
            pl.lit("-" + cat),
        ]
    )


# ── 협의 TF율 (Negotiated TF) ─────────────────────────────────────────────────
# create_warranty_table 이 VW Warranty Claim 생성 시점에 *_cost_tf / *_usd_tf 를
# gross(TF=100) × negotiated_tf 로 재정의하는 데 사용. VW Negotiated TF Rate 마스터
# 데이터셋(create_negotiated_tf_rate.py 출력) 은 create_warranty_table 의 Input 으로
# 직접 지정한다.

# VW Negotiated TF Rate 마스터 데이터셋 RID (create_negotiated_tf_rate.py 출력).
# 경로 대신 RID 사용 (MODULE_PN_MASTER 컨벤션과 동일 — rename/이동 시에도 안정).
NEGOTIATED_TF_MASTER_PATH = "ri.foundry.main.dataset.90efb738-4dea-4b69-bdd5-ea1bf26d7bbf"


def warranty_year_bucket_expr(
    duration_col: str = "warranty_duration_days",
    start_col: str = "warranty_start_date",
    repair_col: str = "repair_date",
) -> pl.Expr:
    """보증 경과연차 → 협의 TF 버킷 ("1-2" / "3-4"), 그 외(5년+·미상)는 null.

    gap(일) = coalesce(원천 LAUFZEIT(warranty_duration_days),
                        repair_date - warranty_start_date).
    year = ceil(gap / 365). year∈{1,2}→"1-2", {3,4}→"3-4", 그 외/미상→null
    (detect_vw_warranty_out 의 OOW 판정 year>=5 과 동일 기준). null 버킷은
    협의 TF 미적용(raw 유지) 을 의미한다.
    """
    gap = pl.coalesce(
        pl.col(duration_col).cast(pl.Float64),
        (pl.col(repair_col) - pl.col(start_col)).dt.total_days().cast(pl.Float64),
    )
    year = (gap / 365.0).ceil().cast(pl.Int32)
    return (
        pl.when(year.is_in([1, 2]))
        .then(pl.lit("1-2"))
        .when(year.is_in([3, 4]))
        .then(pl.lit("3-4"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
    )


def resolve_negotiated_tf(
    claims: pl.LazyFrame,
    master: pl.LazyFrame,
    *,
    brand_col: str,
    project_col: str,
    category_col: str,
    bucket_col: str,
    out_col: str = "negotiated_tf",
) -> pl.LazyFrame:
    """(brand, project, category, warranty_year_bucket) → negotiated_tf 부여.

    - bucket 은 정확 매칭. brand/project/category 는 정확값 또는 "*"(기본값) 매칭 허용.
    - 여러 후보 중 더 구체적인 행(우선순위 높음)을 선택.
    - bucket_col 이 null (5년+·연차 미상) 이면 매칭 없음 → out_col = null (협의 미적용).

    claims 의 원본 컬럼은 모두 보존하고 out_col 만 추가한다.
    """
    m = master.select(
        pl.col("brand").alias("_m_brand"),
        pl.col("project").alias("_m_project"),
        pl.col("category").alias("_m_category"),
        pl.col("warranty_year_bucket").alias("_m_bucket"),
        pl.col("negotiated_tf").alias("_m_tf"),
    ).with_columns(
        (
            (pl.col("_m_brand") != "*").cast(pl.Int32) * 4
            + (pl.col("_m_project") != "*").cast(pl.Int32) * 2
            + (pl.col("_m_category") != "*").cast(pl.Int32) * 1
        ).alias("_m_prio")
    )
    claims_ix = claims.with_row_index("_cix")
    matched = (
        claims_ix.join(m, left_on=bucket_col, right_on="_m_bucket", how="inner")
        .filter(
            ((pl.col("_m_brand") == pl.col(brand_col)) | (pl.col("_m_brand") == "*"))
            & (
                (pl.col("_m_project") == pl.col(project_col))
                | (pl.col("_m_project") == "*")
            )
            & (
                (pl.col("_m_category") == pl.col(category_col))
                | (pl.col("_m_category") == "*")
            )
        )
        .group_by("_cix")
        .agg(pl.col("_m_tf").sort_by("_m_prio", descending=True).first().alias(out_col))
    )
    return claims_ix.join(matched, on="_cix", how="left").drop("_cix")


def add_negotiated_effective_tf(
    line_frame: pl.LazyFrame,
    master: pl.LazyFrame,
    *,
    brand_col: str = "brand",
    project_col: str = "project",
    tf_decimal_col: str = "_tf_decimal",
    out_col: str = "_effective_tf",
) -> pl.LazyFrame:
    """라인(harmonized) 단위 프레임에 협의 effective TF (``_effective_tf``) 부여.

    ``_effective_tf = coalesce(negotiated_tf(brand, project, category, bucket),
                               tf_decimal)``
      - 협의 버킷(1-2/3-4) 매칭 시 → negotiated_tf (0.6 / 0.215)
      - 5년+·보증연차 미상 → raw ``tf_decimal`` (= abs(tf)/100)

    라인 item transform 들은 ``cost_tf = cost_tf100 × _effective_tf`` /
    ``technical_factor = _effective_tf`` 로 사용한다. raw 케이스에서도
    ``cost_tf100 × (abs(tf)/100) == 원래 post-TF cost`` 이므로 5년+·미상은 기존 값과
    정확히 동일하게 재현되고, 1-4년차만 협의율로 대체된다 (claim/event 와 동일 기준).

    선결: ``line_frame`` 에 ``brand`` / ``project`` / ``duration_in_days`` /
    ``warranty_start_date`` / ``repair_date`` / ``tf_decimal_col`` 컬럼이 존재해야 함
    (VW Harmonized 원본 컬럼 그대로).
    """
    enriched = line_frame.with_columns(
        warranty_year_bucket_expr(
            "duration_in_days", "warranty_start_date", "repair_date"
        ).alias("_wty_bucket"),
        pl.lit(CLAIM_CATEGORY).alias("_claim_category"),
        pl.col(brand_col).fill_null("VW").alias("_brand_key"),
    )
    resolved = resolve_negotiated_tf(
        enriched,
        master,
        brand_col="_brand_key",
        project_col=project_col,
        category_col="_claim_category",
        bucket_col="_wty_bucket",
        out_col="_negotiated_tf",
    )
    return resolved.with_columns(
        pl.coalesce(pl.col("_negotiated_tf"), pl.col(tf_decimal_col)).alias(out_col)
    )
