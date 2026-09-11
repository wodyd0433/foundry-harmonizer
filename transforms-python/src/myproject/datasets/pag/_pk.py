"""PAG 파이프라인의 모든 primary key 생성 규칙을 한곳에서 관리한다.

Volvo(`volvo/_pk.py`)와 같은 패턴이다. PAG transform은 서로 다른 grain에서 같은
PK를 다시 조립해야 하는데, 규칙이 파일마다 흩어져 있으면 한쪽만 수정되어 PK가
조용히 어긋난다. 실제로 create_claim_attachment_table이 claim_pk를 자체적으로
조립하면서 debit_note_number를 빠뜨려, linked_pks 30,565건 중 claim 방향
15,274건이 Warranty Claim과 단 한 건도 매칭되지 않는 상태였다. 그래서 모든
규칙을 이 모듈에 모으고, 각 transform은 여기서 가져다 쓰기만 한다.

PK 규칙
-------
claim_pk                   PAG-{vin}-{claimNo}-{debit_note_number}
claim_part_item_pk         {claim_pk}-{partNo}-{partNoBuildin}
claim_labor_item_pk        {claim_pk}-{labor_code}[-{seq}]
claim_extra_item_pk        {claim_pk}-{extra_code}
dtc_pk                     {claim_pk}-{dtc}-{seq}
repair_event_pk            PAG-{vin}-{repair_date | claimNo}
project_pk                 PAG-{project}
invoice_pk                 PAG-{invoice_id}-{invoice_date}  (invoice_date가 없으면 PAG-{invoice_id})
vehicle_repair_history_pk  PAG-{vin}-{debit_note_number}_{customerStatementId}-{report_id}
repair_shop_pk             PAG-{dealId}
repair_shop_yearly_cost_pk PAG-{dealId}-{repair_year}

VIN 자리 표시자
--------------
vin을 알 수 없는 행은 Common Table 단계에서 자리 표시자 VIN(PLACEHOLDER_VIN,
'X' * 17)으로 채운다. PK 조립부(pag_vin_expr)에서도 같은 값을 채우므로, Common
Table을 거치지 않고 원본을 직접 읽는 transform(create_claim_part_item 등)에서도
동일한 키가 나온다. 예전의 "NoVIN" 리터럴은 길이가 VIN(17자)과 달라 키 포맷이
어긋났기 때문에 자리 표시자로 통일했다.

vin을 알 수 없는 행은 repair_date도 없어서 repair_event_pk가
PAG-{PLACEHOLDER_VIN}-{claimNo} 형태가 되고, claim마다 유일하게 유지된다.

null 처리 규약
-------------
- claimNo / debit_note_number / partNo / labor_code 등 claim 내부 식별자는
  ""로 채운다. 비어 있어도 claim 안에서는 유일성이 유지되기 때문이다.
- repair_event_pk는 repair_date가 없으면 claimNo로 대체하고, 둘 다 없으면
  null을 전파해 primary key expectation이 실패하게 둔다.

주의
----
pl.concat_str는 기본값(ignore_nulls=False)에서 구성 요소 중 하나라도 null이면
결과 전체가 null이 된다. 위 규약은 이 동작에 의존한다.
"""

import polars as pl

from ...schemas.customer import Customer

# Common Table / upstream 원본에서 사용하는 기본 컬럼 이름
VIN = "vin"
CLAIM_NO = "claimNo"
DEBIT_NOTE_NUMBER = "debit_note_number"
REPAIR_DATE = "repair_date"
REPAIR_START_DATE = "repairStartDate"
PROJECT = "project"
# Common Table에서 정비소(딜러)를 식별하는 컬럼. 실측상 null이 없다.
REPAIR_SHOP_ID = "dealId"
REPAIR_YEAR = "repair_year"

# vin을 알 수 없는 행에 채우는 자리 표시자. 실제 VIN과 길이(17자)를 맞춘다.
PLACEHOLDER_VIN = "X" * 17


# ---------------------------------------------------------------------------
# 공통 헬퍼
# ---------------------------------------------------------------------------
def pag_vin_expr(vin_col: str = VIN) -> pl.Expr:
    """vin이 null이면 자리 표시자 VIN으로 채운다."""
    return pl.col(vin_col).fill_null(PLACEHOLDER_VIN)


def is_unknown_vin(vin_col: str = VIN) -> pl.Expr:
    """vin을 알 수 없는 행인지 판단한다(null 또는 자리 표시자)."""
    return pl.col(vin_col).is_null() | (pl.col(vin_col) == PLACEHOLDER_VIN)


def _claim_pk_parts(
    vin_col: str,
    claim_no_col: str,
    debit_note_col: str,
) -> list[pl.Expr]:
    """claim 계열 PK의 앞부분(PAG-{vin}-{claimNo}-{debit_note_number})을 만든다."""
    return [
        pl.lit(Customer.PAG),
        pag_vin_expr(vin_col),
        pl.col(claim_no_col).fill_null(""),
        pl.col(debit_note_col).fill_null(""),
    ]


def pag_repair_date_expr(repair_start_date_col: str = REPAIR_START_DATE) -> pl.Expr:
    """repairStartDate(문자열) → Date. 형식이 어긋나면 null."""
    return pl.col(repair_start_date_col).str.to_date("%Y-%m-%d", strict=False)


# ---------------------------------------------------------------------------
# Claim 계열 PK
# ---------------------------------------------------------------------------
def pag_claim_pk_expr(
    *,
    vin_col: str = VIN,
    claim_no_col: str = CLAIM_NO,
    debit_note_col: str = DEBIT_NOTE_NUMBER,
) -> pl.Expr:
    """Warranty Claim PK."""
    return pl.concat_str(
        _claim_pk_parts(vin_col, claim_no_col, debit_note_col),
        separator="-",
    )


def pag_claim_part_item_pk_expr(
    *,
    vin_col: str = VIN,
    claim_no_col: str = CLAIM_NO,
    debit_note_col: str = DEBIT_NOTE_NUMBER,
    part_removed_col: str = "partNo",
    part_installed_col: str = "partNoBuildin",
) -> pl.Expr:
    """Claim Part Item PK. 탈거 부품 + 장착 부품으로 claim 안에서 구분한다."""
    return pl.concat_str(
        [
            *_claim_pk_parts(vin_col, claim_no_col, debit_note_col),
            pl.col(part_removed_col).fill_null(""),
            pl.col(part_installed_col).fill_null(""),
        ],
        separator="-",
    )


def pag_claim_labor_item_pk_expr(
    *,
    vin_col: str = VIN,
    claim_no_col: str = CLAIM_NO,
    debit_note_col: str = DEBIT_NOTE_NUMBER,
    labor_code_col: str = "labor_code",
    sequence_col: str | None = None,
) -> pl.Expr:
    """Claim Labor Item PK.

    같은 claim에서 동일 labor_code가 반복될 수 있는 grain(Claim Labor Item)은
    sequence_col을 넘겨 순번을 붙인다. customerStatementId까지 펼쳐 이미 유일한
    grain(Further Info)은 sequence_col 없이 사용한다.
    """
    parts = [
        *_claim_pk_parts(vin_col, claim_no_col, debit_note_col),
        pl.col(labor_code_col).fill_null(""),
    ]
    if sequence_col is not None:
        parts.append(pl.col(sequence_col).cast(pl.Utf8))
    return pl.concat_str(parts, separator="-")


def pag_claim_extra_item_pk_expr(
    *,
    vin_col: str = VIN,
    claim_no_col: str = CLAIM_NO,
    debit_note_col: str = DEBIT_NOTE_NUMBER,
    extra_code_col: str = "extra_code",
) -> pl.Expr:
    """Claim Extra Item PK. extra_code는 Handling 또는 Landing이다."""
    return pl.concat_str(
        [
            *_claim_pk_parts(vin_col, claim_no_col, debit_note_col),
            pl.col(extra_code_col).fill_null(""),
        ],
        separator="-",
    )


def pag_dtc_pk_expr(
    *,
    claim_pk_col: str = "claim_pk",
    dtc_col: str = "dtc",
    sequence_col: str = "_seq",
) -> pl.Expr:
    """DTC PK. claim 안에서 1부터 붙는 순번을 사용한다."""
    return pl.concat_str(
        [
            pl.col(claim_pk_col),
            pl.col(dtc_col).fill_null(""),
            pl.col(sequence_col).cast(pl.Utf8),
        ],
        separator="-",
    )


# ---------------------------------------------------------------------------
# Repair event / project / invoice PK
# ---------------------------------------------------------------------------
def pag_repair_event_pk_expr(
    *,
    vin_col: str = VIN,
    repair_date_col: str = REPAIR_DATE,
    claim_no_col: str = CLAIM_NO,
) -> pl.Expr:
    """Repair Event PK. repair_date가 없으면 claimNo로 대체한다."""
    return pl.concat_str(
        [
            pl.lit(Customer.PAG),
            pag_vin_expr(vin_col),
            pl.coalesce(pl.col(repair_date_col).cast(pl.Utf8), pl.col(claim_no_col)),
        ],
        separator="-",
    )


def pag_project_pk_expr(project_col: str = PROJECT) -> pl.Expr:
    """Project PK."""
    return pl.concat_str([pl.lit(Customer.PAG), pl.col(project_col)], separator="-")


def pag_invoice_pk_expr(
    *,
    invoice_id_col: str = "invoice_id",
    invoice_date_col: str = "invoice_date",
) -> pl.Expr:
    """Invoice PK. invoice는 invoice_id + invoice_date 단위로 묶인다.

    project는 PK에서 제외한다. PPN은 하나의 인보이스(같은 invoice_id/invoice_date)로
    J1과 J1PA claim을 함께 청구하는데, project를 PK에 넣으면 실제로는 한 장인
    인보이스가 프로젝트 수만큼 쪼개져 Invoice 객체와 Excel 파일이 중복 생성된다.

    invoice_date는 아직 인보이스가 발행되지 않은(청구서 PDF가 들어오지 않은) claim에서
    비어 있을 수 있다. 이때는 날짜 조각을 빼고 `PAG-{invoice_id}` 형태로 만든다.
    concat_str은 인자 중 하나라도 null이면 결과가 null이 되어 PK가 통째로 사라지므로,
    null을 그대로 흘려보내지 않고 여기서 명시적으로 처리한다.
    """
    invoice_id = pl.col(invoice_id_col).cast(pl.Utf8).fill_null("")
    return (
        pl.when(pl.col(invoice_date_col).is_null())
        .then(pl.concat_str([pl.lit(Customer.PAG), invoice_id], separator="-"))
        .otherwise(
            pl.concat_str(
                [pl.lit(Customer.PAG), invoice_id, pl.col(invoice_date_col).cast(pl.Utf8)],
                separator="-",
            )
        )
    )


# ---------------------------------------------------------------------------
# Repair shop PK
# ---------------------------------------------------------------------------
def pag_repair_shop_pk_expr(repair_shop_id_col: str = REPAIR_SHOP_ID) -> pl.Expr:
    """Repair Shop PK.

    정비소 코드는 OEM마다 독립적으로 발급되어 서로 충돌하므로 customer_id를
    접두어로 붙인다. Warranty Claim 계열과 달리 vin이 들어가지 않는다.
    """
    return pl.concat_str(
        [pl.lit(Customer.PAG), pl.col(repair_shop_id_col)],
        separator="-",
    )


def pag_repair_shop_yearly_cost_pk_expr(
    *,
    repair_shop_id_col: str = REPAIR_SHOP_ID,
    repair_year_col: str = REPAIR_YEAR,
) -> pl.Expr:
    """Repair Shop Yearly Cost PK.

    repair_year가 null이면 concat_str가 null을 전파해 primary key expectation이
    실패한다. 연도를 모르는 행은 upstream에서 걸러야 한다.
    """
    return pl.concat_str(
        [
            pl.lit(Customer.PAG),
            pl.col(repair_shop_id_col),
            pl.col(repair_year_col).cast(pl.Utf8),
        ],
        separator="-",
    )


def pag_vehicle_repair_history_pk_expr(
    *,
    vin_col: str = VIN,
    debit_note_col: str = DEBIT_NOTE_NUMBER,
    statement_col: str = "customerStatementId",
    report_col: str = "report_id",
) -> pl.Expr:
    """Vehicle Repair History PK. dbn과 customerStatementId는 '_'로 잇는다."""
    return pl.concat_str(
        [
            pl.lit(Customer.PAG),
            pag_vin_expr(vin_col),
            pl.concat_str(
                [pl.col(debit_note_col), pl.col(statement_col)],
                separator="_",
            ),
            pl.col(report_col),
        ],
        separator="-",
    )
