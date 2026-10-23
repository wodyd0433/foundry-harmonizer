"""Volvo 파이프라인의 모든 primary key 생성 규칙을 한곳에서 관리한다.

Volvo transform은 서로 다른 grain에서 같은 PK를 다시 만들어야 한다. 규칙이
파일마다 흩어져 있으면 한쪽만 수정되어 PK가 조용히 어긋난다. 실제로
한 transform이 invoice_pk를 자체적으로 조립하다가 Invoice와
1,901행(전체의 16%)이 어긋난 적이 있다. 그래서 모든 규칙을 이 모듈에 모으고,
각 transform은 여기서 가져다 쓰기만 한다.

PK 규칙
-------
claim_pk             VOLVO-{vin}-{claim_number}-{period}-{project}-{part_key}
claim_part_item_pk   claim_pk와 동일
claim_labor_item_pk  VOLVO-{vin}-{claim_number}-{period}-{project}-{part_key}-labor
claim_extra_item_pk  VOLVO-{vin}-{claim_number}-{period}-{project}-{part_key}-{extra_code}
dtc_pk               {claim_pk}-dtc-{seq}
repair_event_pk      VOLVO-{vin}-{repair_date}
project_pk           VOLVO-{project}
invoice_pk           PDF 매칭: VOLVO-{site}-{invoice_seg}-{document_number}-{invoice_date}
                     PDF 미매칭: VOLVO-{invoice_id}

invoice_id (Warranty Claim)
                     PDF 존재: {supplier_site}-{document_number}  (예: WA-58501865)
                     PDF 없음: upstream 대체 ID 그대로             (예: WA-2412-PHEV)

null 처리 규약
-------------
- claim_pk와 claim_part_item_pk는 part_key가 null이면 null을 그대로 전파한다.
  비용을 조용히 합치거나 행을 잃는 대신 primary key expectation이 실패해야 한다.
- labor/extra item PK는 part_key가 null이어도 ""로 채워 행을 유지한다.
  두 PK는 part_key 없이도 claim 안에서 유일하기 때문이다.
- project는 모든 claim 계열 PK에서 ""로 채운다.

invoice_pk 판정
--------------
invoice_pk는 invoice_id({site}-{document_number})가 PDF Invoice 데이터셋에 실제로
존재하는지로 분기한다. document_number 컬럼은 upstream에서 미매칭 건에 대해
{WA|OC}-{period}-{EV|PHEV} 형태의 대체 ID로 채워지므로, "document_number가
non-null인가"로는 매칭 여부를 판단할 수 없다. 반드시
volvo_pdf_invoice_lookup()을 join한 뒤 volvo_invoice_pk_expr()를 사용한다.
"""

import polars as pl
from transforms.api import LightweightInput

from ...schemas.customer import Customer


# PDF Invoice의 spec_site_join → site 코드 매핑
SITE_MAPPING = {
    "27556": "OC",
    "30676": "WA",
}

# volvo_pdf_invoice_lookup()이 붙이는 컬럼 이름. upstream 원본 컬럼
# (invoice_seg, supplier_site 등)과 충돌하지 않도록 접두사를 붙인다.
PDF_DOCUMENT_NUMBER = "_pdf_document_number"
PDF_SITE = "_pdf_site"
PDF_INVOICE_SEG = "_pdf_invoice_seg"
PDF_INVOICE_ID = "_pdf_invoice_id"

# invoice_id = {supplier_site}{INVOICE_ID_SEPARATOR}{document_number}
INVOICE_ID_SEPARATOR = "-"


# ---------------------------------------------------------------------------
# Claim grain 컬럼 계약
# ---------------------------------------------------------------------------
def volvo_part_key_expr() -> pl.Expr:
    """source별 part 식별자를 반환한다."""
    return (
        pl.when(pl.col("source") == "EV")
        .then(pl.col("failing_part"))
        .otherwise(pl.col("fitted_part"))
        .alias("part_key")
    )


def volvo_part_desc_expr() -> pl.Expr:
    """source별 part 설명을 반환한다."""
    return (
        pl.when(pl.col("source") == "EV")
        .then(pl.col("failing_part_desc"))
        .otherwise(pl.col("fitted_part_desc"))
        .alias("part_desc")
    )


def volvo_invoice_id_expr(
    document_number_col: str = "document_number",
    supplier_site_col: str = "supplier_site",
    pdf_media_item_col: str = "media_item_rid_invoice",
) -> pl.Expr:
    """Warranty Claim invoice_id.

    PDF Invoice가 존재하면(media_item_rid_invoice non-null) {supplier_site}-{document_number}
    (예: WA-58501865), 없으면 upstream 대체 ID(예: WA-2412-PHEV)를 그대로 반환한다.
    """
    return (
        pl.when(pl.col(pdf_media_item_col).is_not_null())
        .then(
            pl.concat_str(
                [pl.col(supplier_site_col), pl.col(document_number_col).cast(pl.Utf8)],
                separator=INVOICE_ID_SEPARATOR,
            )
        )
        .otherwise(pl.col(document_number_col))
    )


def volvo_invoice_date_expr(invoice_date_col: str = "invoiceDate") -> pl.Expr:
    """Upstream invoice date를 변경 없이 반환한다."""
    return pl.col(invoice_date_col)


# ---------------------------------------------------------------------------
# Claim 계열 PK
# ---------------------------------------------------------------------------
def _claim_pk_parts(*, fill_missing_part_key: bool) -> list[pl.Expr]:
    part_key = pl.col("part_key")
    if fill_missing_part_key:
        part_key = part_key.fill_null("")
    return [
        pl.lit(Customer.VOLVO),
        pl.col("vin"),
        pl.col("claim_number"),
        pl.col("period"),
        pl.col("project").fill_null(""),
        part_key,
    ]


def volvo_claim_pk_expr() -> pl.Expr:
    """part-grain warranty claim PK.

    part_key가 없으면 null을 전파해 primary key expectation이 실패하게 한다.
    """
    return pl.concat_str(_claim_pk_parts(fill_missing_part_key=False), separator="-")


def volvo_claim_part_item_pk_expr() -> pl.Expr:
    """Claim Part Item PK. part item은 part-grain claim과 1:1이므로 claim_pk와 같다."""
    return volvo_claim_pk_expr()


def volvo_claim_labor_item_pk_expr() -> pl.Expr:
    """Claim Labor Item PK."""
    return pl.concat_str(
        [*_claim_pk_parts(fill_missing_part_key=True), pl.lit("labor")],
        separator="-",
    )


def volvo_claim_extra_item_pk_expr(extra_code: str) -> pl.Expr:
    """Claim Extra Item PK. extra_code는 handling 또는 markup이다."""
    return pl.concat_str(
        [*_claim_pk_parts(fill_missing_part_key=True), pl.lit(extra_code)],
        separator="-",
    )


def volvo_dtc_pk_expr(
    claim_pk_col: str = "claim_pk",
    sequence_col: str = "_seq",
) -> pl.Expr:
    """DTC PK. claim 안에서 1부터 붙는 순번을 사용한다."""
    return pl.concat_str(
        [pl.col(claim_pk_col), pl.lit("dtc"), pl.col(sequence_col)],
        separator="-",
    )


# ---------------------------------------------------------------------------
# Repair event / project PK
# ---------------------------------------------------------------------------
def volvo_repair_event_pk_expr(
    vin_col: str = "vin",
    repair_date_col: str = "repair_date",
) -> pl.Expr:
    """Repair Event PK. repair_date가 없으면 null을 전파한다."""
    return pl.concat_str(
        [
            pl.lit(Customer.VOLVO),
            pl.col(vin_col),
            pl.col(repair_date_col).cast(pl.Utf8),
        ],
        separator="-",
    )


def volvo_project_pk_expr(project_col: str = "project") -> pl.Expr:
    """Project PK."""
    return pl.concat_str([pl.lit(Customer.VOLVO), pl.col(project_col)], separator="-")


# ---------------------------------------------------------------------------
# Invoice PK
# ---------------------------------------------------------------------------
def volvo_pdf_invoice_lookup(pdf_invoice: LightweightInput) -> pl.DataFrame:
    """PDF Invoice에서 invoice_id({site}-{document_number}) → (document_number, site, invoice_seg)
    조회 테이블을 만든다.

    spec_site_join을 site 코드로 매핑한다. 매핑에 없는 값은 원본을 유지한다.
    """
    return (
        pdf_invoice.polars()
        .select("document_number", "spec_site_join", "invoice_seg")
        .unique(subset=["document_number"])
        .select(
            pl.col("document_number").alias(PDF_DOCUMENT_NUMBER),
            pl.col("spec_site_join").replace(SITE_MAPPING).alias(PDF_SITE),
            pl.col("invoice_seg").alias(PDF_INVOICE_SEG),
        )
        .with_columns(
            pl.concat_str(
                [pl.col(PDF_SITE), pl.col(PDF_DOCUMENT_NUMBER).cast(pl.Utf8)],
                separator=INVOICE_ID_SEPARATOR,
            ).alias(PDF_INVOICE_ID),
        )
    )


def join_volvo_pdf_invoice(
    frame: pl.DataFrame | pl.LazyFrame,
    lookup: pl.DataFrame,
    *,
    invoice_id_col: str,
) -> pl.DataFrame | pl.LazyFrame:
    """Warranty Claim invoice_id({site}-{document_number}) 기준으로 PDF Invoice 조회 결과를 left join한다."""
    other = lookup.lazy() if isinstance(frame, pl.LazyFrame) else lookup
    return frame.join(
        other,
        left_on=invoice_id_col,
        right_on=PDF_INVOICE_ID,
        how="left",
    )


def volvo_invoice_pk_expr(
    *,
    invoice_id_col: str = "invoice_id",
    invoice_date_col: str = "invoice_date",
) -> pl.Expr:
    """Invoice PK. join_volvo_pdf_invoice()를 먼저 적용해야 한다.

    PDF 매칭: VOLVO-{site}-{invoice_seg}-{document_number}-{invoice_date}
              (document_number는 PDF 원본 값으로, site 접두사가 붙지 않는다)
    PDF 미매칭: VOLVO-{invoice_id}
    """
    return (
        pl.when(pl.col(PDF_SITE).is_not_null())
        .then(
            pl.concat_str(
                [
                    pl.lit(Customer.VOLVO),
                    pl.col(PDF_SITE),
                    pl.col(PDF_INVOICE_SEG).cast(pl.Utf8),
                    pl.col(PDF_DOCUMENT_NUMBER).cast(pl.Utf8),
                    pl.col(invoice_date_col).cast(pl.Utf8),
                ],
                separator="-",
            )
        )
        .otherwise(
            pl.concat_str(
                [pl.lit(Customer.VOLVO), pl.col(invoice_id_col).cast(pl.Utf8)],
                separator="-",
            )
        )
    )
