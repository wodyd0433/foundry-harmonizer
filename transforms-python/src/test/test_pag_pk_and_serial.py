"""PAG 공통 PK 모듈의 계약을 고정한다.

serial number 변환(_transform_serial) 테스트는 create_common_table transform과
함께 [Repo] Create PPN Mergerd Dataset 리포로 이관했다.
"""

from datetime import date

import polars as pl

from myproject.datasets.pag._pk import (
    PLACEHOLDER_VIN,
    is_unknown_vin,
    pag_claim_extra_item_pk_expr,
    pag_claim_labor_item_pk_expr,
    pag_claim_part_item_pk_expr,
    pag_claim_pk_expr,
    pag_dtc_pk_expr,
    pag_invoice_pk_expr,
    pag_project_pk_expr,
    pag_repair_event_pk_expr,
    pag_vehicle_repair_history_pk_expr,
)
# ---------------------------------------------------------------------------
# PK 모듈
# ---------------------------------------------------------------------------
def _claim_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "vin": ["WP0ZZZY13RSA02635", "WP1AAAY13RSA00001", None],
            "claimNo": ["926076", "927750", "730351"],
            "debit_note_number": ["DN-1", "DN-2", "DN-3"],
            "repair_date": [date(2024, 6, 4), None, None],
            "partNo": ["P-OLD", "P-OLD", "P-OLD"],
            "partNoBuildin": ["P-NEW", "P-NEW", "P-NEW"],
            "labor_code": ["L-1", "L-1", "L-1"],
            "extra_code": ["Handling", "Handling", "Handling"],
            "project": ["J1", "J1", "J1"],
        }
    )


def test_claim_pk_includes_debit_note_number():
    actual = _claim_frame().select(pag_claim_pk_expr().alias("pk"))["pk"].to_list()

    assert actual[:2] == [
        "PAG-WP0ZZZY13RSA02635-926076-DN-1",
        "PAG-WP1AAAY13RSA00001-927750-DN-2",
    ]


def test_claim_pk_uses_placeholder_vin_when_vin_is_unknown():
    actual = _claim_frame().select(pag_claim_pk_expr().alias("pk"))["pk"].to_list()

    assert PLACEHOLDER_VIN == "X" * 17
    assert actual[2] == f"PAG-{PLACEHOLDER_VIN}-730351-DN-3"


def test_repair_event_pk_falls_back_to_claim_no_and_uses_placeholder_vin():
    actual = _claim_frame().select(pag_repair_event_pk_expr().alias("pk"))["pk"].to_list()

    assert actual == [
        "PAG-WP0ZZZY13RSA02635-2024-06-04",
        "PAG-WP1AAAY13RSA00001-927750",
        f"PAG-{PLACEHOLDER_VIN}-730351",
    ]


def test_is_unknown_vin_matches_null_and_placeholder():
    source = pl.DataFrame({"vin": ["WP0ZZZY13RSA02635", PLACEHOLDER_VIN, None]})

    actual = source.select(is_unknown_vin().alias("unknown"))["unknown"].to_list()

    assert actual == [False, True, True]


def test_item_pks_extend_claim_pk():
    row = (
        _claim_frame()
        .with_columns(pl.lit("1").alias("_row_num"))
        .select(
            pag_claim_pk_expr().alias("claim_pk"),
            pag_claim_part_item_pk_expr().alias("part_pk"),
            pag_claim_labor_item_pk_expr(sequence_col="_row_num").alias("labor_seq_pk"),
            pag_claim_labor_item_pk_expr().alias("labor_pk"),
            pag_claim_extra_item_pk_expr().alias("extra_pk"),
        )
        .row(0, named=True)
    )

    claim_pk = row["claim_pk"]
    assert row["part_pk"] == f"{claim_pk}-P-OLD-P-NEW"
    assert row["labor_seq_pk"] == f"{claim_pk}-L-1-1"
    assert row["labor_pk"] == f"{claim_pk}-L-1"
    assert row["extra_pk"] == f"{claim_pk}-Handling"


def test_dtc_pk_extends_claim_pk():
    source = pl.DataFrame(
        {"claim_pk": ["PAG-VIN-1-DN-1"], "dtc": ["P0AFA"], "_seq": [2]}
    )

    actual = source.select(pag_dtc_pk_expr().alias("pk"))["pk"].to_list()

    assert actual == ["PAG-VIN-1-DN-1-P0AFA-2"]


def test_invoice_and_project_pk():
    source = pl.DataFrame(
        {
            "project": ["J1"],
            "invoice_id": ["INV-9"],
            "invoice_date": [date(2024, 7, 1)],
        }
    )

    row = source.select(
        pag_invoice_pk_expr().alias("invoice_pk"),
        pag_project_pk_expr().alias("project_pk"),
    ).row(0, named=True)

    # project는 PK에서 제외된다 (한 인보이스에 J1/J1PA가 함께 청구됨).
    assert row["invoice_pk"] == "PAG-INV-9-2024-07-01"
    assert row["project_pk"] == "PAG-J1"


def test_vehicle_repair_history_pk():
    source = pl.DataFrame(
        {
            "vin": ["WP0ZZZY13RSA02635"],
            "debit_note_number": ["DN-1"],
            "customerStatementId": ["CS-1"],
            "report_id": ["cause"],
        }
    )

    actual = source.select(pag_vehicle_repair_history_pk_expr().alias("pk"))["pk"].to_list()

    assert actual == ["PAG-WP0ZZZY13RSA02635-DN-1_CS-1-cause"]
