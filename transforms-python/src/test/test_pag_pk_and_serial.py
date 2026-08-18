"""PAG serial number 변환과 공통 PK 모듈의 계약을 고정한다."""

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
from myproject.datasets.pag.create_common_table import _transform_serial


# ---------------------------------------------------------------------------
# Serial number → module id
# ---------------------------------------------------------------------------
def test_transform_serial_decodes_position_codes():
    # 15=연(A→20), 16=월(9→09), 17=일(M→21), 18=라인(4→F), 19=공장(2→PMF), 21~24=index
    assert _transform_serial("09VMEP1T9J1010A9M4200625") == "LGC-POL21.09.20PMFF0625"
    assert _transform_serial("09VMEP1T9J1010A9L6201218") == "LGC-POL20.09.20PMFS1218"


def test_transform_serial_normalizes_case_and_whitespace():
    assert _transform_serial("  09vmep1t9j1010a9m4200625  ") == "LGC-POL21.09.20PMFF0625"


def test_transform_serial_supports_years_after_2025():
    assert _transform_serial("09VMEP1T9J1010G9M4200625") == "LGC-POL21.09.26PMFF0625"
    assert _transform_serial("09VMEP1T9J1010L9M4200625") == "LGC-POL21.09.30PMFF0625"


def test_transform_serial_keeps_values_it_cannot_decode():
    assert _transform_serial(None) is None
    # 09로 시작하지 않으면 변환 대상이 아니다
    assert _transform_serial("0C3PETFT9J109902D0000025") == "0C3PETFT9J109902D0000025"
    # 24자가 아니면 오류 문자열로 표시한다
    assert _transform_serial("09VMEP1T9J1010A2LA4101890") == "invalid SerialNo"
    # 매핑에 없는 라인 코드(3)는 원본을 그대로 돌려준다
    assert _transform_serial("09VMEP1T9J1010E6J3200333") == "09VMEP1T9J1010E6J3200333"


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

    assert row["invoice_pk"] == "PAG-J1-INV-9-2024-07-01"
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
