"""Warranty Claim의 정비소(Repair Shop) 식별자 계약.

repair_shop_pk는 Repair Shop 객체를 가리키는 FK다. 규칙이 고객사별 transform에
흩어져 있어 한쪽만 바뀌면 링크가 조용히 끊어지므로, 정규화/조립 규약과 GM의 BAC
통일 규칙을 여기서 고정한다.
"""

import polars as pl

from myproject.datasets.gm.create_warranty_table import _gm_repair_shop_id
from myproject.datasets.pag._pk import pag_repair_shop_pk_expr
from myproject.datasets.shared import repair_shop_id_expr, repair_shop_pk_expr
from myproject.schemas.customer import Customer
from myproject.schemas.repair_shop import RepairShop
from myproject.schemas.warranty_claim import WarrantyClaim


def _ids(raw: list[str | None]) -> list[str | None]:
    return (
        pl.DataFrame({"code": raw}, schema={"code": pl.Utf8})
        .select(repair_shop_id_expr("code").alias("id"))["id"]
        .to_list()
    )


def test_warranty_claim_carries_repair_shop_id_and_fk_as_strings():
    assert WarrantyClaim.SCHEMA[WarrantyClaim.repair_shop_id] == pl.Utf8
    assert WarrantyClaim.SCHEMA[WarrantyClaim.repair_shop_pk] == pl.Utf8
    # FK는 Repair Shop의 primary key와 같은 이름/타입이어야 링크가 성립한다.
    assert WarrantyClaim.repair_shop_pk == RepairShop.PRIMARY_KEY
    assert RepairShop.SCHEMA[RepairShop.PRIMARY_KEY] == pl.Utf8


def test_repair_shop_id_strips_padding_and_excel_float_suffix():
    assert _ids(["  36443 ", "36443.0", "NLD21100126"]) == [
        "36443",
        "36443",
        "NLD21100126",
    ]


def test_repair_shop_id_maps_placeholder_tokens_to_null():
    assert _ids([None, "", "  ", "NaN", "nan", "N/A", "-"]) == [None] * 7


def test_repair_shop_fk_prefixes_the_customer_id():
    frame = pl.DataFrame(
        {
            "customer_id": ["BMW", "VW_VW", "VW_SKODA"],
            "repair_shop_id": ["36443", "NLD21100126", "NLD21100126"],
        }
    )

    assert frame.select(repair_shop_pk_expr(Customer.BMW).alias("pk"))["pk"].to_list() == [
        "BMW-36443",
        "BMW-NLD21100126",
        "BMW-NLD21100126",
    ]
    # 브랜드별 customer_id를 쓰는 VW 그룹은 같은 딜러 코드가 브랜드별로 갈린다.
    assert frame.select(
        repair_shop_pk_expr(pl.col("customer_id")).alias("pk")
    )["pk"].to_list() == [
        "BMW-36443",
        "VW_VW-NLD21100126",
        "VW_SKODA-NLD21100126",
    ]


def test_repair_shop_fk_is_null_when_the_shop_is_unknown():
    frame = pl.DataFrame(
        {"repair_shop_id": [None]}, schema={"repair_shop_id": pl.Utf8}
    )
    assert frame.select(repair_shop_pk_expr(Customer.GM).alias("pk"))["pk"].to_list() == [None]


def test_pag_warranty_fk_matches_the_pag_repair_shop_table_rule():
    frame = pl.DataFrame({"dealId": ["1234", "5678"]})
    expected = frame.select(pag_repair_shop_pk_expr().alias("pk"))["pk"].to_list()
    assert expected == ["PAG-1234", "PAG-5678"]
    # Warranty Claim 쪽도 같은 식을 쓰므로 정규화를 끼우지 않는다.
    assert frame.select(
        repair_shop_pk_expr(Customer.PAG, "dealId").alias("pk")
    )["pk"].to_list() == expected


def test_gm_unifies_vitm_composite_code_and_e101a_bac():
    vitm = pl.DataFrame({"repairing_dealer_code": ["13-13128/00000273945", "00000114549"]})
    e101a = pl.DataFrame({"repair_dealer_bac": ["00000273945", "00000114549"]})

    vitm_ids = vitm.select(_gm_repair_shop_id(vitm, "repairing_dealer_code"))[
        WarrantyClaim.repair_shop_id
    ].to_list()
    e101a_ids = e101a.select(_gm_repair_shop_id(e101a, "repair_dealer_bac"))[
        WarrantyClaim.repair_shop_id
    ].to_list()

    # VITM의 '{region}-{dealer}/{BAC}' 복합값은 BAC만 남아 E101A와 같은 키가 된다.
    assert vitm_ids == ["00000273945", "00000114549"]
    assert vitm_ids == e101a_ids


def test_gm_repair_shop_id_is_null_when_the_source_has_no_dealer_column():
    action = pl.DataFrame({"totalcost": [1.0]})
    assert action.select(_gm_repair_shop_id(action, "repairing_dealer_code"))[
        WarrantyClaim.repair_shop_id
    ].to_list() == [None]
