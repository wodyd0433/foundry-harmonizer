"""Repair Shop 데이터셋의 스키마와 검증 계약.

Grain은 정비소 1곳당 1행이다(customer_id + repair_shop_id). 연도별 비용은
grain이 달라서 Repair Shop Yearly Cost로 분리했고, 여기에는 지도 기본 화면에서
바로 색을 칠할 수 있도록 전체 기간 대표 지표만 denormalize한다.

Map은 레이어 객체 타입의 native 속성만 value-based styling의 값 소스로 쓸 수
있다. 그래서 "전체 기간 평균"은 이 테이블에, "특정 연도 평균"은 Yearly Cost
테이블에 두고 각각을 별도 레이어로 올린다.

location
--------
Ontology의 geopoint 속성은 '{lat},{lng}' 문자열이어야 한다. Common Table의
location 컬럼이 이미 해당 형식이라 그대로 통과시킨다.
"""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label
from myproject.schemas._cost_metrics import MODULE_QTY_SUM, cost_schema


class RepairShop:
    SCHEMA = pl.Schema(
        {
            "repair_shop_pk": pl.Utf8,
            "repair_shop_id": pl.Utf8,
            "repair_shop_name": pl.Utf8,
            "customer_id": pl.Utf8,
            "region": pl.Utf8,
            "country_ISO_alpha2": pl.Utf8,
            "country_name": pl.Utf8,
            "city": pl.Utf8,
            "address": pl.Utf8,
            "location": pl.Utf8,
            "claim_count": pl.Int64,
            MODULE_QTY_SUM: pl.Int64,
            "first_repair_date": pl.Date,
            "last_repair_date": pl.Date,
            **cost_schema(),
        }
    )

    PRIMARY_KEY = "repair_shop_pk"

    repair_shop_pk = "repair_shop_pk"
    repair_shop_id = "repair_shop_id"
    repair_shop_name = "repair_shop_name"
    customer_id = "customer_id"
    region = "region"
    country_iso_alpha2 = "country_ISO_alpha2"
    country_name = "country_name"
    city = "city"
    address = "address"
    location = "location"
    claim_count = "claim_count"
    invoiced_module_qty_sum = MODULE_QTY_SUM
    first_repair_date = "first_repair_date"
    last_repair_date = "last_repair_date"

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
            Check(
                E.all(
                    E.col(cls.claim_count).non_null(),
                    E.col(cls.claim_count).gte(1),
                ),
                f"{label}Claim count is positive",
                on_error="FAIL",
            ),
            # 딜러 마스터에 없는 정비소는 좌표가 비어 지도에 찍히지 않는다.
            # 소수라면 정상이지만 비율이 커지면 마스터를 보강해야 하므로 감시한다.
            Check(
                E.col(cls.location).null_percentage().lt(0.1),
                f"{label}Location coverage",
                on_error="WARN",
            ),
        ]
