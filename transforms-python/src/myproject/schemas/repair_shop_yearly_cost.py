"""Repair Shop Yearly Cost 데이터셋의 스키마와 검증 계약.

Grain은 정비소 × 수리 연도다(customer_id + repair_shop_id + repair_year).

왜 Repair Shop과 분리하는가
--------------------------
연도별 값을 Repair Shop에 넣으려면 avg_part_cost_usd_2025처럼 wide 컬럼이 되어
매년 스키마와 온톨로지 속성, 지도 설정을 모두 고쳐야 한다. struct/array로 넣으면
Map의 value-based styling과 필터에서 쓸 수 없다. 그래서 tall 테이블로 분리한다.

지도에 직접 올릴 수 있게 만든 이유
--------------------------------
location과 정비소 식별 정보를 함께 denormalize해 두면, 이 객체 자체를 지도
레이어로 올려 repair_year로 필터한 뒤 avg_*_cost_* 속성으로 바로 색을 칠할 수
있다. 파생 속성이나 함수 없이 Map 애플리케이션 단독으로 "2025년 part 단가 지도"가
완성된다. year_start_date/year_end_date를 온톨로지의 Event 기간으로 지정하면
타임라인을 끌어 연도별 추이를 애니메이션으로 볼 수도 있다.

주의: 같은 좌표에 연도 수만큼 점이 겹치므로 지도에 올릴 때 연도 필터가 필수다.
"""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label
from myproject.schemas._cost_metrics import MODULE_QTY_SUM, cost_schema


class RepairShopYearlyCost:
    SCHEMA = pl.Schema(
        {
            "repair_shop_yearly_cost_pk": pl.Utf8,
            "repair_shop_pk": pl.Utf8,
            "repair_shop_id": pl.Utf8,
            "repair_shop_name": pl.Utf8,
            "customer_id": pl.Utf8,
            "repair_year": pl.Int32,
            # Date가 아니라 Datetime이다. 온톨로지의 Event start/end time capability는
            # Timestamp 속성만 받아서, Date로 두면 Ontology Manager의 dropdown에
            # 아예 나타나지 않는다. 이 두 컬럼을 Event 기간으로 지정하면 지도
            # 타임라인을 끌어 연도별 비용 추이를 애니메이션으로 볼 수 있다.
            "year_start_date": pl.Datetime("us"),
            "year_end_date": pl.Datetime("us"),
            # 객체 타입의 title. Map 라벨과 Search Around 결과에서 정비소 이름만
            # 보이면 연도를 구분할 수 없어 '{정비소} ({연도})' 형태로 만든다.
            # Repair Event의 title 컬럼과 같은 역할이다.
            "title": pl.Utf8,
            "region": pl.Utf8,
            "country_ISO_alpha2": pl.Utf8,
            "country_name": pl.Utf8,
            "city": pl.Utf8,
            "location": pl.Utf8,
            "claim_count": pl.Int64,
            MODULE_QTY_SUM: pl.Int64,
            "first_repair_date": pl.Date,
            "last_repair_date": pl.Date,
            **cost_schema(),
        }
    )

    PRIMARY_KEY = "repair_shop_yearly_cost_pk"

    repair_shop_yearly_cost_pk = "repair_shop_yearly_cost_pk"
    repair_shop_pk = "repair_shop_pk"
    repair_shop_id = "repair_shop_id"
    repair_shop_name = "repair_shop_name"
    customer_id = "customer_id"
    repair_year = "repair_year"
    year_start_date = "year_start_date"
    year_end_date = "year_end_date"
    title = "title"
    region = "region"
    country_iso_alpha2 = "country_ISO_alpha2"
    country_name = "country_name"
    city = "city"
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
            # repair_year가 null이면 PK가 null이 되므로 upstream에서 걸러야 한다.
            Check(
                E.col(cls.repair_year).non_null(),
                f"{label}Repair year is present",
                on_error="FAIL",
            ),
            Check(
                E.all(
                    E.col(cls.claim_count).non_null(),
                    E.col(cls.claim_count).gte(1),
                ),
                f"{label}Claim count is positive",
                on_error="FAIL",
            ),
            # 오타/파싱 오류로 1900년, 2099년 같은 값이 들어오면 연도 축이 망가진다.
            Check(
                E.all(
                    E.col(cls.repair_year).gte(2000),
                    E.col(cls.repair_year).lte(2100),
                ),
                f"{label}Repair year in plausible range",
                on_error="WARN",
            ),
            Check(
                E.col(cls.location).null_percentage().lt(0.1),
                f"{label}Location coverage",
                on_error="WARN",
            ),
        ]
