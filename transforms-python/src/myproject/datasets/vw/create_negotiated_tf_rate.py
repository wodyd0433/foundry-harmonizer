"""VW Negotiated TF Rate — 협의 TF율 마스터 (code-seeded).

LGES↔VW 그룹(VW/SKODA/AUDI/SEAT) 이 **contestable 산정용으로 협의한 TF율**을 담는
마스터 테이블. Raw 데이터의 TF(Technischer Faktor) 를 무시하고, 아래 협의율을 모든
VIN 에 일괄 적용하기 위한 소스 오브 트루스이다 (source of truth = 이 코드).

[다른 제조사와의 관계]
다른 제조사(HKMC/JLR/RSA 등)는 기대 TF 를 소스 데이터 또는 룰 코드에 내재하고 있어
별도 요율 마스터가 없다. VW 는 협의 요율을 명시적으로 관리해야 하므로, 다른 제조사의
"TF 는 코드/소스에 둔다" 관례와 동일하게 **코드에 정의**하되, 가시성/참조를 위해
데이터셋으로 materialize 한다. (온톨로지 객체는 생성하지 않음 — 다른 제조사 요율과 동일 수준)

[스키마 — long 형태]
    tf_rate_pk            : PK  "VW|{brand}|{project}|{category}|{bucket}"
    customer_id           : "VW"
    brand                 : VW / SKODA / AUDI / SEAT / "*"(전 브랜드 기본값)
    project               : MEB_VW 등 / "*"(전 프로젝트 기본값)
    category              : General / Action / Specific / "*"
    warranty_year_bucket  : "1-2" / "3-4"
    negotiated_tf         : 협의 TF율 (0.6 / 0.215)
    note                  : 비고

[협의율] (요청사항)
    - 1~2년차: 0.6
    - 3~4년차: 0.215
    - 5년차(OOW) 및 보증연차 미상: 마스터에 행 없음 → 협의 미적용(raw 유지).

[해석/폴백]
    create_warranty_table 이 (brand, project, category, warranty_year_bucket) 로
    조회하며, brand/project/category 는 정확 매칭 또는 "*"(기본값) 매칭을 허용하고
    더 구체적인 행을 우선한다 (``_constants.resolve_negotiated_tf``).
    초기값은 브랜드/프로젝트 무관 일괄이라 "*" wildcard 행만 둔다. 향후 특정
    브랜드/프로젝트/카테고리가 다른 율로 협의되면 해당 조합 행만 추가하면 된다.

    Specific 카테고리는 아직 데이터가 없지만 곧 유입될 예정이라 행을 미리 만들어 둔다.
"""

import polars as pl
from transforms.api import LightweightOutput, Output, transform

# ── 협의 TF율 (source of truth) ───────────────────────────────────────────────
_RATE_1_2 = 0.6      # 1~2년차
_RATE_3_4 = 0.215    # 3~4년차

# category: General/Action/Specific (Specific 은 곧 유입될 데이터 대비 미리 생성)
_CATEGORIES = ["General", "Action", "Specific"]

# 초기: 브랜드/프로젝트 무관 일괄 (wildcard). 향후 per-brand/project override 행 추가 가능.
_WILDCARD = "*"

_MASTER_SCHEMA = {
    "tf_rate_pk": pl.Utf8,
    "customer_id": pl.Utf8,
    "brand": pl.Utf8,
    "project": pl.Utf8,
    "category": pl.Utf8,
    "warranty_year_bucket": pl.Utf8,
    "negotiated_tf": pl.Float64,
    "note": pl.Utf8,
}


def _seed_rows() -> list[dict]:
    """협의 TF율 마스터 초기 행 (brand=*, project=* 일괄 · category×bucket)."""
    rows: list[dict] = []
    for category in _CATEGORIES:
        for bucket, tf in (("1-2", _RATE_1_2), ("3-4", _RATE_3_4)):
            rows.append(
                {
                    "tf_rate_pk": f"VW|{_WILDCARD}|{_WILDCARD}|{category}|{bucket}",
                    "customer_id": "VW",
                    "brand": _WILDCARD,
                    "project": _WILDCARD,
                    "category": category,
                    "warranty_year_bucket": bucket,
                    "negotiated_tf": tf,
                    "note": "2026 LGES-VW negotiated TF (uniform default)",
                }
            )
    return rows


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/00. Master/VW Negotiated TF Rate"
    ),
)
def compute(output_dataset: LightweightOutput) -> None:
    df = pl.DataFrame(_seed_rows(), schema=_MASTER_SCHEMA)
    output_dataset.write_table(df)
