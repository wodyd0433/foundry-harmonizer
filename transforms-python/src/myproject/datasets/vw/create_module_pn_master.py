"""VW Module Part Number → Project (PJT) lookup master.

LG 가 공급하는 valid VW 배터리 모듈 PN 과 그것이 적용되는 차종 프로젝트 (PJT)
의 매핑. 보증 claim 의 demounted_part / mounted_part 를 이 표에 join 하여
해당 청구가 어느 PJT (eUp / MEB / EVO) 에 속하는지 식별한다.

데이터 출처: 도메인 담당자 (15 행).

매핑 키:
  - ``module_pn``: VW 표준 part number 형식.
    BatterieModule data_source 의 ``XXXXXX0Z1Y`` 형태는
    ``_constants._normalize_part_number_expr()`` 으로 ``0Z1XXXXXXY`` 표준
    형태로 변환된 뒤 join 된다.

다른 customer 의 master 데이터셋 (e.g. FCA LOP master, JLR Pack Replacement
master) 과 동일하게 inline 코드로 정의한 single-source-of-truth.
"""

import polars as pl
from transforms.api import LightweightOutput, Output, transform

# (module_pn, pjt) 매핑 - 도메인 담당자 제공 (15 행).
# PJT 명 컨벤션: ``{차종}_{제조사}`` (예: ``MEB_VW``).
_MAPPING: list[tuple[str, str]] = [
    ("5QE915592Q", "eUp_VW"),
    ("5QE915592R", "eUp_VW"),
    ("0Z1915592G", "MEB_VW"),
    ("0Z1915592H", "MEB_VW"),
    ("0Z1915592I", "MEB_VW"),
    ("0Z1915592J", "MEB_VW"),
    ("0Z1915599G", "MEB_VW"),
    ("0Z1915599H", "MEB_VW"),
    ("0Z1915599I", "MEB_VW"),
    ("0Z1915599J", "MEB_VW"),
    ("0Z1915599P", "MEB_VW"),
    ("0Z1915599DJ", "EVO_VW"),
    ("0Z1915592DJ", "EVO_VW"),
    ("0Z1915599DL", "EVO_VW"),
    ("0Z1915592DL", "EVO_VW"),
]


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/00. Master/VW Module PN Project Master"
    ),
)
def compute(output_dataset: LightweightOutput) -> None:
    df = pl.DataFrame(
        {
            "module_pn": [pn for pn, _ in _MAPPING],
            "pjt": [pjt for _, pjt in _MAPPING],
        }
    )
    output_dataset.write_table(df)
