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
# PJT 명은 접미사 없는 클린값(``eUp`` / ``MEB`` / ``EVO``) 을 사용한다. 제조사 구분은
# 다운스트림 ``customer_id`` (``VW_{brand}``) 가 담당하므로 pjt 에 ``_VW`` 접미사를
# 붙이지 않는다. (기존 ``MEB_VW`` 등은 apply_project_mapping 의 clean_project_expr 이
# 어차피 접미사를 제거해 최종 project 는 클린값이었음 — 마스터를 클린값으로 정렬.)
_MAPPING: list[tuple[str, str]] = [
    ("5QE915592Q", "eUp"),
    ("5QE915592R", "eUp"),
    ("0Z1915592G", "MEB"),
    ("0Z1915592H", "MEB"),
    ("0Z1915592I", "MEB"),
    ("0Z1915592J", "MEB"),
    ("0Z1915599G", "MEB"),
    ("0Z1915599H", "MEB"),
    ("0Z1915599I", "MEB"),
    ("0Z1915599J", "MEB"),
    ("0Z1915599P", "MEB"),
    ("0Z1915599DJ", "EVO"),
    ("0Z1915592DJ", "EVO"),
    ("0Z1915599DL", "EVO"),
    ("0Z1915592DL", "EVO"),
]


@transform.using(
    # VW Module PN Project Master
    output_dataset=Output(
        "ri.foundry.main.dataset.73164a57-a637-44e7-ba0c-8f1b7d63fad5"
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
