"""
TFT_1 Ford Basic Info (48V only).

[2026-07 리팩토링] C727 제거.
  - Ford Warranty Claim 파이프라인은 48V 전용으로 축소되었으므로 C727 basic info
    union 을 제거한다. (C727 은 별도 C727/VIN_Claim_History 트랙에서 계속 사용됨)
  - 출력 데이터셋 RID/경로는 그대로 유지하되 내용만 48V 로 한정한다.
  - 하위 소비자(Ford Vehicle / Ford Claim Part Item / Ford Claim Labor Item /
    Ford Warranty Claim)도 48V 전용으로 일관되게 정리된다.
"""
from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_1/TFT_1 Ford Basic Info",
    ),
    basic_info_48v=Input("ri.foundry.main.dataset.eace898a-5260-481c-ba9a-4a178b0b3265"),
)
def compute(
    output_dataset: LightweightOutput,
    basic_info_48v: LightweightInput,
):
    # 48V only — C727 union 제거 (2026-07)
    output_dataset.write_table(basic_info_48v.polars())
