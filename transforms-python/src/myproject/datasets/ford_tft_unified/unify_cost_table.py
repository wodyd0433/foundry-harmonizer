"""
TFT_1 Ford Cost Table (48V only).

[2026-07 리팩토링] C727 제거.
  - Ford Warranty Claim 파이프라인 48V 전용화에 맞춰 C727 cost table union 제거.
  - 출력 데이터셋 RID/경로는 그대로 유지하되 내용만 48V 로 한정한다.
  - 이 cost EAV 는 Ford Claim Part/Labor Item(라인 단위)과 Ford Claim Master
    (claim 단위 pivot)의 공통 소스로 계속 사용된다.
"""
from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_1/TFT_1 Ford Cost Table",
    ),
    cost_table_48v=Input("ri.foundry.main.dataset.1574d1fe-d0bb-499f-adc2-d429ba51778a"),
)
def compute(
    output_dataset: LightweightOutput,
    cost_table_48v: LightweightInput,
):
    # 48V only — C727 union 제거 (2026-07)
    output_dataset.write_table(cost_table_48v.polars())
