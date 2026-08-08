"""Customer별 Billing Entry를 Ontology용 Billing Entry로 병합한다.

현재는 Volvo Billing Entry만 입력하며, 이후 고객별 데이터셋을 동일 스키마로
추가할 수 있도록 공통 BillingEntry 계약을 강제한다.
"""

from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.billing_entry import BillingEntry
from ..shared import sanitize_nan


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.34fcec16-aea8-457b-b77e-fd7ee6bb2617",
        checks=BillingEntry.checks(),
    ),
    volvo_dataset=Input(
        "ri.foundry.main.dataset.6fbc7efe-09c6-4246-bbda-c88bfbb43918",
        checks=BillingEntry.checks(prefix="VOLVO"),
    ),
)
def compute(
    output_dataset: LightweightOutput,
    volvo_dataset: LightweightInput,
) -> None:
    result = (
        volvo_dataset.polars()
        .select(BillingEntry.SCHEMA.names())
        .cast(BillingEntry.SCHEMA)
    )
    output_dataset.write_table(sanitize_nan(result))
