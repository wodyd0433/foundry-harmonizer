"""Customer별 Billing Entry를 Ontology용 Billing Entry로 병합한다.

현재는 Volvo·PAG·RSA를 입력하며, 이후 고객별 데이터셋을 동일 스키마로 추가할 수
있도록 공통 BillingEntry 계약을 입력마다 강제한다. 각 입력이 이미 계약을
만족하므로 병합은 컬럼 순서와 타입을 맞춘 뒤 세로로 잇기만 한다.

billing_pk에는 customer prefix(PAG-, VOLVO-, RSA-)가 들어 있어 고객 간 충돌은
없다(세션22 RSA 등록, 사용자 명시적 승인 후 진행 — Contract Checks 통과 확인:
RSA 측 음수 CWA 크레딧 529건 + 재청구 539건은 `create_billing_entry.py`에서
`RSA Claim Validity (Korea)` 게이트로 이미 제외되어 union 진입 전 양수 불변식을
만족한다).
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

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
    pag_dataset=Input(
        "ri.foundry.main.dataset.91d2cf16-b7b9-4829-8d7f-a4bef7a87b8a",
        checks=BillingEntry.checks(prefix="PAG"),
    ),
    rsa_dataset=Input(
        "ri.foundry.main.dataset.d07a452d-37c9-471e-9141-9214e64bd263",
        checks=BillingEntry.checks(prefix="RSA"),
    ),
)
def compute(
    output_dataset: LightweightOutput,
    volvo_dataset: LightweightInput,
    pag_dataset: LightweightInput,
    rsa_dataset: LightweightInput,
) -> None:
    frames = [
        source.polars().select(BillingEntry.SCHEMA.names()).cast(BillingEntry.SCHEMA)
        for source in (volvo_dataset, pag_dataset, rsa_dataset)
    ]
    result = pl.concat(frames, how="vertical")
    output_dataset.write_table(sanitize_nan(result))
