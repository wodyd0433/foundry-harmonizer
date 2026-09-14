"""RSA Billing Entry — RSA Warranty Claim의 claim 단위 청구 금액을 Billing Entry로 만든다.

RSA는 GM/PSA와 달리 재청구서·크레딧노트 등 "정정된 금액"을 담은 별도 문서를
받지 않는다(세션21 사용자 확인). 그래서 이 Billing Entry는 항상
`entry_type="Original"`(최초 청구, 양수)만 생성하고, `Reversal`/`Revised`/
`Settlement` 엔트리는 만들지 않는다. CS가 추후 협의해서 확정하는 최종 금액은
ClaimGuard Settlement 화면에서 `unallocated_amount`(Settlement Adjustment)로
직접 입력하는 방식으로 처리한다.

과거 한국(427740) 데이터에는 크레딧(CWA)-재청구 이중계상 패턴이 존재한다(원청구가
크레딧으로 전액 취소되고 새 Operation 번호로 재청구되는 방식). 이 문제는 세션11에
이미 근본적으로 해결되어 있다 — Claim Validation 레포의
`compute_rsa_claim_validity.py` → `RSA Claim Validity (Korea)` 게이트가 매
claim을 `is_validation_eligible`로 판정하고, 기존 RSA 전용 룰 13개
(`detect_rsa_*.py`)가 전부 이 게이트를 `claim_pk` join으로 재사용해 왔다
(credit_row 529건 + superseded_reissue_after_credit 539건 = 1,068건 제외,
한국 전용, 폴란드는 이 게이트에 아예 없어 영향 없음). Billing Entry도
세션22에 이 게이트를 동일하게 재사용하도록 변경했다(세션21 초안은 이 게이트를
참조하지 않아 credit_row 529건의 음수 금액이 "Original은 양수" 스키마 규칙을
위반해 Settlement 집계 단계에서 빌드가 실패했다 — 세션22 사용자 확인 후 수정).

invoice_pk는 RSA Invoice(rsa/create_invoice_table.py)와 반드시 값이 같아야
Settlement 파이프라인이 올바르게 join되므로, 그 파일과 동일한 규칙
(`RSA-{invoice_date}-{invoice_id 또는 -1}`)을 그대로 재사용한다. 세션22에
invoice_pk에서 project를 제거해 실제 인보이스 1장이 project별로 최대 9개까지
쪼개지던 문제를 해결했다(RSA Invoice와 반드시 동일한 공식을 유지해야 함 — 두 파일
중 하나만 고치면 Settlement의 invoice_pk join이 조용히 깨진다).
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.billing_entry import BillingEntry
from ...schemas.customer import Customer
from ..shared import sanitize_nan

BILLING_ROUND = 1
ENTRY_TYPE = "Original"

# Claim Validation 레포의 compute_rsa_claim_validity.py 출력 (RSA Claim Validity (Korea)).
# 기존 RSA 전용 detect_rsa_*.py 룰 13개와 동일한 join 패턴(claim_pk, fill_null(True))을 재사용한다.
RSA_CLAIM_VALIDITY_RID = "ri.foundry.main.dataset.5a232543-02e6-4c7d-9470-29063e3c1063"

_OUTPUT_PATH = (
    "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
    "Datasets/Customers/RSA/Harmonized/RSA Billing Entry"
)


def _rsa_invoice_pk_expr() -> pl.Expr:
    """RSA Invoice(create_invoice_table.py)와 동일한 invoice_pk 규칙(project 제외, 세션22)."""
    return (
        pl.when(pl.col("invoice_id").is_not_null())
        .then(
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
            + pl.lit("-")
            + pl.col("invoice_id").cast(pl.Utf8)
        )
        .otherwise(
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
            + pl.lit("-1")
        )
    )


@transform.using(
    output_dataset=Output(_OUTPUT_PATH, checks=BillingEntry.checks()),
    rsa_warranty_claim=Input("ri.foundry.main.dataset.98f41c8e-ae6c-4eb9-a666-141990f13501"),
    rsa_claim_validity=Input(RSA_CLAIM_VALIDITY_RID),
)
def compute(
    output_dataset: LightweightOutput,
    rsa_warranty_claim: LightweightInput,
    rsa_claim_validity: LightweightInput,
) -> None:
    billing_round = pl.lit(BILLING_ROUND, dtype=pl.Int64)
    created_at = datetime.now(ZoneInfo("Asia/Seoul")).replace(tzinfo=None)

    claim_eligibility = rsa_claim_validity.polars().select("claim_pk", "is_validation_eligible")

    claims = (
        rsa_warranty_claim.polars()
        .filter(pl.col("invoice_date").is_not_null() & pl.col("claim_pk").is_not_null())
        .join(claim_eligibility, on="claim_pk", how="left")
        .with_columns(pl.col("is_validation_eligible").fill_null(True))
        .filter(pl.col("is_validation_eligible"))
        .drop("is_validation_eligible")
    )

    result = (
        claims.select(
            pl.concat_str(
                [pl.col("claim_pk"), billing_round.cast(pl.Utf8)],
                separator="-",
            ).alias(BillingEntry.billing_pk),
            pl.concat_str(
                [pl.col("claim_id"), pl.lit(ENTRY_TYPE)],
                separator="-",
            ).alias(BillingEntry.billing_title),
            pl.col("claim_pk").alias(BillingEntry.claim_pk),
            pl.col("claim_id").alias(BillingEntry.claim_id),
            pl.col("vin").alias(BillingEntry.vin),
            _rsa_invoice_pk_expr().alias(BillingEntry.invoice_pk),
            pl.col("invoice_id").alias(BillingEntry.invoice_id),
            billing_round.alias(BillingEntry.billing_round),
            pl.lit(ENTRY_TYPE).alias(BillingEntry.entry_type),
            pl.lit(created_at, dtype=pl.Datetime("us")).alias(BillingEntry.created_at),
            pl.lit("Pipeline").alias(BillingEntry.created_by),
            pl.col("currency_code").alias(BillingEntry.currency_code),
            pl.col("exchange_rate_to_usd").alias(BillingEntry.exchange_rate_to_usd),
            pl.col("total_cost_tf").alias(BillingEntry.total_cost_tf),
            pl.col("total_cost_usd_tf").alias(BillingEntry.total_cost_tf_usd),
        )
        .with_columns(pl.col("^.*cost.*$").round(2))
        .select(BillingEntry.SCHEMA.names())
        .cast(BillingEntry.SCHEMA)
        .sort(BillingEntry.billing_pk)
    )

    output_dataset.write_table(sanitize_nan(result))
