"""Every customer's inbound submissions, in one table on one contract.

This is the only thing the ingestion tracker reads. Adding a customer is adding an adapter
and listing it here; nothing downstream changes, and no code downstream learns that the
customer exists. That is the whole point of the split - the alternative was a branch
through the tracker for each of fourteen customers, every one of them coupled to the
internals of a notification table owned by another team.

The same arrangement already runs one layer down: the automatic settlement pipeline takes
four customer adapters as inputs and unions them onto `contract_version` 1.3.
"""

from __future__ import annotations

import polars as pl
from transforms import expectations as E
from transforms.api import Check, Input, LightweightInput, LightweightOutput, Output, transform

from myproject.datasets.ingestion import contract

BASE = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Ontology/Ingestion"

GM_ADAPTER = f"{BASE}/GM Email Invoice Adapter"
PSA_ADAPTER = f"{BASE}/PSA RMA Email Adapter"

OUTPUT_PATH = f"{BASE}/Ingestion Submission"


def union_adapters(*frames: pl.DataFrame) -> pl.DataFrame:
    """Stacks adapter outputs, holding each to the contract's column order.

    `conform` has already run inside each adapter, so this re-selection is a guard rather
    than a conversion: it fails loudly here if an adapter drifts from the contract, rather
    than letting a misaligned column reach the tracker and be read as another field.
    """
    aligned = [frame.select(contract.CONTRACT_COLUMNS) for frame in frames]
    return pl.concat(aligned, how="vertical")


@transform.using(
    output=Output(
        OUTPUT_PATH,
        checks=[
            Check(
                E.primary_key("submission_pk"),
                "Ingestion Submission PK",
                on_error="FAIL",
            ),
            Check(
                E.col("flow").is_in(*contract.FLOWS),
                "Flow is contractual",
                on_error="FAIL",
            ),
            Check(
                E.col("customer_id").non_null(),
                "Every submission names its customer",
                on_error="FAIL",
            ),
            # One version in flight at a time. A second would mean the tracker is reading
            # two shapes at once, which is exactly what this table exists to prevent.
            Check(
                E.col("contract_version").equals(contract.CONTRACT_VERSION),
                "Single contract version",
                on_error="FAIL",
            ),
        ],
    ),
    gm=Input(GM_ADAPTER),
    psa=Input(PSA_ADAPTER),
)
def compute(output: LightweightOutput, gm: LightweightInput, psa: LightweightInput) -> None:
    output.write_table(union_adapters(gm.polars(), psa.polars()))
