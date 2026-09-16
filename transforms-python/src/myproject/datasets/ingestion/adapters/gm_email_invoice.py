"""GM's inbound invoice mail, mapped onto the ingestion contract.

GM is the richest intake and the only one that already carries the full routing taxonomy,
because the router was taught to record it this week. Everything this adapter does is
therefore a rename plus two derivations; adapters for customers whose intake carries less
will be shorter still, and will leave most of the contract null.

The classification is read from what the router actually did, never re-derived from the
subject line. The router reads the mail body as well as the subject, so a bill sent as
"GM OWT Bill 309740 수정본 반영 부탁드립니다" is correctly routed to the rebilling media set
even though no subject-line rule would catch it. Re-deriving here would quietly disagree
with where the file really went - which is the bug this whole layer was built to stop.
"""

from __future__ import annotations

import polars as pl
from transforms import expectations as E
from transforms.api import Check, Input, LightweightInput, LightweightOutput, Output, transform

from myproject.datasets.ingestion import contract

ADAPTER_ID = "gm-email-invoice"
CUSTOMER_ID = "GM"

GM_INVOICE_NOTIFICATION = "ri.foundry.main.dataset.508ab995-eeb6-4a51-8f3b-f27dcaa661d4"

OUTPUT_PATH = (
    "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
    "Datasets/Ontology/Ingestion/GM Email Invoice Adapter"
)

# The router appends this to a route key when it sends a file down the revised path. It is
# the authoritative signal for the flow: it records the media set the attachment was
# actually delivered to.
REVISED_ROUTE_SUFFIX = "_REVISED"


def to_contract(notifications: pl.DataFrame) -> pl.DataFrame:
    """Maps one row per (mail, attachment) onto the contract."""
    route_key = pl.col("route_key").cast(pl.String)
    flow = (
        pl.when(route_key.str.ends_with(REVISED_ROUTE_SUFFIX))
        .then(pl.lit(contract.FLOW_REVISED))
        .otherwise(pl.lit(contract.FLOW_ORIGINAL))
    )
    mapped = notifications.select(
        pl.lit(CUSTOMER_ID).alias("customer_id"),
        pl.col("project").cast(pl.String).str.to_uppercase().alias("project"),
        pl.col("category1").cast(pl.String).str.to_uppercase().alias("category1"),
        pl.col("category2").cast(pl.String).str.to_uppercase().alias("category2"),
        flow.alias("flow"),
        route_key.alias("route_key"),
        pl.col("destination_name").cast(pl.String).alias("route_name"),
        pl.col("email_id").cast(pl.String).alias("email_id"),
        contract.email_base_id().alias("email_base_id"),
        pl.col("filename").cast(pl.String).str.strip_chars().alias("source_filename"),
        pl.col("media_item_rid").cast(pl.String).alias("media_item_rid"),
        pl.col("received_at").cast(pl.Datetime(time_unit="us")).alias("received_at"),
    )
    # The same attachment can be recorded more than once by the router; the tracker counts
    # submissions, so a duplicate would inflate every total downstream.
    return contract.conform(mapped, adapter_id=ADAPTER_ID).unique(
        subset=["submission_pk"], keep="first"
    )


@transform.using(
    output=Output(
        OUTPUT_PATH,
        checks=[
            Check(
                E.primary_key("submission_pk"),
                "GM ingestion adapter PK",
                on_error="FAIL",
            ),
            # A flow outside the contract would be silently mistracked: the tracker decides
            # where a submission finishes from this field alone.
            Check(
                E.col("flow").is_in(*contract.FLOWS),
                "GM ingestion adapter flow is contractual",
                on_error="FAIL",
            ),
        ],
    ),
    notifications=Input(GM_INVOICE_NOTIFICATION),
)
def compute(output: LightweightOutput, notifications: LightweightInput) -> None:
    output.write_table(to_contract(notifications.polars()))
