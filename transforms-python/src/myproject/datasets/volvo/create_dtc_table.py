"""Volvo DTCs — explode DTC arrays from EV + PHEV union into individual rows.

Each claim may have multiple DTCs (stored in dtc_llm array).
This transform explodes them into one row per DTC with a sequential suffix on dtc_pk.

Column mapping:
    dtc_pk      = claim_pk + "-dtc-1", "-dtc-2", ...
    claim_pk    = "VOLVO-{vin}-{claim_number}-{period}-{project}"
    vin         = vin
    claim_id    = claim_number
    dtc         = dtc_llm (individual element after explode)
    ecu         = null
    description = dtc (individual element after explode, positionally aligned)
"""

import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc import Dtc
from myproject.datasets.volvo._union_ev_phev import union_ev_phev

_BASE = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/Volvo/4. Harmonized"


@transform.using(
    output=Output("ri.foundry.main.dataset.c8302421-2700-463b-825d-b6aba06aa098",
        checks=Dtc.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(volvo_ev, volvo_phev, output):
    df = union_ev_phev(volvo_ev, volvo_phev)

    # 1. Filter rows with valid DTC data
    df = df.filter(
        pl.col("dtc_llm").is_not_null() & (pl.col("dtc_llm").list.len() > 0)
    )

    # 2. Build claim_pk (same pattern as warranty_table, project 포함)
    df = df.with_columns(
        pl.concat_str([
            pl.lit("VOLVO-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("claim_number"),
            pl.lit("-"),
            pl.col("period"),
            pl.lit("-"),
            pl.col("project").fill_null(""),
        ]).alias("claim_pk"),
    )

    # 3. Align dtc (description) array with dtc_llm length for safe paired explode
    #    EV often has dtc=null while dtc_llm has values → pad with nulls
    df = df.with_columns(
        pl.when(pl.col("dtc").is_null())
        .then(pl.col("dtc_llm").list.eval(pl.lit(None, dtype=pl.Utf8)))
        .when(pl.col("dtc").list.len() != pl.col("dtc_llm").list.len())
        .then(pl.col("dtc_llm").list.eval(pl.lit(None, dtype=pl.Utf8)))
        .otherwise(pl.col("dtc"))
        .alias("_dtc_desc"),
    )

    # 4. Explode both arrays (positionally aligned)
    df = (
        df
        .explode("dtc_llm", "_dtc_desc")
        .filter(pl.col("dtc_llm").is_not_null() & (pl.col("dtc_llm") != ""))
    )

    # 5. Sequential suffix per claim_pk: -dtc-1, -dtc-2, ...
    df = df.with_columns(
        pl.cum_count("dtc_llm").over("claim_pk").cast(pl.Utf8).alias("_seq"),
    ).with_columns(
        (pl.col("claim_pk") + pl.lit("-dtc-") + pl.col("_seq")).alias(Dtc.dtc_pk),
    )

    # 6. Select final Dtc schema
    df = df.select(
        Dtc.dtc_pk,
        pl.col("claim_pk").alias(Dtc.claim_pk),
        pl.col("vin").alias(Dtc.vin),
        pl.col("claim_number").alias(Dtc.claim_id),
        pl.col("dtc_llm").alias(Dtc.dtc),
        pl.lit(None, dtype=pl.Utf8).alias(Dtc.ecu),
        pl.col("_dtc_desc").alias(Dtc.description),
    )

    output.write_table(df)
