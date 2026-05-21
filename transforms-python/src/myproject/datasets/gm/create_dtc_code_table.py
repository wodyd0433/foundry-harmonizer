"""GM DTC Code — Unified DTC code reference table from BOLT + VITM DTC masters + claim-extracted codes."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.dtc_code import DtcCode


_OUTPUT_RID = "ri.foundry.main.dataset.43529774-3fc8-41ff-9718-11c7cbe403c8"

_BOLT_DTC_MASTER_RID = "ri.foundry.main.dataset.1fac5e98-aeec-4538-bfa0-1c61f8a37bd5"
_VITM_DTC_MASTER_RID = "ri.foundry.main.dataset.b7886ed1-8bfb-45fb-a15f-d6ec551b6879"
_BOLT_CLAIMS_RID = "ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"
_VITM_CLAIMS_RID = "ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"


@transform.using(
    output_dataset=Output(_OUTPUT_RID, checks=DtcCode.checks()),
    bolt_dtc_master=Input(_BOLT_DTC_MASTER_RID),
    vitm_dtc_master=Input(_VITM_DTC_MASTER_RID),
    bolt_claims=Input(_BOLT_CLAIMS_RID),
    vitm_claims=Input(_VITM_CLAIMS_RID),
)
def compute(output_dataset, bolt_dtc_master, vitm_dtc_master, bolt_claims, vitm_claims):
    # ----------------------------------------------------------
    # 1. Combine both DTC master lists → code_short + description
    # ----------------------------------------------------------
    bolt_master = bolt_dtc_master.polars().select(
        pl.col("dtc_code").alias("code_short"),
        pl.col("description"),
    )
    vitm_master = vitm_dtc_master.polars().select(
        pl.col("dtc_code").alias("code_short"),
        pl.col("description"),
    )
    master = (
        pl.concat([bolt_master, vitm_master])
        .filter(pl.col("code_short").is_not_null())
        .unique(subset=["code_short"], keep="first")
    )

    # ----------------------------------------------------------
    # 2. Extract unique DTC codes from both claim sources
    # ----------------------------------------------------------
    bolt_claim_df = bolt_claims.polars()
    vitm_claim_df = vitm_claims.polars()
    combined_claims = pl.concat([
        bolt_claim_df.select("dtc_codes"),
        vitm_claim_df.select("dtc_codes"),
    ])

    claim_dtcs = (
        combined_claims
        .filter(pl.col("dtc_codes").is_not_null())
        .select(pl.col("dtc_codes").explode().alias("raw_code"))
        .filter(pl.col("raw_code").is_not_null() & (pl.col("raw_code") != ""))
        .unique(subset=["raw_code"])
    )

    # Extract code_short by stripping suffix (-XX)
    claim_dtcs = claim_dtcs.with_columns(
        pl.when(pl.col("raw_code").str.contains("-"))
        .then(pl.col("raw_code").str.split("-").list.first())
        .otherwise(pl.col("raw_code"))
        .alias("code_short"),
        pl.when(pl.col("raw_code").str.contains("-"))
        .then(pl.col("raw_code"))
        .otherwise(None)
        .alias("code_long"),
    )

    # ----------------------------------------------------------
    # 3. Merge: master descriptions + claim-extracted codes
    # ----------------------------------------------------------
    claim_codes = (
        claim_dtcs
        .group_by("code_short")
        .agg(pl.col("code_long").drop_nulls().first())
        .select("code_short", "code_long")
    )

    merged = master.join(claim_codes, on="code_short", how="full", coalesce=True)

    # ----------------------------------------------------------
    # 4. Final select matching DtcCode schema
    # ----------------------------------------------------------
    result = merged.select(
        pl.col("code_short"),
        pl.col("code_long"),
        pl.col("description"),
        pl.lit(None).cast(pl.Utf8).alias("ecu"),
        pl.lit(None).cast(pl.Utf8).alias("failure_type"),
    ).filter(pl.col("code_short").is_not_null())

    output_dataset.write_table(result)
