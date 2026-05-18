"""GM VITM DTC Code — Build DTC code reference table from GM VITM DTC master list + claim-extracted codes."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.dtc_code import DtcCode


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/GM/Field General/Harmonized/GM VITM DTC Code",
        checks=DtcCode.checks(),
    ),
    dtc_master=Input("ri.foundry.main.dataset.b7886ed1-8bfb-45fb-a15f-d6ec551b6879"),
    claims=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
)
def compute(output_dataset, dtc_master, claims):
    # ----------------------------------------------------------
    # 1. GM VITM DTC master list → code_short + description
    # ----------------------------------------------------------
    master = (
        dtc_master.polars()
        .select(
            pl.col("dtc_code").alias("code_short"),
            pl.col("description"),
        )
        .filter(pl.col("code_short").is_not_null())
        .unique(subset=["code_short"], keep="first")
    )

    # ----------------------------------------------------------
    # 2. Extract unique DTC codes from claim data
    #    Claim data may have short (P0601) or long (P3037-00) codes
    # ----------------------------------------------------------
    claim_df = claims.polars()
    claim_dtcs = (
        claim_df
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
    #    - Master provides description for known codes
    #    - Claim data may have codes NOT in master (still include them)
    # ----------------------------------------------------------
    # Aggregate code_long per code_short (take first non-null)
    claim_codes = (
        claim_dtcs
        .group_by("code_short")
        .agg(pl.col("code_long").drop_nulls().first())
        .select("code_short", "code_long")
    )

    # Full outer join: master + claim codes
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
