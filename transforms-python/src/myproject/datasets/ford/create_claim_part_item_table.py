from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.132ea433-428f-49c7-b6f7-768759cea35f",
        checks=ClaimPartItem.checks(),
    ),
    # Unified TFT_1 inputs (48V + C727 already merged)
    cost_table=Input(
        "ri.foundry.main.dataset.0afa5afd-8253-4eb3-8e1d-b06334358a17",
    ),
    basic_info=Input(
        "ri.foundry.main.dataset.2490a8ef-24df-41b7-b61e-15a370c0379a",
    ),
    # Enriched claims: source of truth for the effective TF rate.
    #   `Calculated_TF_LG` is computed upstream from ford_48v_invoice_master
    #   (confirmed_tf_rate preferred, temporary_tf_rate fallback) per invoice.
    enriched_claims=Input(
        "ri.foundry.main.dataset.61433e81-fab0-4b67-bb69-f58b8384ff11",
    ),
)
def compute(
    output_dataset: LightweightOutput,
    cost_table: LightweightInput,
    basic_info: LightweightInput,
    enriched_claims: LightweightInput,
):
    cost_df = cost_table.polars()
    basic_df = basic_info.polars()
    tf_df = enriched_claims.polars()

    # Build project lookup from basic_info (VIN+Claim_ID → Project_Name)
    project_lookup = (
        basic_df
        .select(
            pl.col("VIN"),
            pl.col("Claim_ID"),
            pl.col("Project_Name").alias("_project"),
        )
        .unique(subset=["VIN", "Claim_ID"])
    )

    # -----------------------------------------------------------
    # Claim-level TF lookup from enriched claims (Claim CS Manager Output_48V).
    # `Calculated_TF_LG` already incorporates the invoice-master derived rate
    # (per period / per category / confirmed-vs-temporary) so the harmonizer
    # does NOT need to hardcode any period table.
    # -----------------------------------------------------------
    tf_lookup = (
        tf_df
        .select(
            pl.col("VIN"),
            pl.col("Claim_Key"),
            pl.col("dtc_category"),
            pl.col("category1"),
            pl.col("Calculated_TF_LG"),
        )
        .unique(subset=["VIN", "Claim_Key"])
    )

    # -----------------------------------------------------------
    # 1. Filter for Part-related rows with Line_No (line-level only)
    # -----------------------------------------------------------
    part_fields = ["Part Code", "Part Description", "Part Cost", "Part QTY"]
    parts_raw = cost_df.filter(
        pl.col("Data").is_in(part_fields) & pl.col("Line_No").is_not_null()
    )

    # -----------------------------------------------------------
    # 2. Pivot EAV → columnar per (VIN, Claim_ID, Line_No)
    # -----------------------------------------------------------
    parts_pivot = parts_raw.pivot(
        on="Data",
        index=["VIN", "Claim_ID", "Line_No"],
        values="Value",
        aggregate_function="first",
    )

    # -----------------------------------------------------------
    # 3. Join with project lookup and TF lookup
    # -----------------------------------------------------------
    result = (
        parts_pivot
        .join(project_lookup, on=["VIN", "Claim_ID"], how="left")
        .join(
            tf_lookup,
            left_on=["VIN", "Claim_ID"],
            right_on=["VIN", "Claim_Key"],
            how="left",
        )
        .select(
            pl.col("VIN").alias("vin"),
            pl.col("Claim_ID").alias("claim_id"),
            pl.col("Line_No").alias("line_no"),
            pl.col("Part Code").alias(ClaimPartItem.part_number),
            pl.col("Part Description").alias(ClaimPartItem.part_description),
            pl.col("Part Cost").cast(pl.Float64, strict=False).alias(ClaimPartItem.part_cost),
            pl.col("Part QTY").cast(pl.Int64, strict=False).alias(ClaimPartItem.quantity),
            pl.col("_project"),
            pl.col("dtc_category"),
            pl.col("category1"),
            pl.col("Calculated_TF_LG"),
        )
    )

    # -----------------------------------------------------------
    # 4. Resolve effective TF rate per part.
    #
    #    Source of truth: `Calculated_TF_LG` from enriched claims
    #    (= ford_48v_invoice_master.confirmed_tf_rate, falling back to
    #    temporary_tf_rate, per invoice / period / category).
    #
    #    Business override (General-only):
    #        DTC absence on a General claim means the claim is not eligible
    #        for the negotiated TF rate, so TF is forced to 0 regardless of
    #        what the master says.
    #            dtc_category ∈ {NO_DTC, PCM_ONLY}  →  0.0
    #
    #    For Action / Specific claims, DTC absence is expected (recall /
    #    campaign / specific fix), so the master rate (currently 0.75)
    #    applies unconditionally.
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.when(
            (pl.col("category1") == "general")
            & pl.col("dtc_category").is_in(["NO_DTC", "PCM_ONLY"])
        )
        .then(pl.lit(0.0))
        .otherwise(pl.col("Calculated_TF_LG"))
        .alias("_tf"),
    )

    # -----------------------------------------------------------
    # 5. Generate PKs
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.lit(Customer.FORD).alias(ClaimPartItem.customer_id),
        pl.concat_str(
            [pl.lit(Customer.FORD), pl.col("vin"), pl.col("claim_id"),
             pl.col(ClaimPartItem.part_number), pl.col("line_no")],
            separator="-",
        ).alias(ClaimPartItem.claim_part_item_pk),
        pl.concat_str(
            [pl.lit(Customer.FORD), pl.col("vin"), pl.col("claim_id")],
            separator="-",
        ).alias(ClaimPartItem.claim_pk),
    )

    # -----------------------------------------------------------
    # 6. Calculate TF-adjusted costs
    #    technical_factor = effective TF rate (master-driven)
    #    part_cost_tf = part_cost * technical_factor
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.col("_tf").alias(ClaimPartItem.technical_factor),
        (pl.col(ClaimPartItem.part_cost) * pl.col("_tf")).alias(ClaimPartItem.part_cost_tf),
    )

    # -----------------------------------------------------------
    # 7. Final select matching schema
    # -----------------------------------------------------------
    result = result.select(
        pl.col(ClaimPartItem.claim_part_item_pk),
        pl.col(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.col(ClaimPartItem.customer_id),
        pl.col(ClaimPartItem.part_number),
        pl.col(ClaimPartItem.part_description),
        pl.col(ClaimPartItem.quantity),
        pl.col(ClaimPartItem.part_cost),
        pl.lit("USD").alias(ClaimPartItem.currency_code),
        pl.lit(None).cast(pl.Float64).alias(ClaimPartItem.exchange_rate_to_usd),
        pl.lit(None).cast(pl.Float64).alias(ClaimPartItem.part_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
        pl.col(ClaimPartItem.technical_factor),
        pl.col(ClaimPartItem.part_cost_tf),
        pl.lit(None).cast(pl.Float64).alias(ClaimPartItem.part_cost_usd_tf),
        pl.col("_project").alias(ClaimPartItem.project),
        pl.lit("Pack").alias(ClaimPartItem.component),
    )

    output_dataset.write_table(result)
