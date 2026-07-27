import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle_report import VehicleReport


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.5bb980da-1a49-415d-8225-1a1c5c72546c",
        checks=VehicleReport.checks(),
    ),
    vsr_data=Input("ri.foundry.main.dataset.398aff97-e44c-4437-a401-77f9cafb01e8"),
    warranty_claims=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
)
def compute(
    output_dataset: LightweightOutput,
    vsr_data: LightweightInput,
    warranty_claims: LightweightInput,
) -> None:
    # Filter out VSRs with null publication_date or invalid/null VIN early
    vsr_df = vsr_data.polars().filter(
        pl.col("publication_date").is_not_null() & pl.col("vin").is_not_null()
    )

    claims_df = warranty_claims.polars()

    # -----------------------------------------------------------
    # 1. Match each claim to its closest-prior VSR by VIN
    #    For each claim, find the VSR with the most recent
    #    publication_date that is ON or BEFORE the repair_date.
    # -----------------------------------------------------------
    claim_vsr = (
        claims_df.select("claim_pk", "vin", "repair_date", "repair_event_pk")
        .join(
            vsr_df.select("media_item_rid", "vin", "publication_date"),
            on="vin",
            how="inner",
        )
        .filter(pl.col("publication_date") <= pl.col("repair_date"))
    )

    # Keep only the closest-prior VSR per claim (max publication_date)
    best_match = (
        claim_vsr.sort("publication_date", descending=True)
        .group_by("claim_pk")
        .first()
        .select("claim_pk", "media_item_rid", "repair_event_pk")
    )

    # -----------------------------------------------------------
    # 2. Aggregate matched claim_pks per VSR (media_item_rid)
    # -----------------------------------------------------------
    related_claims = best_match.group_by("media_item_rid").agg(
        pl.col("claim_pk").alias(VehicleReport.related_claim_pks)
    )

    # -----------------------------------------------------------
    # 3. Get the repair_event_pk for each VSR (take first if multiple)
    # -----------------------------------------------------------
    related_repair_events = best_match.group_by("media_item_rid").agg(
        pl.col("repair_event_pk").first().alias(VehicleReport.related_repair_event_pk)
    )

    # -----------------------------------------------------------
    # 4. Build PK, human-friendly ID, and harmonize columns
    # -----------------------------------------------------------
    vsr_with_ids = (
        vsr_df.sort("publication_timestamp")
        .with_columns(
            pl.col("publication_date").cast(pl.Utf8).alias("_pub_date_str"),
        )
        .with_columns(
            pl.cum_count("media_item_rid").over("vin", "publication_date").alias("_seq"),
        )
        .with_columns(
            (pl.col("vin") + pl.lit("_") + pl.col("_pub_date_str") + pl.lit("_") + pl.col("_seq").cast(pl.Utf8)).alias(
                VehicleReport.vehicle_report_pk
            )
        )
        # Harmonize odometer → mileage / mileage_type
        .with_columns(
            pl.col("odometer_value").cast(pl.Float64, strict=False).alias(VehicleReport.mileage),
            pl.col("odometer_unit").alias(VehicleReport.mileage_type),
        )
        .drop("_pub_date_str", "_seq", "publication_timestamp", "filename", "odometer_value", "odometer_unit")
    )

    # -----------------------------------------------------------
    # 5. Left-join related claims and repair events onto VSR data
    # -----------------------------------------------------------
    result = (
        vsr_with_ids.join(related_claims, on="media_item_rid", how="left")
        .join(related_repair_events, on="media_item_rid", how="left")
        .with_columns(
            pl.col(VehicleReport.related_claim_pks).fill_null([]),
        )
        .select(VehicleReport.SCHEMA.names())
    )

    output_dataset.write_table(result)
