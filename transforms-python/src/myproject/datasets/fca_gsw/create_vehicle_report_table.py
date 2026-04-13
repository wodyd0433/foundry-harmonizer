import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle_report import VehicleReport


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f6afa037-424b-4d14-b931-21a1cf09670a",
        checks=VehicleReport.checks(),
    ),
    vsr_data=Input("ri.foundry.main.dataset.c9fba614-6005-4387-aeb5-e8c331aaf333"),
    vehicle_info=Input("ri.foundry.main.dataset.6eeafd82-b800-4512-99cf-3060411274c2"),
)
def compute(
    output_dataset: LightweightOutput,
    vsr_data: LightweightInput,
    vehicle_info: LightweightInput,
) -> None:
    # -----------------------------------------------------------
    # 0. Prepare sources
    # -----------------------------------------------------------
    # VSR data: publication_date is originally epoch seconds
    # (e.g. 1774874077 → 2026-03-30).
    # Depending on runtime the Polars dtype differs:
    #   - Datetime (build runtime reads the Spark TIMESTAMP as Datetime)
    #     → already a proper timestamp, just cast to Date.
    #   - Int64 / Utf8 (lightweight/preview reads raw numeric)
    #     → epoch seconds, multiply by 1_000_000 to get μs then Datetime → Date.
    vsr_raw = vsr_data.polars()
    src_dtype = vsr_raw.schema["publication_date"]

    if src_dtype == pl.Date:
        # Already Date – nothing to do
        vsr_df = vsr_raw.with_columns(
            pl.col("publication_date").cast(pl.Datetime("us")).alias("publication_timestamp"),
        )
    elif src_dtype.is_(pl.Datetime) or (isinstance(src_dtype, pl.Datetime)):
        # Datetime – cast straight to Date
        vsr_df = vsr_raw.with_columns(
            pl.col("publication_date").alias("publication_timestamp"),
        ).with_columns(
            pl.col("publication_timestamp").cast(pl.Date).alias("publication_date"),
        )
    else:
        # Numeric (epoch seconds) – convert seconds → μs → Datetime → Date
        vsr_df = vsr_raw.with_columns(
            (pl.col("publication_date").cast(pl.Int64) * 1_000_000)
            .cast(pl.Datetime("us"))
            .alias("publication_timestamp"),
        ).with_columns(
            pl.col("publication_timestamp").cast(pl.Date).alias("publication_date"),
        )

    # Vehicle info: occurrence_date may come as Date or epoch millis
    vi_df = vehicle_info.polars()
    if vi_df.schema["occurrence_date"] != pl.Date:
        vi_df = vi_df.with_columns(
            pl.col("occurrence_date").cast(pl.Int64).cast(pl.Datetime("ms")).cast(pl.Date).alias("occurrence_date"),
        )

    # -----------------------------------------------------------
    # 1. Match each vehicle_info row to the closest VSR by VIN
    #    Pick the VSR whose publication_date is nearest (by absolute
    #    day-difference) to the occurrence_date.
    # -----------------------------------------------------------
    claim_vsr = (
        vi_df.select("primary_key", "vin", "occurrence_date")
        .join(
            vsr_df.select("media_item_rid", "vin", "publication_date"),
            on="vin",
            how="inner",
        )
        .with_columns(
            (pl.col("publication_date") - pl.col("occurrence_date")).abs().alias("_date_diff"),
        )
    )

    # Keep only the closest VSR per claim (min absolute date difference)
    best_match = claim_vsr.sort("_date_diff").group_by("primary_key").first().select("primary_key", "media_item_rid")

    # -----------------------------------------------------------
    # 2. Build vehicle_report rows from vehicle_info (base)
    #    Left-join VSR data to enrich with media_item_rid & VSR fields.
    #
    #    publication_date resolution order:
    #      1) VSR publication_date  – preferred, from the matched VSR record
    #      2) occurrence_date       – fallback when no VSR is matched
    #      3) ticket_number / "unknown" – last resort, used only in PK string
    # -----------------------------------------------------------
    vi_with_vsr = vi_df.join(best_match, on="primary_key", how="left").join(
        vsr_df.select(
            "media_item_rid",
            pl.col("publication_date").alias("vsr_publication_date"),
            pl.col("battery_serial_number").alias("vsr_battery_serial_number"),
            pl.col("part_number").alias("vsr_part_number"),
            pl.col("serial_number").alias("vsr_serial_number"),
            pl.col("dtc_codes").alias("vsr_dtc_codes"),
            pl.col("odometer_value").alias("vsr_odometer_value"),
            pl.col("odometer_unit").alias("vsr_odometer_unit"),
        ),
        on="media_item_rid",
        how="left",
    )

    # Build PK: vin + publication_date + seq (same pattern as FCA)
    vi_rows = (
        vi_with_vsr.with_columns(
            # Resolve publication_date:
            #   VSR publication_date → occurrence_date (fallback when VSR not matched)
            pl.coalesce("vsr_publication_date", "occurrence_date").alias("_resolved_pub_date"),
        )
        .with_columns(
            # For PK string: date string → ticket_number → "unknown"
            pl.coalesce(
                pl.col("_resolved_pub_date").cast(pl.Utf8),
                pl.col("ticket_number"),
            )
            .fill_null("unknown")
            .alias("_pub_date_str"),
        )
        .with_columns(
            pl.cum_count("vin").over("vin", "_pub_date_str").alias("_seq"),
        )
        .select(
            (pl.col("vin") + pl.lit("_") + pl.col("_pub_date_str") + pl.lit("_") + pl.col("_seq").cast(pl.Utf8)).alias(
                VehicleReport.vehicle_report_pk
            ),
            pl.col("media_item_rid").alias(VehicleReport.media_item_rid),
            pl.col("vin").alias(VehicleReport.vin),
            pl.col("_resolved_pub_date").alias(VehicleReport.publication_date),
            pl.col("vsr_battery_serial_number").alias(VehicleReport.battery_serial_number),
            pl.col("vsr_part_number").alias(VehicleReport.part_number),
            # Prefer VSR serial_number; fallback to vehicle_info serial_number
            pl.coalesce("vsr_serial_number", "serial_number").alias(VehicleReport.serial_number),
            # Prefer VSR dtc_codes; fallback to vehicle_info dtc
            pl.coalesce("vsr_dtc_codes", "dtc").alias(VehicleReport.dtc_codes),
            # Prefer VSR odometer; fallback to vehicle_info mileage
            pl.coalesce(
                pl.col("vsr_odometer_value").cast(pl.Float64, strict=False),
                pl.col("mileage").cast(pl.Float64, strict=False),
            ).alias(VehicleReport.mileage),
            pl.coalesce("vsr_odometer_unit", "mileage_type").alias(VehicleReport.mileage_type),
            pl.lit([]).cast(pl.List(pl.Utf8)).alias(VehicleReport.related_claim_pks),
            pl.lit(None).cast(pl.Utf8).alias(VehicleReport.related_repair_event_pk),
        )
    )

    # -----------------------------------------------------------
    # 3. VSR-only rows: VSRs whose VIN does NOT appear in vehicle_info
    # -----------------------------------------------------------
    vi_vins = vi_df.select("vin").unique()
    vsr_only = vsr_df.join(vi_vins, on="vin", how="anti")

    if vsr_only.height > 0:
        vsr_only_rows = (
            vsr_only.sort("publication_timestamp")
            .with_columns(
                pl.col("publication_date").cast(pl.Utf8).alias("_pub_date_str"),
            )
            .with_columns(
                pl.cum_count("media_item_rid").over("vin", "publication_date").alias("_seq"),
            )
            .select(
                (
                    pl.col("vin") + pl.lit("_") + pl.col("_pub_date_str") + pl.lit("_") + pl.col("_seq").cast(pl.Utf8)
                ).alias(VehicleReport.vehicle_report_pk),
                pl.col("media_item_rid").alias(VehicleReport.media_item_rid),
                pl.col("vin").alias(VehicleReport.vin),
                pl.col("publication_date").alias(VehicleReport.publication_date),
                pl.col("battery_serial_number").alias(VehicleReport.battery_serial_number),
                pl.col("part_number").alias(VehicleReport.part_number),
                pl.col("serial_number").alias(VehicleReport.serial_number),
                pl.col("dtc_codes").alias(VehicleReport.dtc_codes),
                pl.col("odometer_value").cast(pl.Float64, strict=False).alias(VehicleReport.mileage),
                pl.col("odometer_unit").alias(VehicleReport.mileage_type),
                pl.lit([]).cast(pl.List(pl.Utf8)).alias(VehicleReport.related_claim_pks),
                pl.lit(None).cast(pl.Utf8).alias(VehicleReport.related_repair_event_pk),
            )
        )
        result = pl.concat([vi_rows, vsr_only_rows], how="vertical")
    else:
        result = vi_rows

    # -----------------------------------------------------------
    # 4. Final select to guarantee schema order
    # -----------------------------------------------------------
    result = result.select(VehicleReport.SCHEMA.names())

    output_dataset.write_table(result)
