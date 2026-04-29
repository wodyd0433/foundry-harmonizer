"""PAG Vehicle Repair History — Unpivot translated job documentation into per-report rows."""
import polars as pl
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput
from ...schemas.vehicle_repair_history import VehicleRepairHistory


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.80be7b92-969d-47f9-ae83-bbe07d4eb5b4",
        checks=VehicleRepairHistory.checks(),
    ),
    source_df=Input("ri.foundry.main.dataset.b3a8ff86-4d1d-4fef-8412-84a924071fff"),
)
def compute(output_dataset: LightweightOutput, source_df: LightweightInput) -> None:
    df = source_df.polars()

    # ── 1. Unpivot: explode each row into up to 3 report rows ──
    report_types = [
        ("complaint", "complaint_furthur_information"),
        ("cause", "cause_furthur_information"),
        ("repair", "repair_furthur_information"),
    ]

    frames = []
    for report_id, comment_col in report_types:
        part = df.select(
            "vin",
            "debit_note_number",
            "customerStatementId",
            "repair_date",
            pl.lit(report_id).alias("report_id"),
            pl.col(comment_col).alias("comment"),
        ).filter(pl.col("comment").is_not_null())
        frames.append(part)

    unpivoted = pl.concat(frames)

    # ── 2. Select final columns and build PK ──
    result = unpivoted.select(
        (
            pl.lit("PAG")
            + pl.lit("-")
            + pl.col("vin")
            + pl.lit("-")
            + pl.col("debit_note_number")
            + pl.lit("_")
            + pl.col("customerStatementId")
            + pl.lit("-")
            + pl.col("report_id")
        ).alias(VehicleRepairHistory.vehicle_repair_history_pk),
        pl.col("vin").alias(VehicleRepairHistory.vin),
        pl.col("report_id").alias(VehicleRepairHistory.report_id),
        pl.lit(None).cast(pl.Int64).alias(VehicleRepairHistory.mileage),
        pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias(VehicleRepairHistory.date),
        pl.col("comment").alias(VehicleRepairHistory.comment),
    )

    output_dataset.write_table(result)
