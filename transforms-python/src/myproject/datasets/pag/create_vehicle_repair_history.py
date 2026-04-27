"""PAG Vehicle Repair History — Unpivot translated job documentation into per-report rows."""
from pyspark.sql import functions as F
from transforms.api import transform_df, Input, Output


@transform_df(
    Output("ri.foundry.main.dataset.80be7b92-969d-47f9-ae83-bbe07d4eb5b4"),
    source_df=Input("ri.foundry.main.dataset.b3a8ff86-4d1d-4fef-8412-84a924071fff"),
)
def compute(source_df):
    # ── 1. Unpivot: explode each row into up to 3 report rows ──
    unpivoted = source_df.select(
        "vin",
        "debit_note_number",
        "customerStatementId",
        "repair_date",
        F.explode(
            F.array(
                F.struct(
                    F.lit("complaint").alias("report_id"),
                    F.col("complaint_furthur_information").alias("comment"),
                ),
                F.struct(
                    F.lit("cause").alias("report_id"),
                    F.col("cause_furthur_information").alias("comment"),
                ),
                F.struct(
                    F.lit("repair").alias("report_id"),
                    F.col("repair_furthur_information").alias("comment"),
                ),
            )
        ).alias("report"),
    )

    # ── 2. Select final columns and build PK ──
    result = unpivoted.select(
        F.concat_ws(
            "-",
            F.lit("PAG"),
            F.col("vin"),
            F.concat_ws("_", F.col("debit_note_number"), F.col("customerStatementId")),
            F.col("report.report_id"),
        ).alias("vehicle_repair_history_pk"),
        F.col("vin"),
        F.col("report.report_id").alias("report_id"),
        F.lit(None).cast("string").alias("mileage"),
        F.col("repair_date").alias("date"),
        F.col("report.comment").alias("comment"),
    )

    # ── 3. Exclude rows where comment is null ──
    result = result.filter(F.col("comment").isNotNull())

    return result
