"""PAG Landing Cost Share & FoA Validation — from Common Table."""
import polars as pl
from transforms.api import transform, Input, Output


@transform.using(
    output=Output("ri.foundry.main.dataset.637bdc74-33a9-4a21-9040-a1f72c554c25"),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output, common):
    cm = common.polars().select(
        "project", "type", "debit_note_number", "vin", "claimNo",
        "currency", "dealId", "country_name", "country_ISO_alpha2", "region",
        "landing_origin", "landing_sum", "technical_factor", "invoiced_module_qty",
    )

    cm = cm.with_columns(
        (pl.col("landing_origin") * pl.col("technical_factor")).fill_nan(None).alias("landing_calculated"),
    )
    cm = cm.with_columns(
        pl.when(pl.col("landing_sum") == 0).then(0.0)
          .otherwise(((pl.col("landing_sum") - pl.col("landing_calculated")).abs() / pl.col("landing_sum") * 100))
          .fill_nan(None).round(3).alias("diff_percent"),
    )

    cm = cm.with_columns(
        pl.col("landing_origin").round(4),
        pl.col("landing_calculated").round(4),
        pl.col("landing_sum").round(4),
        pl.col("technical_factor").round(11),
    )

    result = cm.select(
        "project", "type", "debit_note_number", "vin", "claimNo",
        "currency", "dealId", "country_name", "country_ISO_alpha2", "region",
        "landing_origin", "technical_factor", "landing_calculated", "landing_sum",
        "invoiced_module_qty", "diff_percent",
    ).sort(["vin", "claimNo", "debit_note_number"])

    output.write_table(result)
