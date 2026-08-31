"""PAG Handling Cost Share & FoA Validation — from Common Table."""
import polars as pl
from transforms.api import transform, Input, Output


@transform.using(
    output=Output("ri.foundry.main.dataset.6cdcac3e-569b-419f-aff4-1b22122cbe5d"),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output, common):
    cm = common.polars().select(
        "project", "type", "debit_note_number", "vin", "claimNo",
        "currency", "dealId", "country_name", "country_ISO_alpha2", "region",
        "handling_origin", "handling_sum", "technical_factor", "invoiced_module_qty",
    )

    cm = cm.with_columns(
        (pl.col("handling_origin") * pl.col("technical_factor")).fill_nan(None).alias("handling_calculated"),
    )
    cm = cm.with_columns(
        pl.when(pl.col("handling_sum") == 0).then(0.0)
          .otherwise(((pl.col("handling_sum") - pl.col("handling_calculated")).abs() / pl.col("handling_sum") * 100))
          .fill_nan(None).round(3).alias("diff_percent"),
    )

    cm = cm.with_columns(
        pl.col("handling_origin").round(4),
        pl.col("handling_calculated").round(4),
        pl.col("handling_sum").round(4),
        pl.col("technical_factor").round(11),
    )

    result = cm.select(
        "project", "type", "debit_note_number", "vin", "claimNo",
        "currency", "dealId", "country_name", "country_ISO_alpha2", "region",
        "handling_origin", "technical_factor", "handling_calculated", "handling_sum",
        "invoiced_module_qty", "diff_percent",
    ).sort(["vin", "claimNo", "debit_note_number"])

    output.write_table(result)
