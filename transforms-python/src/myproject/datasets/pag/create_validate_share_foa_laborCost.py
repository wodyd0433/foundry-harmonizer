"""PAG Wage (Labor) Share & FoA Validation — from Common Table."""
import polars as pl
from transforms.api import transform, Input, Output


@transform.using(
    output=Output("ri.foundry.main.dataset.9ab4a9d2-a606-4938-863b-107bdffe4f68"),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output, common):
    cm = common.polars().select(
        "project", "type", "debit_note_number", "vin", "claimNo",
        "currency", "dealId", "country_name", "country_ISO_alpha2", "region",
        "wage_origin", "wage_sum", "technical_factor", "invoiced_module_qty",
    )

    cm = cm.with_columns(
        (pl.col("wage_origin") * pl.col("technical_factor")).fill_nan(None).alias("wage_calculated"),
    )
    cm = cm.with_columns(
        pl.when(pl.col("wage_sum") == 0).then(0.0)
          .otherwise(((pl.col("wage_sum") - pl.col("wage_calculated")).abs() / pl.col("wage_sum") * 100))
          .fill_nan(None).round(3).alias("diff_percent"),
    )

    # Rounding
    cm = cm.with_columns(
        pl.col("wage_origin").round(4),
        pl.col("wage_calculated").round(4),
        pl.col("wage_sum").round(4),
        pl.col("technical_factor").round(11),
    )

    result = cm.select(
        "project", "type", "debit_note_number", "vin", "claimNo",
        "currency", "dealId", "country_name", "country_ISO_alpha2", "region",
        "wage_origin", "technical_factor", "wage_calculated", "wage_sum",
        "invoiced_module_qty", "diff_percent",
    ).sort(["vin", "claimNo", "debit_note_number"])

    output.write_table(result)
