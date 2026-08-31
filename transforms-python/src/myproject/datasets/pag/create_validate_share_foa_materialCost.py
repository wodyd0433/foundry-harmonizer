"""PAG Material (Part) Share & FoA Validation — from Common Table."""
import polars as pl
from transforms.api import transform, Input, Output


@transform.using(
    output=Output("ri.foundry.main.dataset.b776e2db-0fb1-49db-aefe-ca6f3f91a738"),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output, common):
    cm = common.polars().select(
        "project", "type", "debit_note_number", "vin", "claimNo",
        "currency", "dealId", "country_name", "country_ISO_alpha2", "region",
        "material_origin", "material_sum", "technical_factor", "invoiced_module_qty",
    )

    cm = cm.with_columns(
        (pl.col("material_origin") * pl.col("technical_factor")).fill_nan(None).alias("material_calculated"),
    )
    cm = cm.with_columns(
        pl.when(pl.col("material_sum") == 0).then(0.0)
          .otherwise(((pl.col("material_sum") - pl.col("material_calculated")).abs() / pl.col("material_sum") * 100))
          .fill_nan(None).round(3).alias("diff_percent"),
    )

    # Rounding
    cm = cm.with_columns(
        pl.col("material_origin").round(4),
        pl.col("material_calculated").round(4),
        pl.col("material_sum").round(4),
        pl.col("technical_factor").round(11),
    )

    result = cm.select(
        "project", "type", "debit_note_number", "vin", "claimNo",
        "currency", "dealId", "country_name", "country_ISO_alpha2", "region",
        "material_origin", "technical_factor", "material_calculated", "material_sum",
        "invoiced_module_qty", "diff_percent",
    ).sort(["vin", "claimNo", "debit_note_number"])

    output.write_table(result)
