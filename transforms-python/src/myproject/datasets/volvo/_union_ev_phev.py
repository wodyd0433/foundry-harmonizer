"""Utility to union EV and PHEV Volvo datasets into a single LazyFrame.

Column standardization rules:
  - Same name / same meaning: direct union
  - Same meaning / different name: standardized name
  - One-side only: kept (null for the other source)
  - Dropped: mfg_site, module_id, location_in_bat, cell_measurements, dtc_becm

Standardized renames:
  EV number_of_modules / PHEV fitted_part_qty -> quantity (Float64)
  EV media_item_rid_aeki / PHEV media_item_rid_spec -> media_item_rid_source
  EV filename_aeki / PHEV filename_spec -> filename_source
  EV module_id_cleaned / PHEV serial_number -> serial_number (List[Utf8])
  EV total_cost_aeki / PHEV total_cost_spec -> total_cost_source
  PHEV material_cost_spec -> material_cost_source
  PHEV labor_cost_spec -> labor_cost_source
"""

import polars as pl
from transforms.api import LightweightInput


# Columns to drop from each source
_EV_DROP = ["mfg_site", "module_id", "location_in_bat", "cell_measurements"]
_PHEV_DROP = ["dtc_becm"]

# Rename mappings for each source
_EV_RENAME = {
    "number_of_modules": "quantity",
    "media_item_rid_aeki": "media_item_rid_source",
    "media_reference_aeki": "media_reference_source",
    "filename_aeki": "filename_source",
    "module_id_cleaned": "serial_number",
    "total_cost_aeki": "total_cost_source",
}

_PHEV_RENAME = {
    "fitted_part_qty": "quantity",
    "media_item_rid_spec": "media_item_rid_source",
    "media_reference_spec": "media_reference_source",
    "filename_spec": "filename_source",
    "total_cost_spec": "total_cost_source",
    "material_cost_spec": "material_cost_source",
    "labor_cost_spec": "labor_cost_source",
}


def union_ev_phev(
    ev_input: LightweightInput,
    phev_input: LightweightInput,
) -> pl.LazyFrame:
    """Read both inputs, standardize columns, and return a diagonal union.

    Returns a LazyFrame containing all rows from EV and PHEV with a `source`
    column ("EV" or "PHEV") for traceability.
    """
    # --- EV ---
    ev = (
        ev_input.polars(lazy=True)
        .drop(_EV_DROP)
        .rename(_EV_RENAME)
        .with_columns(
            pl.col("quantity").cast(pl.Float64),
            pl.lit("EV").alias("source"),
        )
    )

    # --- PHEV ---
    # serial_number in PHEV is String; wrap into List[Utf8] to match EV's Array type.
    phev = (
        phev_input.polars(lazy=True)
        .drop(_PHEV_DROP)
        .rename(_PHEV_RENAME)
        .with_columns(
            pl.col("quantity").cast(pl.Float64),
            pl.when(pl.col("serial_number").is_not_null())
            .then(pl.col("serial_number").str.split(",").list.eval(pl.element().str.strip_chars()))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias("serial_number"),
            pl.lit("PHEV").alias("source"),
        )
    )

    # Diagonal union: keeps all columns from both sides, fills missing with null
    unified = pl.concat([ev, phev], how="diagonal")

    # Fill null VIN with chassis_number
    unified = unified.with_columns(
        pl.when(pl.col("vin").is_not_null())
        .then(pl.col("vin"))
        .otherwise(pl.col("chassis_number"))
        .alias("vin"),
    )

    # Filter out rows where both vin and chassis_number are null
    unified = unified.filter(pl.col("vin").is_not_null())

    # Pre-compute TF-applied cost columns at row level
    # TF(Technical Factor)를 row 단위로 미리 곱해서, 이후 그룹화 시 sum만 수행
    tf = pl.col("tf").fill_null(1.0)
    unified = unified.with_columns(
        (pl.col("labor_cost").fill_null(0.0) * tf).alias("labor_cost_tf"),
        (pl.col("material_cost").fill_null(0.0) * tf).alias("material_cost_tf"),
        (pl.col("markup_cost").fill_null(0.0) * tf).alias("markup_cost_tf"),
        (pl.col("handling_cost").fill_null(0.0) * tf).alias("handling_cost_tf"),
        (pl.col("total_cost_source").fill_null(0.0) * tf).alias("total_cost_source_tf"),
    )

    return unified
