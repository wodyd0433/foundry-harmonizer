import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc_code import DtcCode


@transform.using(
    # Ford master DTC dictionary (~11K codes)
    all_dtc_ford=Input("ri.foundry.main.dataset.18749292-2edf-47d8-a96d-7110f8bc3e51"),
    # DTC Mapping Ref — per-VIN DTC records with ECU, Failure_Type, and Full_DTC
    dtc_mapping_ref=Input("ri.foundry.main.dataset.3db37a59-f231-4125-8e0c-12dd5f804fcd"),
    output=Output(
        "ri.foundry.main.dataset.8f6d91cd-480d-40a7-a79c-e9abe1d412e1",
        checks=DtcCode.checks(),
    ),
)
def compute(all_dtc_ford, dtc_mapping_ref, output):
    # 1. Load Ford master DTC dictionary as spine
    master = (
        all_dtc_ford.polars(lazy=True)
        .select(
            pl.col("Malfunction_Code_DTC").alias(DtcCode.code_short),
            pl.col("Malfunction_Description").alias(DtcCode.description),
        )
        .unique(subset=[DtcCode.code_short])
    )

    # 2. Deduplicate DTC Mapping Ref — get ECU, Failure Type, and Full_DTC per short code
    #    Normalize Full_DTC: replace ":" with "-" for consistency (P0A1F:04 → P0A1F-04)
    mapping = (
        dtc_mapping_ref.polars(lazy=True)
        .select(
            pl.col("DTC").alias(DtcCode.code_short),
            pl.when(pl.col("Full_DTC").str.replace(":", "-").str.ends_with("-"))
            .then(None)
            .otherwise(pl.col("Full_DTC").str.replace(":", "-"))
            .alias(DtcCode.code_long),
            pl.col("ECU_Acronym").alias(DtcCode.ecu),
            pl.col("Failure_Type").alias(DtcCode.failure_type),
        )
        .filter(pl.col(DtcCode.code_short).is_not_null())
        .unique(subset=[DtcCode.code_short])
    )

    # 3. Left join master with mapping ref
    result = master.join(mapping, on=DtcCode.code_short, how="left")

    # 4. Select final schema
    result = result.select(DtcCode.SCHEMA.names())

    output.write_table(result)
