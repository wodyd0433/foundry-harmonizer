"""Ford Master Table — QMS-compatible claim master for the Common pipeline.

Joins the unified Ford Warranty Claim (48V + C727 merged via
`ford_tft_unified`) with Ford Vehicle on VIN, then projects onto the
shared MasterTable schema so it can be concatenated with the other OEMs
in `merge/merge_master_table.py`.

Notes
-----
- `part_number` is not available in the Ford warranty/vehicle harmonized
  layer (it lives at the line-item level in `Ford Claim Part Item`), so
  it is set to NULL here — matching the behavior of OEMs that surface
  part numbers in dedicated downstream tables.
- `comment` is left NULL (parity with other OEMs that have no claim-level
  comment field).
"""

import polars as pl

from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.master_table import MasterTable


@transform.using(
    master_dataset=Output(
        # New output dataset for the Ford Master Table — will be created on
        # first build at the path below; same folder as Ford Warranty Claim
        # / Ford Vehicle.
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/48V/Harmonized/Ford Master Table",
        checks=MasterTable.checks(),
    ),
    warranty_dataset=Input("ri.foundry.main.dataset.3e261f0c-354d-471f-82be-129b4cb454d4"),
    vehicle_dataset=Input("ri.foundry.main.dataset.54133739-513e-4f37-9743-c532d5c79a8e"),
)
def compute(
    master_dataset: LightweightOutput,
    warranty_dataset: LightweightInput,
    vehicle_dataset: LightweightInput,
) -> None:
    war_df = warranty_dataset.polars()
    veh_df = vehicle_dataset.polars()

    master_df = (
        war_df.join(veh_df, on=[MasterTable.vin], how="left")
        .select(
            pl.col(MasterTable.claim_id),
            pl.col(MasterTable.vin),
            pl.col("model").alias(MasterTable.vehicle_name),
            pl.col(MasterTable.assembly_date),
            pl.col(MasterTable.warranty_start_date),
            pl.col("customer_delivery_date").alias(MasterTable.vehicle_received_date),
            pl.col(MasterTable.customer_id),
            pl.col(MasterTable.mileage),
            pl.col(MasterTable.mileage_type),
            pl.col(MasterTable.repair_date),
            pl.col(MasterTable.occurrence_date),
            pl.col(MasterTable.received_date),
            pl.col(MasterTable.country_name),
            pl.col(MasterTable.country_ISO_alpha2),
            pl.col(MasterTable.market),
            pl.col(MasterTable.invoice_id),
            pl.col(MasterTable.invoice_date),
            pl.col(MasterTable.project),
            # part_number is not in the Ford warranty/vehicle harmonized layer
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.part_number),
            pl.col(MasterTable.serial_number),
            pl.col(MasterTable.dtc),
            # voc_code: Ford 원본에 VOC 코드 없음 → null
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),
            pl.col(MasterTable.voc),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.comment),
            pl.col(MasterTable.city),
            pl.col(MasterTable.state),
        )
    )

    master_dataset.write_table(master_df)
