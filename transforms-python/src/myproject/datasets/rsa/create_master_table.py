import polars as pl

from ...schemas.master_table import MasterTable
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


@transform.using(
    master_dataset=Output(
        "ri.foundry.main.dataset.390b543f-bf1a-4972-a55b-4683512a26e3",
        checks=MasterTable.checks(),
    ),
    warranty_dataset=Input("ri.foundry.main.dataset.98f41c8e-ae6c-4eb9-a666-141990f13501"),
    vehicle_dataset=Input("ri.foundry.main.dataset.aa9d34d4-a1e7-4ea1-939c-f72caf69921f"),
    part_item_dataset=Input("ri.foundry.main.dataset.dcf3e58e-a03d-4e19-a96e-fdef7d8636aa"),
)
def compute(
    master_dataset: LightweightOutput,
    warranty_dataset: LightweightInput,
    vehicle_dataset: LightweightInput,
    part_item_dataset: LightweightInput,
) -> None:
    war_df = warranty_dataset.polars()
    veh_df = vehicle_dataset.polars()
    part_df = part_item_dataset.polars()

    # Aggregate part_numbers per claim_pk (comma-separated if multiple)
    part_numbers_by_claim = (
        part_df.filter(pl.col("part_number").is_not_null() & (pl.col("part_number") != ""))
        .group_by("claim_pk")
        .agg(pl.col("part_number").unique().sort().str.concat(", ").alias("_part_number"))
    )

    # Build master table: warranty claims joined with vehicle info and part numbers
    master_df = (
        war_df.join(veh_df, on=[MasterTable.vin], how="left").join(part_numbers_by_claim, on="claim_pk", how="left")
    ).select(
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
        pl.col("_part_number").alias(MasterTable.part_number),
        pl.col(MasterTable.serial_number),
        pl.col(MasterTable.dtc),
        # voc_code: RSA 원본에 VOC 코드 없음 → null
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),
        pl.col(MasterTable.voc),
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.comment),
        pl.col("city").alias(MasterTable.city),
        pl.col("state").alias(MasterTable.state),
    )

    master_dataset.write_table(master_df)
