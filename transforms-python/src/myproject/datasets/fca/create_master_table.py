import polars as pl

from ...schemas.master_table import MasterTable
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


@transform.using(
    master_dataset=Output("ri.foundry.main.dataset.1d37051a-6765-4d4a-b4d3-4b42d6d613a7", checks=MasterTable.checks()),
    warranty_dataset=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
    vehicle_dataset=Input("ri.foundry.main.dataset.71a51075-82a3-45e4-a807-c29ad7fec372"),
    vehicle_report=Input("ri.foundry.main.dataset.5bb980da-1a49-415d-8225-1a1c5c72546c"),
)
def compute(
    master_dataset: LightweightOutput,
    warranty_dataset: LightweightInput,
    vehicle_dataset: LightweightInput,
    vehicle_report: LightweightInput,
) -> None:
    war_df = warranty_dataset.polars()
    veh_df = vehicle_dataset.polars()
    rep_df = vehicle_report.polars()

    # Filter out rows where related_claim_pks is null or empty, then explode to one row per claim pk
    rep_exploded = (
        rep_df.filter(pl.col("related_claim_pks").is_not_null() & (pl.col("related_claim_pks").list.len() > 0))
        .explode("related_claim_pks")
        .rename({"related_claim_pks": "claim_pk"})
        .select(
            "claim_pk",
            pl.col("part_number"),
            pl.when(pl.col("battery_serial_number").is_not_null())
            .then(pl.concat_list(pl.col("battery_serial_number")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias(MasterTable.serial_number),
            pl.col("dtc_codes").alias(MasterTable.dtc),
        )
    )

    # Build master table: warranty claims joined with vehicle info, then enriched with report data
    master_df = (
        war_df.join(veh_df, on=[MasterTable.vin])
        .join(rep_exploded, on=["claim_pk"], how="left")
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
            pl.col(MasterTable.part_number),
            pl.col(MasterTable.serial_number),
            pl.col(MasterTable.dtc),
            # voc_code: FCA 원본에 VOC 코드 없음 → null
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.comment),
            pl.col("city").alias(MasterTable.city),
            pl.col("state").alias(MasterTable.state),
        )
    )
    master_dataset.write_table(master_df)
