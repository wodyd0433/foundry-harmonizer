"""Volvo Master Table — one row per claim, QMS-compatible format.

Maps EV + PHEV Warranty Claim Integrated data to the MasterTable schema.
No aggregation needed as input is already at claim level.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.master_table import MasterTable
from ..shared import MILEAGE_TYPE_MAP
from ._union_ev_phev import union_ev_phev


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.71f3033c-e10c-476c-8d9b-72dd05b66aa2",
        checks=MasterTable.checks(schema=MasterTable.VOLVO_SCHEMA),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput, volvo_phev: LightweightInput):
    unified = union_ev_phev(volvo_ev, volvo_phev)

    result = (
        unified
        .with_columns(
            pl.col("serial_number").list.first().alias("serial_number_str"),
        )
        .select(
            pl.col("claim_number").alias(MasterTable.claim_id),
            pl.col("vin").alias(MasterTable.vin),
            pl.col("model_name").alias(MasterTable.vehicle_name),
            pl.col("assembly_date").alias(MasterTable.assembly_date),
            pl.col("delivery_date").alias(MasterTable.warranty_start_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.vehicle_received_date),
            pl.lit(Customer.VOLVO).alias(MasterTable.customer_id),
            pl.col("mileage").alias(MasterTable.mileage),
            pl.col("mileage_type").alias(MasterTable.mileage_type),
            pl.col("repair_date").alias(MasterTable.repair_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.received_date),
            pl.col("country_name").alias(MasterTable.country_name),
            pl.col("country_ISO_alpha2").alias(MasterTable.country_ISO_alpha2),
            pl.col("market").alias(MasterTable.market),
            pl.col("document_number").alias(MasterTable.invoice_id),
            pl.col("invoiceDate").alias(MasterTable.invoice_date),
            pl.col("project").alias(MasterTable.project),
            pl.col("failing_part").alias(MasterTable.part_number),
            pl.col("serial_number").alias(MasterTable.serial_number),
            pl.col("dtc_llm").alias(MasterTable.dtc),
            pl.col("voc_code").alias(MasterTable.voc_code),
            pl.col("voc").alias(MasterTable.voc),
            pl.col("customer_complaint").alias(MasterTable.comment),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.city),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
        )
        .collect()
    )

    result = result.with_columns(pl.col(MasterTable.mileage_type).replace(MILEAGE_TYPE_MAP))
    output_dataset.write_table(result)
