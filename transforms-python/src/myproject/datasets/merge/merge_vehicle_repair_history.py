import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle_repair_history import VehicleRepairHistory
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.023e9d50-8d0c-42b8-a185-9ff158d1353a", checks=VehicleRepairHistory.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.1a651ce8-a424-4b3d-baf6-8c6ef6ce75c2", checks=VehicleRepairHistory.checks(prefix=Customer.FCA)),
    pag_dataset=Input("ri.foundry.main.dataset.80be7b92-969d-47f9-ae83-bbe07d4eb5b4", checks=VehicleRepairHistory.checks(prefix=Customer.PAG)),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
    pag_dataset: LightweightInput,
) -> None:
    result = pl.concat(
        [
            fca_dataset.polars(),
            pag_dataset.polars(),
        ],
        how="diagonal",
    )
    result = result.select(VehicleRepairHistory.SCHEMA.names()).cast(VehicleRepairHistory.SCHEMA)
    output_dataset.write_table(sanitize_nan(result))
