import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle_report import VehicleReport
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.3d30a1eb-beac-4c08-aa91-846b5d8e23c4", checks=VehicleReport.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.5bb980da-1a49-415d-8225-1a1c5c72546c", checks=VehicleReport.checks(prefix=Customer.FCA)),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
) -> None:
    result = pl.concat(
        [
            fca_dataset.polars(),
        ],
        how="diagonal",
    )
    result = result.select(VehicleReport.ONTOLOGY_SCHEMA.names())
    output_dataset.write_table(sanitize_nan(result))
