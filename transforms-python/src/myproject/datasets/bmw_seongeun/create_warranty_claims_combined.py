"""BMW Seongeun — Combine all 'Warranty claims' datasets into a single unified dataset.

Reads all datasets from the Without Capping Invoices folder whose name contains
"Warranty claims", normalises column types, and concatenates them vertically
into a single output dataset.

Source folder: ri.compass.main.folder.e9a0491f-88ac-4a6f-b93a-1bbfbfcb1e2b
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Logic/Pipelines/Common/datasets/bmw_seongeun/warranty_claims_combined",
    ),
    warranty_claims_2025=Input("ri.foundry.main.dataset.b956783f-b7a3-4fe6-a311-f227eece2d50"),
    warranty_claims_2024=Input("ri.foundry.main.dataset.482945a7-d004-4d36-89f3-d3ecaa8b1651"),
    warranty_claims_2023=Input("ri.foundry.main.dataset.b1a0c9e3-772c-4992-913a-b4f1d96024fa"),
)
def compute(
    output_dataset: LightweightOutput,
    warranty_claims_2025: LightweightInput,
    warranty_claims_2024: LightweightInput,
    warranty_claims_2023: LightweightInput,
):
    # ------------------------------------------------------------------
    # Normalise each dataset to consistent types before concatenating.
    # Minor type differences between years (e.g. INTEGER vs STRING for
    # Defect_code, DOUBLE vs STRING for Other_costs) are resolved by
    # casting to the widest compatible type.
    # ------------------------------------------------------------------
    # Common columns shared across all years (2023 dataset does not have "Other_costs")
    COMMON_COLUMNS = [
        "Claim_ID",
        "Line-No",
        "Application_number",
        "Dealer_number",
        "ISO-Land_Dealer",
        "Chassis-Number",
        "Series",
        "Engine_family",
        "Model_code",
        "Kilometer_reading",
        "Production_date",
        "Registration_date",
        "Repair_date",
        "Credit_note_date",
        "Defect_code",
        "Defect_description",
        "Ko-Group_-_serial_part",
        "Serial_part_number",
        "Serial_part_name",
        "Ko-Group_spare_part",
        "Spare_part_number",
        "Description_of_spare_part",
        "Supplier_for_invoicing",
        "Supplier_for_invoicing_name",
        "Part_basket",
        "Warranty__Late_failure",
        "Replacement_costs",
        "Surcharge_for_purchasing_costs",
        "Remuneration_cost",
        "Handling_Charge",
        "Additional_parts_total",
        "Total_net_costs",
    ]

    CAST_MAP = {
        "Claim_ID": pl.Utf8,
        "Line-No": pl.Int64,
        "Defect_code": pl.Utf8,
        "Ko-Group_-_serial_part": pl.Int64,
        "Ko-Group_spare_part": pl.Int64,
        "Supplier_for_invoicing": pl.Int64,
        "Kilometer_reading": pl.Int64,
        "Replacement_costs": pl.Float64,
        "Surcharge_for_purchasing_costs": pl.Float64,
        "Remuneration_cost": pl.Float64,
        "Handling_Charge": pl.Float64,
        "Additional_parts_total": pl.Float64,
        "Total_net_costs": pl.Float64,
    }

    def read_and_normalise(inp: LightweightInput) -> pl.LazyFrame:
        return inp.polars(lazy=True).select(COMMON_COLUMNS).cast(CAST_MAP)

    df_2025 = read_and_normalise(warranty_claims_2025)
    df_2024 = read_and_normalise(warranty_claims_2024)
    df_2023 = read_and_normalise(warranty_claims_2023)

    combined = pl.concat([df_2025, df_2024, df_2023], how="vertical_relaxed").collect()

    output_dataset.write_table(combined)
