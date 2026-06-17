from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem


def generate_claim_pk(customer_id_col: str, vin_col: str, claim_col: str) -> pl.Expr:
    """Generate claim PK from customer_id, VIN, and claim number columns."""
    return pl.col(customer_id_col) + pl.lit("-") + pl.col(vin_col) + pl.lit("-") + pl.col(claim_col)


def determine_project(vehicle_plant: str, vehicle_body: str) -> str:
    """Determine project based on vehicle plant and body."""
    if vehicle_plant is None:
        return None

    plant_upper = vehicle_plant.upper()

    if "DOUAI" in plant_upper:
        if vehicle_body and "BCB" in vehicle_body.upper():
            return "EV2020(BCB)"
        elif vehicle_body and "HCB" in vehicle_body.upper():
            return "EV2020(HCB)"
    elif "FLINS" in plant_upper:
        return "B10XLR"
    elif "VALLADOLID" in plant_upper:
        return "BT9"
    elif "NOVO" in plant_upper:
        return "BT6"
    elif "PALENCIA" in plant_upper:
        return "BT9"

    # Fallback: match by vehicle_body code
    if vehicle_body:
        body_upper = vehicle_body.upper()
        vehicle_body_map = {
            "LJL": "B10LR",
            "HHN": "B10NR",
            "B10": "BT4XLR",
            "B07": "BT6",
            "F62": "BT1",
            "U62": "BT1",
            "E62": "BT1",
            "F61": "BT1",
            "L38": "BT2",
            "M09": "BT3",
            "HJB": "B10LR",
            "BJA": "B10LR",
        }
        for code, project in vehicle_body_map.items():
            if code in body_upper:
                return project

    return None


def determine_component(project: str) -> str:
    """Determine component based on project."""
    if project is None:
        return None

    component_map = {
        "BT1": "Pack",
        "BT2": "Pack",
        "BT3": "Module+BMS",
        "BT4LR": "Module+BMS",
        "BT4NR": "Module+BMS",
        "BT4XLR": "Module",
        "BT2LR": "Pack",
        "B10NR": "Module+BMS",
        "B10LR": "Module+BMS",
        "B10XLR": "Module",
        "BT6": "Module",
        "BT9": "Module",
        "EV2020(BCB)": "Module",
        "EV2020(HCB)": "Module",
    }

    return component_map.get(project)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.1675c5b0-b6d5-43b6-a740-52eba6651d84",
        checks=ClaimLaborItem.checks(),
    ),
    input_dataset=Input("ri.foundry.main.dataset.625a3e0e-f74b-4d35-b5c8-e6c969db0695"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
)
def compute(
    output_dataset: LightweightOutput,
    input_dataset: LightweightInput,
    exchange_rate: LightweightInput,
):
    # Read input data and convert Labour_cost_amount to float, then filter > 0
    input_df = (
        input_dataset.polars()
        .with_columns(
            pl.col("Labour_cost_amount").cast(pl.Float64).alias("Labour_cost_amount"),
            (pl.col("Liability_Rate").cast(pl.Float64) / 100.0).alias("Liability_Rate"),
        )
        .filter(pl.col("Labour_cost_amount") > 0)
    )

    # Read exchange rate data and prepare for asof join
    fx_df = (
        exchange_rate.polars()
        .select(
            [
                pl.col("date").alias("_fx_date"),
                pl.col("EUR_USD").alias("_fx_rate"),
            ]
        )
        .filter(pl.col("_fx_rate").is_not_null())  # Remove null exchange rates
        .sort("_fx_date")  # Sort by date ascending (required for asof join)
    )

    # Parse Expense_month as date (it's already in date format)
    input_df = input_df.with_columns(pl.col("Expense_month").cast(pl.Date).alias("expense_date_parsed"))

    # Apply project and component logic
    input_df = input_df.with_columns(
        pl.struct(["Vehicle_plant", "Vehicle_body"])
        .map_elements(lambda x: determine_project(x["Vehicle_plant"], x["Vehicle_body"]), return_dtype=pl.Utf8)
        .alias("project_calculated")
    )

    input_df = input_df.with_columns(
        pl.col("project_calculated")
        .map_elements(lambda x: determine_component(x), return_dtype=pl.Utf8)
        .alias("component_calculated")
    )

    # Add labor_code and generate group_idx for duplicate rows by labor_code
    input_df = input_df.with_columns(
        pl.lit(Customer.RSA).alias("customer_id_col"),
        pl.lit("Labor").alias("labor_code"),
    )

    # Generate group_idx based on VIN, Repair_order_Number_BIN, and labor_code (same as extra_item)
    input_df = input_df.with_columns(
        pl.col("labor_code").cum_count().over("VIN", "Repair_order_Number_BIN", "labor_code").alias("_group_idx")
    )

    # Join with exchange rate using asof join with backward strategy (fallback to previous business day)
    input_df = (
        input_df.sort("expense_date_parsed", nulls_last=True)  # Sort left side by date
        .join_asof(
            fx_df,
            left_on="expense_date_parsed",
            right_on="_fx_date",
            strategy="backward",  # Use the most recent exchange rate on or before the expense date
        )
        .with_columns([pl.col("_fx_rate").alias("exchange_rate")])
        .drop(["_fx_rate", "_fx_date"])
    )

    # Add claim_id column: use Repair_order_Number_BIN if valid, otherwise Repair_order_Number
    input_df = input_df.with_columns(
        pl.when(
            pl.col("Repair_order_Number_BIN").is_not_null() & (pl.col("Repair_order_Number_BIN").cast(pl.Utf8) != "-")
        )
        .then(pl.col("Repair_order_Number_BIN").cast(pl.Utf8))
        .otherwise(pl.col("Repair_order_Number").cast(pl.Utf8))
        .alias("claim_id")
    )

    # Build the result with all required columns
    result = input_df.with_columns(
        # claim_labor_item_pk: RSA-VIN-claim_id-labor_code-group_idx
        (
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("VIN")
            + pl.lit("-")
            + pl.col("claim_id")
            + pl.lit("-")
            + pl.col("labor_code")
            + pl.lit("-")
            + pl.col("_group_idx").cast(pl.Utf8)
        ).alias(ClaimLaborItem.claim_labor_item_pk),
        # claim_pk: RSA-VIN-claim_id-Operation_identifier
        (
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("VIN")
            + pl.lit("-")
            + pl.col("claim_id")
            + pl.lit("-")
            + pl.col("Operation_identifier").cast(pl.Utf8)
        ).alias(ClaimLaborItem.claim_pk),
        # vin
        pl.col("VIN").alias(ClaimLaborItem.vin),
        # customer_id
        pl.lit(Customer.RSA).alias(ClaimLaborItem.customer_id),
        # labor_code
        pl.col("labor_code").alias(ClaimLaborItem.labor_code),
        # labor_description
        pl.lit(None, dtype=pl.Utf8).alias(ClaimLaborItem.labor_description),
        # labor_hours
        pl.lit(None, dtype=pl.Float64).alias(ClaimLaborItem.labor_hours),
        # labor_cost
        pl.col("Labour_cost_amount").alias(ClaimLaborItem.labor_cost),
        # cost_per_hour
        pl.col("Labour_cost_amount").alias(ClaimLaborItem.cost_per_hour),
        # currency_code
        pl.lit("EUR").alias(ClaimLaborItem.currency_code),
        # exchange_rate_to_usd
        pl.col("exchange_rate").alias(ClaimLaborItem.exchange_rate_to_usd),
        # labor_cost_usd
        (pl.col("Labour_cost_amount") * pl.col("exchange_rate")).alias(ClaimLaborItem.labor_cost_usd),
        # paid_date - Use Expense_month instead of Repair_order_date_BIN
        pl.col("expense_date_parsed").alias(ClaimLaborItem.paid_date),
        # technical_factor (Liability_Rate / 100)
        pl.col("Liability_Rate").alias(ClaimLaborItem.technical_factor),
        # labor_cost_tf
        (pl.col("Labour_cost_amount") * pl.col("Liability_Rate")).alias(ClaimLaborItem.labor_cost_tf),
        # labor_cost_usd_tf
        (pl.col("Labour_cost_amount") * pl.col("exchange_rate") * pl.col("Liability_Rate")).alias(
            ClaimLaborItem.labor_cost_usd_tf
        ),
        # project
        pl.col("project_calculated").alias(ClaimLaborItem.project),
    ).select(ClaimLaborItem.SCHEMA.names())

    output_dataset.write_table(result)
