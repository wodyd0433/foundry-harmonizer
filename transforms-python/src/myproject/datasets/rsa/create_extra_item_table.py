from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem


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
        "ri.foundry.main.dataset.ceddf59a-ba03-425c-82d2-9a310ce00e8a",
        checks=ClaimExtraItem.checks(),
    ),
    input_dataset=Input("ri.foundry.main.dataset.625a3e0e-f74b-4d35-b5c8-e6c969db0695"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
)
def compute(
    output_dataset: LightweightOutput,
    input_dataset: LightweightInput,
    exchange_rate: LightweightInput,
):
    # Read input data and convert necessary columns
    input_df = input_dataset.polars().with_columns(
        pl.col("Logistic_costs_BIN").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("Resulting_cost").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("Liability_Rate").cast(pl.Float64, strict=False),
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
        .filter(pl.col("_fx_rate").is_not_null())
        .sort("_fx_date")
    )

    # Parse Expense_month as date
    input_df = input_df.with_columns(
        pl.col("Expense_month").cast(pl.Date).alias("expense_date_parsed"),
        (pl.col("Liability_Rate") / 100.0).alias("technical_factor_calculated"),
    )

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

    # Join with exchange rate using asof join
    input_df = (
        input_df.sort("expense_date_parsed", nulls_last=True)
        .join_asof(fx_df, left_on="expense_date_parsed", right_on="_fx_date", strategy="backward")
        .with_columns([pl.col("_fx_rate").alias("exchange_rate")])
        .drop(["_fx_rate", "_fx_date"])
    )

    # Create separate dataframes for Logistic and Resulting costs
    # 1. Logistic costs (where Logistic_costs_BIN > 0)
    logistic_df = input_df.filter(pl.col("Logistic_costs_BIN") > 0).with_columns(
        [
            pl.lit("Logistic").alias("extra_code"),
            pl.lit(None, dtype=pl.Utf8).alias("extra_description"),
            pl.col("Logistic_costs_BIN").alias("extra_cost"),
        ]
    )

    # 2. Resulting costs (where Resulting_cost > 0)
    resulting_df = input_df.filter(pl.col("Resulting_cost") > 0).with_columns(
        [
            pl.lit("Resulting").alias("extra_code"),
            pl.col("Resulting_Costs_Labels").alias("extra_description"),
            pl.col("Resulting_cost").alias("extra_cost"),
        ]
    )

    # Concatenate both dataframes
    combined_df = pl.concat([logistic_df, resulting_df])

    # Generate group_idx for each extra_code within VIN and Repair_order_Number_BIN
    combined_df = combined_df.with_columns(
        pl.col("extra_code").cum_count().over("VIN", "Repair_order_Number_BIN", "extra_code").alias("_group_idx")
    )

    # Add claim_id column: use Repair_order_Number_BIN if valid, otherwise Repair_order_Number
    combined_df = combined_df.with_columns(
        pl.when(
            pl.col("Repair_order_Number_BIN").is_not_null() & 
            (pl.col("Repair_order_Number_BIN").cast(pl.Utf8) != "-")
        )
        .then(pl.col("Repair_order_Number_BIN").cast(pl.Utf8))
        .otherwise(pl.col("Repair_order_Number").cast(pl.Utf8))
        .alias("claim_id")
    )

    # Build the result with all required columns
    result = combined_df.with_columns(
        # claim_extra_item_pk: RSA-VIN-claim_id-extra_code-group_idx
        (
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("VIN")
            + pl.lit("-")
            + pl.col("claim_id")
            + pl.lit("-")
            + pl.col("extra_code")
            + pl.lit("-")
            + pl.col("_group_idx").cast(pl.Utf8)
        ).alias(ClaimExtraItem.claim_extra_item_pk),
        # claim_pk: RSA-VIN-claim_id-Operation_identifier
        (
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("VIN")
            + pl.lit("-")
            + pl.col("claim_id")
            + pl.lit("-")
            + pl.col("Operation_identifier").cast(pl.Utf8)
        ).alias(ClaimExtraItem.claim_pk),
        # vin
        pl.col("VIN").alias(ClaimExtraItem.vin),
        # customer_id
        pl.lit(Customer.RSA).alias(ClaimExtraItem.customer_id),
        # extra_code (already set above)
        pl.col("extra_code").alias(ClaimExtraItem.extra_code),
        # extra_description (already set above)
        pl.col("extra_description").alias(ClaimExtraItem.extra_description),
        # extra_cost (already set above)
        pl.col("extra_cost").alias(ClaimExtraItem.extra_cost),
        # currency_code
        pl.lit("EUR").alias(ClaimExtraItem.currency_code),
        # exchange_rate_to_usd
        pl.col("exchange_rate").alias(ClaimExtraItem.exchange_rate_to_usd),
        # extra_cost_usd
        (pl.col("extra_cost") * pl.col("exchange_rate")).alias(ClaimExtraItem.extra_cost_usd),
        # paid_date
        pl.col("expense_date_parsed").alias(ClaimExtraItem.paid_date),
        # technical_factor
        pl.col("technical_factor_calculated").alias(ClaimExtraItem.technical_factor),
        # extra_cost_tf
        (pl.col("extra_cost") * pl.col("technical_factor_calculated")).alias(ClaimExtraItem.extra_cost_tf),
        # extra_cost_usd_tf
        (pl.col("extra_cost") * pl.col("exchange_rate") * pl.col("technical_factor_calculated")).alias(
            ClaimExtraItem.extra_cost_usd_tf
        ),
        # project
        pl.col("project_calculated").alias(ClaimExtraItem.project),
    ).select(ClaimExtraItem.SCHEMA.names())

    output_dataset.write_table(result)
