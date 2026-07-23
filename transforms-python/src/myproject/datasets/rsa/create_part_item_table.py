from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem
from .project_mapping import determine_project, determine_component


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.dcf3e58e-a03d-4e19-a96e-fdef7d8636aa",
        checks=ClaimPartItem.checks(),
    ),
    input_dataset=Input("ri.foundry.main.dataset.625a3e0e-f74b-4d35-b5c8-e6c969db0695"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
)
def compute(
    output_dataset: LightweightOutput,
    input_dataset: LightweightInput,
    exchange_rate: LightweightInput,
):
    # Read input data
    input_df = input_dataset.polars().with_columns(
        # Convert necessary columns to float, use strict=False to handle invalid values like "-"
        pl.col("Invoiced_amount_EUR").cast(pl.Float64, strict=False),
        pl.col("Liability_Rate").cast(pl.Float64, strict=False),
        pl.col("Logistic_costs_BIN").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("Labour_cost_amount").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("Resulting_cost").cast(pl.Float64, strict=False).fill_null(0.0),
    )

    # Calculate part_cost
    # Formula: (Invoiced_amount_EUR / (Liability_Rate/100)) - sum(Logistic_costs_BIN, Labour_cost_amount, Resulting_cost)
    # Round to 4 decimal places
    input_df = input_df.with_columns(
        (
            (pl.col("Invoiced_amount_EUR") / (pl.col("Liability_Rate") / 100.0))
            - pl.col("Logistic_costs_BIN")
            - pl.col("Labour_cost_amount")
            - pl.col("Resulting_cost")
        )
        .round(4)
        .alias("part_cost_calculated")
    )

    # Filter only rows where part_cost > 0 and not NaN
    input_df = input_df.filter(pl.col("part_cost_calculated").is_finite() & (pl.col("part_cost_calculated") != 0))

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

    # Parse Expense_month as date
    # Most values are date strings (e.g. "2022-09-01"), but some are Excel serial
    # numbers (e.g. "45170" = days since 1899-12-30).
    # Strategy: try str.to_date first; for rows where that returns null, treat the
    # value as an Excel serial number.
    input_df = (
        input_df.with_columns(
            pl.col("Expense_month").str.to_date("%Y-%m-%d", strict=False).alias("_date_parsed"),
            pl.col("Expense_month").cast(pl.Int64, strict=False).alias("_serial_parsed"),
        )
        .with_columns(
            pl.coalesce(
                pl.col("_date_parsed"),
                pl.when(pl.col("_serial_parsed").is_not_null())
                .then(pl.lit("1899-12-30").str.to_date("%Y-%m-%d") + pl.duration(days=pl.col("_serial_parsed")))
                .otherwise(pl.lit(None, dtype=pl.Date)),
            ).alias("expense_date_parsed"),
            (pl.col("Liability_Rate") / 100.0).alias("technical_factor_calculated"),
        )
        .drop("_date_parsed", "_serial_parsed")
    )

    # Apply project and component logic
    input_df = input_df.with_columns(
        pl.struct(["Vehicle_project", "Vehicle_plant", "Vehicle_body", "Defective_part_BIN", "Supplier_account", "Defective_part", "Set_Label"])
        .map_elements(
            lambda x: determine_project(
                x["Vehicle_project"],
                x["Vehicle_plant"],
                x["Vehicle_body"],
                x["Defective_part_BIN"],
                supplier_account=x["Supplier_account"],
                defective_part=x["Defective_part"],
                set_label=x["Set_Label"],
            ),
            return_dtype=pl.Utf8,
        )
        .alias("project_calculated")
    )

    input_df = input_df.with_columns(
        pl.struct(["project_calculated", "Defective_part_BIN"])
        .map_elements(
            lambda x: determine_component(x["project_calculated"], x["Defective_part_BIN"]),
            return_dtype=pl.Utf8,
        )
        .alias("component_calculated")
    )

    # Add customer_id and part_number
    input_df = input_df.with_columns(
        pl.lit(Customer.RSA).alias("customer_id_col"),
        pl.col("Defective_part_BIN").alias("part_number_col"),
    )

    # Add claim_id column first: use Repair_order_Number_BIN if valid, otherwise Repair_order_Number
    input_df = input_df.with_columns(
        pl.when(
            pl.col("Repair_order_Number_BIN").is_not_null() & (pl.col("Repair_order_Number_BIN").cast(pl.Utf8) != "-")
        )
        .then(pl.col("Repair_order_Number_BIN").cast(pl.Utf8))
        .otherwise(pl.col("Repair_order_Number").cast(pl.Utf8))
        .alias("claim_id")
    )

    # Generate group_idx based on VIN, claim_id, and part_number
    input_df = input_df.with_columns(
        pl.col("part_number_col").cum_count().over("VIN", "claim_id", "part_number_col").alias("_group_idx")
    )

    # Join with exchange rate using asof join with backward strategy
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

    # Build the result with all required columns
    result = input_df.with_columns(
        # claim_part_item_pk: RSA-VIN-claim_id-part_number-group_idx
        (
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("VIN")
            + pl.lit("-")
            + pl.col("claim_id")
            + pl.lit("-")
            + pl.col("part_number_col")
            + pl.lit("-")
            + pl.col("_group_idx").cast(pl.Utf8)
        ).alias(ClaimPartItem.claim_part_item_pk),
        # claim_pk: RSA-VIN-claim_id-Operation_identifier
        (
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("VIN")
            + pl.lit("-")
            + pl.col("claim_id")
            + pl.lit("-")
            + pl.col("Operation_identifier").cast(pl.Utf8)
        ).alias(ClaimPartItem.claim_pk),
        # vin
        pl.col("VIN").alias(ClaimPartItem.vin),
        # customer_id
        pl.lit(Customer.RSA).alias(ClaimPartItem.customer_id),
        # part_number
        pl.col("part_number_col").alias(ClaimPartItem.part_number),
        # part_description
        pl.col("Part_name_BIN").alias(ClaimPartItem.part_description),
        # quantity
        pl.col("Qty_part_replaced_BIN").cast(pl.Int64, strict=False).alias(ClaimPartItem.quantity),
        # part_cost
        pl.col("part_cost_calculated").alias(ClaimPartItem.part_cost),
        # currency_code
        pl.lit("EUR").alias(ClaimPartItem.currency_code),
        # exchange_rate_to_usd
        pl.col("exchange_rate").alias(ClaimPartItem.exchange_rate_to_usd),
        # part_cost_usd
        (pl.col("part_cost_calculated") * pl.col("exchange_rate")).alias(ClaimPartItem.part_cost_usd),
        # paid_date
        pl.col("expense_date_parsed").alias(ClaimPartItem.paid_date),
        # technical_factor
        pl.col("technical_factor_calculated").alias(ClaimPartItem.technical_factor),
        # part_cost_tf
        (pl.col("part_cost_calculated") * pl.col("technical_factor_calculated")).alias(ClaimPartItem.part_cost_tf),
        # part_cost_usd_tf
        (pl.col("part_cost_calculated") * pl.col("exchange_rate") * pl.col("technical_factor_calculated")).alias(
            ClaimPartItem.part_cost_usd_tf
        ),
        # project
        pl.col("project_calculated").alias(ClaimPartItem.project),
        # component
        pl.col("component_calculated").alias(ClaimPartItem.component),
        # provenance fields from the original RSA invoice
        pl.col("Invoice_file_number").alias(ClaimPartItem.source_invoice_id),
        pl.col("source_file").alias(ClaimPartItem.source_file_name),
    ).select(ClaimPartItem.SCHEMA.names())

    output_dataset.write_table(result)
