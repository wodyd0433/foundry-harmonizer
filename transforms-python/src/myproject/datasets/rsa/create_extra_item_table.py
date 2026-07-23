from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem
from .project_mapping import determine_project, determine_component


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

    # Join with exchange rate using asof join
    input_df = (
        input_df.sort("expense_date_parsed", nulls_last=True)
        .join_asof(fx_df, left_on="expense_date_parsed", right_on="_fx_date", strategy="backward")
        .with_columns([pl.col("_fx_rate").alias("exchange_rate")])
        .drop(["_fx_rate", "_fx_date"])
    )

    # Create separate dataframes for Logistic and Resulting costs
    # 1. Logistic costs (where Logistic_costs_BIN > 0 and not NaN)
    logistic_df = input_df.filter(
        pl.col("Logistic_costs_BIN").is_finite() & (pl.col("Logistic_costs_BIN") != 0)
    ).with_columns(
        [
            pl.lit("Logistic").alias("extra_code"),
            pl.lit(None, dtype=pl.Utf8).alias("extra_description"),
            pl.col("Logistic_costs_BIN").alias("extra_cost"),
        ]
    )

    # 2. Resulting costs (where Resulting_cost > 0 and not NaN)
    resulting_df = input_df.filter(pl.col("Resulting_cost").is_finite() & (pl.col("Resulting_cost") != 0)).with_columns(
        [
            pl.lit("Resulting").alias("extra_code"),
            pl.col("Resulting_Costs_Labels").alias("extra_description"),
            pl.col("Resulting_cost").alias("extra_cost"),
        ]
    )

    # Concatenate both dataframes
    combined_df = pl.concat([logistic_df, resulting_df])

    # Add claim_id column first: use Repair_order_Number_BIN if valid, otherwise Repair_order_Number
    combined_df = combined_df.with_columns(
        pl.when(
            pl.col("Repair_order_Number_BIN").is_not_null() & (pl.col("Repair_order_Number_BIN").cast(pl.Utf8) != "-")
        )
        .then(pl.col("Repair_order_Number_BIN").cast(pl.Utf8))
        .otherwise(pl.col("Repair_order_Number").cast(pl.Utf8))
        .alias("claim_id")
    )

    # Generate group_idx for each extra_code within VIN, claim_id, and extra_code
    combined_df = combined_df.with_columns(
        pl.col("extra_code").cum_count().over("VIN", "claim_id", "extra_code").alias("_group_idx")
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
        # component
        pl.col("component_calculated").alias(ClaimExtraItem.component),
        # provenance fields from the original RSA invoice
        pl.col("Invoice_file_number").alias(ClaimExtraItem.source_invoice_id),
        pl.col("source_file").alias(ClaimExtraItem.source_file_name),
    ).select(ClaimExtraItem.SCHEMA.names())

    output_dataset.write_table(result)
