"""GM VITM Claim Part Item — Build part-level table from VITM Warranty Invoice Processed."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_part_item import ClaimPartItem
from ...schemas.customer import Customer


def _safe_float(col_name: str) -> pl.Expr:
    return (
        pl.when(pl.col(col_name).is_null() | (pl.col(col_name) == ""))
        .then(None)
        .otherwise(pl.col(col_name))
        .cast(pl.Float64, strict=False)
    )


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/GM/Field General/Harmonized/GM VITM Claim Part Item",
        checks=ClaimPartItem.checks(),
    ),
    source=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
)
def compute(output_dataset, source):
    df = source.polars()

    # Prepare common columns
    df = df.with_columns(
        (pl.lit("GM-") + pl.col("bill_number") + pl.lit("-") + pl.col("Transaction_Id")).alias("_claim_pk"),
        _safe_float("Technical_Factor_pct").alias("_tf_pct"),
        _safe_float("Part_Cost_USD").alias("_part_cost"),
        pl.col("Labor_VPPS").fill_null(pl.lit("UNKNOWN")).alias("_vpps"),
    )
    df = df.with_columns(
        (pl.col("_tf_pct") / 100.0).alias("_tf"),
        pl.when(pl.col("_vpps") == "847.01.02").then(pl.lit("PBIH"))
        .when(pl.col("_vpps") == "847.01").then(pl.lit("VIM"))
        .when(pl.col("_vpps") == "131.01.01").then(pl.lit("BECM"))
        .when(pl.col("_vpps") == "133").then(pl.lit("SPC"))
        .when(pl.col("_vpps") == "846.01").then(pl.lit("Pack"))
        .when(pl.col("_vpps") == "846.01.01").then(pl.lit("Module"))
        .when(pl.col("_vpps") == "846.03").then(pl.lit("BDU"))
        .otherwise(pl.lit("Other"))
        .alias("_component"),
    )

    # -------------------------------------------------------
    # 1. Causal Part rows — Part_Cost_USD assigned here
    # -------------------------------------------------------
    causal = (
        df.filter(pl.col("Causal_Part_Nbr").is_not_null())
        .select(
            pl.col("_claim_pk"),
            pl.col("VIN").alias("vin"),
            pl.col("Causal_Part_Nbr").alias("_part_number"),
            pl.col("Causal_Part_Name").alias("_part_description"),
            (
                _safe_float("Causal_Part_Qty")
                .round(0)
                .cast(pl.Int64, strict=False)
            ).alias("_quantity"),
            pl.col("_part_cost"),
            pl.col("_tf"),
            pl.col("_component"),
            pl.lit("CAUSAL").alias("_line_type"),
        )
    )

    # -------------------------------------------------------
    # 2. Non-Causal Part rows — cost not separable
    # -------------------------------------------------------
    non_causal = (
        df.filter(pl.col("Non-Causal_Part_Number").is_not_null())
        .select(
            pl.col("_claim_pk"),
            pl.col("VIN").alias("vin"),
            pl.col("Non-Causal_Part_Number").alias("_part_number"),
            pl.col("Non-Causal_Part_Number_Description").alias("_part_description"),
            (
                _safe_float("Non-Causal_Part_Qty")
                .round(0)
                .cast(pl.Int64, strict=False)
            ).alias("_quantity"),
            pl.lit(None).cast(pl.Float64).alias("_part_cost"),
            pl.col("_tf"),
            pl.col("_component"),
            pl.lit("NON_CAUSAL").alias("_line_type"),
        )
    )

    # -------------------------------------------------------
    # 3. Stack and build final schema
    # -------------------------------------------------------
    stacked = pl.concat([causal, non_causal], how="vertical")

    result = stacked.select(
        pl.concat_str(
            [pl.col("_claim_pk"), pl.col("_part_number"), pl.col("_line_type")],
            separator="-",
        ).alias(ClaimPartItem.claim_part_item_pk),
        pl.col("_claim_pk").alias(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.lit(Customer.GM).alias(ClaimPartItem.customer_id),
        pl.col("_part_number").alias(ClaimPartItem.part_number),
        pl.col("_part_description").alias(ClaimPartItem.part_description),
        pl.col("_quantity").alias(ClaimPartItem.quantity),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost),
        pl.lit("USD").alias(ClaimPartItem.currency_code),
        pl.lit(1.0).alias(ClaimPartItem.exchange_rate_to_usd),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
        pl.col("_tf").alias(ClaimPartItem.technical_factor),
        (pl.col("_part_cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_tf),
        (pl.col("_part_cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_usd_tf),
        pl.lit("VITM").alias(ClaimPartItem.project),
        pl.col("_component").alias(ClaimPartItem.component),
    )

    output_dataset.write_table(result)
