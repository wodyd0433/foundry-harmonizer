"""GM Claim Part Item — Unified part-level table from BOLT + VITM invoices."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_part_item import ClaimPartItem
from ...schemas.customer import Customer




# Unified component mapping (superset of BOLT + VITM)
_COMPONENT_MAP = {
    "847.01.02": "PBIH",
    "847.01": "VIM",
    "131.01.01": "BECM",
    "133": "SPC",
    "846.01.01": "Module",
    "846.01": "Pack",
    "846.03": "BDU",
}


def _safe_float(col_name: str) -> pl.Expr:
    return (
        pl.when(pl.col(col_name).is_null() | (pl.col(col_name) == ""))
        .then(None)
        .otherwise(pl.col(col_name))
        .cast(pl.Float64, strict=False)
    )


def _build_component_expr() -> pl.Expr:
    """Build component mapping expression from _COMPONENT_MAP."""
    expr = pl.lit("Other")
    for vpps, component in reversed(list(_COMPONENT_MAP.items())):
        expr = pl.when(pl.col("_vpps") == vpps).then(pl.lit(component)).otherwise(expr)
    return expr.alias("_component")


def _process_source(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process a single source into ClaimPartItem schema."""

    # Prepare common columns
    df = df.with_columns(
        (pl.lit("GM-") + pl.col("bill_number") + pl.lit("-") + pl.col("Transaction_Id") + pl.lit("-General")).alias("_claim_pk"),
        _safe_float("Technical_Factor_pct").alias("_tf_pct"),
        _safe_float("Part_Cost_USD").alias("_part_cost"),
        pl.col("Labor_VPPS").fill_null(pl.lit("UNKNOWN")).alias("_vpps"),
    )
    df = df.with_columns(
        (pl.col("_tf_pct") / 100.0).alias("_tf"),
        _build_component_expr(),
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
        pl.lit(project).alias(ClaimPartItem.project),
        pl.col("_component").alias(ClaimPartItem.component),
    )

    return result


def _process_action_dealer_part(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process Action-Dealer (Exhibit D) into ClaimPartItem schema.

    Uses causal_partno/causal_part_nm when available, otherwise 'UNSPECIFIED'.
    Only includes records where partcost > 0.
    """
    df = df.filter(pl.col("vin").is_not_null())

    # Parse part cost
    df = df.with_columns(_safe_float("partcost").alias("_part_cost"))

    # Filter only records with part cost > 0
    df = df.filter(pl.col("_part_cost").is_not_null() & (pl.col("_part_cost") > 0))

    if df.height == 0:
        return pl.DataFrame(schema={
            ClaimPartItem.claim_part_item_pk: pl.Utf8,
            ClaimPartItem.claim_pk: pl.Utf8,
            ClaimPartItem.vin: pl.Utf8,
            ClaimPartItem.customer_id: pl.Utf8,
            ClaimPartItem.part_number: pl.Utf8,
            ClaimPartItem.part_description: pl.Utf8,
            ClaimPartItem.quantity: pl.Int64,
            ClaimPartItem.part_cost: pl.Float64,
            ClaimPartItem.currency_code: pl.Utf8,
            ClaimPartItem.exchange_rate_to_usd: pl.Float64,
            ClaimPartItem.part_cost_usd: pl.Float64,
            ClaimPartItem.paid_date: pl.Date,
            ClaimPartItem.technical_factor: pl.Float64,
            ClaimPartItem.part_cost_tf: pl.Float64,
            ClaimPartItem.part_cost_usd_tf: pl.Float64,
            ClaimPartItem.project: pl.Utf8,
            ClaimPartItem.component: pl.Utf8,
        })

    # Build claim_pk (matches WarrantyClaim PK)
    df = df.with_columns(
        (
            pl.lit("GM-")
            + pl.col("transaction_id").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-Action-Dealer")
        ).alias("_claim_pk"),
    )

    # Part number: use causal_partno if available, else UNSPECIFIED
    df = df.with_columns(
        pl.when(
            pl.col("causal_partno").is_not_null()
            & (pl.col("causal_partno") != "")
            & (pl.col("causal_partno") != "0")
            & (pl.col("causal_partno") != "null")
        )
        .then(pl.col("causal_partno"))
        .otherwise(pl.lit("UNSPECIFIED"))
        .alias("_part_number"),
        pl.when(
            pl.col("causal_part_nm").is_not_null()
            & (pl.col("causal_part_nm") != "")
            & (pl.col("causal_part_nm") != "0")
            & (pl.col("causal_part_nm") != "null")
        )
        .then(pl.col("causal_part_nm"))
        .otherwise(pl.lit("Unspecified Part"))
        .alias("_part_description"),
    )

    result = df.select(
        (pl.col("_claim_pk") + pl.lit("-") + pl.col("_part_number") + pl.lit("-PART"))
        .alias(ClaimPartItem.claim_part_item_pk),
        pl.col("_claim_pk").alias(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.lit(Customer.GM).alias(ClaimPartItem.customer_id),
        pl.col("_part_number").alias(ClaimPartItem.part_number),
        pl.col("_part_description").alias(ClaimPartItem.part_description),
        pl.lit(1).cast(pl.Int64).alias(ClaimPartItem.quantity),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost),
        pl.lit("USD").alias(ClaimPartItem.currency_code),
        pl.lit(1.0).alias(ClaimPartItem.exchange_rate_to_usd),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
        pl.lit(1.0).alias(ClaimPartItem.technical_factor),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost_tf),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost_usd_tf),
        pl.lit(project).alias(ClaimPartItem.project),
        pl.lit("Pack").alias(ClaimPartItem.component),
    )

    return result


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.7085b332-7a83-4aa2-b262-3998e075d3df", checks=ClaimPartItem.checks()),
    bolt_source=Input("ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"),
    vitm_source=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
    bolt_dealer=Input("ri.foundry.main.dataset.21a6149e-291a-453d-bd5b-f03360d6d38f"),
)
def compute(output_dataset, bolt_source, vitm_source, bolt_dealer):
    bolt_df = _process_source(bolt_source.polars(), project="BOLT")
    vitm_df = _process_source(vitm_source.polars(), project="VITM")
    dealer_df = _process_action_dealer_part(bolt_dealer.polars(), project="BOLT")

    result = pl.concat([bolt_df, vitm_df, dealer_df], how="diagonal")
    output_dataset.write_table(result)
