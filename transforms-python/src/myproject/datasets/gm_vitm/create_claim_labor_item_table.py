"""GM VITM Claim Labor Item — Aggregated by Transaction (one row per claim).

Instead of splitting into 4 rows per category (BASE/DIAGNOSTIC/SUPPLEMENTAL/OTHER),
this produces 1 row per Transaction_ID with:
  - labor_code = pure VPPS code (e.g., 846.01.01)
  - labor_hours = BASE + SUPPLEMENTAL + OTHER hours (DIAGNOSTIC excluded as it has no cost)
  - labor_cost = BASE + SUPPLEMENTAL + OTHER costs
  - labor_description = formatted breakdown:
      Normal:  "Battery Module (B:3.3h, D:1.0h, S:1.0h, O:12.6h | rate:$200.0/h)"
      Diff rates: "Battery Module (B:4.5h@$157.8/h, D:1.0h, S:1.5h@$76.0/h)"
"""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_labor_item import ClaimLaborItem
from ...schemas.customer import Customer


_RATE_TOLERANCE = 0.5  # USD — rates within this are considered identical


def _safe_float(col_name: str) -> pl.Expr:
    """Cast column to Float64, treating empty strings and nulls as None."""
    return (
        pl.when(pl.col(col_name).is_null() | (pl.col(col_name) == ""))
        .then(None)
        .otherwise(pl.col(col_name))
        .cast(pl.Float64, strict=False)
    )


def _positive_or_null(col: str) -> pl.Expr:
    """Return column value only if > 0, else null."""
    return pl.when(pl.col(col) > 0).then(pl.col(col)).otherwise(None)


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/GM/Field General/Harmonized/GM VITM Claim Labor Item",
        checks=ClaimLaborItem.checks(),
    ),
    source=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
)
def compute(output_dataset, source):
    df = source.polars()

    # --- Step 1: Parse all columns ---
    df = df.with_columns(
        (pl.lit("GM-") + pl.col("bill_number") + pl.lit("-") + pl.col("Transaction_Id"))
        .alias("_claim_pk"),
        pl.col("VIN").alias("_vin"),
        pl.col("Labor_VPPS").fill_null(pl.lit("UNKNOWN")).alias("_vpps"),
        pl.col("Labor_VPPS_Desc").fill_null(pl.lit("")).alias("_vpps_desc"),
        _safe_float("Technical_Factor_pct").alias("_tf_pct"),
        # Hours
        _safe_float("Base_Labor_Hours").alias("_base_h_raw"),
        _safe_float("Diagnostic_Labor_Hours").alias("_diag_h_raw"),
        _safe_float("Supplemental_Labor_Hours").alias("_suppl_h_raw"),
        _safe_float("Other_Labor_Hours").alias("_other_h_raw"),
        # Costs (Diagnostic has no cost column)
        _safe_float("Base_Labor_Cost_USD").alias("_base_c"),
        _safe_float("Supplemental_Labor_Cost_USD").alias("_suppl_c"),
        _safe_float("Other_Labor_Cost_USD").alias("_other_c"),
    )

    # Technical factor
    df = df.with_columns((pl.col("_tf_pct") / 100.0).alias("_tf"))

    # Only keep positive hours (treat 0/negative as null)
    df = df.with_columns(
        _positive_or_null("_base_h_raw").alias("_base_h"),
        _positive_or_null("_diag_h_raw").alias("_diag_h"),
        _positive_or_null("_suppl_h_raw").alias("_suppl_h"),
        _positive_or_null("_other_h_raw").alias("_other_h"),
    )

    # Filter: at least one category must have hours > 0
    df = df.filter(
        pl.col("_base_h").is_not_null()
        | pl.col("_diag_h").is_not_null()
        | pl.col("_suppl_h").is_not_null()
        | pl.col("_other_h").is_not_null()
    )

    # --- Step 2: Compute rates per category ---
    df = df.with_columns(
        (pl.col("_base_c") / pl.col("_base_h")).alias("_rate_base"),
        (pl.col("_suppl_c") / pl.col("_suppl_h")).alias("_rate_suppl"),
        (pl.col("_other_c") / pl.col("_other_h")).alias("_rate_other"),
    )

    # Determine if rates differ (min/max across non-null rates)
    df = df.with_columns(
        pl.min_horizontal("_rate_base", "_rate_suppl", "_rate_other").alias("_min_rate"),
        pl.max_horizontal("_rate_base", "_rate_suppl", "_rate_other").alias("_max_rate"),
    )
    df = df.with_columns(
        ((pl.col("_max_rate") - pl.col("_min_rate")) > _RATE_TOLERANCE)
        .fill_null(False)
        .alias("_rates_differ"),
    )

    # Representative rate (first non-null)
    df = df.with_columns(
        pl.coalesce("_rate_base", "_rate_suppl", "_rate_other").alias("_rep_rate"),
    )

    # --- Step 3: Build labor_description ---
    # Each category part: "X:Nh" or "X:Nh@$R/h" depending on rates_differ
    base_str = (
        pl.when(pl.col("_base_h").is_not_null())
        .then(
            pl.when(pl.col("_rates_differ") & pl.col("_rate_base").is_not_null())
            .then(
                pl.format("B:{}h@${}/h, ", pl.col("_base_h").round(1), pl.col("_rate_base").round(1))
            )
            .otherwise(pl.format("B:{}h, ", pl.col("_base_h").round(1)))
        )
        .otherwise(pl.lit(""))
    )

    diag_str = (
        pl.when(pl.col("_diag_h").is_not_null())
        .then(pl.format("D:{}h, ", pl.col("_diag_h").round(1)))
        .otherwise(pl.lit(""))
    )

    suppl_str = (
        pl.when(pl.col("_suppl_h").is_not_null())
        .then(
            pl.when(pl.col("_rates_differ") & pl.col("_rate_suppl").is_not_null())
            .then(
                pl.format("S:{}h@${}/h, ", pl.col("_suppl_h").round(1), pl.col("_rate_suppl").round(1))
            )
            .otherwise(pl.format("S:{}h, ", pl.col("_suppl_h").round(1)))
        )
        .otherwise(pl.lit(""))
    )

    other_str = (
        pl.when(pl.col("_other_h").is_not_null())
        .then(
            pl.when(pl.col("_rates_differ") & pl.col("_rate_other").is_not_null())
            .then(
                pl.format("O:{}h@${}/h, ", pl.col("_other_h").round(1), pl.col("_rate_other").round(1))
            )
            .otherwise(pl.format("O:{}h, ", pl.col("_other_h").round(1)))
        )
        .otherwise(pl.lit(""))
    )

    df = df.with_columns(
        (base_str + diag_str + suppl_str + other_str).str.strip_suffix(", ").alias("_parts"),
    )

    # Final description
    df = df.with_columns(
        pl.when(pl.col("_rates_differ"))
        .then(pl.col("_vpps_desc") + pl.lit(" (") + pl.col("_parts") + pl.lit(")"))
        .when(pl.col("_rep_rate").is_not_null())
        .then(
            pl.col("_vpps_desc")
            + pl.lit(" (")
            + pl.col("_parts")
            + pl.lit(" | rate:$")
            + pl.col("_rep_rate").round(1).cast(pl.Utf8)
            + pl.lit("/h)")
        )
        .otherwise(pl.col("_vpps_desc") + pl.lit(" (") + pl.col("_parts") + pl.lit(")"))
        .alias("_labor_description"),
    )

    # --- Step 4: Compute aggregated costs ---
    # labor_hours = BASE + SUPPLEMENTAL + OTHER (DIAGNOSTIC excluded — no cost)
    # labor_cost = BASE + SUPPLEMENTAL + OTHER costs
    df = df.with_columns(
        (
            pl.col("_base_h").fill_null(0)
            + pl.col("_suppl_h").fill_null(0)
            + pl.col("_other_h").fill_null(0)
        ).alias("_labor_hours"),
        (
            pl.col("_base_c").fill_null(0)
            + pl.col("_suppl_c").fill_null(0)
            + pl.col("_other_c").fill_null(0)
        ).alias("_labor_cost_raw"),
    )

    # Handle edge case: if labor_hours is 0 (only diagnostic), set to null
    df = df.with_columns(
        pl.when(pl.col("_labor_hours") > 0)
        .then(pl.col("_labor_hours"))
        .otherwise(None)
        .alias("_labor_hours"),
        pl.when(pl.col("_labor_cost_raw") > 0)
        .then(pl.col("_labor_cost_raw"))
        .otherwise(None)
        .alias("_labor_cost"),
    )

    # Cost per hour
    df = df.with_columns(
        pl.when(pl.col("_labor_hours").is_not_null() & (pl.col("_labor_hours") > 0))
        .then(pl.col("_labor_cost") / pl.col("_labor_hours"))
        .otherwise(None)
        .alias("_cost_per_hour"),
    )

    # --- Step 5: Component mapping by VPPS code ---
    df = df.with_columns(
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

    # --- Step 6: Output ---
    result = df.select(
        (pl.col("_claim_pk") + pl.lit("-") + pl.col("_vpps"))
        .alias(ClaimLaborItem.claim_labor_item_pk),
        pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
        pl.col("_vin").alias(ClaimLaborItem.vin),
        pl.lit(Customer.GM).alias(ClaimLaborItem.customer_id),
        pl.col("_vpps").alias(ClaimLaborItem.labor_code),
        pl.col("_labor_description").alias(ClaimLaborItem.labor_description),
        pl.col("_labor_hours").alias(ClaimLaborItem.labor_hours),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost),
        pl.col("_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
        pl.lit("USD").alias(ClaimLaborItem.currency_code),
        pl.lit(1.0).alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
        pl.col("_tf").alias(ClaimLaborItem.technical_factor),
        (pl.col("_labor_cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
        (pl.col("_labor_cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
        pl.lit("VITM").alias(ClaimLaborItem.project),
        pl.col("_component").alias(ClaimLaborItem.component),
    )

    output_dataset.write_table(result)
