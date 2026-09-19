"""PAG mobility segments; no allocation of Handling costs to rentals."""
import polars as pl
from transforms.api import Input, Output, transform

from myproject.common.rental import attach_claim_context, finish_rentals
from myproject.schemas.rental import Rental
from ._pk import pag_claim_pk_expr

CUSTOMER = "PAG"
NORMAL = "CUSTOMER_MOBILITY_TYPE_NORMAL"
PLUS = "CUSTOMER_MOBILITY_TYPE_PLUS"
VOUCHER = "CUSTOMER_MOBILITY_TYPE_VOUCHER"
TYPE_TAXI = "VOUCHER_TYPE_TAXI"
TYPE_DELIVERY = "VOUCHER_TYPE_TAKE_BRING"
MOBILITY_COLS = ["vin", "claimNo", "debit_note_number", "jobId", "voucherNo",
    "customerMobilityType", "customerMobilityTypeVoucher", "entry_handOverDate",
    "entry_returnDate", "entry_reason", "description"]


@transform.using(
    j1=Input("ri.foundry.main.dataset.8b3f5f23-20f4-42d7-af83-e30f52fe00f4"),
    low_voltage=Input("ri.foundry.main.dataset.0258072d-5d5e-4eae-81fc-673794a58bb1"),
    claims=Input("ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"),
    output=Output("ri.foundry.main.dataset.a4e33ec9-bfb1-4163-96d0-11980ccc1d70", checks=Rental.checks()),
)
def compute(ctx, j1, low_voltage, claims, output):
    df = pl.concat([j1.polars().select(MOBILITY_COLS), low_voltage.polars().select(MOBILITY_COLS)], how="vertical_relaxed")
    result = build_rentals(df, claims.polars())
    if result.is_empty():
        ctx.abort_job()
    output.write_table(result)


def build_rentals(df, claims):
    df = df.with_columns(pag_claim_pk_expr().alias("claim_pk")).rename({"vin": "_source_vin"})
    df = attach_claim_context(df, claims, CUSTOMER).with_columns(
        pl.coalesce("vin", "_source_vin").alias("vin")
    )
    df = df.with_columns(
        pl.when(pl.col("customerMobilityType").is_in([NORMAL, PLUS])).then(pl.lit("REPLACEMENT_VEHICLE"))
        .when((pl.col("customerMobilityType") == VOUCHER) & (pl.col("customerMobilityTypeVoucher") == TYPE_TAXI)).then(pl.lit("TAXI"))
        .when((pl.col("customerMobilityType") == VOUCHER) & (pl.col("customerMobilityTypeVoucher") == TYPE_DELIVERY)).then(pl.lit("PICKUP_DELIVERY"))
        .otherwise(pl.lit("UNKNOWN")).alias("rental_type"),
        pl.when(pl.col("customerMobilityType") == NORMAL).then(pl.lit("NORMAL"))
        .when(pl.col("customerMobilityType") == PLUS).then(pl.lit("PLUS"))
        .otherwise(None).alias("rental_class"),
        pl.col("entry_reason").str.replace(r"^CUSTOMER_MOBILITY_REASON_", "").alias("rental_reason_code"),
        pl.col("description").alias("rental_reason_text"),
        pl.col("entry_handOverDate").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("rental_start_date"),
        pl.col("entry_returnDate").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("rental_end_date"),
    ).with_columns(
        (pl.col("rental_end_date") - pl.col("rental_start_date")).dt.total_days().cast(pl.Float64).alias("rental_days"),
        pl.lit("ACTUAL_PERIOD").alias("rental_days_basis"),
    )
    # Preserve original timestamps only as deterministic tie breakers, never as output properties.
    return finish_rentals(df, ["jobId", "voucherNo", "entry_handOverDate", "entry_returnDate"])
