"""HKMC Warranty Claim harmonization.

Reads the unified HKMC intermediate warranty claims (HQ + WA) and
exchange-rate reference, then produces a dataset conforming to the
common WarrantyClaim schema.

Multi-currency support:
  - HQ claims (KRW): converted via KRW_USD_1000 / 1000
  - WA claims (EUR): converted via EUR_USD
"""
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput
import polars as pl

from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..fca.utils import generate_claim_pk
from ..shared import DEFAULT_MILEAGE_TYPE


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.99a4936b-9c88-4a72-9b95-9b55a36303b9",
        checks=WarrantyClaim.checks(),
    ),
    hkmc_intermediate=Input("ri.foundry.main.dataset.6ff0db87-4e20-445c-86f8-0673c5e9e04a"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
)
def compute(
    output_dataset: LightweightOutput,
    hkmc_intermediate: LightweightInput,
    exchange_rate: LightweightInput,
):
    claims = hkmc_intermediate.polars()
    fx = exchange_rate.polars()

    # ----- 0. Filter to Head rows only (claim-level summary) -----
    # HQ rows: all "H" (each row = one claim)
    # WA rows: "H" = summary row with total cost, "D" = detail line items
    claims = claims.filter(pl.col("title_index") == "H")

    # Save original vin (preserves nulls for output), then override vin with non-null for all operations
    claims = claims.with_columns(
        pl.col("vin").alias("_vin_original"),
        pl.col("vin").fill_null("Null").replace("", "Null").alias("vin"),
    )

    # ----- 1. Prepare exchange rate lookup (most recent rate on or before invoice_date) -----
    # Support multi-currency: KRW via KRW_USD_1000, EUR via EUR_USD
    fx = (
        fx.select(
            pl.col("date").alias("_fx_date"),
            (pl.col("KRW_USD_1000") / 1000.0).alias("_fx_krw_usd"),
            pl.col("EUR_USD").alias("_fx_eur_usd"),
        )
        .sort("_fx_date")
        .drop_nulls(subset=["_fx_date"])
    )

    # ----- 2. Build DTC array: combine cause_code, symptom_code, dtc1, dtc2, dtc3 -----
    dtc_cols = ["cause_code", "symptom_code", "dtc1", "dtc2", "dtc3"]
    # Create a list by concatenating non-null values
    claims = claims.with_columns(
        pl.concat_list([
            pl.when(pl.col(c).is_not_null() & (pl.col(c) != ""))
            .then(pl.col(c))
            .otherwise(pl.lit(None))
            for c in dtc_cols
        ]).list.drop_nulls().alias("_dtc_raw"),
    )
    # Convert empty lists to null
    claims = claims.with_columns(
        pl.when(pl.col("_dtc_raw").list.len() > 0)
        .then(pl.col("_dtc_raw"))
        .otherwise(pl.lit(None))
        .alias(WarrantyClaim.dtc),
    )

    # ----- 3. Cast cost columns to Float64 (intermediate outputs Long) -----
    claims = claims.with_columns(
        pl.col("labor_cost").cast(pl.Float64),
        pl.col("part_cost").cast(pl.Float64),
        pl.col("extra_cost").cast(pl.Float64),
    )

    # ----- 4. Compute TF rate (technical_factor is stored as percentage, e.g. 45 → 0.45) -----
    claims = claims.with_columns(
        (pl.col("technical_factor") / 100.0).alias("_tf"),
    )

    # ----- 5. Assign customer_id, mileage_type -----
    claims = claims.with_columns(
        pl.lit(Customer.HKMC).alias(WarrantyClaim.customer_id),
        pl.lit(DEFAULT_MILEAGE_TYPE).alias(WarrantyClaim.mileage_type),
    )

    # ----- 6. Use repair_event_pk from upstream preprocess (already computed) -----
    # Format: "HKMC-{vin}-{ro_number}-{repair_date(yyyy-MM-dd)}"
    # No recomputation needed; the column is provided by the intermediate dataset.

    # ----- 7. Generate claim_pk -----
    claims = claims.with_columns(
        generate_claim_pk(WarrantyClaim.customer_id, WarrantyClaim.vin, "claim_id").alias(WarrantyClaim.claim_pk),
    )

    # ----- 8. Deduplicate at claim level (FCA pattern: one row per vin+claim_id) -----
    claims = claims.unique(subset=["vin", "claim_id"])

    # ----- 9. Join exchange rate (asof join: most recent rate on or before repair_date) -----
    claims = claims.sort(WarrantyClaim.repair_date)
    claims = claims.join_asof(
        fx,
        left_on=WarrantyClaim.repair_date,
        right_on="_fx_date",
        strategy="backward",
    )

    # Select FX rate based on currency_code (KRW → KRW_USD_1000/1000, EUR → EUR_USD)
    claims = claims.with_columns(
        pl.when(pl.col("currency_code") == "EUR")
        .then(pl.col("_fx_eur_usd"))
        .otherwise(pl.col("_fx_krw_usd"))
        .alias("_fx_rate"),
    )

    # ----- 10. Recompute total_cost as sum of components (align with FCA/PAG pattern) -----
    claims = claims.with_columns(
        (
            pl.col("labor_cost").fill_null(0)
            + pl.col("part_cost").fill_null(0)
            + pl.col("extra_cost").fill_null(0)
        ).alias("total_cost"),
    )

    # ----- 11. Compute USD and TF cost columns -----
    claims = claims.with_columns(
        # USD costs
        (pl.col("labor_cost") * pl.col("_fx_rate")).alias(WarrantyClaim.labor_cost_usd),
        (pl.col("part_cost") * pl.col("_fx_rate")).alias(WarrantyClaim.part_cost_usd),
        (pl.col("extra_cost") * pl.col("_fx_rate")).alias(WarrantyClaim.extra_cost_usd),
        (pl.col("total_cost") * pl.col("_fx_rate")).alias(WarrantyClaim.total_cost_usd),
        # TF costs
        (pl.col("labor_cost") * pl.col("_tf")).alias(WarrantyClaim.labor_cost_tf),
        (pl.col("part_cost") * pl.col("_tf")).alias(WarrantyClaim.part_cost_tf),
        (pl.col("extra_cost") * pl.col("_tf")).alias(WarrantyClaim.extra_cost_tf),
        (pl.col("total_cost") * pl.col("_tf")).alias(WarrantyClaim.total_cost_tf),
        # USD TF costs
        (pl.col("labor_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(WarrantyClaim.labor_cost_usd_tf),
        (pl.col("part_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(WarrantyClaim.part_cost_usd_tf),
        (pl.col("extra_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(WarrantyClaim.extra_cost_usd_tf),
        (pl.col("total_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(WarrantyClaim.total_cost_usd_tf),
    )

    # ----- 12. Final select matching WarrantyClaim.SCHEMA -----
    result = claims.select(
        pl.col(WarrantyClaim.claim_pk),
        pl.col("claim_id").alias(WarrantyClaim.claim_id),
        pl.col("_vin_original").alias(WarrantyClaim.vin),
        pl.col(WarrantyClaim.customer_id),
        pl.col("claim_category").alias(WarrantyClaim.claim_category),
        pl.col(WarrantyClaim.repair_event_pk),
        pl.col(WarrantyClaim.mileage).cast(pl.Int64),
        pl.col(WarrantyClaim.mileage_type),
        pl.col(WarrantyClaim.repair_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
        pl.col("country_name").alias(WarrantyClaim.country_name),
        pl.col("country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.market),
        pl.col("invoice_id").alias(WarrantyClaim.invoice_id),
        pl.col("invoice_date").alias(WarrantyClaim.invoice_date),
        pl.col("project").alias(WarrantyClaim.project),
        pl.col("labor_cost").alias(WarrantyClaim.labor_cost),
        pl.col("part_cost").alias(WarrantyClaim.part_cost),
        pl.col("extra_cost").alias(WarrantyClaim.extra_cost),
        pl.col("total_cost").alias(WarrantyClaim.total_cost),
        pl.col("currency_code").alias(WarrantyClaim.currency_code),
        pl.col("_fx_rate").alias(WarrantyClaim.exchange_rate_to_usd),
        pl.col(WarrantyClaim.labor_cost_usd),
        pl.col(WarrantyClaim.part_cost_usd),
        pl.col(WarrantyClaim.extra_cost_usd),
        pl.col(WarrantyClaim.total_cost_usd),
        # claim 단위 TF = technical_factor(%) / 100
        pl.col("_tf").cast(pl.Float64).alias(WarrantyClaim.technical_factor),
        pl.col(WarrantyClaim.labor_cost_tf),
        pl.col(WarrantyClaim.part_cost_tf),
        pl.col(WarrantyClaim.extra_cost_tf),
        pl.col(WarrantyClaim.total_cost_tf),
        pl.col(WarrantyClaim.labor_cost_usd_tf),
        pl.col(WarrantyClaim.part_cost_usd_tf),
        pl.col(WarrantyClaim.extra_cost_usd_tf),
        pl.col(WarrantyClaim.total_cost_usd_tf),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias(WarrantyClaim.serial_number),
        pl.col(WarrantyClaim.dtc),
        # voc_code: HKMC 원본에 VOC 코드 없음 → null
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        # 정비소: VAATZ 인보이스에는 정비 오더 번호(ro_number)만 있고 정비소 식별자가 없다.
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_pk),
        pl.col("source_file").alias(WarrantyClaim.invoice_filename),

    )

    output_dataset.write_table(result)
