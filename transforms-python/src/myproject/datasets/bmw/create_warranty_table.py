"""BMW Warranty Claim — one row per raw data row (1:1 with bmw_enriched).

Pipeline dependency:
  1. claim_part_item, claim_labor_item, claim_extra_item (from bmw_enriched)
  2. warranty_claim (this file) — aggregates costs from item tables per row
  3. repair_event (from warranty_claim)
  4. master_table (from warranty_claim + vehicle)

BMW invoice structure:
  - Each raw row represents a spare part line item.
  - We now treat each raw row as a separate warranty claim row.
  - claim_pk is derived from item tables (union of claim_pk from part, labor, extra items).
  - The item tables are the source of truth for claim_pk.
  - Enriched data is joined back for attribute columns (VIN, dates, etc.).
  - Costs come from joining with item tables that share the same row-level claim_pk.
  - technical_factor = 0.50 (stored as fraction, not percentage like JLR).
  - currency_code = "EUR", exchange_rate_to_usd = 1.09 (from enriched).
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...common.technical_factor import (
    LINE_TF_MAX,
    LINE_TF_MIN,
    item_tf_bounds,
    uniform_or_effective_tf_expr,
)
from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..shared import MILEAGE_TYPE_MAP, repair_shop_id_expr, repair_shop_pk_expr


def _build_warranty_claim(
    lazy_df: pl.LazyFrame,
    labor_items_df: pl.DataFrame,
    part_items_df: pl.DataFrame,
    extra_items_df: pl.DataFrame,
) -> pl.DataFrame:
    """Build BMW warranty claim table — claim_pk derived from item tables."""
    # -----------------------------------------------------------
    # 1. Derive claim_pk from item tables (source of truth)
    # -----------------------------------------------------------
    all_claim_pks = pl.concat(
        [
            labor_items_df.select("claim_pk"),
            part_items_df.select("claim_pk"),
            extra_items_df.select("claim_pk"),
        ]
    ).unique()

    # -----------------------------------------------------------
    # 2. Build row-level base data from enriched, filtered to item claim_pks
    # -----------------------------------------------------------
    base_claims = (
        lazy_df.with_columns(
            # repair_event_pk: BMW-{VIN}-{Repair_date}
            pl.when(pl.col("Repair_date").is_not_null())
            .then(
                pl.concat_str(
                    [
                        pl.lit(Customer.BMW + "-"),
                        pl.col("VIN"),
                        pl.lit("-"),
                        pl.col("Repair_date").cast(pl.Utf8),
                    ]
                )
            )
            .otherwise(None)
            .alias(WarrantyClaim.repair_event_pk),
            # dtc: wrap single Defect_code into a list
            pl.when(pl.col("Defect_code").is_not_null() & (pl.col("Defect_code") != ""))
            .then(pl.concat_list(pl.col("Defect_code")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias("dtc_list"),
            # serial_number: wrap into a list (single value per row)
            pl.when(pl.col("Serial_part_number").is_not_null() & (pl.col("Serial_part_number") != ""))
            .then(pl.concat_list(pl.col("Serial_part_number")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias("serial_number_final"),
        )
        .collect()
        .join(all_claim_pks, on="claim_pk", how="inner")
    )

    # -----------------------------------------------------------
    # 2. Aggregate costs from item tables (per row-level claim_pk)
    # -----------------------------------------------------------
    labor_costs = labor_items_df.group_by("claim_pk").agg(
        pl.col("labor_cost").sum().alias(WarrantyClaim.labor_cost),
        pl.col("labor_cost_usd").sum().alias(WarrantyClaim.labor_cost_usd),
        pl.col("labor_cost_tf").sum().alias(WarrantyClaim.labor_cost_tf),
        pl.col("labor_cost_usd_tf").sum().alias(WarrantyClaim.labor_cost_usd_tf),
    )

    part_costs = part_items_df.group_by("claim_pk").agg(
        pl.col("part_cost").sum().alias(WarrantyClaim.part_cost),
        pl.col("part_cost_usd").sum().alias(WarrantyClaim.part_cost_usd),
        pl.col("part_cost_tf").sum().alias(WarrantyClaim.part_cost_tf),
        pl.col("part_cost_usd_tf").sum().alias(WarrantyClaim.part_cost_usd_tf),
    )

    extra_costs = extra_items_df.group_by("claim_pk").agg(
        pl.col("extra_cost").sum().alias(WarrantyClaim.extra_cost),
        pl.col("extra_cost_usd").sum().alias(WarrantyClaim.extra_cost_usd),
        pl.col("extra_cost_tf").sum().alias(WarrantyClaim.extra_cost_tf),
        pl.col("extra_cost_usd_tf").sum().alias(WarrantyClaim.extra_cost_usd_tf),
    )

    # Currency metadata from item tables
    currency_by_claim = (
        pl.concat(
            [
                labor_items_df.select("claim_pk", "currency_code", "exchange_rate_to_usd"),
                part_items_df.select("claim_pk", "currency_code", "exchange_rate_to_usd"),
                extra_items_df.select("claim_pk", "currency_code", "exchange_rate_to_usd"),
            ]
        )
        .filter(pl.col("currency_code").is_not_null())
        .group_by("claim_pk")
        .agg(
            pl.col("currency_code").mode().first().alias(WarrantyClaim.currency_code),
            pl.col("exchange_rate_to_usd").mean().alias(WarrantyClaim.exchange_rate_to_usd),
        )
    )

    # -----------------------------------------------------------
    # 3. Join costs with base claims
    # -----------------------------------------------------------
    result = (
        base_claims.join(labor_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(part_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(extra_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(currency_by_claim, on=WarrantyClaim.claim_pk, how="left")
        .join(
            item_tf_bounds([labor_items_df, part_items_df, extra_items_df]),
            on=WarrantyClaim.claim_pk,
            how="left",
        )
        .with_columns(
            pl.col(WarrantyClaim.labor_cost).fill_null(0.0),
            pl.col(WarrantyClaim.part_cost).fill_null(0.0),
            pl.col(WarrantyClaim.extra_cost).fill_null(0.0),
            pl.col(WarrantyClaim.labor_cost_usd).fill_null(0.0),
            pl.col(WarrantyClaim.part_cost_usd).fill_null(0.0),
            pl.col(WarrantyClaim.extra_cost_usd).fill_null(0.0),
            pl.col(WarrantyClaim.labor_cost_tf).fill_null(0.0),
            pl.col(WarrantyClaim.part_cost_tf).fill_null(0.0),
            pl.col(WarrantyClaim.extra_cost_tf).fill_null(0.0),
            pl.col(WarrantyClaim.labor_cost_usd_tf).fill_null(0.0),
            pl.col(WarrantyClaim.part_cost_usd_tf).fill_null(0.0),
            pl.col(WarrantyClaim.extra_cost_usd_tf).fill_null(0.0),
        )
        .with_columns(
            (
                pl.col(WarrantyClaim.labor_cost) + pl.col(WarrantyClaim.part_cost) + pl.col(WarrantyClaim.extra_cost)
            ).alias(WarrantyClaim.total_cost),
            (
                pl.col(WarrantyClaim.labor_cost_usd)
                + pl.col(WarrantyClaim.part_cost_usd)
                + pl.col(WarrantyClaim.extra_cost_usd)
            ).alias(WarrantyClaim.total_cost_usd),
            (
                pl.col(WarrantyClaim.labor_cost_tf)
                + pl.col(WarrantyClaim.part_cost_tf)
                + pl.col(WarrantyClaim.extra_cost_tf)
            ).alias(WarrantyClaim.total_cost_tf),
            (
                pl.col(WarrantyClaim.labor_cost_usd_tf)
                + pl.col(WarrantyClaim.part_cost_usd_tf)
                + pl.col(WarrantyClaim.extra_cost_usd_tf)
            ).alias(WarrantyClaim.total_cost_usd_tf),
        )
    )

    # -----------------------------------------------------------
    # 4. Final select
    # -----------------------------------------------------------
    result = result.select(
        pl.col(WarrantyClaim.claim_pk),
        pl.col("Claim_ID").alias(WarrantyClaim.claim_id),
        pl.col("VIN").alias(WarrantyClaim.vin),
        pl.lit(Customer.BMW).alias(WarrantyClaim.customer_id),
        pl.lit("General").alias(WarrantyClaim.claim_category),
        pl.col(WarrantyClaim.repair_event_pk),
        pl.col("Mileage").alias(WarrantyClaim.mileage),
        pl.col("Mileage_type").alias(WarrantyClaim.mileage_type),
        pl.col("Repair_date").alias(WarrantyClaim.repair_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
        pl.col("country_name").alias(WarrantyClaim.country_name),
        pl.col("country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
        pl.col("country_ISO_alpha2").alias(WarrantyClaim.market),
        pl.col("_source_filename").str.extract(r"YEI-LG_Energy_Solution-(\d{4})-MD_").alias(WarrantyClaim.invoice_id),
        pl.col("_source_filename")
        .str.extract(r"-MD_(\d{4}-\d{2}-\d{2})")
        .str.to_date("%Y-%m-%d")
        .alias(WarrantyClaim.invoice_date),
        pl.col("Project").alias(WarrantyClaim.project),
        pl.col(WarrantyClaim.labor_cost),
        pl.col(WarrantyClaim.part_cost),
        pl.col(WarrantyClaim.extra_cost),
        pl.col(WarrantyClaim.total_cost),
        pl.col(WarrantyClaim.currency_code),
        pl.col(WarrantyClaim.exchange_rate_to_usd),
        pl.col(WarrantyClaim.labor_cost_usd),
        pl.col(WarrantyClaim.part_cost_usd),
        pl.col(WarrantyClaim.extra_cost_usd),
        pl.col(WarrantyClaim.total_cost_usd),
        # claim 단위 TF: 라인아이템 TF 가 단일값이면 그 값, 혼재 시 실효 TF
        uniform_or_effective_tf_expr(
            pl.col(LINE_TF_MIN),
            pl.col(LINE_TF_MAX),
            pl.col(WarrantyClaim.total_cost_tf),
            pl.col(WarrantyClaim.total_cost),
        ).alias(WarrantyClaim.technical_factor),
        pl.col(WarrantyClaim.labor_cost_tf),
        pl.col(WarrantyClaim.part_cost_tf),
        pl.col(WarrantyClaim.extra_cost_tf),
        pl.col(WarrantyClaim.total_cost_tf),
        pl.col(WarrantyClaim.labor_cost_usd_tf),
        pl.col(WarrantyClaim.part_cost_usd_tf),
        pl.col(WarrantyClaim.extra_cost_usd_tf),
        pl.col(WarrantyClaim.total_cost_usd_tf),
        pl.col("serial_number_final").alias(WarrantyClaim.serial_number),
        pl.col("dtc_list").alias(WarrantyClaim.dtc),
        # voc_code: BMW 원본에 VOC 코드 없음 → null (voc는 Defect_description)
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        pl.col("Defect_description").alias(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        # 정비소: BMW는 코드(Dealer_number)만 제공하고 이름/주소는 인보이스에 없다.
        repair_shop_id_expr("Dealer_number").alias(WarrantyClaim.repair_shop_id),
        pl.col("_source_filename").alias(WarrantyClaim.invoice_filename),
    )

    result = result.with_columns(
        pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP),
        repair_shop_pk_expr(Customer.BMW).alias(WarrantyClaim.repair_shop_pk),
    )
    return result.filter(pl.col(WarrantyClaim.total_cost) != 0.0)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.4e06b41b-3688-4430-b6e3-8757cb3b473c",
        checks=WarrantyClaim.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.81115616-22ad-45f5-8df9-a1ff06f8f330"),
    bmw_claim_labor_items=Input("ri.foundry.main.dataset.a92b0ac3-0a92-4d32-9762-afd32a7f4032"),
    bmw_claim_part_items=Input("ri.foundry.main.dataset.9570d43d-31e1-4079-9917-d2f227e77811"),
    bmw_claim_extra_items=Input("ri.foundry.main.dataset.6e7cc1c5-2c8e-4fcd-8a23-a4a427ffc021"),
)
def compute_1(
    output_dataset: LightweightOutput,
    bmw_enriched: LightweightInput,
    bmw_claim_labor_items: LightweightInput,
    bmw_claim_part_items: LightweightInput,
    bmw_claim_extra_items: LightweightInput,
):
    result = _build_warranty_claim(
        bmw_enriched.polars(lazy=True),
        bmw_claim_labor_items.polars(),
        bmw_claim_part_items.polars(),
        bmw_claim_extra_items.polars(),
    )
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.eb3e81c7-1606-44b0-bff4-bd2a848e9032",
        checks=WarrantyClaim.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.6994bf0f-3d35-4ecf-9900-42c257e49a01"),
    bmw_claim_labor_items=Input("ri.foundry.main.dataset.7b563a34-167f-4f2c-a283-ec955cbd19d7"),
    bmw_claim_part_items=Input("ri.foundry.main.dataset.814fbf1f-c2ad-41c6-88e5-bd2d5bf74acb"),
    bmw_claim_extra_items=Input("ri.foundry.main.dataset.11d89b20-3448-427f-8f8a-46e87ebd7cec"),
)
def compute_2(
    output_dataset: LightweightOutput,
    bmw_enriched: LightweightInput,
    bmw_claim_labor_items: LightweightInput,
    bmw_claim_part_items: LightweightInput,
    bmw_claim_extra_items: LightweightInput,
):
    result = _build_warranty_claim(
        bmw_enriched.polars(lazy=True),
        bmw_claim_labor_items.polars(),
        bmw_claim_part_items.polars(),
        bmw_claim_extra_items.polars(),
    )
    output_dataset.write_table(result)
