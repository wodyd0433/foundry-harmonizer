"""VW FA Repair Event — FS create_repair_event_table 재사용 (category="Action").

repair_event_pk(-Action) 단위 집계 → 1 event = 1 row. FS 대비 차이: latest_invoice_date 는
외부 CS 값(후행) → 현재 null(pending). 협의 TF(*_cost_tf) 는 FS 동일 기준.
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ....schemas.repair_event import RepairEvent
from . import _constants as C


def _eff_tf_cost(kind: str) -> pl.Expr:
    return (
        pl.when(pl.col("_negotiated_tf").is_not_null())
        .then(pl.col(f"_{kind}_cost") * pl.col("_negotiated_tf"))
        .otherwise(pl.col(f"_{kind}_cost_tf"))
    )


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.f7ba296c-e4f8-4ba5-91da-1743badf4857", checks=RepairEvent.checks()),
    vw_harmonized=Input("ri.foundry.main.dataset.0f8ade2a-344f-4c7d-bea2-90146830148d"),
    module_pn_master=Input("ri.foundry.main.dataset.73164a57-a637-44e7-ba0c-8f1b7d63fad5"),
    negotiated_tf_master=Input("ri.foundry.main.dataset.90efb738-4dea-4b69-bdd5-ea1bf26d7bbf"),
)
def compute(
    output_dataset: LightweightOutput,
    vw_harmonized: LightweightInput,
    module_pn_master: LightweightInput,
    negotiated_tf_master: LightweightInput,
) -> None:
    fx = pl.lit(C.DEFAULT_EXCHANGE_RATE_TO_USD)

    aggregated = (
        C.apply_project_mapping(
            vw_harmonized.polars(lazy=True),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .group_by("repair_event_pk")
        .agg(
            pl.first("customer_id").alias("_customer_id"),
            pl.first("vin"),
            pl.first("repair_date"),
            pl.first("mileage"),
            pl.first("project").alias("_project"),
            pl.first("brand").alias("_brand"),
            pl.first("warranty_start_date").alias("_warranty_start_date"),
            pl.first("duration_in_days").alias("_warranty_duration_days"),
            # Latest date across source claims; legacy-only events remain null here.
            pl.max("invoice_date_override").alias("_invoice_date_override"),
            pl.len().cast(pl.Int64).alias("claim_count"),
            pl.col("labor_cost_tf100").sum().alias("_labor_cost"),
            pl.col("part_cost_tf100").sum().alias("_part_cost"),
            pl.col("extra_cost_tf100").sum().alias("_extra_cost"),
            pl.col("total_cost_tf100").sum().alias("_total_cost"),
            pl.col("labor_cost").sum().alias("_labor_cost_tf"),
            pl.col("part_cost").sum().alias("_part_cost_tf"),
            pl.col("extra_cost").sum().alias("_extra_cost_tf"),
            pl.col("total_cost").sum().alias("_total_cost_tf"),
        )
    )

    with_bucket = aggregated.with_columns(
        C.warranty_year_bucket_expr(
            "_warranty_duration_days", "_warranty_start_date", "repair_date"
        ).alias("_wty_bucket"),
        pl.lit(C.CLAIM_CATEGORY).alias("_claim_category"),
        pl.col("_brand").fill_null("VW").alias("_brand_key"),
    )
    priced = C.resolve_negotiated_tf(
        with_bucket,
        negotiated_tf_master.polars(lazy=True),
        brand_col="_brand_key",
        project_col="_project",
        category_col="_claim_category",
        bucket_col="_wty_bucket",
        out_col="_negotiated_tf",
    ).with_columns(
        _eff_tf_cost("labor").alias("_labor_cost_tf_eff"),
        _eff_tf_cost("part").alias("_part_cost_tf_eff"),
        _eff_tf_cost("extra").alias("_extra_cost_tf_eff"),
        _eff_tf_cost("total").alias("_total_cost_tf_eff"),
    )

    result = priced.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("_customer_id").alias(RepairEvent.customer_id),
        pl.lit(C.CLAIM_CATEGORY).alias(RepairEvent.claim_category),
        pl.col("_project").alias(RepairEvent.project),
        (pl.col("_customer_id") + pl.lit("-") + pl.col("_project")).alias(RepairEvent.project_pk),
        pl.lit(None, dtype=pl.Date).alias(RepairEvent.received_date),
        pl.col("repair_date").alias(RepairEvent.repair_date),
        pl.col("mileage").alias(RepairEvent.mileage),
        pl.lit(C.DEFAULT_MILEAGE_TYPE).alias(RepairEvent.mileage_type),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        pl.col("_labor_cost").alias(RepairEvent.labor_cost),
        pl.col("_part_cost").alias(RepairEvent.part_cost),
        pl.col("_extra_cost").alias(RepairEvent.extra_cost),
        pl.col("_total_cost").alias(RepairEvent.total_cost),
        pl.lit(C.DEFAULT_CURRENCY).alias(RepairEvent.currency_code),
        fx.alias(RepairEvent.exchange_rate_to_usd),
        (pl.col("_labor_cost") * fx).alias(RepairEvent.labor_cost_usd),
        (pl.col("_part_cost") * fx).alias(RepairEvent.part_cost_usd),
        (pl.col("_extra_cost") * fx).alias(RepairEvent.extra_cost_usd),
        (pl.col("_total_cost") * fx).alias(RepairEvent.total_cost_usd),
        pl.col("_labor_cost_tf_eff").alias(RepairEvent.labor_cost_tf),
        pl.col("_part_cost_tf_eff").alias(RepairEvent.part_cost_tf),
        pl.col("_extra_cost_tf_eff").alias(RepairEvent.extra_cost_tf),
        pl.col("_total_cost_tf_eff").alias(RepairEvent.total_cost_tf),
        (pl.col("_labor_cost_tf_eff") * fx).alias(RepairEvent.labor_cost_usd_tf),
        (pl.col("_part_cost_tf_eff") * fx).alias(RepairEvent.part_cost_usd_tf),
        (pl.col("_extra_cost_tf_eff") * fx).alias(RepairEvent.extra_cost_usd_tf),
        (pl.col("_total_cost_tf_eff") * fx).alias(RepairEvent.total_cost_usd_tf),
        # Mail attachments use their email date; legacy-only events retain the
        # historical constant as a backwards-compatible fallback.
        pl.coalesce(
            pl.col("_invoice_date_override"),
            pl.lit(C.INVOICE_DATE, dtype=pl.Date),
        ).alias(RepairEvent.latest_invoice_date),
        (
            pl.col("vin")
            + pl.lit(" (")
            + pl.col("repair_date").cast(pl.Utf8)
            + pl.lit(")")
        ).alias(RepairEvent.title),
    ).collect()

    output_dataset.write_table(result)
