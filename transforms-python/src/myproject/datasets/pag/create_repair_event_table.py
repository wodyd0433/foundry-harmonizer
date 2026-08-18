"""PAG Repair Event — from Common Table, grouped by vin + repairStartDate."""

import polars as pl
from transforms.api import transform, Input, Output

from ...schemas.repair_event import RepairEvent
from ..shared import MILEAGE_TYPE_MAP, DEFAULT_MILEAGE_TYPE
from ._pk import is_unknown_vin, pag_project_pk_expr, pag_repair_event_pk_expr

_AGG_EXPRS = [
    pl.col("repair_date").first(),
    pl.col("claimNo").first(),
    pl.col("project").first(),
    pl.col("customer_id").first(),
    pl.col("currency").first().alias("currency_code"),
    pl.col("exchange_rate_to_usd").first(),
    pl.col("mileage").first(),
    pl.col("mileageType").first().replace(MILEAGE_TYPE_MAP).fill_null(DEFAULT_MILEAGE_TYPE).alias("mileage_type"),
    pl.col("vehicleAcceptanceDate").first().alias("received_date"),
    pl.col("service_date").max().alias("latest_invoice_date"),
    pl.col("wage_origin").sum().alias("labor_cost"),
    pl.col("material_origin").sum().alias("part_cost"),
    (pl.col("handling_origin") + pl.col("landing_origin")).sum().alias("extra_cost"),
    pl.col("wage_sum").sum().alias("labor_cost_tf"),
    pl.col("material_sum").sum().alias("part_cost_tf"),
    (pl.col("handling_sum") + pl.col("landing_sum")).sum().alias("extra_cost_tf"),
    pl.len().alias("claim_count"),
]


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.1ba08e29-6127-4af3-a798-b1285ff4f13c",
        checks=RepairEvent.checks(),
    ),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output_dataset, common):
    cm = common.polars()

    # ── 1. Parse repair_date ──
    cm = cm.with_columns(
        pl.col("repairStartDate").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
    )

    # ── 2. Split: vin-present → group by (vin, repairStartDate); vin-unknown → each row stays separate ──
    #    vin을 알 수 없는 행은 Common Table에서 자리 표시자 VIN으로 채워져 있으므로
    #    is_unknown_vin()으로 판별한다. 하나로 뭉치지 않도록 claimNo를 키에 넣는다.
    has_vin = cm.filter(~is_unknown_vin())
    no_vin = cm.filter(is_unknown_vin())

    # Group vin-present rows by vin + repairStartDate (original logic)
    agg_vin = has_vin.group_by(["vin", "repairStartDate"]).agg(*_AGG_EXPRS)

    # No-vin rows: each row is its own "group" — use claimNo as unique key
    # Remove claimNo from agg since it's already a groupby key
    _novin_agg = [e for e in _AGG_EXPRS if not (hasattr(e, "_pyexpr") and "claimNo" in str(e))]
    agg_novin = no_vin.group_by(["vin", "repairStartDate", "claimNo"]).agg(
        pl.col("repair_date").first(),
        pl.col("project").first(),
        pl.col("customer_id").first(),
        pl.col("currency").first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").first(),
        pl.col("mileage").first(),
        pl.col("mileageType").first().replace(MILEAGE_TYPE_MAP).fill_null(DEFAULT_MILEAGE_TYPE).alias("mileage_type"),
        pl.col("vehicleAcceptanceDate").first().alias("received_date"),
        pl.col("service_date").max().alias("latest_invoice_date"),
        pl.col("wage_origin").sum().alias("labor_cost"),
        pl.col("material_origin").sum().alias("part_cost"),
        (pl.col("handling_origin") + pl.col("landing_origin")).sum().alias("extra_cost"),
        pl.col("wage_sum").sum().alias("labor_cost_tf"),
        pl.col("material_sum").sum().alias("part_cost_tf"),
        (pl.col("handling_sum") + pl.col("landing_sum")).sum().alias("extra_cost_tf"),
        pl.len().alias("claim_count"),
    )

    # Align columns before concat: agg_novin has claimNo as group key, agg_vin needs it from agg
    # agg_vin already has claimNo from _AGG_EXPRS; agg_novin has it as group key
    _shared_cols = sorted(set(agg_vin.columns) & set(agg_novin.columns))
    agg = pl.concat([agg_vin.select(_shared_cols), agg_novin.select(_shared_cols)])

    # ── 3. Derived columns ──
    agg = agg.with_columns(
        (pl.col("labor_cost") + pl.col("part_cost") + pl.col("extra_cost")).alias("total_cost"),
        (pl.col("labor_cost_tf") + pl.col("part_cost_tf") + pl.col("extra_cost_tf")).alias("total_cost_tf"),
        pl.col("received_date").str.to_date("%Y-%m-%d", strict=False).cast(pl.Date).alias("received_date"),
        pl.col("mileage").cast(pl.Int64, strict=False),
    )

    # ── 4. PK — 규칙은 _pk 모듈이 소유한다.
    #    vin이 null이면 "NoVIN"으로 가짜 키를 만들지 않고 null을 그대로 전파한다.
    agg = agg.with_columns(
        pag_repair_event_pk_expr().alias("repair_event_pk"),
    )

    # ── 5. USD conversions ──
    for base in ["labor_cost", "part_cost", "extra_cost", "total_cost"]:
        agg = agg.with_columns(
            (pl.col(base) * pl.col("exchange_rate_to_usd")).fill_nan(None).alias(f"{base}_usd"),
        )
    for base in ["labor_cost_tf", "part_cost_tf", "extra_cost_tf", "total_cost_tf"]:
        agg = agg.with_columns(
            (pl.col(base) * pl.col("exchange_rate_to_usd")).fill_nan(None).alias(f"{base.replace('_tf', '_usd_tf')}"),
        )

    # ── 6. Rounding ──
    _R4 = [
        "labor_cost",
        "part_cost",
        "extra_cost",
        "total_cost",
        "labor_cost_usd",
        "part_cost_usd",
        "extra_cost_usd",
        "total_cost_usd",
        "labor_cost_tf",
        "part_cost_tf",
        "extra_cost_tf",
        "total_cost_tf",
        "labor_cost_usd_tf",
        "part_cost_usd_tf",
        "extra_cost_usd_tf",
        "total_cost_usd_tf",
    ]
    agg = agg.with_columns([pl.col(c).round(4) for c in _R4])
    agg = agg.with_columns(pl.col("exchange_rate_to_usd").round(10))

    # ── 7. Title ──
    agg = agg.with_columns(
        pl.when(is_unknown_vin())
        .then(pl.lit("NoVIN (") + pl.col("claimNo").fill_null("") + pl.lit(")"))
        .otherwise(pl.col("vin") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")"))
        .alias("title"),
    )

    # ── 8. Final select ──
    result = agg.select(
        "repair_event_pk",
        "vin",
        "customer_id",
        pl.lit("General").alias("claim_category"),
        "project",
        pag_project_pk_expr().alias("project_pk"),
        "received_date",
        "repair_date",
        pl.col("mileage").cast(pl.Int64),
        "mileage_type",
        pl.col("claim_count").cast(pl.Int64),
        "labor_cost",
        "part_cost",
        "extra_cost",
        "total_cost",
        "currency_code",
        "exchange_rate_to_usd",
        "labor_cost_usd",
        "part_cost_usd",
        "extra_cost_usd",
        "total_cost_usd",
        "labor_cost_tf",
        "part_cost_tf",
        "extra_cost_tf",
        "total_cost_tf",
        "labor_cost_usd_tf",
        "part_cost_usd_tf",
        "extra_cost_usd_tf",
        "total_cost_usd_tf",
        "latest_invoice_date",
        "title",
    ).sort("repair_event_pk")

    output_dataset.write_table(result)
