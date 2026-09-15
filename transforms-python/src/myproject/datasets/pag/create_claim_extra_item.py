"""PAG Claim Extra Item — Common table + Mobility info for handling/landing costs."""

import polars as pl
from transforms.api import transform, Input, Output
from ...schemas.claim_extra_item import ClaimExtraItem
from ...schemas.customer import Customer
from ._pk import pag_claim_extra_item_pk_expr, pag_claim_pk_expr

# extra_code 값. PK(claim_pk + extra_code)의 일부이므로 변경하면 기존 PK가 바뀐다.
LANDING_EXTRA_CODE = "Landing"
HANDLING_EXTRA_CODE = "Handling"
THIRD_PARTY_EXTRA_CODE = "Third Party"


@transform.using(
    output=Output(
        "ri.foundry.main.dataset.3dc458c2-a999-4d24-a9f1-d8193a88253c",
        checks=ClaimExtraItem.checks(),
    ),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
    mob_j1=Input("ri.foundry.main.dataset.8b3f5f23-20f4-42d7-af83-e30f52fe00f4"),
    mob_12v=Input("ri.foundry.main.dataset.0258072d-5d5e-4eae-81fc-673794a58bb1"),
)
def compute(output, common, mob_j1, mob_12v):
    # ══════════════════════════════════════════════════════════════
    # 1. Load common table
    # ══════════════════════════════════════════════════════════════
    cm = (
        common.polars()
        .select(
            "vin",
            "claimNo",
            "debit_note_number",
            "type",
            "repairStartDate",
            "currency",
            "exchange_rate_to_usd",
            "handling_origin",
            "landing_origin",
            "third_party_origin",
            "handling_sum",
            "landing_sum",
            "third_party_sum",
            "technical_factor",
            "project",
            # component는 Common Table이 project로부터 확정한다(J1/J1PA=Module, 12V=Pack).
            "component",
            "customer_id",
            "service_date",
        )
        .rename({"currency": "currency_code", "service_date": "paid_date"})
    )

    # ══════════════════════════════════════════════════════════════
    # 2. Split into Landing and Handling rows
    # ══════════════════════════════════════════════════════════════
    landing = cm.with_columns(
        pl.lit(LANDING_EXTRA_CODE).alias("extra_code"),
        pl.col("landing_origin").fill_nan(None).alias("extra_cost"),
        pl.col("landing_sum").fill_nan(None).alias("extra_cost_tf"),
    )
    handling = cm.with_columns(
        pl.lit(HANDLING_EXTRA_CODE).alias("extra_code"),
        pl.col("handling_origin").fill_nan(None).alias("extra_cost"),
        pl.col("handling_sum").fill_nan(None).alias("extra_cost_tf"),
    )
    # Third Party(외주) 비용은 PPN이 항상 청구하는 항목이 아니다. 값이 없는 claim까지
    # 0원짜리 항목을 만들면 Extra Item이 두 배로 불어나므로 실제 금액이 있는 행만 남긴다.
    third_party = cm.with_columns(
        pl.lit(THIRD_PARTY_EXTRA_CODE).alias("extra_code"),
        pl.col("third_party_origin").fill_nan(None).alias("extra_cost"),
        pl.col("third_party_sum").fill_nan(None).alias("extra_cost_tf"),
    ).filter(
        (pl.col("extra_cost").fill_null(0) != 0) | (pl.col("extra_cost_tf").fill_null(0) != 0)
    )
    cm = pl.concat([landing, handling, third_party])
    cm = cm.with_columns(
        (pl.col("extra_cost") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("extra_cost_usd"),
        (pl.col("extra_cost_tf") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("extra_cost_usd_tf"),
    )

    # ══════════════════════════════════════════════════════════════
    # 3. Mobility info — J1 + 12V
    # ══════════════════════════════════════════════════════════════
    _mob_cols = [
        "debit_note_number",
        "claimNo",
        "vin",
        "customerMobilityType",
        "entry_handOverDate",
        "entry_reason",
        "entry_returnDate",
    ]

    _mob_j1_df = mob_j1.polars()
    _mob_12v_df = mob_12v.polars()
    _mob_frames = []
    if _mob_j1_df.columns:
        _mob_frames.append(_mob_j1_df.select(_mob_cols))
    if _mob_12v_df.columns:
        _mob_frames.append(_mob_12v_df.select(_mob_cols))
    mob = (
        pl.concat(_mob_frames, how="vertical_relaxed")
        if _mob_frames
        else pl.DataFrame(schema={c: pl.Utf8 for c in _mob_cols})
    )

    mob = mob.with_columns(
        pl.when(pl.col("customerMobilityType").is_not_null())
        .then(pl.lit("Y"))
        .otherwise(pl.lit("N"))
        .alias("mobility_flag"),
        pl.col("entry_handOverDate").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("_handover"),
        pl.col("entry_returnDate").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("_return"),
    )
    mob = mob.with_columns(
        pl.when(pl.col("_return").is_not_null() & pl.col("_handover").is_not_null())
        .then((pl.col("_return") - pl.col("_handover")).dt.total_days().cast(pl.Int64))
        .otherwise(None)
        .alias("_rent_days"),
    )
    mob = mob.with_columns(
        pl.when(pl.col("customerMobilityType") == "CUSTOMER_MOBILITY_TYPE_NORMAL")
        .then(pl.col("_rent_days"))
        .otherwise(pl.lit(0))
        .alias("rent_period_normal"),
        pl.when(pl.col("customerMobilityType") == "CUSTOMER_MOBILITY_TYPE_PLUS")
        .then(pl.col("_rent_days"))
        .otherwise(pl.lit(0))
        .alias("rent_period_plus"),
        pl.when(pl.col("entry_reason").is_not_null() & (pl.col("entry_reason").str.len_chars() > 25))
        .then(pl.col("entry_reason").str.slice(25))
        .otherwise(pl.col("entry_reason"))
        .alias("_reason_parsed"),
    )

    mob_agg = mob.group_by(["vin", "claimNo", "debit_note_number"]).agg(
        (pl.col("customerMobilityType") == "CUSTOMER_MOBILITY_TYPE_VOUCHER").sum().alias("mobility_type_voucher"),
        (pl.col("customerMobilityType") == "CUSTOMER_MOBILITY_TYPE_NORMAL").sum().alias("mobility_type_normal"),
        (pl.col("customerMobilityType") == "CUSTOMER_MOBILITY_TYPE_PLUS").sum().alias("mobility_type_plus"),
        pl.col("rent_period_normal").sum(),
        pl.col("rent_period_plus").sum(),
        pl.col("_reason_parsed").drop_nulls().unique().alias("_reasons"),
        pl.col("mobility_flag").first(),
    )

    mob_agg = mob_agg.with_columns(
        pl.when(pl.col("mobility_flag") == "N")
        .then(pl.lit(""))
        .otherwise(
            pl.lit("Mobility Total: ")
            + (pl.col("mobility_type_normal") + pl.col("mobility_type_plus") + pl.col("mobility_type_voucher")).cast(
                pl.Utf8
            )
            + pl.lit(" times, ")
            + (pl.col("rent_period_normal").fill_null(0) + pl.col("rent_period_plus").fill_null(0)).cast(pl.Utf8)
            + pl.lit("days\n")
            + pl.lit("Voucher: ")
            + pl.col("mobility_type_voucher").cast(pl.Utf8)
            + pl.lit(" times\n")
            + pl.lit("Mobility Normal: ")
            + pl.col("mobility_type_normal").cast(pl.Utf8)
            + pl.lit(" times, ")
            + pl.col("rent_period_normal").fill_null(0).cast(pl.Utf8)
            + pl.lit(" days\n")
            + pl.lit("Mobility Plus: ")
            + pl.col("mobility_type_plus").cast(pl.Utf8)
            + pl.lit(" times, ")
            + pl.col("rent_period_plus").fill_null(0).cast(pl.Utf8)
            + pl.lit(" days\n")
            + pl.lit("Reason: ")
            + pl.col("_reasons").list.join(", ")
        )
        .alias("extra_description"),
    )

    cm = cm.join(
        mob_agg.select("vin", "claimNo", "debit_note_number", "extra_description"),
        on=["vin", "claimNo", "debit_note_number"],
        how="left",
    )
    cm = cm.with_columns(
        pl.when((pl.col("extra_description") == "") | (pl.col("extra_code") != HANDLING_EXTRA_CODE))
        .then(None)
        .otherwise(pl.col("extra_description"))
        .alias("extra_description"),
    )

    # ══════════════════════════════════════════════════════════════
    # 4. Build PKs — 규칙은 _pk 모듈이 소유한다.
    #    vin이 null이면 null이 그대로 전파된다.
    # ══════════════════════════════════════════════════════════════
    cm = cm.with_columns(
        pag_claim_extra_item_pk_expr().alias("claim_extra_item_pk"),
        pag_claim_pk_expr().alias("claim_pk"),
    )

    # ══════════════════════════════════════════════════════════════
    # 5. Rounding
    # ══════════════════════════════════════════════════════════════
    cm = cm.with_columns(
        pl.col("extra_cost").round(4),
        pl.col("extra_cost_usd").round(4),
        pl.col("extra_cost_tf").round(4),
        pl.col("extra_cost_usd_tf").round(4),
        pl.col("technical_factor").round(4),
        pl.col("exchange_rate_to_usd").round(10),
    )

    # ══════════════════════════════════════════════════════════════
    # 6. Final select + sort
    # ══════════════════════════════════════════════════════════════
    result = (
        cm.select(
            "claim_extra_item_pk",
            "claim_pk",
            "vin",
            pl.lit(Customer.PAG).alias("customer_id"),
            "extra_code",
            "extra_description",
            "extra_cost",
            "currency_code",
            "exchange_rate_to_usd",
            "extra_cost_usd",
            "paid_date",
            "technical_factor",
            "extra_cost_tf",
            "extra_cost_usd_tf",
            "project",
            "component",
        )
        .unique(subset=["claim_extra_item_pk"], keep="first")
        .sort(["claim_pk", "claim_extra_item_pk"])
    )

    output.write_table(result)