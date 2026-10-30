from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...common.technical_factor import (
    LINE_TF_MAX,
    LINE_TF_MIN,
    item_tf_bounds,
    uniform_or_effective_tf_expr,
)
from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from .utils import add_invoice_aware_claim_identity, assign_repair_event_groups, build_project_lookup, override_project
from ..shared import MILEAGE_TYPE_MAP, prepare_country_lookup

COUNTRY_ISO_MAP = {"Canada": "CA", "United States": "US", "International": None}

REPAIR_EVENT_DATE_TOLERANCE_DAYS = 7
REPAIR_EVENT_MILEAGE_TOLERANCE = 50


def _build_invoice_associations(lop_df: pl.DataFrame) -> pl.DataFrame:
    identified = add_invoice_aware_claim_identity(
        lop_df,
        customer_id=Customer.FCA,
        customer_id_col=WarrantyClaim.customer_id,
        vin_col="Vin#",
        claim_col="Claim#",
        debit_col="Debit_#",
        filename_col="path",
        project_col=WarrantyClaim.project,
        invoice_date_col=WarrantyClaim.invoice_date,
        claim_pk_col=WarrantyClaim.claim_pk,
    )
    return (
        identified.select(
            pl.col("Vin#").cast(pl.Utf8).str.strip_chars().alias("vin"),
            pl.col("Claim#").cast(pl.Utf8).str.strip_chars().alias("claim_id"),
            pl.col(WarrantyClaim.claim_pk),
            pl.col(WarrantyClaim.customer_id),
            pl.col("_resolved_invoice_id").alias(WarrantyClaim.invoice_id),
            pl.col(WarrantyClaim.invoice_date),
            pl.col(WarrantyClaim.project),
            pl.col("path").alias(WarrantyClaim.invoice_filename),
        )
        .unique(
            subset=[
                "vin",
                "claim_id",
                WarrantyClaim.project,
                WarrantyClaim.invoice_id,
                WarrantyClaim.invoice_date,
            ]
        )
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e",
        checks=WarrantyClaim.checks(),
    ),
    vin_details=Input("ri.foundry.main.dataset.00fb46e1-4492-4e32-8845-454ac4e68712"),
    lop_expense=Input("ri.foundry.main.dataset.ea530fec-9032-4d96-a107-4271ffe7fc01"),
    fca_claim_labor_items=Input("ri.foundry.main.dataset.fa1c7c41-07d9-49cd-a0df-8f9eb93c4d49"),
    fca_claim_part_items=Input("ri.foundry.main.dataset.4899a0c7-5f09-401a-9852-2f0e656eaf26"),
    fca_claim_extra_items=Input("ri.foundry.main.dataset.4753359a-b1d9-43c8-8962-319303e0ac5b"),
    vsr_data=Input("ri.foundry.main.dataset.398aff97-e44c-4437-a401-77f9cafb01e8"),
    dealer_info=Input("ri.foundry.main.dataset.8ab81743-fa02-4c8b-a199-6cdcee0be78f"),
    case_project_map=Input("ri.foundry.main.dataset.1b4147c0-0532-4c06-ad53-eae752da61b0"),
    manual_excel_map=Input("ri.foundry.main.dataset.79a3fdac-09fd-42e9-83b0-2df1c149bbc8"),
    country_code=Input("ri.foundry.main.dataset.d7b99c8b-1d48-4cf3-a49b-19d30d7a4bf0"),
)
def compute(
    output_dataset: LightweightOutput,
    vin_details: LightweightInput,
    lop_expense: LightweightInput,
    fca_claim_labor_items: LightweightInput,
    fca_claim_part_items: LightweightInput,
    fca_claim_extra_items: LightweightInput,
    vsr_data: LightweightInput,
    dealer_info: LightweightInput,
    case_project_map: LightweightInput,
    manual_excel_map: LightweightInput,
    country_code: LightweightInput,
):
    project_lookup = build_project_lookup(case_project_map.polars(), manual_excel_map.polars())

    vin_df = vin_details.polars()
    lop_df = lop_expense.polars()
    lop_df = override_project(lop_df, project_lookup)
    vsr_df = vsr_data.polars().filter(pl.col("publication_date").is_not_null())
    country_lookup = prepare_country_lookup(country_code.polars())

    # -----------------------------------------------------------
    # 1. GCS VIN Details → 1 row per (vin, claim_id)
    # -----------------------------------------------------------
    claims_gcs = (
        vin_df.filter(pl.col("parse_error").is_null())
        .with_columns(
            pl.col("vin").cast(pl.Utf8).str.strip_chars().alias("vin"),
            pl.col("claim_id").cast(pl.Utf8).str.strip_chars().alias("claim_id"),
            pl.col("completed_date").str.to_date("%m/%d/%Y", strict=False).alias(WarrantyClaim.repair_date),
            pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
            pl.col("received_date").str.to_date("%m/%d/%Y", strict=False).alias(WarrantyClaim.received_date),
            pl.col("occurrence_country")
            .str.strip_chars()
            .replace_strict(COUNTRY_ISO_MAP, default=None)
            .alias(WarrantyClaim.country_ISO_alpha2),
        )
        .unique(subset=["vin", "claim_id"])
        .select(
            "vin",
            "claim_id",
            WarrantyClaim.repair_date,
            WarrantyClaim.occurrence_date,
            WarrantyClaim.received_date,
            pl.col("odometer").alias(WarrantyClaim.mileage),
            pl.col("odometerType").alias(WarrantyClaim.mileage_type),
            WarrantyClaim.country_ISO_alpha2,
            pl.col("market").alias(WarrantyClaim.market),
        )
        .join(country_lookup, on=WarrantyClaim.country_ISO_alpha2, how="left")
    )

    # -----------------------------------------------------------
    # 2. LOP Expense → one Claim occurrence per logical invoice
    # -----------------------------------------------------------
    debit_by_claim = _build_invoice_associations(lop_df)

    # -----------------------------------------------------------
    # 3. Join GCS claims with debit numbers
    # -----------------------------------------------------------
    joined = claims_gcs.join(debit_by_claim, on=["vin", "claim_id"], how="left")

    # -----------------------------------------------------------
    # 3b. Join dealer location (city, state) from GCS Dealer Parsed
    # -----------------------------------------------------------
    dealer_df = (
        dealer_info.polars()
        .filter(pl.col("parse_error").is_null())
        .select(
            pl.col("vin").cast(pl.Utf8).str.strip_chars().alias("vin"),
            pl.col("claim_id").cast(pl.Utf8).str.strip_chars().alias("claim_id"),
            pl.col("dealerCity").str.strip_chars().alias(WarrantyClaim.city),
            pl.col("dealerState").str.strip_chars().alias(WarrantyClaim.state),
        )
        .unique(subset=["vin", "claim_id"])
    )
    joined = joined.join(dealer_df, on=["vin", "claim_id"], how="left")

    # -----------------------------------------------------------
    # 4. Final select with derived fields
    # -----------------------------------------------------------
    result = joined

    # Assign repair_event_pk via fuzzy grouping
    result = assign_repair_event_groups(
        result,
        customer_id=Customer.FCA,
        date_tolerance_days=REPAIR_EVENT_DATE_TOLERANCE_DAYS,
        mileage_tolerance=REPAIR_EVENT_MILEAGE_TOLERANCE,
    )

    # -----------------------------------------------------------
    # 5. Aggregate invoice-scoped item costs per Claim occurrence
    # -----------------------------------------------------------
    labor_items_df = fca_claim_labor_items.polars()
    part_items_df = fca_claim_part_items.polars()
    extra_items_df = fca_claim_extra_items.polars()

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

    # Currency metadata: mode of currency_code and mean of exchange_rate_to_usd
    # across all item types for each claim (most frequent currency wins)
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

    result = (
        result.join(labor_costs, on=WarrantyClaim.claim_pk, how="left")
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
    # 6. Match each claim to its closest-prior VSR by VIN and repair_date
    #    For each claim, find the VSR with the most recent publication_date
    #    that is ON or BEFORE the repair_date.
    # -----------------------------------------------------------
    claim_vsr = (
        result.select("claim_pk", "vin", WarrantyClaim.repair_date)
        .join(
            vsr_df.select("media_item_rid", "vin", "publication_date", "battery_serial_number", "dtc_codes"),
            on="vin",
            how="inner",
        )
        .filter(pl.col("publication_date") <= pl.col(WarrantyClaim.repair_date))
    )

    # Keep only the closest-prior VSR per claim (max publication_date)
    best_vsr_per_claim = (
        claim_vsr.sort("publication_date", descending=True)
        .group_by("claim_pk")
        .first()
        .select(
            "claim_pk",
            pl.col("battery_serial_number").alias(WarrantyClaim.serial_number),
            # OSv2 rejects null elements within array properties.
            pl.col("dtc_codes").list.drop_nulls().alias(WarrantyClaim.dtc),
            pl.col("publication_date").alias("vsr_publication_date"),
        )
    )

    # Join VSR data with result
    result = result.join(best_vsr_per_claim, on="claim_pk", how="left")

    # Use VSR publication_date as occurrence_date
    result = result.with_columns(
        pl.col("vsr_publication_date").alias(WarrantyClaim.occurrence_date),
    ).drop("vsr_publication_date")

    # Convert serial_number to List(String)
    result = result.with_columns(
        pl.when(pl.col(WarrantyClaim.serial_number).is_not_null())
        .then(pl.col(WarrantyClaim.serial_number).str.split(",").list.eval(pl.element().str.strip_chars()))
        .otherwise(pl.lit(None))
        .alias(WarrantyClaim.serial_number)
    )

    # Add voc_code / voc columns as null (not available in VSR data)
    result = result.with_columns(
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc),
    )

    # -----------------------------------------------------------
    # 6b. Determine claim_category based on matched VSR dtc_codes
    #     If any of the ACTION_DTC_CODES are found in the dtc_codes list, set "Action"; otherwise "General".
    # -----------------------------------------------------------
    ACTION_DTC_CODES = ["P1C5E", "P0BBE", "P0EDD"]

    result = result.with_columns(
        pl.when(
            pl.col(WarrantyClaim.dtc).is_not_null()
            & pl.col(WarrantyClaim.dtc)
            .list.eval(
                pl.element().str.starts_with("P1C5E")
                | pl.element().str.starts_with("P0BBE")
                | pl.element().str.starts_with("P0EDD")
            )
            .list.any()
        )
        .then(pl.lit("Action"))
        .otherwise(pl.lit("General"))
        .alias(WarrantyClaim.claim_category),
    )

    result = result.select(
        pl.col(WarrantyClaim.claim_pk),
        pl.col("claim_id").alias(WarrantyClaim.claim_id),
        pl.col("vin").alias(WarrantyClaim.vin),
        pl.col(WarrantyClaim.customer_id),
        pl.col(WarrantyClaim.claim_category),
        pl.col(WarrantyClaim.repair_event_pk),
        pl.col(WarrantyClaim.mileage),
        pl.col(WarrantyClaim.mileage_type),
        pl.col(WarrantyClaim.repair_date),
        pl.col(WarrantyClaim.occurrence_date),
        pl.col(WarrantyClaim.received_date),
        pl.col(WarrantyClaim.country_name),
        pl.col(WarrantyClaim.country_ISO_alpha2),
        pl.col(WarrantyClaim.market),
        pl.col(WarrantyClaim.invoice_id),
        pl.col(WarrantyClaim.invoice_date),
        pl.col(WarrantyClaim.project),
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
        pl.col(WarrantyClaim.serial_number),
        pl.col(WarrantyClaim.dtc),
        pl.col(WarrantyClaim.voc_code),
        pl.col(WarrantyClaim.voc),
        pl.col(WarrantyClaim.city),
        pl.col(WarrantyClaim.state),
        # 정비소: GCS Dealer Parsed 는 dealerName/dealerCity/dealerState 만 제공하고
        # 안정적인 딜러 코드가 없다(딜러명 2,200개). 이름 기반 surrogate ID 발급은
        # 표기 정규화 품질 검증이 필요해 후속 단계로 미룬다.
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_pk),
        pl.col(WarrantyClaim.invoice_filename),
    )

    result = result.with_columns(pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP, default=None))

    output_dataset.write_table(result)
