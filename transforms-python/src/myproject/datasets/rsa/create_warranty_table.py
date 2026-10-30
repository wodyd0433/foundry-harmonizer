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
from ..shared import prepare_country_lookup


# ---------------------------------------------------------------------------
# Helper: Union-Find based repair_event_pk assignment (7-day grouping)
# ---------------------------------------------------------------------------


def _assign_repair_event_pk(df: pl.DataFrame) -> pl.DataFrame:
    """Assign repair_event_pk by grouping claims within 7 days for the same VIN.

    Algorithm (per VIN group):
      1. Sort claims by repair_date.
      2. Walk through sorted claims; if the current claim's repair_date is
         within 7 days of the group's latest date, merge into the same group.
         Otherwise, start a new group.
      3. Each group's repair_event_pk = RSA-{VIN}-{min repair_date}-{group_idx}
         where group_idx is a 1-based counter per VIN to ensure uniqueness.
    """
    from datetime import date as _date

    vin_col = "vin"
    date_col = WarrantyClaim.repair_date
    pk_col = WarrantyClaim.claim_pk

    # Collect the columns we need into Python for the grouping logic
    work = df.select(pk_col, vin_col, date_col).to_dicts()

    # Group indices by VIN
    vin_groups: dict[str, list[int]] = {}
    for i, row in enumerate(work):
        v = row[vin_col]
        if v is not None:
            vin_groups.setdefault(v, []).append(i)

    # Assign group to each row index
    row_event_pk: list[str | None] = [None] * len(work)

    for vin_val, indices in vin_groups.items():
        # Sort by repair_date (nulls last)
        indices.sort(key=lambda i: work[i][date_col] or _date(9999, 12, 31))

        # Walk through and form groups using a greedy approach:
        # Compare each claim to the group's max_date (not just the first claim).
        # If within 7 days of the group's max_date → extend group.
        groups: list[list[int]] = []
        current_group: list[int] = []
        current_max_date: _date | None = None

        for idx in indices:
            d = work[idx][date_col]
            if d is None:
                # Null dates: attach to current group if one exists, else start new
                current_group.append(idx)
                continue

            if current_max_date is None or (d - current_max_date).days <= 7:
                # Extend current group
                current_group.append(idx)
                if current_max_date is None or d > current_max_date:
                    current_max_date = d
            else:
                # Start new group
                if current_group:
                    groups.append(current_group)
                current_group = [idx]
                current_max_date = d

        if current_group:
            groups.append(current_group)

        # Assign repair_event_pk for each group
        for group_idx, members in enumerate(groups, start=1):
            dates = [work[m][date_col] for m in members if work[m][date_col] is not None]
            if dates:
                min_date = min(dates)
                event_pk = f"{Customer.RSA}-{vin_val}-{min_date}-{group_idx}"
            else:
                event_pk = None
            for m in members:
                row_event_pk[m] = event_pk

    # Map back to DataFrame
    return df.with_columns(pl.Series(name=WarrantyClaim.repair_event_pk, values=row_event_pk, dtype=pl.Utf8))


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.98f41c8e-ae6c-4eb9-a666-141990f13501",
        checks=WarrantyClaim.checks(),
    ),
    input_dataset=Input("ri.foundry.main.dataset.625a3e0e-f74b-4d35-b5c8-e6c969db0695"),
    rsa_claim_labor_items=Input("ri.foundry.main.dataset.1675c5b0-b6d5-43b6-a740-52eba6651d84"),
    rsa_claim_part_items=Input("ri.foundry.main.dataset.dcf3e58e-a03d-4e19-a96e-fdef7d8636aa"),
    rsa_claim_extra_items=Input("ri.foundry.main.dataset.ceddf59a-ba03-425c-82d2-9a310ce00e8a"),
    country_code_dataset=Input("ri.foundry.main.dataset.d7b99c8b-1d48-4cf3-a49b-19d30d7a4bf0"),
)
def compute(
    output_dataset: LightweightOutput,
    input_dataset: LightweightInput,
    rsa_claim_labor_items: LightweightInput,
    rsa_claim_part_items: LightweightInput,
    rsa_claim_extra_items: LightweightInput,
    country_code_dataset: LightweightInput,
):
    # Read input data
    input_df = input_dataset.polars()

    # Country Code (NEW): validate/dedupe ISO keys before joining to prevent fanout.
    country_source = country_code_dataset.polars()
    country_code_df = prepare_country_lookup(country_source).join(
        country_source.select(
            pl.col("iso_alpha2").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("country_ISO_alpha2"),
            pl.col("continent_common_code_api").alias("market"),
        ).unique(subset=["country_ISO_alpha2"], keep="first"),
        on="country_ISO_alpha2",
        how="left",
    )

    # -----------------------------------------------------------
    # 1. Create mileage lookup: get non-zero mileage per VIN + claim_id
    #    If all are 0, result will be null
    # -----------------------------------------------------------
    mileage_lookup = (
        input_df.with_columns(
            [
                # Alias VIN to vin for consistency
                pl.col("VIN").alias("vin"),
                # Convert Mileage to Int64 first
                pl.col("Mileage").cast(pl.Int64, strict=False).alias("Mileage_int"),
                # Create claim_id: use Repair_order_Number_BIN if valid, otherwise Repair_order_Number
                pl.when(
                    pl.col("Repair_order_Number_BIN").is_not_null()
                    & (pl.col("Repair_order_Number_BIN").cast(pl.Utf8) != "-")
                )
                .then(pl.col("Repair_order_Number_BIN").cast(pl.Utf8))
                .otherwise(pl.col("Repair_order_Number").cast(pl.Utf8))
                .alias("claim_id"),
            ]
        )
        .group_by(["vin", "claim_id"])
        .agg(
            # Get the maximum mileage value
            pl.col("Mileage_int").max().alias("mileage_value")
        )
    )

    # -----------------------------------------------------------
    # 2. Create base claim data from input dataset
    #    One row per VIN + Repair_order_Number_BIN + Operation_identifier
    # -----------------------------------------------------------
    claims_base = (
        input_df.with_columns(
            [
                # Parse repair_date from Repair_order_date_BIN (first 10 chars), fallback to Repair_order_date, then Expense_month
                # Both date columns format: "2025-05-27 00:00:00" - extract first 10 chars (YYYY-MM-DD)
                pl.coalesce(
                    pl.when(
                        pl.col("Repair_order_date_BIN").is_not_null()
                        & (pl.col("Repair_order_date_BIN").cast(pl.Utf8) != "")
                    ).then(
                        pl.col("Repair_order_date_BIN")
                        .cast(pl.Utf8)
                        .str.slice(0, 10)
                        .str.to_date("%Y-%m-%d", strict=False)
                    ),
                    pl.when(
                        pl.col("Repair_order_date").is_not_null() & (pl.col("Repair_order_date").cast(pl.Utf8) != "")
                    ).then(
                        pl.col("Repair_order_date").cast(pl.Utf8).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False)
                    ),
                    pl.coalesce(
                        pl.col("Expense_month").str.to_date("%Y-%m-%d", strict=False),
                        pl.lit("1899-12-30").str.to_date("%Y-%m-%d")
                        + pl.duration(days=pl.col("Expense_month").cast(pl.Int64, strict=False)),
                    ),
                ).alias("repair_date_parsed"),
                # received_date: Delivery_date는 차량 고객 인도일(warranty_start_date 성격)로
                # outlier 통계 기준일로 부적합 (2022년 데이터로 2026년 클레임 판단).
                # null로 고정 → fallback 체인이 invoice_date를 사용하도록 함.
                # (BMW, JLR, PSA, VW 등 대다수 고객사와 동일한 방식)
                pl.lit(None).cast(pl.Date).alias("received_date_parsed"),
                # Create claim_id: use Repair_order_Number_BIN if valid, otherwise Repair_order_Number
                pl.when(
                    pl.col("Repair_order_Number_BIN").is_not_null()
                    & (pl.col("Repair_order_Number_BIN").cast(pl.Utf8) != "-")
                )
                .then(pl.col("Repair_order_Number_BIN").cast(pl.Utf8))
                .otherwise(pl.col("Repair_order_Number").cast(pl.Utf8))
                .alias("claim_id"),
            ]
        )
        .unique(subset=["VIN", "claim_id", "Operation_identifier"])
        .select(
            pl.col("VIN").alias("vin"),
            pl.col("claim_id"),
            pl.col("Repair_order_Number_BIN"),
            pl.col("Operation_identifier"),
            pl.col("Invoice_file_number"),
            pl.col("repair_date_parsed").alias(WarrantyClaim.repair_date),
            pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
            pl.col("received_date_parsed").alias(WarrantyClaim.received_date),
            pl.when(
                pl.col("Repair_Country_BIN").is_null()
                | (pl.col("Repair_Country_BIN").cast(pl.Utf8).str.strip_chars() == "-")
                | (pl.col("Repair_Country_BIN").cast(pl.Utf8).str.strip_chars() == "")
                | (pl.col("Repair_Country_BIN").cast(pl.Utf8).str.to_uppercase() == "NAN")
            )
            .then(pl.col("Repair_Country"))
            .otherwise(pl.col("Repair_Country_BIN"))
            .alias("country_raw"),
            pl.col("Invoice_month"),
            pl.col("List_ID_Modules_BMS"),
            pl.col("BIN"),
            pl.col("NITG_BIN_Label"),
            pl.col("source_file"),
        )
    )

    # -----------------------------------------------------------
    # 3. Join with mileage lookup and country code mapping
    # -----------------------------------------------------------
    claims_base = (
        claims_base.with_columns(
            pl.col("country_raw").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("country_raw")
        )
        .join(mileage_lookup, on=["vin", "claim_id"], how="left")
        .join(country_code_df, left_on="country_raw", right_on="country_ISO_alpha2", how="left")
        .with_columns(
            pl.col("mileage_value").cast(pl.Int64).alias(WarrantyClaim.mileage),
            # "km"이 아니라 "kilometer" — BMW/HKMC/PSA/VOLVO/VW 등 다른 미터법
            # 고객사 표준(및 All Warranty Conditions 데이터셋)과 정렬 (2026-07-21)
            pl.lit("kilometer").alias(WarrantyClaim.mileage_type),
            pl.col("country_raw").alias(WarrantyClaim.country_ISO_alpha2),
        )
    )

    # -----------------------------------------------------------
    # 3b. Fill null/empty country and market values with valid values from same claim_id
    # -----------------------------------------------------------
    # Get valid country and market values per claim_id (non-null, non-empty, not "NaN")
    valid_country_market = (
        claims_base.filter(
            pl.col(WarrantyClaim.country_ISO_alpha2).is_not_null()
            & (pl.col(WarrantyClaim.country_ISO_alpha2) != "")
            & (pl.col(WarrantyClaim.country_ISO_alpha2).str.to_uppercase() != "NAN")
            & pl.col(WarrantyClaim.market).is_not_null()
            & (pl.col(WarrantyClaim.market) != "")
            & (pl.col(WarrantyClaim.market).str.to_uppercase() != "NAN")
        )
        .group_by(["vin", "claim_id"])
        .agg(
            pl.col(WarrantyClaim.country_ISO_alpha2).first().alias("valid_country_ISO_alpha2"),
            pl.col(WarrantyClaim.country_name).first().alias("valid_country_name"),
            pl.col(WarrantyClaim.market).first().alias("valid_market"),
        )
    )

    # Join valid values back and fill nulls
    claims_base = (
        claims_base.join(valid_country_market, on=["vin", "claim_id"], how="left")
        .with_columns(
            pl.when(
                pl.col(WarrantyClaim.country_ISO_alpha2).is_null()
                | (pl.col(WarrantyClaim.country_ISO_alpha2) == "")
                | (pl.col(WarrantyClaim.country_ISO_alpha2).str.to_uppercase() == "NAN")
            )
            .then(pl.col("valid_country_ISO_alpha2"))
            .otherwise(pl.col(WarrantyClaim.country_ISO_alpha2))
            .alias(WarrantyClaim.country_ISO_alpha2),
            pl.when(pl.col(WarrantyClaim.country_name).is_null() | (pl.col(WarrantyClaim.country_name) == ""))
            .then(pl.col("valid_country_name"))
            .otherwise(pl.col(WarrantyClaim.country_name))
            .alias(WarrantyClaim.country_name),
            pl.when(
                pl.col(WarrantyClaim.market).is_null()
                | (pl.col(WarrantyClaim.market) == "")
                | (pl.col(WarrantyClaim.market).str.to_uppercase() == "NAN")
            )
            .then(pl.col("valid_market"))
            .otherwise(pl.col(WarrantyClaim.market))
            .alias(WarrantyClaim.market),
        )
        .drop(["valid_country_ISO_alpha2", "valid_country_name", "valid_market"])
    )

    # -----------------------------------------------------------
    # 4. Add remaining base columns
    # -----------------------------------------------------------
    # 4a. invoice_id: use Invoice_file_number; if null/NaN, parse from source_file
    #     e.g. "RSA/.../418236_2402_WA.xlsx" → extract "2402" → "IWA2402"
    _invoice_file_number = pl.col("Invoice_file_number").cast(pl.Utf8).str.strip_chars()
    _invoice_id_from_filename = pl.lit("IWA") + pl.col("source_file").cast(pl.Utf8).str.extract(
        r"/[^/]*?_(\d{4})_[^/]*$", 1
    )

    result = claims_base.with_columns(
        pl.when(
            _invoice_file_number.is_null()
            | (_invoice_file_number == "")
            | (_invoice_file_number.str.to_uppercase() == "NAN")
        )
        .then(_invoice_id_from_filename)
        .otherwise(_invoice_file_number)
        .alias(WarrantyClaim.invoice_id),
        # 4b. invoice_date: use Invoice_month (YYYYMM → 1st of that month)
        (pl.col("Invoice_month").cast(pl.Utf8).str.strip_chars() + pl.lit("01"))
        .str.to_date("%Y%m%d", strict=False)
        .alias(WarrantyClaim.invoice_date),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        # 정비소: 원천에 Dealer_Account 가 있으나 코드가 국가별로 재사용되어
        # (예: 00491/GB vs 004400/FR) Repair_Country 를 포함한 복합 키가 필요하다.
        # 이번 단계에서는 채우지 않는다.
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_pk),
    )

    # -----------------------------------------------------------
    # 5. Generate claim_pk and customer_id
    #    claim_pk: RSA-VIN-Repair_order_Number_BIN-Operation_identifier (or Repair_order_Number if BIN is null/-)
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.lit(Customer.RSA).alias(WarrantyClaim.customer_id),
        (
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("vin")
            + pl.lit("-")
            + pl.col("claim_id")
            + pl.lit("-")
            + pl.col("Operation_identifier").cast(pl.Utf8)
        ).alias(WarrantyClaim.claim_pk),
    )

    # -----------------------------------------------------------
    # 6. Generate repair_event_pk by grouping claims within 7 days
    #    for the same VIN. Uses greedy grouping on sorted dates.
    # -----------------------------------------------------------
    result = _assign_repair_event_pk(result)

    # -----------------------------------------------------------
    # 7. Aggregate costs from labor, part, and extra items per claim
    # -----------------------------------------------------------
    labor_items_df = rsa_claim_labor_items.polars()
    part_items_df = rsa_claim_part_items.polars()
    extra_items_df = rsa_claim_extra_items.polars()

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

    # Currency metadata and project: mode of currency_code, mean of exchange_rate_to_usd, mode of project
    currency_and_project_by_claim = (
        pl.concat(
            [
                labor_items_df.select("claim_pk", "currency_code", "exchange_rate_to_usd", "project"),
                part_items_df.select("claim_pk", "currency_code", "exchange_rate_to_usd", "project"),
                extra_items_df.select("claim_pk", "currency_code", "exchange_rate_to_usd", "project"),
            ]
        )
        .filter(pl.col("currency_code").is_not_null())
        .group_by("claim_pk")
        .agg(
            pl.col("currency_code").mode().first().alias(WarrantyClaim.currency_code),
            pl.col("exchange_rate_to_usd").mean().alias(WarrantyClaim.exchange_rate_to_usd),
            pl.col("project").mode().first().alias(WarrantyClaim.project),
        )
    )

    # -----------------------------------------------------------
    # 8. Join cost aggregations with claims
    # -----------------------------------------------------------
    result = (
        result.join(labor_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(part_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(extra_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(currency_and_project_by_claim, on=WarrantyClaim.claim_pk, how="left")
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
    # 8b. Add claim_category and invoice_filename columns
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.lit("General").alias(WarrantyClaim.claim_category),
        pl.col("source_file").alias(WarrantyClaim.invoice_filename),
    )

    # -----------------------------------------------------------
    # 9. Add serial_number, dtc, and voc columns
    # -----------------------------------------------------------
    # Pack projects: BT1, BT2, BT2LR
    PACK_PROJECTS = ["BT1", "BT2", "BT2LR"]

    result = result.with_columns(
        # Determine serial_number based on project component type:
        # - Pack projects (BT1, BT2, BT2LR): use BIN as single-element array
        # - Module/Module+BMS projects: use List_ID_Modules_BMS (comma-separated)
        # - Otherwise: null
        # - NaN values should be treated as null
        pl.when(
            pl.col(WarrantyClaim.project).is_in(PACK_PROJECTS)
            & pl.col("BIN").is_not_null()
            & (pl.col("BIN").cast(pl.Utf8) != "")
            & (pl.col("BIN").cast(pl.Utf8).str.to_uppercase() != "NAN")
        )
        .then(pl.concat_list([pl.col("BIN").cast(pl.Utf8).str.strip_chars()]))
        .when(
            pl.col(WarrantyClaim.project).is_not_null()
            & ~pl.col(WarrantyClaim.project).is_in(PACK_PROJECTS)
            & pl.col("List_ID_Modules_BMS").is_not_null()
            & (pl.col("List_ID_Modules_BMS").cast(pl.Utf8) != "")
            & (pl.col("List_ID_Modules_BMS").cast(pl.Utf8).str.to_uppercase() != "NAN")
        )
        .then(
            pl.col("List_ID_Modules_BMS")
            .cast(pl.Utf8)
            .str.split(",")
            .list.eval(pl.element().str.strip_chars())
            .list.eval(pl.when(pl.element().str.to_uppercase() == "NAN").then(pl.lit(None)).otherwise(pl.element()))
            .list.drop_nulls()
        )
        .otherwise(pl.lit(None))
        .alias(WarrantyClaim.serial_number),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias(WarrantyClaim.dtc),
        # voc_code: RSA 원본에 VOC 코드 없음 → null (voc 는 NITG_BIN_Label)
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        pl.col("NITG_BIN_Label").cast(pl.Utf8).alias(WarrantyClaim.voc),
    )

    # -----------------------------------------------------------
    # 10. Filter out claims with zero total cost
    #     (all item costs were 0 or no matching items found)
    # -----------------------------------------------------------
    result = result.filter(pl.col(WarrantyClaim.total_cost) != 0)

    # -----------------------------------------------------------
    # 11. Final select with schema ordering
    # -----------------------------------------------------------
    # claim 단위 TF: 라인아이템 TF 가 단일값이면 그 값, 혼재 시 실효 TF
    result = result.join(
        item_tf_bounds([labor_items_df, part_items_df, extra_items_df]),
        on=WarrantyClaim.claim_pk,
        how="left",
    ).with_columns(
        uniform_or_effective_tf_expr(
            pl.col(LINE_TF_MIN),
            pl.col(LINE_TF_MAX),
            pl.col(WarrantyClaim.total_cost_tf),
            pl.col(WarrantyClaim.total_cost),
        ).alias(WarrantyClaim.technical_factor),
    )
    result = result.select(WarrantyClaim.SCHEMA.names())

    output_dataset.write_table(result)
