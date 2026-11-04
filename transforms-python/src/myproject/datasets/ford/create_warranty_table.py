"""
Ford Warranty Claim (48V) harmonizer.

[2026-07 리팩토링] 입력 단순화 + TF 단일화.
  - 입력 5 → 3: invoice_master(A) / period_temp_tf(B) 직접 참조 제거.
    기간 TF율 해석(Field Action=0.75 / period<2607=confirmed / period>=2607=temporary)은
    enrich(Claim CS Manager Output_48V)에서 단일 산정되어, 이 transform 은
    enriched 의 tf_rate_confirmed/temporary/applied/is_tf_confirmed 를 그대로 읽는다.
    → A/B 이중 참조(다이아몬드) 및 순환-근접 제거, TF 정합성 단일화.
  - C727 제거: 상류(unify)에서 48V 전용화되어 이 transform 은 48V claim 만 처리한다.
  - cost 우선순위: invoice(enriched) > GSAR(cost_table). GSAR fallback 유지.
"""
from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..fca.utils import generate_claim_pk
from ..shared import MILEAGE_TYPE_MAP


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.3e261f0c-354d-471f-82be-129b4cb454d4",
        checks=WarrantyClaim.checks(),
    ),
    # TFT_1 Ford Basic Info (48V) — claim 기본 속성 spine
    basic_info=Input(
        "ri.foundry.main.dataset.2490a8ef-24df-41b7-b61e-15a370c0379a",
    ),
    # TFT_1 Ford Cost Table (48V, EAV) — GSAR JSON 기반 cost fallback
    cost_table=Input(
        "ri.foundry.main.dataset.0afa5afd-8253-4eb3-8e1d-b06334358a17",
    ),
    # Enriched claims (48V): country / invoice cost / dtc_category / source_filename +
    #   기간 TF율 해석 결과(tf_rate_confirmed/temporary/applied/is_tf_confirmed + category1).
    #   TF 해석이 enrich 로 단일화되어, 이 transform 은 더 이상 invoice_master /
    #   period_temp_tf 를 직접 읽지 않는다 (다이아몬드/순환-근접 제거).
    enriched_claims=Input(
        "ri.foundry.main.dataset.61433e81-fab0-4b67-bb69-f58b8384ff11",
    ),
)
def compute(
    output_dataset: LightweightOutput,
    basic_info: LightweightInput,
    cost_table: LightweightInput,
    enriched_claims: LightweightInput,
):
    basic_df = basic_info.polars()
    cost_df = cost_table.polars()
    tf_df = enriched_claims.polars()

    # -----------------------------------------------------------
    # 1. Preserve Market verbatim. Standardized country fields come from
    #    enriched claims below; do not parse country from Market.
    # -----------------------------------------------------------
    claims = basic_df.with_columns(
        pl.col("Market").str.strip_chars().alias(WarrantyClaim.market),
    )

    # -----------------------------------------------------------
    # 2. Type conversions: String → Date, String → Int64
    # -----------------------------------------------------------
    claims = claims.with_columns(
        pl.col("Repair_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.repair_date),
        pl.col("Occurrence_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.occurrence_date),
        pl.col("Vechicle_Received_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.received_date),
        pl.col("Invoice_Date").str.to_date("%Y-%m-%d", strict=False).alias(WarrantyClaim.invoice_date),
        pl.col("Mileage").cast(pl.Int64, strict=False).alias(WarrantyClaim.mileage),
        # Convert DTC from string to list - handle null/empty strings
        pl.when(pl.col("DTC").is_not_null() & (pl.col("DTC").str.strip_chars() != ""))
        .then(pl.col("DTC").str.strip_chars().str.split(",").list.eval(pl.element().str.strip_chars()))
        .otherwise(pl.lit(None))
        .alias("dtc_list"),
    )

    # -----------------------------------------------------------
    # 3. Select and rename basic info columns; serial_number → List(String)
    # -----------------------------------------------------------
    claims = claims.select(
        pl.col("VIN").alias("vin"),
        pl.col("Claim_ID").alias("claim_id"),
        pl.col(WarrantyClaim.repair_date),
        pl.col(WarrantyClaim.occurrence_date),
        pl.col(WarrantyClaim.received_date),
        pl.col(WarrantyClaim.mileage),
        pl.col("Milage_Type_M/KM_").alias(WarrantyClaim.mileage_type),
        pl.col(WarrantyClaim.market),
        pl.col("Invoice_Id").alias(WarrantyClaim.invoice_id),
        pl.col(WarrantyClaim.invoice_date),
        pl.col("Project_Name").alias(WarrantyClaim.project),
        pl.when(pl.col("S/N").is_not_null() & (pl.col("S/N").str.strip_chars() != ""))
        .then(pl.col("S/N").str.strip_chars().str.split(",").list.eval(pl.element().str.strip_chars()))
        .otherwise(pl.lit(None))
        .alias(WarrantyClaim.serial_number),
        pl.col("dtc_list").alias(WarrantyClaim.dtc),
        # voc_code: Ford 원본에 VOC 코드 없음 → null (voc 는 VOC 텍스트)
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        pl.col("VOC").alias(WarrantyClaim.voc),
    ).unique(subset=["vin", "claim_id"])

    # -----------------------------------------------------------
    # 4. Pivot cost table (GSAR): claim-level totals + part cost
    # -----------------------------------------------------------
    claim_totals = (
        cost_df.filter(pl.col("Data").is_in(["Total Labor Cost", "Total Cost Gross", "Misc Expense", "VAT"]))
        .with_columns(pl.col("Value").cast(pl.Float64, strict=False))
        .pivot(on="Data", index=["VIN", "Claim_ID"], values="Value", aggregate_function="first")
    )
    # pivot 결과에 특정 Data 종류가 없을 수 있으므로 누락 컬럼 보강 (48V-only 대비)
    for _c in ["Total Labor Cost", "Total Cost Gross", "Misc Expense", "VAT"]:
        if _c not in claim_totals.columns:
            claim_totals = claim_totals.with_columns(pl.lit(None).cast(pl.Float64).alias(_c))
    claim_totals = (
        claim_totals
        .rename(
            {
                "VIN": "vin",
                "Claim_ID": "claim_id",
                "Total Labor Cost": WarrantyClaim.labor_cost,
                "Total Cost Gross": WarrantyClaim.total_cost,
            }
        )
        .with_columns(
            (pl.col("Misc Expense").fill_null(0.0) - pl.col("VAT").fill_null(0.0)).alias(WarrantyClaim.extra_cost),
        )
        .drop(["Misc Expense", "VAT"])
    )

    part_costs = (
        cost_df.filter(pl.col("Data") == "Part Cost")
        .with_columns(pl.col("Value").cast(pl.Float64, strict=False))
        .group_by(["VIN", "Claim_ID"])
        .agg(pl.col("Value").sum().alias(WarrantyClaim.part_cost))
        .rename({"VIN": "vin", "Claim_ID": "claim_id"})
    )

    # -----------------------------------------------------------
    # 4c. Enriched lookup: VIN + Claim_Key →
    #       mail_received_date / dtc_category / category1 / source_filename / country
    #       + invoice cost (GSAR fallback 용)
    #       + 기간 TF율 해석 결과 (tf_rate_confirmed/temporary/applied/is_tf_confirmed)
    #
    #   invoice 기반 cost 는 GSAR(cost_table) 값이 0/null 인 경우의 fallback 으로 사용.
    #   TF율은 enrich 에서 이미 산정(Action=0.75 / period<2607=confirmed /
    #   period>=2607=temporary) → 여기서는 재계산하지 않고 그대로 읽는다.
    # -----------------------------------------------------------
    invoice_cost_lookup = tf_df.select(
        pl.col("VIN").alias("vin"),
        pl.col("Claim_Key").alias("claim_id"),
        pl.col("mail_received_date"),
        pl.col("dtc_category"),
        pl.col("category1"),
        pl.col("source_filename"),
        pl.col("country_name"),
        pl.col("country_ISO_alpha2"),
        # 인보이스 총액: Total_Cost_Gross, 없으면 Net_Cost (2026-11-04).
        # 두 컬럼이 모두 있는 기간(2503~2609)은 전 건 값이 같다 → 같은 의미의 총액.
        # 2611 Specific(23N03)처럼 Net_Cost만 있는 인보이스도 인보이스 총액을 쓴다.
        pl.coalesce(
            pl.col("Total_Cost_Gross").cast(pl.Float64, strict=False),
            pl.col("Net_Cost").cast(pl.Float64, strict=False),
        ).alias("_inv_total_cost"),
        pl.col("Labor_Cost").cast(pl.Float64, strict=False).alias("_inv_labor_cost"),
        pl.col("Material_Cost").cast(pl.Float64, strict=False).alias("_inv_part_cost"),
        pl.col("Misc_Amt_total").cast(pl.Float64, strict=False).alias("_inv_misc"),
        pl.col("VAT_Amount").cast(pl.Float64, strict=False).alias("_inv_vat"),
        pl.col("tf_rate_confirmed").cast(pl.Float64, strict=False).alias("tf_rate_confirmed"),
        pl.col("tf_rate_temporary").cast(pl.Float64, strict=False).alias("tf_rate_temporary"),
        pl.col("tf_rate_applied").cast(pl.Float64, strict=False).alias("tf_rate_applied"),
        pl.col("is_tf_confirmed").cast(pl.Boolean, strict=False).alias("is_tf_confirmed"),
    ).unique(subset=["vin", "claim_id"])
    invoice_cost_lookup = invoice_cost_lookup.with_columns(
        (pl.col("_inv_misc").fill_null(0.0) - pl.col("_inv_vat").fill_null(0.0)).alias("_inv_extra_cost"),
    )
    period_lookup = invoice_cost_lookup.select(
        "vin", "claim_id", "mail_received_date", "dtc_category", "category1", "source_filename",
        "country_name", "country_ISO_alpha2",
        "_inv_total_cost", "_inv_labor_cost", "_inv_part_cost", "_inv_extra_cost",
        "tf_rate_confirmed", "tf_rate_temporary", "tf_rate_applied", "is_tf_confirmed",
    )

    # -----------------------------------------------------------
    # 5. Join claims with cost data + enriched lookup.
    #    cost 우선순위: invoice(enriched) > GSAR(cost_table).
    # -----------------------------------------------------------
    result = (
        claims.join(claim_totals, on=["vin", "claim_id"], how="left")
        .join(part_costs, on=["vin", "claim_id"], how="left")
        .join(period_lookup, on=["vin", "claim_id"], how="left")
    )

    def _prefer_invoice(invoice_col: str, fallback_col: str) -> pl.Expr:
        return (
            pl.when(pl.col(invoice_col).is_not_null() & (pl.col(invoice_col) != 0.0))
            .then(pl.col(invoice_col))
            .otherwise(pl.col(fallback_col))
        )

    result = result.with_columns(
        _prefer_invoice("_inv_total_cost", WarrantyClaim.total_cost).alias(WarrantyClaim.total_cost),
        _prefer_invoice("_inv_labor_cost", WarrantyClaim.labor_cost).alias(WarrantyClaim.labor_cost),
        _prefer_invoice("_inv_part_cost", WarrantyClaim.part_cost).alias(WarrantyClaim.part_cost),
        _prefer_invoice("_inv_extra_cost", WarrantyClaim.extra_cost).alias(WarrantyClaim.extra_cost),
    ).drop("_inv_total_cost", "_inv_labor_cost", "_inv_part_cost", "_inv_extra_cost")

    result = result.with_columns(
        pl.col(WarrantyClaim.labor_cost).fill_null(0.0),
        pl.col(WarrantyClaim.part_cost).fill_null(0.0),
        pl.col(WarrantyClaim.extra_cost).fill_null(0.0),
        pl.col(WarrantyClaim.total_cost).fill_null(0.0),
    )

    # -----------------------------------------------------------
    # 5b. Claim-level 적용 TF (_tf):
    #     TF율 해석(Field Action=0.75 / period<2607=confirmed / period>=2607=temporary)은
    #     enrich 에서 이미 tf_rate_applied 로 산정됨. 여기서는 dtc_category 게이트만 적용.
    #       - dtc_category ∈ {BECM, NO_DTC, PCM_ONLY} → tf_rate_applied
    #       - 그 외 / 미매칭(null)               → null (TF 비용 미산정)
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.when(pl.col("dtc_category").is_in(["BECM", "NO_DTC", "PCM_ONLY"]))
        .then(pl.col("tf_rate_applied"))
        .otherwise(pl.lit(None).cast(pl.Float64))
        .alias("_tf"),
    )

    # -----------------------------------------------------------
    # 6. customer_id + claim_category (enrich 의 category1 → TitleCase, 없으면 General)
    #    claim_category 는 repair_event_pk 에 박히므로 enrich 의 category1 을 사용해
    #    기존 값(General/Action/Specific)을 그대로 보존한다.
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.lit(Customer.FORD).alias(WarrantyClaim.customer_id),
        pl.coalesce([pl.col("category1").str.to_titlecase(), pl.lit("General")]).alias(
            WarrantyClaim.claim_category
        ),
    )

    # repair_event_pk (Ford 독자 로직): FORD-{VIN}-{General/Action/Specific}-{repair_date}
    result = result.with_columns(
        (
            pl.lit(Customer.FORD)
            + pl.lit("-")
            + pl.col(WarrantyClaim.vin)
            + pl.lit("-")
            + pl.col(WarrantyClaim.claim_category)
            + pl.lit("-")
            + pl.col(WarrantyClaim.repair_date).cast(pl.Utf8)
        ).alias(WarrantyClaim.repair_event_pk)
    )

    # -----------------------------------------------------------
    # 7. Generate claim_pk and final select
    # -----------------------------------------------------------
    result = result.with_columns(
        generate_claim_pk(WarrantyClaim.customer_id, "vin", "claim_id").alias(WarrantyClaim.claim_pk),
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
        pl.lit("USD").alias(WarrantyClaim.currency_code),
        pl.lit(1.0).alias(WarrantyClaim.exchange_rate_to_usd),
        pl.col(WarrantyClaim.labor_cost).alias(WarrantyClaim.labor_cost_usd),
        pl.col(WarrantyClaim.part_cost).alias(WarrantyClaim.part_cost_usd),
        pl.col(WarrantyClaim.extra_cost).alias(WarrantyClaim.extra_cost_usd),
        pl.col(WarrantyClaim.total_cost).alias(WarrantyClaim.total_cost_usd),
        # claim 단위 TF = tf_rate_claim (dtc_category 게이트 미통과 시 null)
        pl.col("_tf").alias(WarrantyClaim.technical_factor),
        (pl.col(WarrantyClaim.labor_cost) * pl.col("_tf")).alias(WarrantyClaim.labor_cost_tf),
        (pl.col(WarrantyClaim.part_cost) * pl.col("_tf")).alias(WarrantyClaim.part_cost_tf),
        (pl.col(WarrantyClaim.extra_cost) * pl.col("_tf")).alias(WarrantyClaim.extra_cost_tf),
        (pl.col(WarrantyClaim.total_cost) * pl.col("_tf")).alias(WarrantyClaim.total_cost_tf),
        (pl.col(WarrantyClaim.labor_cost) * pl.col("_tf")).alias(WarrantyClaim.labor_cost_usd_tf),
        (pl.col(WarrantyClaim.part_cost) * pl.col("_tf")).alias(WarrantyClaim.part_cost_usd_tf),
        (pl.col(WarrantyClaim.extra_cost) * pl.col("_tf")).alias(WarrantyClaim.extra_cost_usd_tf),
        (pl.col(WarrantyClaim.total_cost) * pl.col("_tf")).alias(WarrantyClaim.total_cost_usd_tf),
        pl.col(WarrantyClaim.serial_number),
        pl.col(WarrantyClaim.dtc),
        pl.col(WarrantyClaim.voc_code),
        pl.col(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        # 정비소: enriched claims 에 Repair_Dealer_Code 가 있으나 실측 커버리지가 46%
        # (395/850)에 불과해 이번 단계에서는 채우지 않는다.
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_pk),
        pl.col("source_filename").alias(WarrantyClaim.invoice_filename),
        # ─── TF Rate 추적 컬럼 (enrich 에서 산정) ─────────────────
        pl.col("tf_rate_confirmed"),       # Ford 협의 확정 TF율 (미확정 시 null)
        pl.col("tf_rate_temporary"),       # 임시 TF율 (자동 산정)
        pl.col("tf_rate_applied"),         # 적용 기간 TF율 (Action=0.75 / <2607 confirmed / >=2607 temporary)
        pl.col("is_tf_confirmed"),         # Ford 협의 완료 여부
        pl.col("_tf").alias("tf_rate_claim"),  # Claim-level 최종 적용 TF (dtc_category 게이트 반영)
    )

    result = result.with_columns(pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP))

    # ─── Final NaN sanitization: replace NaN with null in all TF cost columns ───
    # The Ontology datasource sync rejects NaN as invalid Double values.
    _TF_COST_COLS = [
        WarrantyClaim.technical_factor,
        WarrantyClaim.labor_cost_tf,
        WarrantyClaim.part_cost_tf,
        WarrantyClaim.extra_cost_tf,
        WarrantyClaim.total_cost_tf,
        WarrantyClaim.labor_cost_usd_tf,
        WarrantyClaim.part_cost_usd_tf,
        WarrantyClaim.extra_cost_usd_tf,
        WarrantyClaim.total_cost_usd_tf,
        "tf_rate_confirmed",
        "tf_rate_temporary",
        "tf_rate_applied",
        "tf_rate_claim",
    ]
    result = result.with_columns(
        [
            pl.when(pl.col(c).is_nan()).then(pl.lit(None).cast(pl.Float64)).otherwise(pl.col(c)).alias(c)
            for c in _TF_COST_COLS
        ]
    )

    output_dataset.write_table(result)
