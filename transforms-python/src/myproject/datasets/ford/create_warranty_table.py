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
    # Unified TFT_1 inputs (48V + C727 already merged)
    basic_info=Input(
        "ri.foundry.main.dataset.2490a8ef-24df-41b7-b61e-15a370c0379a",
    ),
    cost_table=Input(
        "ri.foundry.main.dataset.0afa5afd-8253-4eb3-8e1d-b06334358a17",
    ),
    # Enriched claims: provides mail_received_date + dtc_category per claim
    enriched_claims=Input(
        "ri.foundry.main.dataset.61433e81-fab0-4b67-bb69-f58b8384ff11",
    ),
    # Period TF Rate 마스터 테이블 (CONFIRMED, 통합): OCR/Action/Specific 자동 등록 포함
    period_tf_master=Input(
        "ri.foundry.main.dataset.4ff076c0-d515-4240-9dae-16a49766790d"
    ),
    # 단일 소스 Pre 임시 TF율 (compute_period_temp_tf) — enrich 와 동일 산정값 사용
    period_temp_tf=Input(
        "ri.foundry.main.dataset.294b2cb1-02b6-4f71-87ce-6aae8f238e92"
    ),
)
def compute(
    output_dataset: LightweightOutput,
    basic_info: LightweightInput,
    cost_table: LightweightInput,
    enriched_claims: LightweightInput,
    period_tf_master: LightweightInput,
    period_temp_tf: LightweightInput,
):
    basic_df = basic_info.polars()
    cost_df = cost_table.polars()
    tf_df = enriched_claims.polars()
    master_df = period_tf_master.polars()
    temp_tf_df = period_temp_tf.polars()

    # ═══════════════════════════════════════════════════════════════════
    # 0. Period TF Rate: 마스터 테이블에서 확정/임시 TF율 읽기
    # ═══════════════════════════════════════════════════════════════════
    # category1 (lowercase: general/action/specific) → titlecase (General/Action/Specific)
    # Field 구분(General/Action/Specific)을 ClaimGuard 까지 전파하기 위함.
    # 동일 period 에 여러 row 가 있을 수 있으나(merge_ford_invoices 가 정정 처리 후
    # 동일 (period, project, category1) 조합당 1 row 만 유지), 안전을 위해 first 사용.
    master_dedup = master_df.sort("period").unique(subset=["period"], keep="first")

    # NaN → null 정규화 헬퍼.
    # Spark/Polars 및 Ontology 는 NaN 을 "유효한 Double" 로 취급하므로, master 의
    # temporary/confirmed_tf_rate 에 NaN 이 섞이면 (예: Pre 인보이스로 확정/임시
    # 모두 미기록) coalesce 가 NaN 을 non-null 로 보고 잘못 선택하거나 downstream
    # (*_cost_tf → contestable) 으로 NaN 이 전파된다. → 반드시 null 로 정규화.
    def _nan_to_null(col: str) -> pl.Expr:
        return (
            pl.when(pl.col(col).is_nan())
            .then(pl.lit(None).cast(pl.Float64))
            .otherwise(pl.col(col))
            .alias(col)
        )

    period_tf_lookup = master_dedup.select(
        pl.col("period").alias("mail_received_date"),
        pl.col("temporary_tf_rate").alias("tf_rate_temporary"),
        # 확정된 경우만 confirmed rate 사용, 미확정이면 null
        pl.when(pl.col("is_confirmed") == True)  # noqa: E712
        .then(pl.col("confirmed_tf_rate"))
        .otherwise(pl.lit(None).cast(pl.Float64))
        .alias("tf_rate_confirmed"),
        pl.col("is_confirmed").alias("is_tf_confirmed"),
        # category1 을 TitleCase 로 변환하여 claim_category 로 사용 (Field General / Action / Specific)
        pl.col("category1").str.to_titlecase().alias("claim_category_from_email"),
    ).with_columns(
        _nan_to_null("tf_rate_temporary"),
        _nan_to_null("tf_rate_confirmed"),
    )
    # NOTE: tf_rate_applied 는 아래(5a-bis / 5b)에서 DTC 기반 임시율 fallback 까지
    #       반영하여 최종 계산한다. (여기서 미리 coalesce 하지 않음)

    # -----------------------------------------------------------
    # 1. Preserve Market verbatim. Standardized country fields come from
    #    Claim CS Manager Output_48V below; do not parse country from Market.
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
    # 3. Select and rename basic info columns (including new fields)
    #    Convert serial_number to List(String)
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
        # Convert serial_number to List(String)
        pl.when(pl.col("S/N").is_not_null() & (pl.col("S/N").str.strip_chars() != ""))
        .then(pl.col("S/N").str.strip_chars().str.split(",").list.eval(pl.element().str.strip_chars()))
        .otherwise(pl.lit(None))
        .alias(WarrantyClaim.serial_number),
        pl.col("dtc_list").alias(WarrantyClaim.dtc),
        pl.col("VOC").alias(WarrantyClaim.voc),
    ).unique(subset=["vin", "claim_id"])

    # -----------------------------------------------------------
    # 4. Pivot cost table: extract claim-level totals
    #    - Total Labor Cost (1 per claim)
    #    - Total Cost Gross (1 per claim)
    #    - Part Cost (line-level → aggregate per claim)
    # -----------------------------------------------------------
    # 4a. Claim-level totals from EAV
    claim_totals = (
        cost_df.filter(pl.col("Data").is_in(["Total Labor Cost", "Total Cost Gross", "Misc Expense", "VAT"]))
        .with_columns(pl.col("Value").cast(pl.Float64, strict=False))
        .pivot(on="Data", index=["VIN", "Claim_ID"], values="Value", aggregate_function="first")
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

    # 4b. Part Cost: aggregate per claim (sum of line-level values)
    part_costs = (
        cost_df.filter(pl.col("Data") == "Part Cost")
        .with_columns(pl.col("Value").cast(pl.Float64, strict=False))
        .group_by(["VIN", "Claim_ID"])
        .agg(pl.col("Value").sum().alias(WarrantyClaim.part_cost))
        .rename({"VIN": "vin", "Claim_ID": "claim_id"})
    )

    # -----------------------------------------------------------
    # 4c. Period lookup: VIN + Claim_Key → mail_received_date + dtc_category
    #
    # 또한 invoice 기반 cost (Total_Cost_Gross / Labor_Cost / Material_Cost /
    # Misc_Amt_total / VAT_Amount) 도 함께 가져와 cost_table (GSAR JSON 기반)
    # 값이 0/null 인 경우의 fallback 으로 사용한다.
    #
    # 배경: cost_table 은 Ford GSAR claim_info JSON 의 tot_cost_gross 등을
    # 그대로 사용하는데, 일부 VIN(예: WF0YXXTTGYPD84345, WF0AXXTTRANM76931 등)
    # 은 GSAR 시스템에 비용이 .00 으로 등록되어 있는 반면, 실제 청구 invoice
    # excel 에서는 정상 금액(2,165.78 등)이 기재되어 있다. 이런 경우
    # cost_table 만 사용하면 ClaimGuard 의 Total Cost 가 0 으로 표시된다.
    # -----------------------------------------------------------
    invoice_cost_lookup = tf_df.select(
        pl.col("VIN").alias("vin"),
        pl.col("Claim_Key").alias("claim_id"),
        pl.col("mail_received_date"),
        pl.col("dtc_category"),
        pl.col("source_filename"),
        pl.col("country_name"),
        pl.col("country_ISO_alpha2"),
        pl.col("Total_Cost_Gross").cast(pl.Float64, strict=False).alias("_inv_total_cost"),
        pl.col("Labor_Cost").cast(pl.Float64, strict=False).alias("_inv_labor_cost"),
        pl.col("Material_Cost").cast(pl.Float64, strict=False).alias("_inv_part_cost"),
        pl.col("Misc_Amt_total").cast(pl.Float64, strict=False).alias("_inv_misc"),
        pl.col("VAT_Amount").cast(pl.Float64, strict=False).alias("_inv_vat"),
    ).unique(subset=["vin", "claim_id"])
    invoice_cost_lookup = invoice_cost_lookup.with_columns(
        (pl.col("_inv_misc").fill_null(0.0) - pl.col("_inv_vat").fill_null(0.0)).alias("_inv_extra_cost"),
    )
    period_lookup = invoice_cost_lookup.select(
        "vin", "claim_id", "mail_received_date", "dtc_category", "source_filename",
        "country_name", "country_ISO_alpha2",
        "_inv_total_cost", "_inv_labor_cost", "_inv_part_cost", "_inv_extra_cost",
    )

    # -----------------------------------------------------------
    # 5. Join claims with cost data and period lookup
    #
    # cost 우선순위: invoice (enriched_claims) > GSAR JSON (cost_table)
    #   - invoice 값이 존재하고 0 이 아니면 invoice 값 사용
    #   - 그 외 (C727 등 invoice 데이터 없는 경우)에는 cost_table 값 사용
    # -----------------------------------------------------------
    result = (
        claims.join(claim_totals, on=["vin", "claim_id"], how="left")
        .join(part_costs, on=["vin", "claim_id"], how="left")
        .join(period_lookup, on=["vin", "claim_id"], how="left")
    )

    # invoice 값이 의미 있는 경우(non-null & non-zero) 우선 사용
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
    # 5a. Join period TF rate lookup (확정/임시 TF율)
    # -----------------------------------------------------------
    result = result.join(
        period_tf_lookup,
        on="mail_received_date",
        how="left",
    )

    # -----------------------------------------------------------
    # 5a-bis. DTC 기반 임시 TF율 추정 (Pre 인보이스 fallback)
    #
    # master 에 확정/임시 TF율이 아직 없는 Pre(사전) 인보이스의 경우, 해당 invoice
    # 의 claim 별 개별 DTC TF(Individual_DTC_TF_LG)를 집계해 임시 TF율을 산정한다.
    #     temporary_tf_rate = sum(개별 DTC TF, NO_DTC/null/NaN → 0) / total_claim_count
    # invoice(=mail_received_date) 단위로 1개 값을 산정하여 모든 claim 에 균일 적용.
    # (직전 기간 값 fallback 이 아니라, 이 invoice 자체의 DTC 로부터 추정.)
    #
    # 배경: master(ford_48v_invoice_master) 는 invoice-level 상류에서 빌드되어
    # claim/DTC 데이터가 없으므로 Pre 임시율을 채우지 못하고 NaN 으로 남는다.
    # DTC 별 TF 는 enriched_claims(Individual_DTC_TF_LG)에 이미 계산되어 있으므로
    # 여기(harmonizer)에서 집계하면 빌드 순환 없이 임시율을 산정할 수 있다.
    # -----------------------------------------------------------
    # Pre 임시 TF율은 단일 소스(compute_period_temp_tf)에서 가져온다.
    #   이전에는 여기서 Individual_DTC_TF_LG 를 자체 재집계했는데, enrich 가 쓰는
    #   compute_period_temp_tf 와 산정 경로(dedup/denominator)가 미세하게 달라
    #   downstream 적용 임시율이 어긋났다(예: 2607 = 0.6268 vs enrich 0.6273).
    #   → 동일 상류 산정값을 단일 소스로 사용해 enrich 와 완전히 일치시킨다.
    #   compute_period_temp_tf 는 (period, project, category1) 단위 임시율이며,
    #   48V 는 period 당 1 family 이므로 period(mail_received_date) 기준으로 매핑.
    if temp_tf_df is not None and temp_tf_df.height > 0:
        dtc_tf_estimate = (
            temp_tf_df.select(
                pl.col("period").alias("mail_received_date"),
                pl.col("temporary_tf_rate").cast(pl.Float64, strict=False).alias("tf_rate_dtc_estimate"),
            )
            .filter(pl.col("mail_received_date").is_not_null())
            .unique(subset=["mail_received_date"], keep="first")
        )
        result = result.join(dtc_tf_estimate, on="mail_received_date", how="left")
    else:
        result = result.with_columns(pl.lit(None).cast(pl.Float64).alias("tf_rate_dtc_estimate"))

    # -----------------------------------------------------------
    # 5b. Apply TF rates by project + period + dtc_category
    #     C727        → TF = 1.0 (100%, 전액 귀책)
    #     48V (모든 dtc_category) → period rate (확정 or 임시)
    #
    #  비즈니스 로직: 동일 invoice 내 모든 claim은 동일 TF율을 가져간다.
    #     - 임시 TF율 산정 단계 (master 등록 시 사전 계산):
    #         BECM non-OoW: 개별 DTC TF / OoW·NO_DTC·PCM_ONLY: 0
    #         → temporary_tf_rate = sum(개별 TFs) / total_claim_count
    #     - 적용 단계 (이 transform):
    #         confirmed_tf_rate (없으면 temporary_tf_rate)을 모든 claim에 일괄 적용.
    #         BECM / NO_DTC / PCM_ONLY 구분 없이 동일 rate.
    # -----------------------------------------------------------
    # _master_temporary: master(ford_48v_invoice_master)에 명시적으로 등록된 임시율.
    #   • 값이 있으면 → 협의로 관리되는 historical invoice family (2503/2511/2603 등).
    #   • null 이면  → Pre(사전) 인보이스 (예: 2607). master 에 임시/확정율이 없어
    #                  Pre DTC estimate 로만 임시율을 산정.
    result = result.with_columns(
        pl.col("tf_rate_temporary").alias("_master_temporary"),
    )
    # tf_rate_temporary(표시/보존용): master 임시율 우선, 없으면 Pre DTC 추정치.
    result = result.with_columns(
        pl.coalesce(["_master_temporary", "tf_rate_dtc_estimate"]).alias("tf_rate_temporary"),
    )
    # 최종 적용 TF율 (downstream 비용 계산에 실제 사용):
    #   • master 에 임시율이 등록된 invoice family(historical): 확정 > 임시 (기존 동작 유지).
    #   • master 임시율이 없는 Pre 인보이스(예: 2607): Final 확정 TF율이 도착해도
    #     downstream 은 Pre 에서 산정한 임시(DTC estimate) TF율을 계속 사용한다.
    #     → 확정 TF율(tf_rate_confirmed)은 audit 컬럼으로만 노출되고 비용에는 미반영.
    result = result.with_columns(
        pl.when(pl.col("_master_temporary").is_not_null())
        .then(pl.coalesce(["tf_rate_confirmed", "tf_rate_temporary"]))
        .otherwise(pl.coalesce(["tf_rate_temporary", "tf_rate_confirmed"]))
        .alias("tf_rate_applied"),
    ).drop("_master_temporary")
    # Sanitize: NaN → null (Ontology rejects NaN as invalid Double)
    result = result.with_columns(
        pl.when(pl.col("tf_rate_applied").is_nan())
        .then(pl.lit(None).cast(pl.Float64))
        .otherwise(pl.col("tf_rate_applied"))
        .alias("tf_rate_applied"),
        pl.when(pl.col("tf_rate_temporary").is_nan())
        .then(pl.lit(None).cast(pl.Float64))
        .otherwise(pl.col("tf_rate_temporary"))
        .alias("tf_rate_temporary"),
    )

    result = result.with_columns(
        pl.when(pl.col(WarrantyClaim.project) == "C727")
        .then(pl.lit(1.0))
        .when(pl.col("dtc_category").is_in(["BECM", "NO_DTC", "PCM_ONLY"]))
        .then(pl.col("tf_rate_applied"))
        .otherwise(pl.lit(None).cast(pl.Float64))
        .alias("_tf"),
    )

    # -----------------------------------------------------------
    # 6. Assign customer_id and repair_event_pk
    # -----------------------------------------------------------
    result = result.with_columns(
        pl.lit(Customer.FORD).alias(WarrantyClaim.customer_id),
        # claim_category 확정 (category1 이메일 분류 → 없으면 "General").
        pl.coalesce([pl.col("claim_category_from_email"), pl.lit("General")]).alias(
            WarrantyClaim.claim_category
        ),
    )

    # repair_event_pk (Ford 독자 로직 — FCA 공용 assign_repair_event_groups 미사용):
    #   FORD-{VIN}-{General/Action/Specific}-{repair_date}
    # 날짜/주행거리 tolerance 및 세션 그룹핑 없이 claim 의 repair_date 를 그대로 사용한다.
    # → 수리일 또는 category 가 다르면 항상 별개의 repair event 로 취급한다
    #   (BMW/GM/JLR 등 다른 계열사와 동일한 행 단위 직접 결합 방식).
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
        # claim_category 는 위(§6)에서 이미 확정됨 — repair_event_pk 에 박힌 category 와 동일 값 보장.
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
        pl.col(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        pl.col("source_filename").alias(WarrantyClaim.invoice_filename),
        # ─── TF Rate 추적 컬럼 ───────────────────────────────────
        pl.col("tf_rate_confirmed"),       # Ford 협의 확정 TF율 (미확정 시 null)
        pl.col("tf_rate_temporary"),       # 임시 TF율 (마스터 테이블에서 관리)
        pl.col("tf_rate_applied"),         # 실제 적용된 기간 TF율 (확정 ?? 임시)
        pl.col("is_tf_confirmed"),         # Ford 협의 완료 여부 (true/false)
        pl.col("_tf").alias("tf_rate_claim"),  # Claim-level 최종 적용 TF (C727=1.0, PCM=0.0 등 포함)
    )

    result = result.with_columns(pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP))

    # ─── Final NaN sanitization: replace NaN with null in all Float64 columns ───
    # The Ontology datasource sync rejects NaN as invalid Double values.
    # This catches any NaN introduced by upstream data or arithmetic (e.g. 0 * NaN).
    _TF_COST_COLS = [
        WarrantyClaim.labor_cost_tf,
        WarrantyClaim.part_cost_tf,
        WarrantyClaim.extra_cost_tf,
        WarrantyClaim.total_cost_tf,
        WarrantyClaim.labor_cost_usd_tf,
        WarrantyClaim.part_cost_usd_tf,
        WarrantyClaim.extra_cost_usd_tf,
        WarrantyClaim.total_cost_usd_tf,
    ]
    result = result.with_columns(
        [
            pl.when(pl.col(c).is_nan()).then(pl.lit(None).cast(pl.Float64)).otherwise(pl.col(c)).alias(c)
            for c in _TF_COST_COLS
        ]
    )

    output_dataset.write_table(result)
