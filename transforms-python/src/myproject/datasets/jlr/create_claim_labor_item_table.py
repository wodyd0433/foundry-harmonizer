"""JLR Claim Labor Item — Merge Quarterly + Sample Market labor cost items."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem

# Large Repair 분류 기준 Part Number 목록 (2025 이전 인보이스 기준)
# 해당 파트가 포함된 클레임은 'labor_module', 그 외는 'labor_part'
# 목적: Extra Cost Outlier / Total Labor Cost Outlier 통계를 대형/소형 수리로 분리
_LARGE_PART_NUMBERS = [
    "T4K8155",   # BASE AND FRAME ASSEMBLY- HIGH VOLTAGE BATTERY
    "T4K14339",  # BASE PLATE ASSEMBLY - BATTERY ELECTRICAL MODULE
    "T4K14338",  # BATTERY ELECTRICAL MODULE ASSEMBLY
    "T4K14340",  # BATTERY ELECTRICAL MODULE
    "T4K8506",   # BATTERY ELECTRICAL MODULE (구형 PN)
    "431123460", # BATTERY MODULE - BATTERY ELECTRIC VEHICLE
]

# 2026+ 인보이스: Part Description 기반 대형수리 기준 키워드
# 기존 Part Code 목록은 배터리 서브 부품(BASE PLATE 등)을 포함하여 분류 왜곡 발생.
# 2026 Q1 GHTNC 포맷부터: 'BATTERY ELECTRIC VEHICLE' 포함 파트만 labor_module (대형수리)
# 검증: avg £3,506(대형) vs £1,034(소형) → 3.4× 분리 (기존 기준: median 역전 현상)
_LARGE_PART_DESC_KEYWORD_2026 = "BATTERY ELECTRIC VEHICLE"
_LARGE_PART_INVOICE_YEAR_THRESHOLD = "26"  # inv_invoice_id[7:9] >= "26" → 2026+


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.008fdc8d-2863-4a08-9b29-9fa0ebf660b6",
        checks=ClaimLaborItem.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"),  # quarterly_enriched,
    sm_enriched=Input("ri.foundry.main.dataset.d9721cdb-6a31-424b-9eb7-f691f7b5464c"),  # samplemarket_enriched,
    pack_enriched=Input("ri.foundry.main.dataset.8a97528e-967b-4731-ae91-3b47c91fe8d7"),  # pack_enriched
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
    pack_enriched: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly: Claim_ID-based labor items
    # LOP_Code / LOP_Description are not available in the JLR invoice.
    # labor_code: "labor_module" if claim contains a Large Repair part, else "labor_part"
    # -----------------------------------------------------------
    qtr_df = (
        qtr_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Hour").cast(pl.Float64, strict=False),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
        )
        .group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("vehicle_name"),
            pl.first("Labor_Hour"),
            pl.first("Labor_Cost"),
            pl.first("technical_factor"),
            pl.first("Replacement_Type"),
            # 클레임 내 Part_Code 중 하나라도 Large Part이면 True (2025 이전 기준)
            pl.col("Part_Code").is_in(_LARGE_PART_NUMBERS).any().alias("_claim_has_large_old"),
            # 2026+ 기준: Part_Description 'BATTERY ELECTRIC VEHICLE' 포함 여부
            pl.col("Part_Description").str.to_uppercase().str.contains(
                _LARGE_PART_DESC_KEYWORD_2026
            ).any().alias("_claim_has_large_new"),
            # 인보이스 연도 판별 (inv_invoice_id[7:9]: e.g. MRMAQTR260331 → "26")
            pl.first("inv_invoice_id").alias("_inv_invoice_id"),
        )
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null() & pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
            (pl.col("technical_factor") / 100.0).alias("_tf"),
            # Large Repair → labor_module, Small Repair → labor_part
            # 2026+ 인보이스: Part Description 기반 (더 정확한 분류)
            # 2025- 인보이스: Part Code 기반 (기존 동작 유지)
            pl.when(
                pl.col("_inv_invoice_id").str.slice(7, 2) >= _LARGE_PART_INVOICE_YEAR_THRESHOLD
            )
            .then(pl.col("_claim_has_large_new"))
            .otherwise(pl.col("_claim_has_large_old"))
            .alias("_claim_has_large"),
        )
        .with_columns(
            pl.when(pl.col("_claim_has_large"))
            .then(pl.lit("labor_module"))
            .otherwise(pl.lit("labor_part"))
            .alias(ClaimLaborItem.labor_code),
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID"), pl.col(ClaimLaborItem.labor_code)],
                separator="-",
            ).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID")],
                separator="-",
            ).alias(ClaimLaborItem.claim_pk),
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col(ClaimLaborItem.labor_code),
            pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.col("_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("Labor_Cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("Labor_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimLaborItem.project),
            pl.col("Replacement_Type").alias(ClaimLaborItem.component),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market: Wr_Label-based labor items
    # SM Part_Code = 431123460 (BATTERY MODULE) → 항상 Large → labor_module
    # -----------------------------------------------------------
    sm_df = (
        sm_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Hour").cast(pl.Float64, strict=False),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
        )
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null() & pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
            (pl.col("technical_factor") / 100.0).alias("_tf"),
            # SM은 항상 배터리 모듈 교체 → labor_module
            pl.when(pl.col("Part_Code").is_in(_LARGE_PART_NUMBERS))
            .then(pl.lit("labor_module"))
            .otherwise(pl.lit("labor_part"))
            .alias(ClaimLaborItem.labor_code),
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Wr_Label"), pl.col(ClaimLaborItem.labor_code)],
                separator="-",
            ).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Wr_Label")],
                separator="-",
            ).alias(ClaimLaborItem.claim_pk),
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col(ClaimLaborItem.labor_code),
            pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.col("_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("Labor_Cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("Labor_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimLaborItem.project),
            pl.col("Replacement_Type").alias(ClaimLaborItem.component),
        )
    )

    # -----------------------------------------------------------
    # 3. Pack: Claim_ID-based labor items (always 'labor_pack')
    # -----------------------------------------------------------
    pack_df = (
        pack_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Hour").cast(pl.Float64, strict=False),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
        )
        .group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("vehicle_name"),
            pl.first("Labor_Hour"),
            pl.first("Labor_Cost"),
            pl.first("technical_factor"),
            pl.first("Replacement_Type"),
        )
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null() & pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
            (pl.col("technical_factor") / 100.0).alias("_tf"),
            # Pack → 항상 labor_pack
            pl.lit("labor_pack").alias(ClaimLaborItem.labor_code),
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID"), pl.col(ClaimLaborItem.labor_code)],
                separator="-",
            ).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID")],
                separator="-",
            ).alias(ClaimLaborItem.claim_pk),
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col(ClaimLaborItem.labor_code),
            pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.col("_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("Labor_Cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("Labor_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimLaborItem.project),
            pl.col("Replacement_Type").alias(ClaimLaborItem.component),
        )
    )

    # -----------------------------------------------------------
    # 4. Merge QTR + SM + Pack
    # -----------------------------------------------------------
    frames = [qtr_df.collect()]
    sm_collected = sm_enriched.polars()
    if not sm_collected.is_empty():
        frames.append(sm_df.collect())
    pack_collected = pack_enriched.polars()
    if not pack_collected.is_empty():
        frames.append(pack_df.collect())
    result = pl.concat(frames) if len(frames) > 1 else frames[0]
    output_dataset.write_table(result)
