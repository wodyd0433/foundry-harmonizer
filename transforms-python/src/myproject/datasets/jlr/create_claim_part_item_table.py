"""JLR Claim Part Item — Merge Quarterly + Sample Market part cost items."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem

# 2026-10 fix: project 필드가 미등록 VIN(vehicle_name 미확인) 클레임에서 null로
# 떨어지던 버그 수정 — create_warranty_table.py는 이미
# coalesce([vehicle_name 추출, lit("X590")])로 fallback을 적용하는데, 이 파일은
# fallback 없이 추출값을 그대로 썼음. 그 결과 Claim Part Item.project가 null인
# 클레임은 Claim Validation(customer_id, project) 구독 필터(INNER JOIN)에서
# 전부 조용히 탈락함 (2026-10 JLR SM 2026 검증 세션에서 발견, create_claim_labor_item_table.py와
# 동일 패턴 — 상세 근거는 그 파일 주석 참고). Warranty Claim과 동일하게 X590 폴백 추가.
_JLR_PROJECT_FALLBACK = "X590"


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.8ea1bf16-ff8e-4e0e-b023-e3d6419e43b6",
        checks=ClaimPartItem.checks(),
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
    # 1. Quarterly: Claim_ID-based part items
    # -----------------------------------------------------------
    qtr_df = (
        qtr_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Part_Cost").cast(pl.Float64, strict=False),
            pl.col("Part_QTY").cast(pl.Int64, strict=False),
        )
        .with_columns(
            (pl.col("technical_factor") / 100.0).alias("_tf"),
        )
        .with_row_index("_row_idx")
        .with_columns(
            # 동일 VIN+Claim_ID+Part_Code 내 순서 (0-based)
            # 인보이스에 동일 부품이 2번 기재된 경우 (e.g. Claim 7717728)
            # → 첫 번째: suffix 없음, 두 번째: suffix "-1"
            (pl.col("_row_idx") - pl.col("_row_idx").min().over(["VIN", "Claim_ID", "Part_Code"])).alias("_part_seq")
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID"),
                 pl.lit("-"), pl.col("claim_category"),  # Phase 4: category 추가
                 pl.lit("-"), pl.col("Part_Code"), pl.lit("-part"),
                 pl.when(pl.col("_part_seq") > 0)
                 .then(pl.lit("-") + pl.col("_part_seq").cast(pl.Utf8))
                 .otherwise(pl.lit(""))]
            ).alias(ClaimPartItem.claim_part_item_pk),  # v1.1: 동일 부품 복수 행 PK 충돌 방지 (seq suffix)
            pl.concat_str([pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID"), pl.lit("-"), pl.col("claim_category")]).alias(
                ClaimPartItem.claim_pk
            ),  # Phase 4: category suffix 추가
            pl.col("VIN").alias(ClaimPartItem.vin),
            pl.lit(Customer.JLR).alias(ClaimPartItem.customer_id),
            pl.col("Part_Code").alias(ClaimPartItem.part_number),
            pl.col("Part_Description").alias(ClaimPartItem.part_description),
            pl.col("Part_QTY").alias(ClaimPartItem.quantity),
            pl.col("Part_Cost").alias(ClaimPartItem.part_cost),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimPartItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimPartItem.exchange_rate_to_usd),
            (pl.col("Part_Cost") * pl.lit(1.30)).alias(ClaimPartItem.part_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
            pl.col("_tf").alias(ClaimPartItem.technical_factor),
            (pl.col("Part_Cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_tf),
            (pl.col("Part_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimPartItem.part_cost_usd_tf),
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(ClaimPartItem.project),
            pl.col("Replacement_Type").alias(ClaimPartItem.component),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market: Wr_Label-based part items
    # -----------------------------------------------------------
    sm_df = (
        sm_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Part_Cost").cast(pl.Float64, strict=False),
            pl.col("Part_QTY").cast(pl.Int64, strict=False),
        )
        .with_columns(
            (pl.col("technical_factor") / 100.0).alias("_tf"),
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Wr_Label"), pl.lit("-"), pl.col("claim_category"), pl.lit("-part")]
            ).alias(ClaimPartItem.claim_part_item_pk),  # Phase 4: category 추가
            pl.concat_str([pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Wr_Label"), pl.lit("-"), pl.col("claim_category")]).alias(
                ClaimPartItem.claim_pk
            ),  # Phase 4: SM category suffix 추가
            pl.col("VIN").alias(ClaimPartItem.vin),
            pl.lit(Customer.JLR).alias(ClaimPartItem.customer_id),
            pl.col("Part_Code").alias(ClaimPartItem.part_number),
            pl.col("Part_Description").alias(ClaimPartItem.part_description),
            pl.col("Part_QTY").alias(ClaimPartItem.quantity),
            pl.col("Part_Cost").alias(ClaimPartItem.part_cost),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimPartItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimPartItem.exchange_rate_to_usd),
            (pl.col("Part_Cost") * pl.lit(1.30)).alias(ClaimPartItem.part_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
            pl.col("_tf").alias(ClaimPartItem.technical_factor),
            (pl.col("Part_Cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_tf),
            (pl.col("Part_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimPartItem.part_cost_usd_tf),
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(ClaimPartItem.project),
            pl.col("Replacement_Type").alias(ClaimPartItem.component),
        )
    )

    # -----------------------------------------------------------
    # 3. Pack: Claim_ID-based part items (same structure as QTR, v1.1 seq suffix 적용)
    # -----------------------------------------------------------
    pack_df = (
        pack_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Part_Cost").cast(pl.Float64, strict=False),
            pl.col("Part_QTY").cast(pl.Int64, strict=False),
        )
        .with_columns(
            (pl.col("technical_factor") / 100.0).alias("_tf"),
        )
        .with_row_index("_row_idx")
        .with_columns(
            # 동일 VIN+Claim_ID+Part_Code 내 순서 (0-based)
            # QTR v1.1 패턴 적용: Pack 내 동일 부품 복수 행 PK 충돌 방지
            (pl.col("_row_idx") - pl.col("_row_idx").min().over(["VIN", "Claim_ID", "Part_Code"])).alias("_part_seq")
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID"),
                 pl.lit("-"), pl.col("claim_category"),  # Phase 4: category 추가
                 pl.lit("-"), pl.col("Part_Code"), pl.lit("-part"),
                 pl.when(pl.col("_part_seq") > 0)
                 .then(pl.lit("-") + pl.col("_part_seq").cast(pl.Utf8))
                 .otherwise(pl.lit(""))]
            ).alias(ClaimPartItem.claim_part_item_pk),  # v1.1: seq suffix for Pack (동일 부품 복수 행 PK 충돌 방지)
            pl.concat_str([pl.lit(Customer.JLR + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID"), pl.lit("-"), pl.col("claim_category")]).alias(
                ClaimPartItem.claim_pk
            ),  # Phase 4: Pack category suffix 추가
            pl.col("VIN").alias(ClaimPartItem.vin),
            pl.lit(Customer.JLR).alias(ClaimPartItem.customer_id),
            pl.col("Part_Code").alias(ClaimPartItem.part_number),
            pl.col("Part_Description").alias(ClaimPartItem.part_description),
            pl.col("Part_QTY").alias(ClaimPartItem.quantity),
            pl.col("Part_Cost").alias(ClaimPartItem.part_cost),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimPartItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimPartItem.exchange_rate_to_usd),
            (pl.col("Part_Cost") * pl.lit(1.30)).alias(ClaimPartItem.part_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
            pl.col("_tf").alias(ClaimPartItem.technical_factor),
            (pl.col("Part_Cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_tf),
            (pl.col("Part_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimPartItem.part_cost_usd_tf),
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(ClaimPartItem.project),
            pl.col("Replacement_Type").alias(ClaimPartItem.component),
        )
    )

    # -----------------------------------------------------------
    # 4. Merge QTR + SM + Pack (Pack takes priority for overlapping claim_pks)
    # -----------------------------------------------------------
    pack_collected = pack_enriched.polars()
    if not pack_collected.is_empty():
        pack_df_collected = pack_df.collect()
        # Pack 우선 처리: QTR에서 Pack과 동일한 기본 클레임(VIN+ClaimID) 아이템 제거
        # Phase 4: claim_pk에 category suffix가 붙으므로 base_pk(category 제외)로 비교
        # str.replace(r"-[^-]+$", "") → "JLR-VIN-ClaimID-category" → "JLR-VIN-ClaimID"
        _base_pk_expr = pl.col(ClaimPartItem.claim_pk).str.replace(r"-[^-]+$", "")
        pack_base_pks = (
            pack_df_collected
            .with_columns(_base_pk_expr.alias("_base_pk"))
            ["_base_pk"].unique().to_list()
        )
        qtr_deduped = (
            qtr_df.collect()
            .with_columns(_base_pk_expr.alias("_base_pk"))
            .filter(~pl.col("_base_pk").is_in(pack_base_pks))
            .drop("_base_pk")
        )
        frames = [qtr_deduped, pack_df_collected]
    else:
        frames = [qtr_df.collect()]

    sm_collected = sm_enriched.polars()
    if not sm_collected.is_empty():
        frames.append(sm_df.collect())

    result = pl.concat(frames) if len(frames) > 1 else frames[0]
    output_dataset.write_table(result)
