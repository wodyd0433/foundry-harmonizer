"""PAG Warranty Claim — from Common Table, grouped by vin+claimNo, with VOC from Job Doc."""

import polars as pl
from transforms.api import transform, Input, Output
from ...schemas.warranty_claim import WarrantyClaim
from ...schemas.customer import Customer
from ..shared import MILEAGE_TYPE_MAP, DEFAULT_MILEAGE_TYPE
from ._pk import pag_claim_pk_expr, pag_repair_event_pk_expr, pag_repair_shop_pk_expr


@transform.using(
    output=Output(
        "ri.foundry.main.dataset.7292073b-61db-47c8-bdac-41c2e9af1ece",
        checks=WarrantyClaim.checks(),
    ),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
    doc_j1=Input("ri.foundry.main.dataset.0faf420b-80dc-41c8-91d8-251f067aacfa"),
    doc_12v=Input("ri.foundry.main.dataset.c1d72ff3-f71f-4190-9894-fc53fe400030"),
)
def compute(output, common, doc_j1, doc_12v):
    # ── 1. Load common table ──
    cm = common.polars()

    # ── 2. Group by vin + claimNo + debit_note_number ──
    #   Rows with the same vin+claimNo but different debit_note_number
    #   (e.g. analysed vs nonrequested) must remain separate warranty claims.
    agg = cm.group_by(["vin", "claimNo", "debit_note_number"]).agg(
        pl.col("project").first(),
        pl.col("repairStartDate").first(),
        pl.col("currency").first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").first(),
        pl.col("mileage").first(),
        pl.col("mileageType").first().replace(MILEAGE_TYPE_MAP).fill_null(DEFAULT_MILEAGE_TYPE).alias("mileage_type"),
        pl.col("dealId").first(),
        pl.col("country_name").first(),
        pl.col("country_ISO_alpha2").first(),
        pl.col("region").first().alias("market"),
        pl.col("service_date").first().alias("invoice_date"),
        pl.col("transaction_number").first().alias("invoice_id"),
        pl.col("customerComplaintDate").first().alias("occurrence_date"),
        pl.col("vehicleAcceptanceDate").first().alias("received_date"),
        # costs: origin → labor/part/extra/total_cost
        # Extra Cost = handling + landing + third party(외주) 비용.
        pl.col("wage_origin").sum().alias("labor_cost"),
        pl.col("material_origin").sum().alias("part_cost"),
        (pl.col("handling_origin") + pl.col("landing_origin") + pl.col("third_party_origin"))
        .sum()
        .alias("extra_cost"),
        (
            pl.col("wage_origin")
            + pl.col("material_origin")
            + pl.col("handling_origin")
            + pl.col("landing_origin")
            + pl.col("third_party_origin")
        )
        .sum()
        .alias("total_cost"),
        # costs: sum → _tf columns
        # total_cost_tf는 PPN 원본 total(고객 청구 총액)을 그대로 쓴다.
        pl.col("wage_sum").sum().alias("labor_cost_tf"),
        pl.col("material_sum").sum().alias("part_cost_tf"),
        (pl.col("handling_sum") + pl.col("landing_sum") + pl.col("third_party_sum"))
        .sum()
        .alias("extra_cost_tf"),
        pl.col("total_sum").sum().alias("total_cost_tf"),
        # serial numbers / dtc from common
        # Common Table은 dtc_code로 바뀌었지만 이 데이터셋의 스키마 필드명은 dtc다.
        pl.col("serial_number").first(),
        pl.col("dtc_code").first().alias("dtc"),
        # city from common table
        pl.col("city").first(),
        # invoice filename from PDF invoice (via common table)
        pl.col("invoice_filename").first(),
    )

    # ── 3. VOC from Job Documentation ──
    # Common Table에서는 같은 텍스트를 tech_comment로 부른다(고객 진술이 아니라
    # 딜러의 고장 위치/증상 기록이기 때문). 여기서는 WarrantyClaim 스키마 필드명이
    # voc라서 기존 이름을 유지한다. 실제 VOC가 확보되면 함께 정리한다.
    _voc_cols = [
        "vin",
        "claimNo",
        "customerStatementId",
        "warrantyFlag",
        "cau_location_fes5Id",
        "cau_location_locationTextBezeichnung",
        "cau_symptom_schadensArtId",
        "cau_symptom_symptomTextBezeichnung",
    ]
    doc = (
        pl.concat(
            [
                doc_j1.polars().select(_voc_cols),
                doc_12v.polars().select(_voc_cols),
            ],
            how="vertical_relaxed",
        )
        .filter(pl.col("warrantyFlag").is_in(["RELEVANT_CREDITED", "RELEVANT"]))
        .unique(subset=["vin", "claimNo", "customerStatementId"])
    )

    doc = doc.with_columns(
        (
            pl.lit("Location: ")
            + pl.col("cau_location_fes5Id").fill_null("")
            + pl.lit(" ")
            + pl.col("cau_location_locationTextBezeichnung").fill_null("")
            + pl.lit(" \nSymptom: ")
            + pl.col("cau_symptom_schadensArtId").fill_null("")
            + pl.lit(" ")
            + pl.col("cau_symptom_symptomTextBezeichnung").fill_null("")
        )
        .str.strip_chars()
        .alias("_voc_entry"),
    )

    voc_agg = (
        doc.group_by(["vin", "claimNo"])
        .agg(
            pl.col("_voc_entry").unique().alias("_voc_list"),
        )
        .with_columns(
            pl.col("_voc_list").list.join(",\n").alias("voc"),
        )
        .select("vin", "claimNo", "voc")
    )

    agg = agg.join(voc_agg, on=["vin", "claimNo"], how="left")

    # ── 3b. invoice_id 보완 ──
    # 기본값은 Common Table의 transaction_number(PPN 청구서 번호)다. 청구서 PDF가 아직
    # 들어오지 않아 transaction_number가 없는 claim은 debit note 번호로 대신 채운다.
    # (비워 두면 Invoice 객체와 Claim-Invoice 링크에서 통째로 빠진다.)
    agg = agg.with_columns(
        pl.coalesce(pl.col("invoice_id"), pl.col("debit_note_number")).alias("invoice_id"),
    )

    # ── 4. Compute derived columns ──
    agg = agg.with_columns(
        pl.col("repairStartDate").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
        pl.col("occurrence_date").str.to_date("%Y-%m-%d", strict=False).cast(pl.Date).alias("occurrence_date"),
        pl.col("received_date").str.to_date("%Y-%m-%d", strict=False).cast(pl.Date).alias("received_date"),
    )

    # USD conversions
    for base in ["labor_cost", "part_cost", "extra_cost", "total_cost"]:
        agg = agg.with_columns(
            (pl.col(base) * pl.col("exchange_rate_to_usd")).fill_nan(None).alias(f"{base}_usd"),
        )
    for base in ["labor_cost_tf", "part_cost_tf", "extra_cost_tf", "total_cost_tf"]:
        agg = agg.with_columns(
            (pl.col(base) * pl.col("exchange_rate_to_usd")).fill_nan(None).alias(f"{base.replace('_tf', '_usd_tf')}"),
        )

    # PK — 규칙은 _pk 모듈이 소유한다. vin이 null이면 null이 그대로 전파된다.
    agg = agg.with_columns(
        pl.col("claimNo").alias("claim_id"),
        pag_claim_pk_expr().alias("claim_pk"),
        pag_repair_event_pk_expr().alias("repair_event_pk"),
        pl.lit(None).cast(pl.Utf8).alias("state"),
    )

    # ── 5. Rounding ──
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

    # Strip null elements from array columns (Ontology indexing rejects them)
    agg = agg.with_columns(
        pl.col("serial_number").list.eval(pl.element().drop_nulls()),
        pl.col("dtc").list.eval(pl.element().drop_nulls()),
    )

    # ── 6. Final select ──
    result = agg.select(
        "claim_pk",
        "claim_id",
        "vin",
        pl.lit(Customer.PAG).alias("customer_id"),
        pl.lit("General").alias("claim_category"),
        "repair_event_pk",
        pl.col("mileage").cast(pl.Int64),
        "mileage_type",
        "repair_date",
        "occurrence_date",
        "received_date",
        "country_name",
        "country_ISO_alpha2",
        "market",
        "invoice_id",
        "invoice_date",
        "project",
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
        "serial_number",
        "dtc",
        # voc_code: PAG 원본에 VOC 코드 없음 → null (voc는 Job Doc 텍스트)
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        "voc",
        "city",
        "state",
        # 정비소: Common Table의 dealId를 그대로 쓴다. PAG Repair Shop 테이블도 같은
        # 값으로 repair_shop_pk를 만들므로 정규화를 끼우면 FK가 어긋난다.
        pl.col("dealId").alias(WarrantyClaim.repair_shop_id),
        pag_repair_shop_pk_expr().alias(WarrantyClaim.repair_shop_pk),
        "invoice_filename",
    ).sort("claim_pk")

    output.write_table(result)
