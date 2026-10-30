"""Warranty Claim 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label, nullable_is_in, required_is_in
from myproject.schemas.enums import ISO_ALPHA2_CODES, MILEAGE_TYPES


class WarrantyClaim:
    SCHEMA = pl.Schema(
        {
            "claim_pk": pl.Utf8,
            "claim_id": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "claim_category": pl.Utf8,
            "repair_event_pk": pl.Utf8,
            "mileage": pl.Int64,
            "mileage_type": pl.Utf8,
            "repair_date": pl.Date,
            "occurrence_date": pl.Date,
            "received_date": pl.Date,
            "country_name": pl.Utf8,
            "country_ISO_alpha2": pl.Utf8,
            "market": pl.Utf8,
            "invoice_id": pl.Utf8,
            "invoice_date": pl.Date,
            "project": pl.Utf8,
            "labor_cost": pl.Float64,
            "part_cost": pl.Float64,
            "extra_cost": pl.Float64,
            "total_cost": pl.Float64,
            "currency_code": pl.Utf8,
            "exchange_rate_to_usd": pl.Float64,
            "labor_cost_usd": pl.Float64,
            "part_cost_usd": pl.Float64,
            "extra_cost_usd": pl.Float64,
            "total_cost_usd": pl.Float64,
            # technical_factor: claim 단위 TF(0~1 비율). 고객사 TF가 claim 내 단일값이면
            # 그 값, 라인별로 혼재하면 실효 TF(= TF 적용 비용 / 원 비용). TF 미산정 claim은 null.
            "technical_factor": pl.Float64,
            "labor_cost_tf": pl.Float64,
            "part_cost_tf": pl.Float64,
            "extra_cost_tf": pl.Float64,
            "total_cost_tf": pl.Float64,
            "labor_cost_usd_tf": pl.Float64,
            "part_cost_usd_tf": pl.Float64,
            "extra_cost_usd_tf": pl.Float64,
            "total_cost_usd_tf": pl.Float64,
            "serial_number": pl.List(pl.Utf8),
            "dtc": pl.List(pl.Utf8),
            # voc_code: 고객사 원본 VOC 코드 (설명 텍스트는 voc). 미제공 고객사는 null.
            "voc_code": pl.Utf8,
            "voc": pl.Utf8,
            "city": pl.Utf8,
            "state": pl.Utf8,
            # repair_shop_id: 고객사가 발급한 정비소(딜러) 코드 원본. 고객사 간 코드
            # 체계가 독립적이라 이 값만으로는 전역 유일하지 않다.
            "repair_shop_id": pl.Utf8,
            # repair_shop_pk: Repair Shop 객체를 가리키는 FK("{customer_id}-{repair_shop_id}").
            # 정비소 정보를 제공하지 않는 고객사의 claim은 두 컬럼 모두 null이다.
            "repair_shop_pk": pl.Utf8,
            "invoice_filename": pl.Utf8,
        }
    )

    PRIMARY_KEY = "claim_pk"

    (
        claim_pk,
        claim_id,
        vin,
        customer_id,
        claim_category,
        repair_event_pk,
        mileage,
        mileage_type,
        repair_date,
        occurrence_date,
        received_date,
        country_name,
        country_ISO_alpha2,
        market,
        invoice_id,
        invoice_date,
        project,
        labor_cost,
        part_cost,
        extra_cost,
        total_cost,
        currency_code,
        exchange_rate_to_usd,
        labor_cost_usd,
        part_cost_usd,
        extra_cost_usd,
        total_cost_usd,
        technical_factor,
        labor_cost_tf,
        part_cost_tf,
        extra_cost_tf,
        total_cost_tf,
        labor_cost_usd_tf,
        part_cost_usd_tf,
        extra_cost_usd_tf,
        total_cost_usd_tf,
        serial_number,
        dtc,
        voc_code,
        voc,
        city,
        state,
        repair_shop_id,
        repair_shop_pk,
        invoice_filename,
    ) = SCHEMA.names()

    @classmethod
    def checks(
        cls,
        prefix: str = "",
        *,
        enforce_canonical_values: bool = False,
        schema: pl.Schema | None = None,
    ) -> list[Check]:
        """Warranty Claim 데이터셋의 데이터 품질 검증을 반환한다.

        Args:
            prefix: 검증 이름에 추가할 접두사.
            enforce_canonical_values: 정규화 이후에만 적용할 strict 값 검증을 추가할지 여부.
        """
        label = check_label(prefix)
        expected_schema = cls.SCHEMA if schema is None else schema
        checks = [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().contains(expected_schema), f"{label}Schema", on_error="FAIL"),
            Check(
                nullable_is_in(cls.country_ISO_alpha2, ISO_ALPHA2_CODES),
                f"{label}Country ISO alpha2 must be null or valid",
                on_error="WARN",
            ),
        ]
        if enforce_canonical_values:
            checks.append(
                Check(
                    required_is_in(cls.mileage_type, MILEAGE_TYPES),
                    f"{label}Mileage type must be 'kilometer' or 'mile'",
                    on_error="FAIL",
                )
            )
        return checks
