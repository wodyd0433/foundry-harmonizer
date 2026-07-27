import polars as pl
from transforms.api import Check
from transforms import expectations as E


# Sourced from the iso_alpha2 column of Country Code (NEW):
# ri.foundry.main.dataset.d7b99c8b-1d48-4cf3-a49b-19d30d7a4bf0
VALID_ISO_ALPHA2 = (
    "AD", "AE", "AF", "AG", "AI", "AL", "AM", "AN", "AO", "AQ",
    "AR", "AS", "AT", "AU", "AW", "AX", "AZ", "BA", "BB", "BD",
    "BE", "BF", "BG", "BH", "BI", "BJ", "BL", "BM", "BN", "BO",
    "BQ", "BR", "BS", "BT", "BV", "BW", "BY", "BZ", "CA", "CC",
    "CD", "CF", "CG", "CH", "CI", "CK", "CL", "CM", "CN", "CO",
    "CR", "CS", "CU", "CV", "CW", "CX", "CY", "CZ", "DE", "DJ",
    "DK", "DM", "DO", "DZ", "EC", "EE", "EG", "EH", "ER", "ES",
    "ET", "EU", "FI", "FJ", "FK", "FM", "FO", "FR", "GA", "GB",
    "GD", "GE", "GF", "GG", "GH", "GI", "GL", "GM", "GN", "GP",
    "GQ", "GR", "GS", "GT", "GU", "GW", "GY", "HK", "HM", "HN",
    "HR", "HT", "HU", "ID", "IE", "IL", "IM", "IN", "IO", "IQ",
    "IR", "IS", "IT", "JE", "JM", "JO", "JP", "KE", "KG", "KH",
    "KI", "KM", "KN", "KP", "KR", "KW", "KY", "KZ", "LA", "LB",
    "LC", "LI", "LK", "LR", "LS", "LT", "LU", "LV", "LY", "MA",
    "MC", "MD", "ME", "MF", "MG", "MH", "MK", "ML", "MM", "MN",
    "MO", "MP", "MQ", "MR", "MS", "MT", "MU", "MV", "MW", "MX",
    "MY", "MZ", "NA", "NC", "NE", "NF", "NG", "NI", "NL", "NO",
    "NP", "NR", "NU", "NZ", "OM", "PA", "PE", "PF", "PG", "PH",
    "PK", "PL", "PM", "PN", "PR", "PS", "PT", "PW", "PY", "QA",
    "RE", "RO", "RS", "RU", "RW", "SA", "SB", "SC", "SD", "SE",
    "SG", "SH", "SI", "SJ", "SK", "SL", "SM", "SN", "SO", "SR",
    "SS", "ST", "SV", "SX", "SY", "SZ", "TC", "TD", "TF", "TG",
    "TH", "TJ", "TK", "TL", "TM", "TN", "TO", "TR", "TT", "TV",
    "TW", "TZ", "UA", "UG", "UM", "US", "UY", "UZ", "VA", "VC",
    "VE", "VG", "VI", "VN", "VU", "WF", "WS", "XK", "YE", "YT",
    "ZA", "ZM", "ZW",
)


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
            "voc": pl.Utf8,
            "city": pl.Utf8,
            "state": pl.Utf8,
            "invoice_filename": pl.Utf8,
        }
    )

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
        voc,
        city,
        state,
        invoice_filename,
    ) = SCHEMA.names()

    @staticmethod
    def checks(prefix: str = "", output: bool = False) -> list[Check]:
        """Return data quality checks for Warranty Claim datasets.

        Args:
            prefix: Label prefix for check names (e.g. customer ID).
            output: If True, include strict value-level checks that should
                    only be enforced after sanitization (i.e. on the merge output).
        """
        label = f"{prefix} - " if prefix else ""
        base = [
            Check(E.primary_key(WarrantyClaim.claim_pk), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().contains(WarrantyClaim.SCHEMA), f"{label}Schema", on_error="FAIL"),
            Check(
                E.any(
                    E.col(WarrantyClaim.country_ISO_alpha2).is_null(),
                    E.col(WarrantyClaim.country_ISO_alpha2).is_in(*VALID_ISO_ALPHA2),
                ),
                f"{label}Country ISO alpha2 must be null or valid",
                on_error="WARN",
            ),
        ]
        if output:
            base.append(
                Check(
                    E.all(
                        E.col(WarrantyClaim.mileage_type).non_null(),
                        E.col(WarrantyClaim.mileage_type).is_in("kilometer", "mile"),
                    ),
                    f"{label}Mileage type must be 'kilometer' or 'mile'",
                    on_error="FAIL",
                )
            )
        return base
