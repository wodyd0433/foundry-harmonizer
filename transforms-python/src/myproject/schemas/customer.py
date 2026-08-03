"""Customer 데이터셋의 스키마 계약."""

import polars as pl


class Customer:
    SCHEMA = pl.Schema(
        {
            "customer_id": pl.Utf8,
            "customer_name": pl.Utf8,
        }
    )

    customer_id, customer_name = SCHEMA.names()

    # Customer ID constants — must match the reference table
    FCA = "FCA"
    PAG = "PAG"
    FORD = "FORD"
    GM = "GM"
    RSA = "RSA"
    HYUNDAI = "HYUNDAI"
    VOLVO = "VOLVO"
    PSA = "PSA"
    VW = "VW"
    AUDI = "VW_AUDI"
    BMW = "BMW"
    JLR = "JLR"
    HKMC = "HKMC"
