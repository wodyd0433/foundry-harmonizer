import polars as pl

COUNTRY_MAP = {"USA": "UNITED STATES", "undefined": None, "null": None, "": None}


def generate_claim_pk(customer_id_col: str, vin_col: str, claim_col: str) -> pl.Expr:
    return pl.col(customer_id_col) + pl.lit("-") + pl.col(vin_col) + pl.lit("-") + pl.col(claim_col)
