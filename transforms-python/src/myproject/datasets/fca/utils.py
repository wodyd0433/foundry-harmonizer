import polars as pl


def generate_claim_id(customer_id_col: str, vin_col: str, claim_col: str) -> pl.Expr:
    return pl.col(customer_id_col) + pl.lit("-") + pl.col(vin_col) + pl.lit("-") + pl.col(claim_col)
