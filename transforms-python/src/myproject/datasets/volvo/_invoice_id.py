"""Volvo Harmonized transform의 upstream invoice passthrough 표현식."""

import polars as pl


def volvo_invoice_id_expr(
    document_number_col: str = "document_number",
) -> pl.Expr:
    """Upstream document number를 변경 없이 반환한다."""
    return pl.col(document_number_col)


def volvo_invoice_date_expr(
    invoice_date_col: str = "invoiceDate",
) -> pl.Expr:
    """Upstream invoice date를 변경 없이 반환한다."""
    return pl.col(invoice_date_col)
