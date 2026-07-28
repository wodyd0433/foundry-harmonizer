"""Volvo invoice identifier expressions shared by harmonization transforms."""

import polars as pl


SUPPLIER_CODE_TO_SITE = {
    "27556": "OC",
    "30676": "WA",
}


def volvo_invoice_id_expr(
    document_number_col: str = "document_number",
    supplier_code_col: str = "supplier_code",
    invoice_seg_col: str = "invoice_seg",
    period_col: str = "period",
    source_col: str = "source",
) -> pl.Expr:
    """Return the customer document number or a source-qualified fallback ID."""
    return (
        pl.when(pl.col(document_number_col).is_not_null())
        .then(pl.col(document_number_col))
        .otherwise(
            pl.concat_str(
                [
                    pl.col(supplier_code_col).replace(SUPPLIER_CODE_TO_SITE),
                    pl.lit("-"),
                    pl.col(invoice_seg_col),
                    pl.lit("-"),
                    pl.col(period_col),
                    pl.lit("-"),
                    pl.col(source_col),
                ]
            )
        )
    )
