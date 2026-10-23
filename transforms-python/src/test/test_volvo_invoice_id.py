"""Volvo Warranty Claim invoice_id / invoice_pk 회귀 테스트."""
from datetime import date
import unittest

import polars as pl

from myproject.datasets.volvo import _pk as invoice_fields


class VolvoInvoicePassthroughTest(unittest.TestCase):
    def test_invoice_id_prefixes_supplier_site_only_when_pdf_exists(self):
        input_df = pl.DataFrame({
            "document_number": ["58501865", "522602625", "WA-2412-PHEV", None],
            "supplier_site": ["WA", "OC", "WA", "OC"],
            "media_item_rid_invoice": ["ri.mio.item.a", "ri.mio.item.b", None, None],
        })

        actual = input_df.select(
            invoice_fields.volvo_invoice_id_expr().alias("invoice_id")
        )["invoice_id"].to_list()

        self.assertEqual(actual, ["WA-58501865", "OC-522602625", "WA-2412-PHEV", None])

    def test_invoice_pk_matches_prefixed_invoice_id_and_keeps_raw_document_number(self):
        lookup = pl.DataFrame({
            invoice_fields.PDF_DOCUMENT_NUMBER: ["58501865"],
            invoice_fields.PDF_SITE: ["WA"],
            invoice_fields.PDF_INVOICE_SEG: ["SEG"],
        }).with_columns(pl.lit("WA-58501865").alias(invoice_fields.PDF_INVOICE_ID))
        claims = pl.DataFrame({
            "invoice_id": ["WA-58501865", "WA-2412-PHEV"],
            "invoice_date": [date(2026, 1, 2), None],
        })

        actual = invoice_fields.join_volvo_pdf_invoice(
            claims, lookup, invoice_id_col="invoice_id"
        ).select(invoice_fields.volvo_invoice_pk_expr().alias("invoice_pk"))["invoice_pk"].to_list()

        self.assertEqual(actual, ["VOLVO-WA-SEG-58501865-2026-01-02", "VOLVO-WA-2412-PHEV"])

    def test_invoice_date_preserves_upstream_value_without_derivation(self):
        date_expr = getattr(invoice_fields, "volvo_invoice_date_expr", None)
        self.assertIsNotNone(date_expr, "volvo_invoice_date_expr must be defined")

        input_df = pl.DataFrame({
            "invoiceDate": [date(2026, 1, 2), None],
            "period": ["2601", "2507"],
            "document_number": ["INV-2026-001", None],
        })
        actual = input_df.select(date_expr().alias("invoice_date"))["invoice_date"].to_list()

        self.assertEqual(actual, [date(2026, 1, 2), None])


if __name__ == "__main__":
    unittest.main()
