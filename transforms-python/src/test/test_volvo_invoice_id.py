"""Volvo Warranty Claim invoice passthrough 회귀 테스트."""
from datetime import date
import unittest

import polars as pl

from myproject.datasets.volvo import _invoice_id as invoice_fields


class VolvoInvoicePassthroughTest(unittest.TestCase):
    def test_invoice_id_preserves_document_number_without_fallback(self):
        input_df = pl.DataFrame({
            "document_number": [None, "", "INV-2026-001"],
            "supplier_code": ["30676", "27556", "30676"],
            "period": ["2507", "2607", "2605"],
            "source": ["PHEV", "EV", "PHEV"],
        })

        actual = input_df.select(
            invoice_fields.volvo_invoice_id_expr().alias("invoice_id")
        )["invoice_id"].to_list()

        self.assertEqual(actual, [None, "", "INV-2026-001"])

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
