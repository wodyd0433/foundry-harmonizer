"""Regression tests for FCA RU/DT/WS invoice-aware Claim identity."""
from datetime import date
import unittest

import polars as pl

from myproject.datasets.fca import (
    create_invoice_table,
    create_warranty_table,
    detailed_lop_expense_add_pk,
    detailed_part_expense_add_pk,
    utils,
)


class FcaInvoiceAwareClaimPkTest(unittest.TestCase):
    def test_resolved_invoice_id_prefers_debit_and_falls_back_for_null_or_blank(self):
        resolver = getattr(utils, "resolve_invoice_id", None)
        self.assertTrue(callable(resolver), "resolve_invoice_id must be defined")

        source = pl.DataFrame({
            "debit": [" 12345 ", None, "   "],
            "path": ["IGNORED_202601.xlsx", "FILE-A_202602.xlsx", "FILE-B_202603.xlsx"],
        })
        actual = source.select(resolver("debit", "path").alias("resolved_invoice_id"))["resolved_invoice_id"].to_list()
        self.assertEqual(actual, ["12345", "FILE-A", "FILE-B"])

    def test_claim_pk_changes_with_canonical_invoice_identity(self):
        canonical_key = getattr(utils, "generate_canonical_invoice_key", None)
        generate_claim_pk = getattr(utils, "generate_invoice_aware_claim_pk", None)
        self.assertTrue(callable(canonical_key), "generate_canonical_invoice_key must be defined")
        self.assertTrue(callable(generate_claim_pk), "generate_invoice_aware_claim_pk must be defined")

        source = pl.DataFrame({
            "customer_id": ["FCA", "FCA"],
            "vin": ["VIN-1", "VIN-1"],
            "claim_id": ["CLAIM-1", "CLAIM-1"],
            "project": ["RU", "RU"],
            "invoice_id": ["INV-A", "INV-B"],
            "invoice_date": [date(2026, 1, 1), date(2026, 2, 1)],
        }).with_columns(canonical_key("project", "invoice_id", "invoice_date").alias("canonical_invoice_key"))
        actual = source.select(generate_claim_pk("customer_id", "vin", "claim_id", "canonical_invoice_key").alias("claim_pk"))["claim_pk"].to_list()
        self.assertEqual(actual, [
            "FCA-VIN-1-CLAIM-1-RU-INV-A-2026-01-01",
            "FCA-VIN-1-CLAIM-1-RU-INV-B-2026-02-01",
        ])

    def test_key_generation_is_independent_of_input_order(self):
        canonical_key = getattr(utils, "generate_canonical_invoice_key", None)
        generate_claim_pk = getattr(utils, "generate_invoice_aware_claim_pk", None)
        self.assertTrue(callable(canonical_key), "generate_canonical_invoice_key must be defined")
        self.assertTrue(callable(generate_claim_pk), "generate_invoice_aware_claim_pk must be defined")
        source = pl.DataFrame({
            "customer_id": ["FCA", "FCA"],
            "vin": ["VIN-1", "VIN-1"],
            "claim_id": ["CLAIM-1", "CLAIM-1"],
            "project": ["RU", "RU"],
            "invoice_id": ["INV-A", "INV-B"],
            "invoice_date": [date(2026, 1, 1), date(2026, 2, 1)],
        })

        def keys(df):
            return (df.with_columns(canonical_key("project", "invoice_id", "invoice_date").alias("canonical_invoice_key"))
                    .select(generate_claim_pk("customer_id", "vin", "claim_id", "canonical_invoice_key").alias("claim_pk"))["claim_pk"].to_list())

        self.assertEqual(keys(source), list(reversed(keys(source.reverse()))))


    def test_item_identity_partitions_duplicate_codes_by_invoice_occurrence(self):
        add_identity = getattr(utils, "add_invoice_aware_claim_identity", None)
        self.assertTrue(callable(add_identity), "add_invoice_aware_claim_identity must be defined")

        source = pl.DataFrame({
            "vin": ["VIN-1", "VIN-1", "VIN-1"],
            "claim_id": ["CLAIM-1", "CLAIM-1", "CLAIM-1"],
            "project": ["RU", "RU", "RU"],
            "debit": ["INV-A", "INV-A", "INV-B"],
            "path": ["A_202601.xlsx", "A_202601.xlsx", "B_202602.xlsx"],
            "invoice_date": [date(2026, 1, 1), date(2026, 1, 1), date(2026, 2, 1)],
            "item_code": ["LOP-1", "LOP-1", "LOP-1"],
        })
        actual = add_identity(
            source,
            customer_id="FCA",
            customer_id_col="customer_id",
            vin_col="vin",
            claim_col="claim_id",
            debit_col="debit",
            filename_col="path",
            project_col="project",
            invoice_date_col="invoice_date",
            claim_pk_col="claim_pk",
        ).with_columns(
            pl.cum_count("item_code").over("claim_pk", "item_code").alias("item_index")
        ).with_columns(
            pl.concat_str(["claim_pk", "item_code", "item_index"], separator="-").alias("item_pk")
        )

        claim_pks = actual["claim_pk"].to_list()
        self.assertEqual(claim_pks[0], claim_pks[1])
        self.assertNotEqual(claim_pks[0], claim_pks[2])
        self.assertEqual(actual["item_pk"].n_unique(), 3)


    def test_warranty_invoice_associations_collapse_same_invoice_and_preserve_different_invoices(self):
        builder = getattr(create_warranty_table, "_build_invoice_associations", None)
        self.assertTrue(callable(builder), "_build_invoice_associations must be defined")

        source = pl.DataFrame({
            "Vin#": ["VIN-1", "VIN-1", "VIN-1"],
            "Claim#": ["CLAIM-1", "CLAIM-1", "CLAIM-1"],
            "Debit_#": ["INV-A", "INV-A", "INV-B"],
            "invoice_date": [date(2026, 1, 1), date(2026, 1, 1), date(2026, 2, 1)],
            "project": ["RU", "RU", "RU"],
            "path": ["A_202601.xlsx", "A_202601.xlsx", "B_202602.xlsx"],
        })
        actual = builder(source).sort("invoice_id")

        self.assertEqual(actual.height, 2)
        self.assertEqual(actual["invoice_id"].to_list(), ["INV-A", "INV-B"])
        self.assertEqual(actual["claim_pk"].n_unique(), 2)


    def test_invoice_claim_links_remove_only_exact_duplicates(self):
        builder = getattr(create_invoice_table, "_build_invoice_claim_links", None)
        self.assertTrue(callable(builder), "_build_invoice_claim_links must be defined")

        source = pl.DataFrame({
            "invoice_pk": ["INV-A", "INV-A", "INV-A"],
            "claim_pk": ["CLAIM-1", "CLAIM-1", "CLAIM-2"],
            "repair_event_pk": ["RE-1", "RE-1", "RE-1"],
        })
        actual = builder(source).sort("claim_pk")

        self.assertEqual(actual.height, 2)
        self.assertEqual(actual["claim_pk"].to_list(), ["CLAIM-1", "CLAIM-2"])


    def test_lop_add_pk_uses_invoice_aware_claim_identity(self):
        source = pl.DataFrame({
            "Vin#": ["VIN-1", "VIN-1"],
            "Claim#": ["CLAIM-1", "CLAIM-1"],
            "project": ["OLD", "OLD"],
            "Debit_#": ["INV-A", "INV-B"],
            "path": ["A_202601.xlsx", "B_202602.xlsx"],
            "invoice_date": [date(2026, 1, 1), date(2026, 2, 1)],
            "case_number": ["CASE-A", "CASE-B"],
            "LOP": ["LOP-1", "LOP-1"],
            "LOP__Hours_": [1.0, 1.0],
            "Claim_Paid_Date/Chargeback_Date": [date(2026, 1, 2), date(2026, 2, 2)],
            "Total_Adj_LOP_Expense__$_": [100.0, 200.0],
            "Claim_Labor_Expense__$_": [100.0, 200.0],
            "Supplier_Resp_ID": [1, 1],
        })
        project_lookup = pl.DataFrame({
            "case_number": ["CASE-A", "CASE-B"],
            "_authoritative_project": ["RU", "DT"],
        })

        actual = detailed_lop_expense_add_pk._add_item_pks(source, project_lookup)

        self.assertEqual(actual["project"].to_list(), ["RU", "DT"])
        self.assertEqual(actual["claim_labor_item_pk"].to_list(), [
            "FCA-VIN-1-CLAIM-1-RU-INV-A-2026-01-01-LOP-1-1",
            "FCA-VIN-1-CLAIM-1-DT-INV-B-2026-02-01-LOP-1-1",
        ])
        self.assertEqual(actual["claim_extra_item_pk"].to_list(), [None, None])

    def test_part_add_pk_uses_invoice_aware_claim_identity(self):
        source = pl.DataFrame({
            "Vin#": ["VIN-1", "VIN-1"],
            "Claim#": ["CLAIM-1", "CLAIM-1"],
            "project": ["OLD", "OLD"],
            "Debit#": ["INV-A", "INV-B"],
            "path": ["A_202601.xlsx", "B_202602.xlsx"],
            "invoice_date": [date(2026, 1, 1), date(2026, 2, 1)],
            "case_number": ["CASE-A", "CASE-B"],
            "Failed_Part_#": ["PART-1", "PART-1"],
            "Other_Part_#": [None, None],
            "Claim_Paid_Date/Chargeback_Date": [date(2026, 1, 2), date(2026, 2, 2)],
            "Part_Quantity": [1, 1],
            "Total_Adj_Part_Expense_$_": [100.0, 200.0],
            "Supplier_Resp_ID": [1, 1],
        })
        project_lookup = pl.DataFrame({
            "case_number": ["CASE-A", "CASE-B"],
            "_authoritative_project": ["RU", "DT"],
        })

        actual = detailed_part_expense_add_pk._add_item_pk(source, project_lookup)

        self.assertEqual(actual["project"].to_list(), ["RU", "DT"])
        self.assertEqual(actual["claim_part_item_pk"].to_list(), [
            "FCA-VIN-1-CLAIM-1-RU-INV-A-2026-01-01-PART-1-1",
            "FCA-VIN-1-CLAIM-1-DT-INV-B-2026-02-01-PART-1-1",
        ])

    def test_legacy_three_component_claim_pk_contract_remains_available(self):
        source = pl.DataFrame({
            "customer_id": ["HKMC"],
            "vin": ["VIN-1"],
            "claim_id": ["CLAIM-1"],
        })
        try:
            expression = utils.generate_claim_pk("customer_id", "vin", "claim_id")
        except TypeError as error:
            self.fail(f"legacy generate_claim_pk signature must remain compatible: {error}")

        actual = source.select(expression.alias("claim_pk"))["claim_pk"].item()
        self.assertEqual(actual, "HKMC-VIN-1-CLAIM-1")


    def test_item_sequence_is_stable_when_input_order_changes(self):
        indexer = getattr(utils, "add_deterministic_group_index", None)
        self.assertTrue(callable(indexer), "add_deterministic_group_index must be defined")

        source = pl.DataFrame({
            "claim_pk": ["CLAIM-1", "CLAIM-1", "CLAIM-1"],
            "item_code": ["ITEM-1", "ITEM-1", "ITEM-1"],
            "stable_value": ["B", "A", "C"],
            "amount": [2.0, 1.0, 3.0],
        })

        def indexed(df):
            return (
                indexer(
                    df,
                    value_col="item_code",
                    group_cols=["claim_pk", "item_code"],
                    order_cols=["stable_value", "amount"],
                    index_col="item_index",
                )
                .with_columns(
                    pl.concat_str(["claim_pk", "item_code", "item_index"], separator="-").alias("item_pk")
                )
                .sort("stable_value")
                .select("stable_value", "item_pk")
                .to_dicts()
            )

        self.assertEqual(indexed(source), indexed(source.reverse()))


if __name__ == "__main__":
    unittest.main()
