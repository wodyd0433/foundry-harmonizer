"""Regression coverage for the DTC projection used by the FCA transform."""
import ast
from pathlib import Path
import unittest

import polars as pl

from myproject.schemas.warranty_claim import WarrantyClaim


class FcaDtcNullElementsTest(unittest.TestCase):
    def test_dtc_projection_removes_only_null_elements(self):
        # Execute the actual projection from the transform, without Foundry I/O.
        path = Path(__file__).parents[1] / "myproject/datasets/fca/create_warranty_table.py"
        tree = ast.parse(path.read_text())
        projections = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "alias"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Attribute)
            and isinstance(node.args[0].value, ast.Name)
            and node.args[0].value.id == "WarrantyClaim"
            and node.args[0].attr == "dtc"
        ]
        self.assertEqual(len(projections), 1)
        expression = eval(
            compile(ast.Expression(projections[0]), str(path), "eval"),
            {"pl": pl, "WarrantyClaim": WarrantyClaim},
        )
        source = pl.DataFrame({
            "dtc_codes": pl.Series(
                [["P0123", None, "P0456", "P0123"], [None, None], [], None, ["P0123"]],
                dtype=pl.List(pl.String),
            )
        })
        actual = source.select(expression)
        self.assertEqual(
            actual[WarrantyClaim.dtc].to_list(),
            [["P0123", "P0456", "P0123"], [], [], None, ["P0123"]],
        )
        self.assertEqual(actual.schema[WarrantyClaim.dtc], pl.List(pl.String))
