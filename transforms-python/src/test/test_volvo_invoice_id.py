import polars as pl

from myproject.datasets.volvo._invoice_id import volvo_invoice_id_expr


def test_fallback_invoice_id_includes_source_and_preserves_document_number():
    input_df = pl.DataFrame(
        {
            "supplier_code": ["30676", "27556", "30676", "30676", "30676"],
            "invoice_seg": ["Chengdu", "Common", "Common", "Common", "Luqiao"],
            "period": ["2507", "2607", "2605", "2605", "2605"],
            "source": ["PHEV", "EV", "PHEV", "EV", "EV"],
            "document_number": [None, None, None, None, "INV-2026-001"],
        }
    )

    actual = input_df.select(volvo_invoice_id_expr().alias("invoice_id"))["invoice_id"].to_list()

    assert actual == [
        "WA-Chengdu-2507-PHEV",
        "OC-Common-2607-EV",
        "WA-Common-2605-PHEV",
        "WA-Common-2605-EV",
        "INV-2026-001",
    ]
    assert actual[2] != actual[3]
