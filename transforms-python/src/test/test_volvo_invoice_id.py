import polars as pl

from myproject.datasets.volvo._invoice_id import volvo_invoice_id_expr


def test_fallback_invoice_id_excludes_invoice_seg_and_preserves_document_number():
    input_df = pl.DataFrame(
        {
            "supplier_code": ["30676", "27556", "30676", "30676", "30676", "30676"],
            "invoice_seg": ["Chengdu", "Common", "Common", "Common", "Luqiao", "Luqiao"],
            "period": ["2507", "2607", "2605", "2605", "2605", "2605"],
            "source": ["PHEV", "EV", "PHEV", "EV", "PHEV", "EV"],
            "document_number": [None, None, None, None, None, "INV-2026-001"],
        }
    )

    actual = input_df.select(volvo_invoice_id_expr().alias("invoice_id"))["invoice_id"].to_list()

    assert actual == [
        "WA-2507-PHEV",
        "OC-2607-EV",
        "WA-2605-PHEV",
        "WA-2605-EV",
        "WA-2605-PHEV",
        "INV-2026-001",
    ]
    assert actual[2] != actual[3]
    assert actual[2] == actual[4]
