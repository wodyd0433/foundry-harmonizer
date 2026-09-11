import polars as pl
from polars.testing import assert_frame_equal

from myproject.datasets.merge.merge_invoice_validation_aggregate import (
    _append_vw_fa_supplement,
)
from myproject.schemas.invoice import InvoiceValidationAggregate

_COUNT_COLUMNS = [
    "repair_event_count",
    "critical_warning_repair_event_count",
    "info_pass_repair_event_count",
    "repair_events_critical_count",
    "total_critical_flag_count",
    "repair_events_warning_count",
    "total_warning_flag_count",
    "claim_count_critical",
    "claim_count_warning",
    "claim_count_info",
    "claim_count_pass",
]


def _main_result() -> pl.DataFrame:
    row = {
        "invoice_pk": "NON-FA-KEEP",
        "repair_event_count": 3,
        "critical_warning_repair_event_count": 1,
        "info_pass_repair_event_count": 2,
        "contestable_cost_critical": 7.5,
        "repair_events_critical_count": 1,
        "total_critical_flag_count": 1,
        "triggered_critical_rules": ["existing-critical-rule"],
        "contestable_cost_warning": 2.5,
        "repair_events_warning_count": 1,
        "total_warning_flag_count": 1,
        "triggered_warning_rules": ["existing-warning-rule"],
        "warning_rule_distribution": '{"existing-warning-rule": {}}',
        "critical_rule_distribution": '{"existing-critical-rule": {}}',
        "total_contestable_cost": 10.0,
        "contestable_cost_ratio": 0.1,
        "contestable_cost_ratio_critical": 0.075,
        "claim_count_critical": 1,
        "claim_count_warning": 1,
        "claim_count_info": 0,
        "claim_count_pass": 1,
        "claim_total_cost_tf_critical": 50.0,
        "claim_total_cost_tf_warning": 25.0,
        "claim_total_cost_tf_info": 0.0,
        "claim_total_cost_tf_pass": 25.0,
        "claim_contestable_cost_critical": 7.5,
        "claim_contestable_cost_warning": 2.5,
        "claim_contestable_cost_info": 0.0,
        "claim_contestable_cost_pass": 0.0,
        "claim_contestable_ratio_critical": 0.15,
        "claim_contestable_ratio_warning": 0.1,
        "claim_contestable_ratio_total": 0.1,
    }
    existing_invoice_pks = [
        "VW-SPECIFIC-KEEP",
        "VW-GENERAL-KEEP",
        "AUDI-FG-KEEP",
        "NON-VW-KEEP",
    ]
    rows = [{**row, "invoice_pk": invoice_pk} for invoice_pk in existing_invoice_pks]
    return (
        pl.DataFrame(rows)
        .with_columns([pl.col(name).cast(pl.Int32) for name in _COUNT_COLUMNS])
        .select(InvoiceValidationAggregate.COLUMNS)
    )


def _supplement_inputs() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    vw_fa_invoices = pl.DataFrame(
        {
            "invoice_pk": ["VW-FA-A", "VW-FA-B", "VW-SPECIFIC-KEEP"],
            # Nullable invoice_id is intentionally present but never used as identity.
            "invoice_id": [None, "FUTURE-FILE-B", None],
            "total_cost": [100.0, 40.0, 999.0],
        }
    )
    vw_fa_links = pl.DataFrame(
        {
            "invoice_pk": [
                "VW-FA-A",
                "VW-FA-A",
                "VW-FA-A",  # duplicate claim/link must not multiply counts or TF cost
                "VW-FA-B",
                "VW-FA-B",
                "LINK-ONLY-OUT-OF-SCOPE",
            ],
            "claim_pk": ["A-C1", "A-C2", "A-C2", "B-C1", "B-C2", "X-C1"],
            "repair_event_pk": ["A-RE1", "A-RE2", "A-RE2", "B-RE1", "B-RE1", "X-RE1"],
        }
    )
    warranty_claims = pl.DataFrame(
        {
            "claim_pk": ["A-C1", "A-C2", "B-C1", "B-C2", "X-C1"],
            "total_cost_tf": [10.0, 20.0, 15.0, 5.0, 999.0],
        }
    )
    return vw_fa_invoices, vw_fa_links, warranty_claims


def test_vw_fa_supplement_is_scoped_by_dedicated_invoice_and_link_keys():
    main = _main_result()
    vw_fa_invoices, vw_fa_links, warranty_claims = _supplement_inputs()

    actual = _append_vw_fa_supplement(
        main,
        vw_fa_invoices,
        vw_fa_links,
        warranty_claims,
    )

    assert set(actual["invoice_pk"].to_list()) == {
        "VW-SPECIFIC-KEEP",
        "VW-GENERAL-KEEP",
        "AUDI-FG-KEEP",
        "NON-VW-KEEP",
        "VW-FA-A",
        "VW-FA-B",
    }
    assert "LINK-ONLY-OUT-OF-SCOPE" not in actual["invoice_pk"].to_list()

    supplement = actual.filter(pl.col("invoice_pk").str.starts_with("VW-FA")).sort(
        "invoice_pk"
    )
    assert supplement["repair_event_count"].to_list() == [2, 1]
    assert supplement["info_pass_repair_event_count"].to_list() == [2, 1]
    assert supplement["claim_count_pass"].to_list() == [2, 2]
    assert supplement["claim_total_cost_tf_pass"].to_list() == [30.0, 20.0]

    for name in [
        "critical_warning_repair_event_count",
        "repair_events_critical_count",
        "total_critical_flag_count",
        "repair_events_warning_count",
        "total_warning_flag_count",
        "claim_count_critical",
        "claim_count_warning",
        "claim_count_info",
    ]:
        assert supplement[name].to_list() == [0, 0]

    for name in [
        "contestable_cost_critical",
        "contestable_cost_warning",
        "total_contestable_cost",
        "claim_contestable_cost_critical",
        "claim_contestable_cost_warning",
        "claim_contestable_cost_info",
        "claim_contestable_cost_pass",
    ]:
        assert supplement[name].to_list() == [0.0, 0.0]


def test_non_fa_rows_are_full_row_identical_to_main_result():
    main = _main_result()
    vw_fa_invoices, vw_fa_links, warranty_claims = _supplement_inputs()

    actual = _append_vw_fa_supplement(
        main,
        vw_fa_invoices,
        vw_fa_links,
        warranty_claims,
    )
    pass_through = actual.filter(
        pl.col("invoice_pk").is_in(main["invoice_pk"].to_list())
    )

    assert_frame_equal(
        pass_through.sort("invoice_pk"),
        main.sort("invoice_pk"),
        check_row_order=True,
        check_column_order=True,
    )
