import polars as pl

from myproject.datasets.gm.create_owt_settlement_table import (
    _build_e101a_revision_settlement,
)


def _row(
    version: int,
    transaction_number: str,
    transaction_id: str,
    seq: int,
    amount: float,
    battery_bin: str,
    logistics: float = 0.0,
    crate: float = 0.0,
    pack: float = 0.0,
) -> dict:
    return {
        "invoice_id": "Ultium Cells-2025-10-27",
        "invoice_version": version,
        "transaction_number": transaction_number,
        "transaction_id": transaction_id,
        "transaction_seq": seq,
        "vin": f"VIN-{transaction_number}",
        "battery_bin": battery_bin,
        "svc_labor_operation_cd": "LAB-1",
        "prts": "PRTS-1",
        "claim_total_global_amt": amount,
        "logistics_inbound": logistics,
        "crate_costs": crate,
        "pack_cost_once_per_vin": pack,
        "source_file": f"invoice-v{version}.xlsx",
    }


def test_e101a_revision_settlement_reduced_removed_and_unchanged() -> None:
    history = pl.DataFrame(
        [
            # Single-line transaction: reduced from 110 to 80.
            _row(1, "100", "TX-100", 1, 100.0, "BIN-100", logistics=10.0),
            _row(6, "100", "TX-100", 1, 80.0, "BIN-100"),
            # Two lines share transaction_id and are matched by stable composite fields.
            _row(1, "200", "TX-200", 1, 50.0, "BIN-A"),
            _row(1, "200", "TX-200", 2, 75.0, "BIN-B"),
            _row(6, "200", "TX-200", 1, 50.0, "BIN-A"),
            # BIN-B is removed from v6.
            # A new v6-only transaction must reconcile into the final total.
            _row(6, "300", "TX-300", 1, 25.0, "BIN-300"),
        ]
    )

    result = _build_e101a_revision_settlement(history)
    by_claim = {row["claim_pk"]: row for row in result.to_dicts()}

    reduced = by_claim["GM-Ultium Cells-2025-10-27-100-General"]
    assert reduced["revision_status"] == "REDUCED"
    assert reduced["baseline_amount"] == 110.0
    assert reduced["latest_amount"] == 80.0
    assert reduced["adjustment"] == -30.0
    assert reduced["gross_reduction"] == 30.0
    assert reduced["supplier_allocation_50pct"] is None
    assert reduced["allocation_method"] == "FINAL_AMOUNT_X_TF_NO_50PCT"

    unchanged = by_claim["GM-Ultium Cells-2025-10-27-200-General"]
    assert unchanged["revision_status"] == "UNCHANGED"
    assert unchanged["match_method"] == "TRANSACTION_ID_COMPOSITE"

    removed = by_claim["GM-Ultium Cells-2025-10-27-200-2-General"]
    assert removed["revision_status"] == "REMOVED"
    assert removed["latest_amount"] == 0.0
    assert removed["gross_reduction"] == 75.0

    added = by_claim["GM-Ultium Cells-2025-10-27-300-V6-ADDED-General"]
    assert added["revision_status"] == "ADDED"
    assert added["baseline_amount"] == 0.0
    assert added["latest_amount"] == 25.0
    assert added["adjustment"] == 25.0

    assert result["baseline_amount"].sum() == 235.0
    assert result["latest_amount"].sum() == 155.0


def test_e101a_revision_settlement_uses_highest_available_version() -> None:
    history = pl.DataFrame(
        [
            _row(1, "100", "TX-100", 1, 100.0, "BIN-100"),
            _row(4, "100", "TX-100", 1, 90.0, "BIN-100"),
            _row(6, "100", "TX-100", 1, 80.0, "BIN-100"),
            _row(7, "100", "TX-100", 1, 60.0, "BIN-100"),
        ]
    )

    result = _build_e101a_revision_settlement(history)
    assert result.height == 1
    outcome = result.row(0, named=True)
    assert outcome["baseline_version"] == 1
    assert outcome["latest_version"] == 7
    assert outcome["baseline_amount"] == 100.0
    assert outcome["latest_amount"] == 60.0
    assert outcome["adjustment"] == -40.0
    assert outcome["revision_status"] == "REDUCED"
    assert "v1 to v7" in outcome["adjustment_reason"]


def test_e101a_revision_settlement_preserves_exact_latest_component_increase() -> None:
    history = pl.DataFrame(
        [
            _row(
                1,
                "1503512030",
                "1296393350",
                1,
                61297.76,
                "BIN-100",
                logistics=4409.0,
                crate=300.0,
            ),
            _row(
                6,
                "1503512030",
                "1296393350",
                1,
                61297.76,
                "BIN-100",
                logistics=4935.0,
                crate=300.0,
            ),
        ]
    )

    result = _build_e101a_revision_settlement(history)
    outcome = result.row(0, named=True)
    assert outcome["revision_status"] == "INCREASED"
    assert outcome["adjustment"] == 526.0
    assert outcome["latest_claim_amount"] == 61297.76
    assert outcome["latest_logistics"] == 4935.0
    assert outcome["latest_crate"] == 300.0
    assert outcome["latest_pack"] == 0.0
    # Reduction-only metrics remain zero for an increase; the exact latest
    # component values above carry the direction and location of the change.
    assert outcome["logistics_reduction"] == 0.0


def test_e101a_revision_settlement_waits_for_version_after_v1() -> None:
    history = pl.DataFrame([_row(1, "100", "TX-100", 1, 100.0, "BIN-100")])
    result = _build_e101a_revision_settlement(history)
    assert result.is_empty()
