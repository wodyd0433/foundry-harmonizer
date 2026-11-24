"""PSA submissions, from what the mailbox holds to what the operator sees.

PSA is the second intake on the ingestion contract and the one that tests whether the
contract is a contract or just GM's table with different column names. Every case here is
drawn from a real PSA mail.

The cases run the real adapter rather than fabricating contract rows, for the same reason
the GM taxonomy cases do: the adapter is where a customer's intake is actually interpreted,
and a test that skips it lets the adapter and the tracker drift apart unnoticed.
"""

from datetime import date, datetime

import polars as pl

from myproject.datasets.ingestion.adapters.psa_rma_email import to_contract
from myproject.datasets.ingestion.invoice_ingestion_status import (
    build_invoice_ingestion_status,
)

NOW = datetime(2026, 9, 15, 0, 0, 0)
RECEIVED = datetime(2026, 9, 1, 0, 0, 0)

# The 2026-09 mail, verbatim: two claim lists, the cost summary that accompanies them and
# the VIN history. Only the first two are invoices.
RMA_2026_09 = [
    "P006381 Justificatifs AME2609-024 SUB.xlsx",
    "P009318 Justificatifs AME2609-024 SUB.xlsx",
    "AME2609-024 OV_Invoice_details_for_Stephan SUB.xlsx",
    "AME2609-024 48P_Historique_pour_VIN_List.xlsx",
]


def _psa_emails(rows: list[dict]) -> pl.DataFrame:
    """Mails as the shared Customer Service table holds them, attachment details and all."""
    return pl.DataFrame(
        [
            {
                "email_id": row["email_id"],
                "subject": row["subject"],
                "date": row.get("date", RECEIVED),
                "processed_at": row.get("processed_at", RECEIVED),
                "from_address": row.get("from_address", "PSA <rma@external.stellantis.com>"),
                "attachments": ", ".join(row["attachments"]),
                "attachment_details": _attachment_details(row["attachments"]),
            }
            for row in rows
        ],
        schema={
            "email_id": pl.String,
            "subject": pl.String,
            "date": pl.Datetime("us"),
            "processed_at": pl.Datetime("us"),
            "from_address": pl.String,
            "attachments": pl.String,
            "attachment_details": pl.String,
        },
    )


def _attachment_details(filenames: list[str]) -> str:
    import json

    return json.dumps(
        [
            {
                "filename": name,
                "media_set_rid": "ri.mio.main.media-set.psa-test",
                "media_item_rid": f"ri.mio.main.media-item.{index}",
            }
            for index, name in enumerate(filenames)
        ]
    )


def _tracker_emails(emails: pl.DataFrame) -> pl.DataFrame:
    """The subset of mail columns the tracker reads."""
    return emails.select(
        "email_id", "subject", "date", "processed_at", "from_address", "attachments"
    )


def _claims(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "invoice_id": pl.String,
            "claim_pk": pl.String,
            "customer_id": pl.String,
            "project": pl.String,
            "invoice_date": pl.Date,
            "total_cost_usd": pl.Float64,
            "invoice_filename": pl.String,
        },
        orient="row",
    )


def _claim_pks(values: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"claim_pk": values}, schema={"claim_pk": pl.String})


def _psa_parsed(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"source_file": pl.String, "parse_warning": pl.String},
        orient="row",
    )


def _build(emails: pl.DataFrame, **overrides) -> pl.DataFrame:
    defaults = {
        "emails": _tracker_emails(emails),
        "submissions": to_contract(emails),
        "gm_claims": _claims([]),
        "bolt_processed": pl.DataFrame({"source_file": []}, schema={"source_file": pl.String}),
        "stacked": pl.DataFrame(
            {"source_file": [], "invoice_id": []},
            schema={"source_file": pl.String, "invoice_id": pl.String},
        ),
        "rebilling": pl.DataFrame(
            {"source_attachment_name": [], "invoice_id": []},
            schema={"source_attachment_name": pl.String, "invoice_id": pl.String},
        ),
        "psa_claims": _claims([]),
        "psa_parsed": _psa_parsed([]),
        "ontology_claims": _claim_pks([]),
        "contestable": _claim_pks([]),
        # Both settlement frames are read for the source reference that names the workbook
        # an outcome was built from. PSA never exercises that path - its submissions are
        # all Original, and the evidence only finishes a Revised one - but the frames still
        # have to arrive in their real shape.
        "settlement_items": pl.DataFrame(
            {"automatic_settlement_pk": [], "claim_pk": []},
            schema={"automatic_settlement_pk": pl.String, "claim_pk": pl.String},
        ),
        "settlements": pl.DataFrame(
            {"automatic_settlement_pk": [], "source_reference_id": [], "is_current": []},
            schema={
                "automatic_settlement_pk": pl.String,
                "source_reference_id": pl.String,
                "is_current": pl.Boolean,
            },
        ),
        # Read only for whether a BOLT General rebilling reached OWT Settlement. PSA has
        # no BOLT General submissions, but the frame still has to arrive in its real shape.
        "owt_settlement": pl.DataFrame(
            schema={"match_method": pl.String, "latest_source_file": pl.String},
        ),
        "now": NOW,
    }
    defaults.update(overrides)
    return build_invoice_ingestion_status(**defaults)


def _row(frame: pl.DataFrame, filename: str) -> dict:
    matching = frame.filter(pl.col("source_filename") == filename)
    assert matching.height == 1, f"expected one {filename}, got {matching.height}"
    return matching.to_dicts()[0]


def test_only_the_claim_lists_on_a_psa_mail_are_submissions():
    """The cost summary and the VIN history ride along; they are not invoices.

    This is the case that decided the adapter's grain. Treating every spreadsheet on the
    mail as a submission would report the two supporting files as invoices that failed to
    parse - the same false alarm that had a GM QDAP detail report permanently flagged.
    The filter is PSA's own, copied from the parser that will actually read these files.
    """
    contract_rows = to_contract(
        _psa_emails(
            [{"email_id": "ri.mio.main.media-item.psa-09", "subject": "RMA 2026-09",
              "attachments": RMA_2026_09}]
        )
    )

    assert sorted(contract_rows.get_column("source_filename").to_list()) == [
        "P006381 Justificatifs AME2609-024 SUB.xlsx",
        "P009318 Justificatifs AME2609-024 SUB.xlsx",
    ]
    assert contract_rows.get_column("customer_id").unique().to_list() == ["PSA"]


def test_psa_submissions_leave_the_taxonomy_empty_rather_than_inventing_it():
    """PSA's intake records no project, no 구분1 or 구분2 and no destination.

    An adapter that filled these in would group PSA submissions under headings that do not
    exist. The contract makes them nullable precisely so it can decline.
    """
    row = to_contract(
        _psa_emails(
            [{"email_id": "ri.mio.main.media-item.psa-09", "subject": "RMA 2026-09",
              "attachments": RMA_2026_09}]
        )
    ).to_dicts()[0]

    assert row["project"] is None
    assert row["category1"] is None
    assert row["category2"] is None
    assert row["route_key"] is None
    assert row["route_name"] is None
    assert row["media_item_rid"] is not None


def test_corrected_data_still_delivers_claims_and_stays_on_the_original_ladder():
    """PSA's "Corrected Data" is a re-issue of the invoice, not a settlement response.

    The first version of this adapter read the word as GM's rebilling flow, by analogy.
    The analogy is wrong: GM rebilling answers claims already raised and delivers none of
    its own, so it finishes at Settlement, whereas a PSA corrected workbook delivers claims
    and finishes at Validate. Putting it on the settlement ladder reported a finished
    submission as stuck, waiting for a settlement response that this file never triggers.
    """
    filename = "P006381-1 Justificatifs AME2512-018 sub.xlsx"
    emails = _psa_emails(
        [
            {
                "email_id": "ri.mio.main.media-item.psa-12__orig",
                "subject": "Corrected Data for Invoice AME2512-018",
                "attachments": [filename, "48P_Historique_pour_VIN_List.xlsx"],
            }
        ]
    )

    result = _build(
        emails,
        psa_parsed=_psa_parsed([{"source_file": filename, "parse_warning": None}]),
        psa_claims=_claims(
            [
                {
                    "invoice_id": "AME2512-018",
                    "claim_pk": "PSA-1",
                    "customer_id": "PSA",
                    "project": "RMA",
                    "invoice_date": date(2025, 12, 9),
                    "total_cost_usd": 120.0,
                    "invoice_filename": filename,
                }
            ]
        ),
        ontology_claims=_claim_pks(["PSA-1"]),
        contestable=_claim_pks(["PSA-1"]),
    )

    row = _row(result, filename)
    assert row["category3"] == "Original"
    assert row["stage_total"] == 5
    assert row["current_stage"] == 5
    assert row["overall_status"] == "Ready"
    assert row["is_validate_ready"] is True


def test_a_file_recorded_as_a_parse_error_is_not_reported_as_parsed():
    """PSA's parser writes a file it could not open into the parsed layer as an error row.

    Thirteen `.xls` attachments sit there today with MediaItemNotFound and nobody is
    looking at them. Counting those rows as claims would report a workbook that never
    opened as successfully parsed, which is the exact inversion of what this dataset is
    for - so the tracker must read the file as unparsed and say so.
    """
    failed = "P006381 Justificatifs AME2511-019 SUB.xls"
    emails = _psa_emails(
        [
            {
                "email_id": "ri.mio.main.media-item.psa-11__orig",
                "subject": "Corrected Data for Invoice AME2511-019",
                "attachments": [failed],
            }
        ]
    )

    result = _build(
        emails,
        psa_parsed=_psa_parsed(
            [{"source_file": failed, "parse_warning": "ERROR:404 Client Error: Not Found"}]
        ),
    )

    row = _row(result, failed)
    assert row["stage_parsed"] is False
    assert row["claim_count_parsed"] == 0
    # Tracked, so the failure reads as a failure. An untracked flow would have excused it.
    assert row["is_tracked_flow"] is True
    assert row["overall_status"] == "Not recognized"


def test_psa_submissions_are_classified_even_though_no_route_was_recorded():
    """Classification means an adapter accounted for the file, not that a route exists.

    While it meant the latter, every intake that records no destination - which is most of
    them - would have been reported as mail the router could not read, with instructions to
    resend using GM's subject convention.
    """
    filename = "P009318 Justificatifs AME2609-024 SUB.xlsx"
    result = _build(
        _psa_emails(
            [{"email_id": "ri.mio.main.media-item.psa-09", "subject": "RMA 2026-09",
              "attachments": RMA_2026_09}]
        )
    )

    row = _row(result, filename)
    assert row["is_classified"] is True
    assert row["route_name"] == "No destination recorded"
    assert "Resend it using the standard subject" not in (row["blocked_reason"] or "")
