"""Ingestion status must follow the route a file was actually sent down.

Every case here is drawn from a real submission that the previous subject-line
classification reported wrongly. The taxonomy comes from the router
(project / 구분1 / 구분2 / 구분3), and each 구분3 has its own chain: an Original workbook
raises claims and finishes at Validate, a Rebilling workbook answers claims and finishes
at Settlement.
"""

from datetime import date, datetime

import polars as pl

from myproject.datasets.ingestion.adapters.gm_email_invoice import to_contract
from myproject.datasets.ingestion.invoice_ingestion_status import (
    build_invoice_ingestion_status,
)

NOW = datetime(2026, 9, 15, 0, 0, 0)
RECEIVED = datetime(2026, 9, 1, 0, 0, 0)


def _emails(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "email_id": pl.String,
            "subject": pl.String,
            "date": pl.Datetime("us"),
            "processed_at": pl.Datetime("us"),
            "from_address": pl.String,
            "attachments": pl.String,
        },
        orient="row",
    )


def _notifications(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "email_id": pl.String,
            "filename": pl.String,
            "project": pl.String,
            "category1": pl.String,
            "category2": pl.String,
            "route_key": pl.String,
            "destination_name": pl.String,
        },
        orient="row",
    )


def _submissions(rows: list[dict]) -> pl.DataFrame:
    """GM notification rows put through the real adapter, not a hand-built contract row.

    The tracker reads the ingestion contract now, so a test could fabricate contract rows
    directly - but then the adapter, which is where a customer's intake is actually
    interpreted, would go untested, and the two could drift apart without any test
    noticing. Feeding GM-shaped rows through `to_contract` keeps these cases covering the
    whole path from what the router recorded to what the operator sees.
    """
    notifications = _notifications(rows).with_columns(
        pl.lit(None, dtype=pl.String).alias("media_item_rid"),
        pl.lit(None, dtype=pl.Datetime(time_unit="us")).alias("received_at"),
    )
    return to_contract(notifications)


def _gm_claims(rows: list[dict]) -> pl.DataFrame:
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


def _stacked(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema={"source_file": pl.String, "invoice_id": pl.String}, orient="row"
    )


def _processed(files: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"source_file": files}, schema={"source_file": pl.String})


def _rebilling(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"source_attachment_name": pl.String, "invoice_id": pl.String},
        orient="row",
    )


def _psa_parsed(rows: list[dict]) -> pl.DataFrame:
    """PSA's parsed layer, which records a file it could not open as a row of its own."""
    return pl.DataFrame(
        rows,
        schema={"source_file": pl.String, "parse_warning": pl.String},
        orient="row",
    )


def _build(**overrides) -> pl.DataFrame:
    defaults = {
        "emails": _emails([]),
        "submissions": _submissions([]),
        "gm_claims": _gm_claims([]),
        "bolt_processed": _processed([]),
        "stacked": _stacked([]),
        "rebilling": _rebilling([]),
        "psa_claims": _gm_claims([]),
        "psa_parsed": _psa_parsed([]),
        "ontology_claims": _claim_pks([]),
        "contestable": _claim_pks([]),
        "settlement_items": _claim_pks([]),
        "now": NOW,
    }
    defaults.update(overrides)
    return build_invoice_ingestion_status(**defaults)


def _row(frame: pl.DataFrame, filename: str, channel: str | None = None) -> dict:
    matching = frame.filter(pl.col("source_filename") == filename)
    if channel is not None:
        matching = matching.filter(pl.col("category3") == channel)
    assert matching.height == 1, f"expected one {filename} ({channel}), got {matching.height}"
    return matching.to_dicts()[0]


def test_forwarded_attachment_keeps_the_classification_the_router_gave_it():
    """The router calls a forwarded attachment __fwd0, the mail table calls it __orig.

    Bill 309740_수정본.xlsx arrives this way and is routed to the rebilling media set even
    though its subject never says "rebilling". Joining on the raw email id drops exactly
    this row, leaving it silently classified as a first-issue invoice with Explore and
    Validate offered against claims it never delivered.
    """
    base = "ri.mio.main.media-item.01a05ff6-064c-72c2-a172-482c2e62e41f"
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": f"{base}__orig",
                    "subject": "GM OWT Bill 309740 수정본 반영 부탁드립니다",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": "Bill 309740_수정본.xlsx",
                }
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": f"{base}__fwd0",
                    "filename": "Bill 309740_수정본.xlsx",
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "INVOICE",
                    "route_key": "BOLT_GENERAL_INVOICE_REVISED",
                    "destination_name": "Bolt Warranty Invoice Rebilling",
                }
            ]
        ),
        rebilling=_rebilling(
            [{"source_attachment_name": "Bill 309740_수정본.xlsx", "invoice_id": "309740"}]
        ),
        gm_claims=_gm_claims(
            [
                {
                    "invoice_id": "309740",
                    "claim_pk": "c1",
                    "customer_id": "GM",
                    "project": "BOLT",
                    "invoice_date": date(2026, 8, 2),
                    "total_cost_usd": 100.0,
                    "invoice_filename": "OWT Bill 309740_in.xlsx",
                }
            ]
        ),
        settlement_items=_claim_pks(["c1"]),
    )

    row = _row(result, "Bill 309740_수정본.xlsx")
    assert row["category3"] == "Revised"
    assert row["route_key"] == "BOLT_GENERAL_INVOICE_REVISED"
    assert row["is_classified"] is True
    assert row["customer_id"] == "GM"


def test_rebilling_submission_does_not_borrow_the_invoices_validation_stages():
    """A rebilling workbook answers claims raised earlier, it does not raise its own.

    Harmonize, Ontology and Validate counts therefore describe the invoices it
    references. Reporting them as this file's progress is how a 690 row workbook came to
    report 691 rows harmonized.
    """
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-1",
                    "subject": "RE: [GM] BOLT General Invoice Rebilling",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": "Rebill.xlsx",
                }
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-1",
                    "filename": "Rebill.xlsx",
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "INVOICE",
                    "route_key": "BOLT_GENERAL_INVOICE_REVISED",
                    "destination_name": "Bolt Warranty Invoice Rebilling",
                }
            ]
        ),
        rebilling=_rebilling([{"source_attachment_name": "Rebill.xlsx", "invoice_id": "1001"}]),
        gm_claims=_gm_claims(
            [
                {
                    "invoice_id": "1001",
                    "claim_pk": "c1",
                    "customer_id": "GM",
                    "project": "BOLT",
                    "invoice_date": date(2026, 8, 1),
                    "total_cost_usd": 10.0,
                    "invoice_filename": "Bill 1001.xlsx",
                }
            ]
        ),
        ontology_claims=_claim_pks(["c1"]),
        contestable=_claim_pks(["c1"]),
        settlement_items=_claim_pks(["c1"]),
    )

    row = _row(result, "Rebill.xlsx")
    assert row["stage_harmonized"] is False
    assert row["stage_ontology"] is False
    assert row["stage_validated"] is False
    assert row["stage_settlement"] is True
    # Explore and Validate belong to the original invoice, not to the answer to it.
    assert row["is_explore_ready"] is False
    assert row["is_validate_ready"] is False
    assert row["is_settlement_ready"] is True
    assert (row["current_stage"], row["stage_total"]) == (3, 3)
    assert row["current_stage_name"] == "3. Settlement matched"
    assert row["overall_status"] == "Ready"


def test_original_submission_is_ready_at_validate_without_waiting_for_settlement():
    """Settlement depends on the customer replying, so it cannot gate our own readiness.

    Under the old shared six step chain a fully validated invoice sat at "5 of 6" and
    looked outstanding forever.
    """
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-2",
                    "subject": "[GM] BOLT General Invoice Raw Data",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": "Bill 1001.xlsx",
                }
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-2",
                    "filename": "Bill 1001.xlsx",
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "INVOICE",
                    "route_key": "BOLT_GENERAL_INVOICE",
                    "destination_name": "Bolt Warranty Invoice by Partlink",
                }
            ]
        ),
        stacked=_stacked([{"source_file": "Bill 1001.xlsx", "invoice_id": "1001"}]),
        bolt_processed=_processed(["Bill 1001.xlsx"]),
        gm_claims=_gm_claims(
            [
                {
                    "invoice_id": "1001",
                    "claim_pk": "c1",
                    "customer_id": "GM",
                    "project": "BOLT",
                    "invoice_date": date(2026, 8, 1),
                    "total_cost_usd": 10.0,
                    "invoice_filename": "Bill 1001.xlsx",
                }
            ]
        ),
        ontology_claims=_claim_pks(["c1"]),
        contestable=_claim_pks(["c1"]),
        settlement_items=_claim_pks([]),
    )

    row = _row(result, "Bill 1001.xlsx")
    assert row["category3"] == "Original"
    assert (row["current_stage"], row["stage_total"]) == (5, 5)
    assert row["current_stage_name"] == "5. Validated — Validate ready"
    assert row["overall_status"] == "Ready"
    assert row["is_validate_ready"] is True
    assert row["is_settlement_ready"] is False
    assert row["blocked_reason"] is None


def test_one_filename_sent_down_two_routes_is_reported_as_two_submissions():
    """Exhibit A-D Q3'25 Revision.xlsx really does arrive twice under the same name.

    Once as BOLT Action Original and once as BOLT Action Rebilling. Joining the
    classification on filename alone would collapse them onto one route.
    """
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-orig",
                    "subject": "[GM] BOLT Action Invoice Raw Data",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": "Exhibit A-D.xlsx",
                },
                {
                    "email_id": "mail-rebill",
                    "subject": "[GM] BOLT Action Invoice Rebilling",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": "Exhibit A-D.xlsx",
                },
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-orig",
                    "filename": "Exhibit A-D.xlsx",
                    "project": "BOLT",
                    "category1": "ACTION",
                    "category2": "INVOICE",
                    "route_key": "BOLT_ACTION_INVOICE",
                    "destination_name": "Bolt Recall Invoice",
                },
                {
                    "email_id": "mail-rebill",
                    "filename": "Exhibit A-D.xlsx",
                    "project": "BOLT",
                    "category1": "ACTION",
                    "category2": "INVOICE",
                    "route_key": "BOLT_ACTION_INVOICE_REVISED",
                    "destination_name": "Bolt Recall Invoice Rebilling",
                },
            ]
        ),
    )

    assert result.height == 2
    original = _row(result, "Exhibit A-D.xlsx", channel="Original")
    rebilling = _row(result, "Exhibit A-D.xlsx", channel="Revised")
    assert original["route_key"] == "BOLT_ACTION_INVOICE"
    assert rebilling["route_key"] == "BOLT_ACTION_INVOICE_REVISED"
    assert original["stage_total"] == 5
    assert rebilling["stage_total"] == 3
    # Neither route has a parsed layer wired in, so neither may be called a failure.
    assert original["overall_status"] == "Not tracked"
    assert rebilling["overall_status"] == "Not tracked"
    # Separate routes are separate submissions, not resends of one another.
    assert original["is_latest_submission"] is True
    assert rebilling["is_latest_submission"] is True


def test_qdap_report_is_untracked_rather_than_a_parsing_failure():
    """QDAP workbooks are detail reports, not claim ledgers.

    Warranty Detail Report.xlsx produces no claims by design, so judging it against the
    claim pipeline reported a healthy submission as Not recognized.
    """
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-qdap",
                    "subject": "[GM] BOLT General QDAP Raw Data",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": "Warranty Detail Report.xlsx",
                }
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-qdap",
                    "filename": "Warranty Detail Report.xlsx",
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "QDAP",
                    "route_key": "BOLT_GENERAL_QDAP",
                    "destination_name": "Bolt Warranty Detail Report by QDAP",
                }
            ]
        ),
    )

    row = _row(result, "Warranty Detail Report.xlsx")
    assert row["category2"] == "QDAP"
    assert row["overall_status"] == "Not tracked"
    assert "Bolt Warranty Detail Report by QDAP" in row["blocked_reason"]
    # 구분2 also rides on Program, because that is the only field carrying it that the
    # ingestion screen can currently read. Invoice rows must keep their bare value.
    assert row["submission_scope"] == "BOLT_GENERAL_QDAP"


def test_invoice_rows_keep_their_bare_program_value():
    """The QDAP suffix must not leak onto claim ledgers, or every filter shifts."""
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-inv",
                    "subject": "[GM] BOLT General Invoice Raw Data",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": "Bill 2002.xlsx",
                }
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-inv",
                    "filename": "Bill 2002.xlsx",
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "INVOICE",
                    "route_key": "BOLT_GENERAL_INVOICE",
                    "destination_name": "Bolt Warranty Invoice by Partlink",
                }
            ]
        ),
    )

    assert _row(result, "Bill 2002.xlsx")["submission_scope"] == "BOLT_GENERAL"


def test_unclassified_email_is_surfaced_with_instructions_to_resend():
    """A mail the router cannot classify never reaches a media set at all.

    Nothing downstream will ever mention it, so ingestion status is the only place it can
    surface, and the operator's fix is to resend with a conforming subject.
    """
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-bad",
                    "subject": "[GM] please process attached",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": "Mystery.xlsx",
                }
            ]
        ),
    )

    row = _row(result, "Mystery.xlsx")
    assert row["is_classified"] is False
    assert row["route_key"] is None
    assert row["route_name"] == "Not routed"
    assert row["overall_status"] == "Not recognized"
    assert "standard subject" in row["blocked_reason"]
