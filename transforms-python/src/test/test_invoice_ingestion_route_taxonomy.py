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
    _owt_rebilling_reflected,
    build_invoice_ingestion_status,
)

NOW = datetime(2026, 9, 15, 0, 0, 0)
RECEIVED = datetime(2026, 9, 1, 0, 0, 0)
# Well before RECEIVED, and far enough back that a submission left here has aged past the
# three hour grace period - which is what makes it a failure candidate rather than a file
# still in the queue.
RECEIVED_EARLIER = datetime(2026, 8, 25, 0, 0, 0)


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


def _settlement_items(rows: list[dict]) -> pl.DataFrame:
    """Canonical settlement Items, keyed to the outcome they belong to.

    Unmatched Items carry no claim, which is why claim_pk is nullable here: an outcome can
    contain rows whose claim could not be resolved, and counting them would overstate how
    much of a workbook actually landed.
    """
    return pl.DataFrame(
        rows,
        schema={"automatic_settlement_pk": pl.String, "claim_pk": pl.String},
        orient="row",
    )


def _settlements(rows: list[dict]) -> pl.DataFrame:
    """Settlement outcomes, carrying the source reference that names their workbook."""
    return pl.DataFrame(
        rows,
        schema={
            "automatic_settlement_pk": pl.String,
            "source_reference_id": pl.String,
            "is_current": pl.Boolean,
        },
        orient="row",
    )


def _psa_parsed(rows: list[dict]) -> pl.DataFrame:
    """PSA's parsed layer, which records a file it could not open as a row of its own."""
    return pl.DataFrame(
        rows,
        schema={"source_file": pl.String, "parse_warning": pl.String},
        orient="row",
    )


def _owt_settlement(rows: list[dict]) -> pl.DataFrame:
    """GM OWT Settlement, read only for whether a BOLT General rebilling was reflected."""
    return pl.DataFrame(
        rows,
        schema={"match_method": pl.String, "latest_source_file": pl.String},
        orient="row",
    )


def test_bolt_general_rebilling_is_settled_only_when_owt_records_it():
    """A parsed rebilling workbook is not a settled one.

    BOLT General rebilling had no path into OWT Settlement at all, yet the tracker called
    it "Settlement matched" as soon as the workbook parsed. Every one of the 32 invoices
    received from 2026-08-26 sat that way while the settlement figures stayed on the
    original, which is what CS kept reporting. Only the reflection record counts.
    """
    reflected = _owt_rebilling_reflected(
        _owt_settlement(
            [
                {"match_method": "REBILLING_TRANSACTION_ID", "latest_source_file": "321819.xlsx"},
                {"match_method": "REBILLING_TRANSACTION_ID", "latest_source_file": "321819.xlsx"},
                # Dispute credits touch the same columns but are a different outcome.
                {"match_method": "DISPUTE_CREDIT_UPLOAD", "latest_source_file": "credit.xlsx"},
                {"match_method": None, "latest_source_file": None},
            ]
        )
    )

    assert reflected.get_column("source_filename").to_list() == ["321819.xlsx"]
    assert reflected.get_column("_owt_rebilling_reflected").to_list() == [True]


def test_owt_rebilling_reflection_is_empty_without_the_settlement_columns():
    """The settlement schema changing must not silently mark everything as settled."""
    assert _owt_rebilling_reflected(pl.DataFrame({"invoice_id": ["321819"]})).height == 0
    assert _owt_rebilling_reflected(_owt_settlement([])).height == 0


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
        "settlement_items": _settlement_items([]),
        "settlements": _settlements([]),
        "owt_settlement": _owt_settlement([]),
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
        settlement_items=_settlement_items(
            [{"automatic_settlement_pk": "as-309740", "claim_pk": "c1"}]
        ),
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
        settlement_items=_settlement_items(
            [{"automatic_settlement_pk": "as-1001", "claim_pk": "c1"}]
        ),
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
        settlement_items=_settlement_items([]),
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
    # Neither route has a parsed layer wired in and no settlement outcome names this
    # workbook, so neither may be called a failure.
    assert original["overall_status"] == "Not tracked"
    assert rebilling["overall_status"] == "Not tracked"
    # Separate routes are separate submissions, not resends of one another.
    assert original["is_latest_submission"] is True
    assert rebilling["is_latest_submission"] is True


def test_revised_submission_is_ready_when_a_settlement_was_built_from_it():
    """A settlement outcome names the workbook it came from, so the finish line is visible
    even where that workbook's parse layer is not wired into this dataset.

    GM's BOLT Action rebilling and E101A rebilling files both reported "추적 미지원" while
    their outcomes sat finished in the Ontology - 1,376 and 4,598 Items matched, 247 of
    them already waiting on a reviewer. Nothing was broken; the tracker was looking for
    them in a layer they never pass through.

    Only the Revised send may claim the outcome. The same workbook name also arrived as a
    BOLT Action Original a day later, which produced nothing, and crediting that send with
    this outcome would report a misdirected file as progressing.
    """
    workbook = "Exhibit A-D_LG Bolt Invoice_Q3'25_6.22.26 Revision.xlsx"
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-rebill",
                    "subject": "[GM] BOLT Action Invoice Rebilling",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": workbook,
                },
                {
                    "email_id": "mail-orig",
                    "subject": "[GM] BOLT Action Invoice Raw Data",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": workbook,
                },
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-rebill",
                    "filename": workbook,
                    "project": "BOLT",
                    "category1": "ACTION",
                    "category2": "INVOICE",
                    "route_key": "BOLT_ACTION_INVOICE_REVISED",
                    "destination_name": "Bolt Recall Invoice Rebilling",
                },
                {
                    "email_id": "mail-orig",
                    "filename": workbook,
                    "project": "BOLT",
                    "category1": "ACTION",
                    "category2": "INVOICE",
                    "route_key": "BOLT_ACTION_INVOICE",
                    "destination_name": "Bolt Recall Invoice",
                },
            ]
        ),
        settlements=_settlements(
            [
                {
                    "automatic_settlement_pk": "as-q3",
                    # GM's OWT adapter prefixes its reference with the ingestion timestamp
                    # and the media item it read.
                    "source_reference_id": (
                        "20260902T074446000000Z__"
                        "01a06114-89ac-7489-93de-63feae88e678__" + workbook
                    ),
                    "is_current": True,
                }
            ]
        ),
        settlement_items=_settlement_items(
            [
                {"automatic_settlement_pk": "as-q3", "claim_pk": "c1"},
                {"automatic_settlement_pk": "as-q3", "claim_pk": "c2"},
                {"automatic_settlement_pk": "as-q3", "claim_pk": None},
            ]
        ),
    )

    revised = _row(result, workbook, channel="Revised")
    assert revised["stage_parsed"] is True
    assert revised["stage_settlement"] is True
    assert revised["is_tracked_flow"] is True
    assert revised["is_settlement_ready"] is True
    assert (revised["current_stage"], revised["stage_total"]) == (3, 3)
    assert revised["current_stage_name"] == "3. Settlement matched"
    assert revised["overall_status"] == "Ready"
    assert revised["blocked_reason"] is None
    # An Item whose claim could not be resolved must not inflate the count.
    assert revised["claim_count_settlement"] == 2
    # Settlement answers claims raised earlier, so this file's own chain skips them.
    assert revised["is_explore_ready"] is False
    assert revised["is_validate_ready"] is False

    original = _row(result, workbook, channel="Original")
    assert original["stage_parsed"] is False
    assert original["stage_settlement"] is False
    assert original["claim_count_settlement"] == 0
    assert original["overall_status"] == "Not tracked"


def test_superseded_settlement_version_does_not_finish_a_submission():
    """An Invoice keeps its historical source versions, and only the current one counts.

    Also covers the other reference dialect: FCA's and PSA's adapters record a bare
    filename where GM's records a prefixed one, and both have to resolve to the same
    workbook name.
    """
    workbook = "Rebill withdrawn.xlsx"
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-old",
                    "subject": "[GM] BOLT General Invoice Rebilling",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": workbook,
                }
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-old",
                    "filename": workbook,
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "INVOICE",
                    "route_key": "BOLT_GENERAL_INVOICE_REVISED",
                    "destination_name": "Bolt Warranty Invoice Rebilling",
                }
            ]
        ),
        settlements=_settlements(
            [
                {
                    "automatic_settlement_pk": "as-withdrawn",
                    "source_reference_id": workbook,
                    "is_current": False,
                }
            ]
        ),
        settlement_items=_settlement_items(
            [{"automatic_settlement_pk": "as-withdrawn", "claim_pk": "c1"}]
        ),
    )

    row = _row(result, workbook)
    assert row["stage_settlement"] is False
    assert row["claim_count_settlement"] == 0
    # Its route is wired in and it was never parsed, so this is a genuine failure.
    assert row["overall_status"] == "Not recognized"


def test_qdap_report_is_info_only_rather_than_judged_against_the_claim_pipeline():
    """QDAP workbooks are detail reports, not claim ledgers.

    Warranty Detail Report.xlsx produces no claims by design, so every rung above Received
    is unreachable for it and any verdict about its progress is meaningless. It used to
    report Not tracked, which was right only by accident - its route happens to have no
    stages mapped. The decision is taken on 구분2 now, which says what is actually true
    about the file.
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
    assert row["overall_status"] == "Info only"
    # One rung long. Reporting "1 of 5" would invent four rungs it was never going to
    # reach and sit a healthy file at the bottom of a progress bar.
    assert (row["current_stage"], row["stage_total"]) == (1, 1)
    assert row["current_stage_name"] == "1. Email received"
    assert "detail report" in row["blocked_reason"]
    # 구분2 also rides on Program, because that is the only field carrying it that the
    # ingestion screen can currently read. Invoice rows must keep their bare value.
    assert row["submission_scope"] == "BOLT_GENERAL_QDAP"


def test_qdap_stays_info_only_once_its_route_has_stages_mapped():
    """The guarantee the previous behaviour could not make.

    While QDAP escaped judgement only by having no stages mapped, wiring a QDAP route in
    would have flipped every detail report to Not recognized - a failure that never
    happened, reported the moment the tracker got better at looking. Simulated here by
    putting a QDAP workbook on a route that is already tracked.
    """
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-qdap-tracked",
                    "subject": "[GM] BOLT General QDAP Raw Data",
                    "date": RECEIVED,
                    "processed_at": RECEIVED,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": "Detail Report tracked.xlsx",
                }
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-qdap-tracked",
                    "filename": "Detail Report tracked.xlsx",
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "QDAP",
                    "route_key": "BOLT_GENERAL_INVOICE",
                    "destination_name": "Bolt Warranty Invoice by Partlink",
                }
            ]
        ),
    )

    row = _row(result, "Detail Report tracked.xlsx")
    assert row["is_tracked_flow"] is True
    assert row["stage_parsed"] is False
    # Tracked, unparsed and months old - Not recognized on every other route.
    assert row["overall_status"] == "Info only"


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


def _resend_pair(
    failed: str, succeeded: str, failed_at: datetime, succeeded_at: datetime
) -> pl.DataFrame:
    """One document sent twice: a copy that never parsed, and a copy that did.

    Both on a route that is wired in, so nothing here is excused by the tracker simply not
    looking. The readable copy is carried all the way to a harmonized claim, because
    "parsed" is what the resend has to prove.
    """
    return _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-failed",
                    "subject": "[GM] BOLT General Invoice Raw Data",
                    "date": failed_at,
                    "processed_at": failed_at,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": failed,
                },
                {
                    "email_id": "mail-ok",
                    "subject": "[GM] BOLT General Invoice Raw Data",
                    "date": succeeded_at,
                    "processed_at": succeeded_at,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": succeeded,
                },
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-failed",
                    "filename": failed,
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "INVOICE",
                    "route_key": "BOLT_GENERAL_INVOICE",
                    "destination_name": "Bolt Warranty Invoice by Partlink",
                },
                {
                    "email_id": "mail-ok",
                    "filename": succeeded,
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "INVOICE",
                    "route_key": "BOLT_GENERAL_INVOICE",
                    "destination_name": "Bolt Warranty Invoice by Partlink",
                },
            ]
        ),
        bolt_processed=_processed([succeeded]),
        stacked=_stacked([{"source_file": succeeded, "invoice_id": "3003"}]),
        gm_claims=_gm_claims(
            [
                {
                    "invoice_id": "3003",
                    "claim_pk": "c1",
                    "customer_id": "GM",
                    "project": "BOLT",
                    "invoice_date": date(2026, 8, 20),
                    "total_cost_usd": 10.0,
                    "invoice_filename": succeeded,
                }
            ]
        ),
    )


def test_failure_already_fixed_by_a_resend_stops_asking_to_be_fixed():
    """Seven of the nine failures on screen were this, and none of them needed anybody.

    PSA sends `.xls` attachments the parser cannot open and then sends the same document
    again as `.xlsx`, sometimes within hours. The earlier copy did genuinely fail, so it
    was reported as a failure - correctly, and then forever, telling an operator to "check
    the file, then resend" work that had already been resent and processed weeks earlier.

    The point is not tidiness. A screen that keeps asking for finished work is a screen
    whose warnings get ignored, and the one genuine failure in the set - a PSA attachment
    from November that never did arrive in a readable form - was sitting in that noise.
    """
    result = _resend_pair(
        failed="P006381 Justificatifs AME2608-025 SUB.xls",
        succeeded="P006381 Justificatifs AME2608-025 SUB.xlsx",
        failed_at=RECEIVED_EARLIER,
        succeeded_at=RECEIVED,
    )

    failed = _row(result, "P006381 Justificatifs AME2608-025 SUB.xls")
    # Tracked route, never parsed, long past the grace period: Not recognized on the old
    # rules, and the whole question is what to say instead.
    assert failed["is_tracked_flow"] is True
    assert failed["stage_parsed"] is False
    assert failed["overall_status"] == "Resent"
    assert failed["is_resent"] is True
    # The advice must not be to do the thing that has already been done.
    assert "No action needed" in failed["blocked_reason"]
    assert "Check the file format" not in failed["blocked_reason"]
    assert "standard subject" not in failed["blocked_reason"]

    # The readable copy is untouched by any of this: it parsed, so it is not a resend of
    # anything as far as this column is concerned.
    succeeded = _row(result, "P006381 Justificatifs AME2608-025 SUB.xlsx")
    assert succeeded["stage_parsed"] is True
    assert succeeded["is_resent"] is False
    assert succeeded["overall_status"] != "Resent"


def test_a_failure_after_the_readable_copy_is_still_a_failure():
    """Order is the whole test. "Elsewhere" is not evidence; "afterwards" is.

    If a file fails *after* a readable copy of the same document arrived, nobody has
    dealt with that failure - it is a new event, and excusing it because an older send
    happened to work would hide exactly the recurrence an operator needs to see.
    """
    result = _resend_pair(
        failed="Bill 4004.xls",
        succeeded="Bill 4004.xlsx",
        failed_at=RECEIVED,
        succeeded_at=RECEIVED_EARLIER,
    )

    failed = _row(result, "Bill 4004.xls")
    assert failed["is_resent"] is False
    assert failed["overall_status"] == "Not recognized"
    assert "never parsed" in failed["blocked_reason"]


def test_a_failure_with_no_readable_copy_remains_the_one_real_failure():
    """The residue, and the reason for all of the above.

    `P008998 Justificatifs AME2511-019 SUB.xls` arrived in November 2025 and no readable
    copy of it ever followed - its sibling attachment in the same mail parsed fine, so the
    format is not the explanation. Ten months later it is still outstanding, and it has to
    stay visible when the seven resolved failures beside it stop being.
    """
    workbook = "P008998 Justificatifs AME2511-019 SUB.xls"
    result = _build(
        emails=_emails(
            [
                {
                    "email_id": "mail-nov",
                    "subject": "[GM] BOLT General Invoice Raw Data",
                    "date": RECEIVED_EARLIER,
                    "processed_at": RECEIVED_EARLIER,
                    "from_address": "Effy <effy@lgensol.com>",
                    "attachments": workbook,
                }
            ]
        ),
        submissions=_submissions(
            [
                {
                    "email_id": "mail-nov",
                    "filename": workbook,
                    "project": "BOLT",
                    "category1": "GENERAL",
                    "category2": "INVOICE",
                    "route_key": "BOLT_GENERAL_INVOICE",
                    "destination_name": "Bolt Warranty Invoice by Partlink",
                }
            ]
        ),
    )

    row = _row(result, workbook)
    assert row["is_resent"] is False
    assert row["overall_status"] == "Not recognized"


def test_the_extension_is_the_only_part_of_a_filename_treated_as_noise():
    """Two attachments in one PSA mail differ by a single token, and are different files.

    "P006381 1 Justificatifs AME2606-021 SUB" and "P006381 Justificatifs AME2606-021 SUB"
    arrive together. A match loose enough to pair `.xls` with `.xlsx` and also pair those
    two would let one attachment's success excuse the other's failure, which is the same
    false reassurance this change exists to remove - only harder to notice.
    """
    result = _resend_pair(
        failed="P006381 Justificatifs AME2606-021 SUB.xls",
        succeeded="P006381 1 Justificatifs AME2606-021 SUB.xlsx",
        failed_at=RECEIVED_EARLIER,
        succeeded_at=RECEIVED,
    )

    failed = _row(result, "P006381 Justificatifs AME2606-021 SUB.xls")
    assert failed["is_resent"] is False
    assert failed["overall_status"] == "Not recognized"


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
