"""Track every customer invoice submission from inbound email to ClaimGuard readiness.

This dataset answers the operator question: "I emailed an invoice - where is it now,
and can I already open it in ClaimGuard (Explore / Validate / Settlement)?"

Stage ladder (the ladder is customer agnostic; only ROUTES and the customer
processed-layer inputs are customer specific):

  1 RECEIVED    the email carrying the attachment landed in the Customer Service mailbox
  2 PARSED      the workbook was parsed into a customer processed layer
  3 HARMONIZED  its rows reached the harmonized claim table and an invoice_id is known
  4 ONTOLOGY    the claims are in the Warranty Claim ontology dataset  -> Explore tab
  5 VALIDATED   validation ran against those claims                   -> Validate tab
  6 SETTLEMENT  a customer settlement / rebilling response was matched -> Settlement tab

Stage 6 is optional for a plain invoice submission: it only becomes reachable once the
customer sends a settlement response, so an invoice that rests at stage 5 is healthy.

Two design rules keep the output trustworthy:

* Readiness is decided by the *presence of the rows themselves* in each stage dataset,
  never by whether a build or schedule succeeded. A green build that produced the wrong
  rows cannot report a false "ready".
* A submission whose flow is not wired into this dataset yet is reported as
  "추적 미지원", never as "인식 실패". Crying wolf would make operators distrust the
  whole screen, so an unknown flow must look different from a real failure.

Scope today is GM BOLT General / VITM, for both first-issue invoices and rebilling
responses. GM BOLT Action and E101A arrive through separate recall/QDAP paths that are
not mapped here yet and are therefore reported as untracked.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import polars as pl
from transforms import expectations as E
from transforms.api import (
    Check,
    Input,
    LightweightInput,
    LightweightOutput,
    Output,
    transform,
)

EMAIL_DATASET = "ri.foundry.main.dataset.6e070145-799f-411a-98d8-db5420ee30f5"
GM_WARRANTY_CLAIM = "ri.foundry.main.dataset.8233b34d-27d7-41f1-8641-12ddd8961b9d"
BOLT_INVOICE_PROCESSED = "ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"
# Pre-deduplication layer. "Was my workbook parsed?" must be answered here: the
# processed layer keeps only one row per transaction, so a workbook that lost the
# dedup tiebreak to a later resend vanishes from it entirely even though it parsed
# perfectly well.
BOLT_INVOICE_STACKED = "ri.foundry.main.dataset.d2407610-34b1-4132-82f7-bfd1c6ada8c0"
BOLT_REBILLING_PARSED = "ri.foundry.main.dataset.5e33b346-d9bb-418b-8b92-2fdb038d5b71"
WARRANTY_CLAIM = "ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"
WARRANTY_CLAIM_CONTESTABLE_COST = "ri.foundry.main.dataset.fea1da43-8dd1-4000-9cbb-8fe6385cbcf5"
AUTOMATIC_SETTLEMENT_ITEM = "ri.foundry.main.dataset.e74588a6-1ccc-4a46-8a98-93aeea7562a3"

OUTPUT_PATH = (
    "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
    "Datasets/Ontology/Invoice Ingestion Status"
)

# GM extraction runs hourly, so an attachment of a tracked flow that is still unparsed
# after three hours has almost certainly been rejected rather than merely queued.
NOT_RECOGNISED_AFTER_HOURS = 3.0

# Only spreadsheet attachments can be invoice workbooks; signatures and logos are noise.
SPREADSHEET_PATTERN = r"(?i)\.xlsx?$"

STAGE_LABELS = {
    1: "1. Email received",
    2: "2. File parsed",
    3: "3. Harmonized",
    4: "4. In Ontology — Explore ready",
    5: "5. Validated — Validate ready",
    6: "6. Settlement matched",
}

STATUS_READY = "Ready"
STATUS_IN_PROGRESS = "In progress"
STATUS_NOT_RECOGNISED = "Not recognized"
STATUS_UNTRACKED = "Not tracked"
# A workbook that parsed but whose every row was replaced by a later send of the same
# bill. Distinct from Not recognized on purpose: nothing went wrong, so the operator
# needs no action, and reporting it as a failure would be a false alarm.
STATUS_SUPERSEDED = "Superseded"

SUBMISSION_INVOICE = "INVOICE"
SUBMISSION_REBILLING = "REBILLING"

# Flows whose end-to-end path is mapped by this transform. Anything else is reported
# as untracked rather than failed.
TRACKED_SCOPES = ("BOLT_GENERAL", "VITM")


@dataclass(frozen=True)
class Route:
    """Maps an inbound email to the customer whose pipeline should pick it up."""

    customer_id: str
    subject_pattern: str


ROUTES = (Route(customer_id="GM", subject_pattern=r"(?i)\[\s*gm\s*\]"),)

# Evaluated in order; the first match wins.
SCOPE_PATTERNS = (
    ("BOLT_ACTION", r"(?i)bolt\s*action"),
    ("E101A", r"(?i)e101a"),
    ("VITM", r"(?i)vitm"),
    ("BOLT_GENERAL", r"(?i)bolt"),
)


def _claim_pk_flag(frame: pl.DataFrame, alias: str) -> pl.DataFrame:
    """Distinct claim_pk keys present in a stage dataset, marked with a boolean flag."""
    return (
        frame.select(pl.col("claim_pk").cast(pl.String))
        .drop_nulls()
        .unique()
        .with_columns(pl.lit(True).alias(alias))
    )


def _claim_state(
    gm_claims: pl.DataFrame,
    ontology_claims: pl.DataFrame,
    contestable: pl.DataFrame,
    settlement_items: pl.DataFrame,
) -> pl.DataFrame:
    """Every harmonized claim with flags for how far down the pipeline it reached."""
    claims = gm_claims.select(
        pl.col("invoice_id").cast(pl.String),
        pl.col("claim_pk").cast(pl.String),
        pl.col("customer_id").cast(pl.String),
        pl.col("project").cast(pl.String),
        pl.col("invoice_date").cast(pl.Date, strict=False),
        pl.col("total_cost_usd").cast(pl.Float64, strict=False),
        pl.col("invoice_filename").cast(pl.String).str.strip_chars().alias("source_filename"),
    ).filter(pl.col("invoice_id").is_not_null())

    return (
        claims.join(_claim_pk_flag(ontology_claims, "_in_ontology"), on="claim_pk", how="left")
        .join(_claim_pk_flag(contestable, "_validated"), on="claim_pk", how="left")
        .join(_claim_pk_flag(settlement_items, "_in_settlement"), on="claim_pk", how="left")
    )


def _file_to_invoice(
    claim_state: pl.DataFrame, rebilling: pl.DataFrame, stacked: pl.DataFrame
) -> pl.DataFrame:
    """Map each source workbook to the invoice IDs it carries.

    Three sources, deliberately unioned rather than ranked. The harmonized claim table
    and the parsed rebilling sheets only know about workbooks that survived
    deduplication, so a bill resent under a new filename erases the earlier send from
    both. The stacked layer predates dedup and still remembers it, which is what lets a
    superseded submission keep reporting the invoice it actually delivered.
    """
    from_stacked = (
        stacked.select(
            pl.col("source_file").cast(pl.String).str.strip_chars().alias("source_filename"),
            pl.col("invoice_id").cast(pl.String),
        )
        .filter(
            pl.col("source_filename").is_not_null()
            & (pl.col("source_filename") != "")
            & pl.col("invoice_id").is_not_null()
        )
    )
    from_invoice = (
        claim_state.select("source_filename", "invoice_id")
        .filter(pl.col("source_filename").is_not_null() & (pl.col("source_filename") != ""))
    )
    from_rebilling = (
        rebilling.select(
            pl.col("source_attachment_name")
            .cast(pl.String)
            .str.strip_chars()
            .alias("source_filename"),
            pl.col("invoice_id").cast(pl.String),
        )
        .filter(
            pl.col("source_filename").is_not_null()
            & (pl.col("source_filename") != "")
            & pl.col("invoice_id").is_not_null()
        )
    )
    return pl.concat(
        [from_stacked, from_invoice, from_rebilling], how="vertical"
    ).unique()


def _invoice_level_state(
    file_to_invoice: pl.DataFrame, claim_state: pl.DataFrame
) -> pl.DataFrame:
    """Per source workbook: its invoice IDs and how far those invoices have travelled.

    Counts are taken at invoice level rather than per file because ClaimGuard readiness
    is a property of the invoice: when a corrected workbook supersedes an earlier one,
    what the operator needs to know is the current state of the invoice itself.
    """
    joined = file_to_invoice.join(
        claim_state.drop("source_filename"), on="invoice_id", how="left"
    )
    return joined.group_by("source_filename").agg(
        pl.col("customer_id").drop_nulls().first().alias("_pipeline_customer_id"),
        pl.col("project").drop_nulls().unique().sort().alias("projects"),
        pl.col("invoice_id").drop_nulls().unique().sort().alias("invoice_ids"),
        pl.col("invoice_date").min().alias("invoice_date"),
        pl.col("claim_pk").n_unique().alias("claim_count_harmonized"),
        pl.col("_in_ontology").fill_null(False).sum().alias("claim_count_ontology"),
        pl.col("_validated").fill_null(False).sum().alias("claim_count_validated"),
        pl.col("_in_settlement").fill_null(False).sum().alias("claim_count_settlement"),
        pl.col("total_cost_usd").sum().alias("total_cost_usd"),
    )


def _row_counts_per_file(frames: list[pl.DataFrame], alias: str) -> pl.DataFrame:
    """Count rows attributed to each source workbook across the given layers."""
    return (
        pl.concat(frames, how="vertical")
        .filter(pl.col("source_filename").is_not_null() & (pl.col("source_filename") != ""))
        .with_columns(pl.lit(1, dtype=pl.Int64).alias("_row"))
        .group_by("source_filename")
        .agg(pl.col("_row").sum().alias(alias))
    )


def _parsed_counts(stacked: pl.DataFrame, rebilling: pl.DataFrame) -> pl.DataFrame:
    """Rows parsed out of each workbook, before deduplication.

    This answers "was my file read at all?", so it must come from the pre-dedup layer.
    """
    return _row_counts_per_file(
        [
            stacked.select(
                pl.col("source_file").cast(pl.String).str.strip_chars().alias("source_filename")
            ),
            rebilling.select(
                pl.col("source_attachment_name")
                .cast(pl.String)
                .str.strip_chars()
                .alias("source_filename")
            ),
        ],
        "claim_count_parsed",
    )


def _current_counts(bolt_processed: pl.DataFrame, rebilling: pl.DataFrame) -> pl.DataFrame:
    """Rows still attributed to each workbook after deduplication.

    A workbook with parsed rows but no current rows was entirely replaced by a later
    send of the same bill.
    """
    return _row_counts_per_file(
        [
            bolt_processed.select(
                pl.col("source_file").cast(pl.String).str.strip_chars().alias("source_filename")
            ),
            rebilling.select(
                pl.col("source_attachment_name")
                .cast(pl.String)
                .str.strip_chars()
                .alias("source_filename")
            ),
        ],
        "claim_count_current",
    )


def _submissions(emails: pl.DataFrame, known_filenames: list[str]) -> pl.DataFrame:
    """One row per (email, spreadsheet attachment) belonging to a routed customer.

    An attachment is kept when either the subject matches a route (so submissions that
    never parsed remain visible as failures) or the filename is already known to a
    customer pipeline (so unconventional subject lines are not silently dropped).
    """
    subject = pl.col("subject").cast(pl.String).fill_null("")
    routed = pl.lit(False)
    routed_customer = pl.lit(None, dtype=pl.String)
    for route in ROUTES:
        matches = subject.str.contains(route.subject_pattern)
        routed = routed | matches
        routed_customer = (
            pl.when(matches).then(pl.lit(route.customer_id)).otherwise(routed_customer)
        )

    scope = pl.lit("OTHER")
    for scope_name, pattern in reversed(SCOPE_PATTERNS):
        scope = pl.when(subject.str.contains(pattern)).then(pl.lit(scope_name)).otherwise(scope)

    submission_type = (
        pl.when(subject.str.contains(r"(?i)rebilling"))
        .then(pl.lit(SUBMISSION_REBILLING))
        .otherwise(pl.lit(SUBMISSION_INVOICE))
    )

    from_address = pl.col("from_address").cast(pl.String).fill_null("")
    return (
        emails.select(
            pl.col("email_id").cast(pl.String),
            # A handful of archived mails carry no send date; the ingestion time is the
            # closest honest substitute and keeps ordering and ageing well defined.
            pl.coalesce(
                pl.col("date").cast(pl.Datetime("us"), strict=False),
                pl.col("processed_at").cast(pl.Datetime("us"), strict=False),
            ).alias("received_at"),
            pl.col("processed_at")
            .cast(pl.Datetime("us"), strict=False)
            .alias("email_processed_at"),
            subject.alias("email_subject"),
            pl.coalesce(from_address.str.extract(r"<([^>]+)>", 1), from_address).alias(
                "sender_address"
            ),
            pl.coalesce(
                from_address.str.extract(r'^"([^"]+)"', 1),
                from_address.str.extract(r"^([^<]+)<", 1).str.strip_chars(),
                from_address,
            ).alias("sender_name"),
            routed.alias("_subject_routed"),
            routed_customer.alias("_routed_customer"),
            scope.alias("submission_scope"),
            submission_type.alias("submission_type"),
            # Filenames never contain ", " in practice, so collapsing the separator
            # first keeps a literal split safe.
            pl.col("attachments")
            .cast(pl.String)
            .fill_null("")
            .str.replace_all(r",\s+", ",")
            .str.split(",")
            .alias("_attachment"),
        )
        .explode("_attachment")
        .with_columns(
            pl.col("_attachment").cast(pl.String).str.strip_chars().alias("source_filename")
        )
        .filter(pl.col("source_filename").str.contains(SPREADSHEET_PATTERN))
        .filter(pl.col("_subject_routed") | pl.col("source_filename").is_in(known_filenames))
        .drop("_attachment")
    )


def build_invoice_ingestion_status(
    emails: pl.DataFrame,
    gm_claims: pl.DataFrame,
    bolt_processed: pl.DataFrame,
    stacked: pl.DataFrame,
    rebilling: pl.DataFrame,
    ontology_claims: pl.DataFrame,
    contestable: pl.DataFrame,
    settlement_items: pl.DataFrame,
    now: datetime,
) -> pl.DataFrame:
    """Join each emailed workbook to how far it has travelled through the pipeline."""
    claim_state = _claim_state(gm_claims, ontology_claims, contestable, settlement_items)
    file_to_invoice = _file_to_invoice(claim_state, rebilling, stacked)
    invoice_state = _invoice_level_state(file_to_invoice, claim_state)
    parsed = _parsed_counts(stacked, rebilling)
    current = _current_counts(bolt_processed, rebilling)

    known_filenames = (
        pl.concat(
            [invoice_state.select("source_filename"), parsed.select("source_filename")],
            how="vertical",
        )
        .unique()
        .get_column("source_filename")
        .to_list()
    )

    joined = (
        _submissions(emails, known_filenames)
        .join(invoice_state, on="source_filename", how="left")
        .join(parsed, on="source_filename", how="left")
        .join(current, on="source_filename", how="left")
        .with_columns(
            pl.col("claim_count_current").fill_null(0).cast(pl.Int64),
            pl.col("claim_count_harmonized").fill_null(0).cast(pl.Int64),
            pl.col("claim_count_ontology").fill_null(0).cast(pl.Int64),
            pl.col("claim_count_validated").fill_null(0).cast(pl.Int64),
            pl.col("claim_count_settlement").fill_null(0).cast(pl.Int64),
            pl.col("claim_count_parsed").fill_null(0).cast(pl.Int64),
            pl.col("total_cost_usd").fill_null(0.0).cast(pl.Float64),
        )
    )

    stage_harmonized = pl.col("claim_count_harmonized") > 0
    stage_ontology = pl.col("claim_count_ontology") > 0
    stage_validated = pl.col("claim_count_validated") > 0
    stage_settlement = pl.col("claim_count_settlement") > 0
    # A workbook whose customer processed layer is not wired in here still proves it was
    # parsed by virtue of reaching the harmonized table.
    stage_parsed = (pl.col("claim_count_parsed") > 0) | stage_harmonized

    hours_since_received = (
        (pl.lit(now).cast(pl.Datetime("us")) - pl.col("received_at")).dt.total_minutes() / 60.0
    )

    staged = joined.with_columns(
        pl.lit(True).alias("stage_received"),
        stage_parsed.alias("stage_parsed"),
        stage_harmonized.alias("stage_harmonized"),
        stage_ontology.alias("stage_ontology"),
        stage_validated.alias("stage_validated"),
        stage_settlement.alias("stage_settlement"),
        hours_since_received.cast(pl.Float64).alias("hours_since_received"),
        pl.coalesce(pl.col("_routed_customer"), pl.col("_pipeline_customer_id")).alias(
            "customer_id"
        ),
        pl.when(pl.col("invoice_ids").is_null())
        .then(pl.lit([], dtype=pl.List(pl.String)))
        .otherwise(pl.col("invoice_ids"))
        .alias("invoice_ids"),
        pl.when(pl.col("projects").is_null())
        .then(pl.lit([], dtype=pl.List(pl.String)))
        .otherwise(pl.col("projects"))
        .alias("projects"),
    ).with_columns(
        pl.when(pl.col("stage_settlement"))
        .then(pl.lit(6))
        .when(pl.col("stage_validated"))
        .then(pl.lit(5))
        .when(pl.col("stage_ontology"))
        .then(pl.lit(4))
        .when(pl.col("stage_harmonized"))
        .then(pl.lit(3))
        .when(pl.col("stage_parsed"))
        .then(pl.lit(2))
        .otherwise(pl.lit(1))
        .cast(pl.Int32)
        .alias("current_stage"),
    )

    stage_name = pl.lit(STAGE_LABELS[1])
    for stage, label in STAGE_LABELS.items():
        stage_name = (
            pl.when(pl.col("current_stage") == stage).then(pl.lit(label)).otherwise(stage_name)
        )

    aged_out = pl.col("hours_since_received") > NOT_RECOGNISED_AFTER_HOURS
    # Trust observed data over the subject line: anything the pipeline actually picked up
    # is tracked, whatever its subject said.
    is_tracked = pl.col("submission_scope").is_in(list(TRACKED_SCOPES)) | pl.col("stage_parsed")
    # Parsed fine, but every row was replaced by a later send of the same bill. Reported
    # ahead of Ready because the operator asked about this file, not only about the
    # invoice: they need to know this particular send is no longer the live one.
    is_superseded = (pl.col("claim_count_parsed") > 0) & (pl.col("claim_count_current") == 0)

    return (
        staged.with_columns(
            stage_name.alias("current_stage_name"),
            is_tracked.alias("is_tracked_flow"),
            is_superseded.alias("is_superseded"),
            pl.when(is_superseded)
            .then(pl.lit(STATUS_SUPERSEDED))
            .when(pl.col("stage_validated"))
            .then(pl.lit(STATUS_READY))
            .when(~is_tracked)
            .then(pl.lit(STATUS_UNTRACKED))
            .when(~pl.col("stage_parsed") & aged_out)
            .then(pl.lit(STATUS_NOT_RECOGNISED))
            .otherwise(pl.lit(STATUS_IN_PROGRESS))
            .alias("overall_status"),
            pl.when(is_superseded)
            .then(
                pl.lit(
                    "Parsed, then fully replaced by a later send of the same bill. "
                    "No action needed - check the invoice itself for its current state."
                )
            )
            .when(pl.col("stage_validated"))
            .then(pl.lit(None, dtype=pl.String))
            .when(~is_tracked)
            .then(
                pl.lit(
                    "This submission route is not wired into ingestion tracking yet "
                    "(GM BOLT Action, E101A). Processing may still be running in a "
                    "separate pipeline."
                )
            )
            .when(~pl.col("stage_parsed") & aged_out)
            .then(
                pl.lit(
                    "The attachment was never parsed. Check the file format, the sheet "
                    "structure, or the email subject convention."
                )
            )
            .when(~pl.col("stage_parsed"))
            .then(pl.lit("Waiting for the extraction pipeline. GM extraction runs hourly."))
            .when(~pl.col("stage_harmonized"))
            .then(
                pl.lit(
                    "Parsed, but dropped during harmonization. The mapping rules need "
                    "review."
                )
            )
            .when(~pl.col("stage_ontology"))
            .then(pl.lit("Waiting to load into the Ontology."))
            .otherwise(pl.lit("Waiting for validation."))
            .alias("blocked_reason"),
            pl.col("stage_ontology").alias("is_explore_ready"),
            pl.col("stage_validated").alias("is_validate_ready"),
            pl.col("stage_settlement").alias("is_settlement_ready"),
            pl.col("invoice_ids").list.join(", ").alias("invoice_id_display"),
            pl.concat_str(
                [
                    pl.col("customer_id").fill_null("UNKNOWN"),
                    pl.col("email_id"),
                    pl.col("source_filename"),
                ],
                separator="|",
            ).alias("ingestion_pk"),
            pl.lit(now).cast(pl.Datetime("us")).alias("status_computed_at"),
        )
        .with_columns(
            (
                pl.col("received_at")
                == pl.col("received_at").max().over(["customer_id", "source_filename"])
            )
            .fill_null(value=False)
            .alias("is_latest_submission"),
        )
        .select(
            "ingestion_pk",
            "customer_id",
            "submission_type",
            "submission_scope",
            "is_tracked_flow",
            "is_superseded",
            "projects",
            "source_filename",
            "invoice_ids",
            "invoice_id_display",
            "invoice_date",
            "email_id",
            "email_subject",
            "sender_name",
            "sender_address",
            "received_at",
            "email_processed_at",
            "is_latest_submission",
            "current_stage",
            "current_stage_name",
            "overall_status",
            "blocked_reason",
            "stage_received",
            "stage_parsed",
            "stage_harmonized",
            "stage_ontology",
            "stage_validated",
            "stage_settlement",
            "is_explore_ready",
            "is_validate_ready",
            "is_settlement_ready",
            "claim_count_parsed",
            "claim_count_current",
            "claim_count_harmonized",
            "claim_count_ontology",
            "claim_count_validated",
            "claim_count_settlement",
            "total_cost_usd",
            "hours_since_received",
            "status_computed_at",
        )
        .sort(["received_at", "source_filename"], descending=[True, False])
    )


@transform.using(
    output=Output(
        OUTPUT_PATH,
        checks=[
            Check(
                E.primary_key("ingestion_pk"),
                "Invoice Ingestion Status PK",
                on_error="FAIL",
            ),
            Check(
                E.col("overall_status").non_null(),
                "Overall status always resolved",
                on_error="FAIL",
            ),
        ],
    ),
    emails=Input(EMAIL_DATASET),
    gm_claims=Input(GM_WARRANTY_CLAIM),
    bolt_processed=Input(BOLT_INVOICE_PROCESSED),
    stacked=Input(BOLT_INVOICE_STACKED),
    rebilling=Input(BOLT_REBILLING_PARSED),
    ontology_claims=Input(WARRANTY_CLAIM),
    contestable=Input(WARRANTY_CLAIM_CONTESTABLE_COST),
    settlement_items=Input(AUTOMATIC_SETTLEMENT_ITEM),
)
def compute(
    output: LightweightOutput,
    emails: LightweightInput,
    gm_claims: LightweightInput,
    bolt_processed: LightweightInput,
    stacked: LightweightInput,
    rebilling: LightweightInput,
    ontology_claims: LightweightInput,
    contestable: LightweightInput,
    settlement_items: LightweightInput,
) -> None:
    output.write_table(
        build_invoice_ingestion_status(
            emails=emails.polars(),
            gm_claims=gm_claims.polars(),
            bolt_processed=bolt_processed.polars(),
            stacked=stacked.polars(),
            rebilling=rebilling.polars(),
            ontology_claims=ontology_claims.polars(),
            contestable=contestable.polars(),
            settlement_items=settlement_items.polars(),
            now=datetime.now(timezone.utc).replace(tzinfo=None),
        )
    )
