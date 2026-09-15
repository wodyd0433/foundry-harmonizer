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
# One row per (GM email, spreadsheet attachment), written by the routing transform that
# actually decides which media set a file lands in. It carries the classification the
# router used - project, 구분1, 구분2 and the destination route - so reading it here keeps
# this dataset agreeing with reality instead of re-deriving the taxonomy from the subject
# line and drifting away from it.
GM_INVOICE_NOTIFICATION = "ri.foundry.main.dataset.508ab995-eeb6-4a51-8f3b-f27dcaa661d4"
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

# Each route gets its own chain, because the two media set families do different work.
#
# An Original workbook delivers new claim rows, so it has to be harmonized, loaded into
# the Ontology and validated before ClaimGuard can open it: its journey ends at Validate.
# A Rebilling workbook answers claims that already exist, so harmonization and validation
# belong to the original invoice rather than to this file; its own journey ends when its
# rows are matched into settlement.
#
# A single shared six step chain misreported both ends of this. A finished Original sat
# at "5 of 6" as though something were still outstanding, when settlement depends on the
# customer replying rather than on anything we do. A Rebilling file claimed stages 3 to 5
# that it never passed through, because those counts were read off the invoices it
# referenced - visible in the data as a rebilling workbook parsing 690 rows and then
# reporting 691 harmonized.
ORIGINAL_STAGE_LABELS = {
    1: "1. Email received",
    2: "2. File parsed",
    3: "3. Harmonized",
    4: "4. In Ontology — Explore ready",
    5: "5. Validated — Validate ready",
}
REBILLING_STAGE_LABELS = {
    1: "1. Email received",
    2: "2. File parsed",
    3: "3. Settlement matched",
}
ORIGINAL_STAGE_TOTAL = max(ORIGINAL_STAGE_LABELS)
REBILLING_STAGE_TOTAL = max(REBILLING_STAGE_LABELS)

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

# 구분3, named after the media set family a file is routed into. This is the only
# authoritative signal for it: Original workbooks raise claims, Rebilling workbooks
# answer claims that already exist.
CHANNEL_ORIGINAL = "Original"
CHANNEL_REBILLING = "Rebilling"

# The routing transform appends this to a route key for 구분3 = Rebilling.
REVISED_ROUTE_SUFFIX = "_REVISED"

# Routes this transform can actually observe end to end, because a parsed layer for them
# is wired in as an input above. Everything else is reported as untracked rather than
# failed: a route with no pipeline behind it has not gone wrong, there is simply nothing
# here able to watch it. QDAP is deliberately absent - those workbooks are detail reports
# rather than claim ledgers, so they never produce claims and must not be judged against
# a claim pipeline.
TRACKED_ROUTE_KEYS = (
    "BOLT_GENERAL_INVOICE",
    "VITM_GENERAL_INVOICE",
    "BOLT_GENERAL_INVOICE_REVISED",
)


@dataclass(frozen=True)
class Route:
    """Maps an inbound email to the customer whose pipeline should pick it up."""

    customer_id: str
    subject_pattern: str


GM_CUSTOMER_ID = "GM"

ROUTES = (Route(customer_id=GM_CUSTOMER_ID, subject_pattern=r"(?i)\[\s*gm\s*\]"),)


def _email_base_id(column: str = "email_id") -> pl.Expr:
    """Email identity with the router's attachment-origin suffix removed.

    The router labels a forwarded attachment "<rid>__fwd0" while the mail table calls the
    same mail "<rid>__orig". Joining on the raw value drops precisely the forwarded
    submissions, which is where misrouting is most likely and least visible. Media item
    RIDs never contain "__", so cutting at the first one cannot truncate a real
    identifier.
    """
    return pl.col(column).cast(pl.String).str.replace(r"__.*$", "")


def _classification(notifications: pl.DataFrame) -> pl.DataFrame:
    """The taxonomy the router actually applied, keyed by email and attachment.

    Read rather than re-derived. The subject line is not a reliable signal for this: the
    router also reads the mail body, so a bill sent as "GM OWT Bill 309740 수정본 반영
    부탁드립니다" is correctly routed to the rebilling media set even though the word
    rebilling never appears in its subject.
    """
    project = pl.col("project").cast(pl.String).str.to_uppercase()
    category1 = pl.col("category1").cast(pl.String).str.to_uppercase()
    route_key = pl.col("route_key").cast(pl.String)
    channel = (
        pl.when(route_key.str.ends_with(REVISED_ROUTE_SUFFIX))
        .then(pl.lit(CHANNEL_REBILLING))
        .otherwise(pl.lit(CHANNEL_ORIGINAL))
    )
    # Legacy value, kept so saved filters and views keep resolving. BOLT is the only
    # project with more than one 구분1, so it is the only one that needs that suffix.
    #
    # 구분2 rides along here as a "_QDAP" suffix. That is a workaround, not a design: the
    # OSDK generator currently omits this object type from every SDK it produces, so
    # Category 2 - added with the rest of the taxonomy - cannot be read by the ingestion
    # screen at all, while this field predates the break and still comes through.
    # Carrying 구분2 on a field the screen can actually see is the difference between an
    # operator being able to tell a claim ledger from a detail report and not. Invoice
    # rows keep their existing values, so nothing reading this field today changes
    # behaviour. Drop the suffix once Category 2 is reachable.
    scope = (
        pl.when(project == pl.lit("BOLT"))
        .then(
            pl.when(category1 == pl.lit("ACTION"))
            .then(pl.lit("BOLT_ACTION"))
            .otherwise(pl.lit("BOLT_GENERAL"))
        )
        .otherwise(project)
    )
    scope = (
        pl.when(pl.col("category2").cast(pl.String).str.to_uppercase() == pl.lit("QDAP"))
        .then(scope + pl.lit("_QDAP"))
        .otherwise(scope)
    )
    return notifications.select(
        _email_base_id().alias("_email_base_id"),
        pl.col("filename").cast(pl.String).str.strip_chars().alias("source_filename"),
        project.alias("project"),
        category1.alias("category1"),
        pl.col("category2").cast(pl.String).str.to_uppercase().alias("category2"),
        channel.alias("category3"),
        route_key.alias("route_key"),
        pl.col("destination_name").cast(pl.String).alias("route_name"),
        scope.alias("submission_scope"),
        pl.when(channel == pl.lit(CHANNEL_REBILLING))
        .then(pl.lit(SUBMISSION_REBILLING))
        .otherwise(pl.lit(SUBMISSION_INVOICE))
        .alias("submission_type"),
    ).unique(subset=["_email_base_id", "source_filename"], keep="first")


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


def _submissions(
    emails: pl.DataFrame, notifications: pl.DataFrame, known_filenames: list[str]
) -> pl.DataFrame:
    """One row per (email, spreadsheet attachment) belonging to a routed customer.

    An attachment is kept when the router classified it, when the subject matches a
    route, or when the filename is already known to a customer pipeline. The last two
    clauses are what keep failures visible: a mail the router could not parse never
    reaches a media set at all, so nothing downstream would otherwise report it, and that
    is exactly the case an operator has to chase.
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
            _email_base_id().alias("_email_base_id"),
            routed.alias("_subject_routed"),
            routed_customer.alias("_routed_customer"),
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
        .drop("_attachment")
        .join(
            _classification(notifications),
            on=["_email_base_id", "source_filename"],
            how="left",
        )
        .filter(
            pl.col("route_key").is_not_null()
            | pl.col("_subject_routed")
            | pl.col("source_filename").is_in(known_filenames)
        )
        .with_columns(
            # A missing route means the router could not classify the mail, so the file
            # never entered any media set. Recorded rather than guessed at: inventing a
            # classification here would hide the one failure mode the operator can fix by
            # resending with a correct subject.
            pl.col("route_key").is_not_null().alias("is_classified"),
            pl.col("project").fill_null("UNKNOWN"),
            pl.col("category1").fill_null("UNKNOWN"),
            pl.col("category2").fill_null("UNKNOWN"),
            pl.col("category3").fill_null(CHANNEL_ORIGINAL),
            pl.col("route_name").fill_null("Not routed"),
            pl.col("submission_scope").fill_null("OTHER"),
            pl.col("submission_type").fill_null(SUBMISSION_INVOICE),
        )
        .drop("_email_base_id")
    )


def build_invoice_ingestion_status(
    emails: pl.DataFrame,
    notifications: pl.DataFrame,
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
        _submissions(emails, notifications, known_filenames)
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

    is_rebilling = pl.col("category3") == pl.lit(CHANNEL_REBILLING)

    # A workbook whose customer processed layer is not wired in here still proves it was
    # parsed by virtue of reaching the harmonized table.
    stage_parsed = (pl.col("claim_count_parsed") > 0) | (pl.col("claim_count_harmonized") > 0)
    stage_settlement = pl.col("claim_count_settlement") > 0
    # Harmonize, Ontology and Validate describe what became of the claim rows an Original
    # workbook delivered. A Rebilling workbook delivers no claims of its own - it answers
    # claims raised earlier - so these counts are read off the invoices it references and
    # would overstate its progress. Left false rather than null so the flags stay usable
    # as plain booleans downstream; 구분3 says whether they are meaningful.
    stage_harmonized = ~is_rebilling & (pl.col("claim_count_harmonized") > 0)
    stage_ontology = ~is_rebilling & (pl.col("claim_count_ontology") > 0)
    stage_validated = ~is_rebilling & (pl.col("claim_count_validated") > 0)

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
        pl.coalesce(
            pl.col("_routed_customer"),
            pl.col("_pipeline_customer_id"),
            # The notification table only ever describes GM mail, so anything the router
            # classified is GM even when the subject skipped the [GM] tag.
            pl.when(pl.col("is_classified")).then(pl.lit(GM_CUSTOMER_ID)),
        ).alias("customer_id"),
        pl.when(pl.col("invoice_ids").is_null())
        .then(pl.lit([], dtype=pl.List(pl.String)))
        .otherwise(pl.col("invoice_ids"))
        .alias("invoice_ids"),
        pl.when(pl.col("projects").is_null())
        .then(pl.lit([], dtype=pl.List(pl.String)))
        .otherwise(pl.col("projects"))
        .alias("projects"),
    ).with_columns(
        pl.when(is_rebilling)
        .then(
            pl.when(pl.col("stage_settlement"))
            .then(pl.lit(3))
            .when(pl.col("stage_parsed"))
            .then(pl.lit(2))
            .otherwise(pl.lit(1))
        )
        .otherwise(
            pl.when(pl.col("stage_validated"))
            .then(pl.lit(5))
            .when(pl.col("stage_ontology"))
            .then(pl.lit(4))
            .when(pl.col("stage_harmonized"))
            .then(pl.lit(3))
            .when(pl.col("stage_parsed"))
            .then(pl.lit(2))
            .otherwise(pl.lit(1))
        )
        .cast(pl.Int32)
        .alias("current_stage"),
        pl.when(is_rebilling)
        .then(pl.lit(REBILLING_STAGE_TOTAL))
        .otherwise(pl.lit(ORIGINAL_STAGE_TOTAL))
        .cast(pl.Int32)
        .alias("stage_total"),
    )

    # Position is only meaningful against its own chain, so the label has to be picked
    # from the chain the file is actually on: stage 3 is Harmonized on the Original route
    # and Settlement matched on the Rebilling one.
    stage_name = pl.lit(ORIGINAL_STAGE_LABELS[1])
    for stage, label in ORIGINAL_STAGE_LABELS.items():
        stage_name = (
            pl.when(~is_rebilling & (pl.col("current_stage") == stage))
            .then(pl.lit(label))
            .otherwise(stage_name)
        )
    for stage, label in REBILLING_STAGE_LABELS.items():
        stage_name = (
            pl.when(is_rebilling & (pl.col("current_stage") == stage))
            .then(pl.lit(label))
            .otherwise(stage_name)
        )

    aged_out = pl.col("hours_since_received") > NOT_RECOGNISED_AFTER_HOURS
    # Trust observed data over the declared route: anything the pipeline actually picked
    # up is tracked, whatever it was classified as.
    is_tracked = pl.col("route_key").is_in(list(TRACKED_ROUTE_KEYS)) | pl.col("stage_parsed")
    # Each route finishes somewhere different, and that is the whole point of the split.
    # An Original workbook is done when its claims are validated and can be opened in
    # Validate; settlement comes later and depends on the customer replying, so holding
    # it against the file would report a finished submission as outstanding. A Rebilling
    # workbook is done when its rows are matched into settlement.
    reached_terminal = (
        pl.when(is_rebilling)
        .then(pl.col("stage_settlement"))
        .otherwise(pl.col("stage_validated"))
    )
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
            .when(reached_terminal)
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
            .when(reached_terminal)
            .then(pl.lit(None, dtype=pl.String))
            .when(~pl.col("is_classified"))
            .then(
                pl.lit(
                    "The email could not be classified, so the attachment was never "
                    "routed to a media set. Resend it using the standard subject: "
                    "[GM] {BOLT|VITM|E101A} {General|Action} {Invoice|QDAP} "
                    "{Raw Data|Rebilling}."
                )
            )
            .when(~is_tracked)
            .then(
                pl.concat_str(
                    [
                        pl.lit("Routed to "),
                        pl.col("route_name"),
                        pl.lit(
                            ", which has no ingestion tracking wired in yet. Processing "
                            "may still be running in a separate pipeline."
                        ),
                    ]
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
            .when(is_rebilling)
            .then(
                pl.lit(
                    "Parsed, but its rows have not been matched into settlement yet. "
                    "Check that the invoices it answers are already settled."
                )
            )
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
            # Partitioned by route as well as filename: the same workbook name can arrive
            # on two different routes and they are separate submissions, not resends of
            # one another. Exhibit A-D Q3'25 Revision.xlsx does exactly this, arriving
            # once as BOLT Action Original and once as BOLT Action Rebilling.
            (
                pl.col("received_at")
                == pl.col("received_at")
                .max()
                .over(["customer_id", "source_filename", "route_key"])
            )
            .fill_null(value=False)
            .alias("is_latest_submission"),
        )
        .select(
            "ingestion_pk",
            "customer_id",
            "project",
            "category1",
            "category2",
            "category3",
            "route_key",
            "route_name",
            "is_classified",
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
            "stage_total",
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
    notifications=Input(GM_INVOICE_NOTIFICATION),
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
    notifications: LightweightInput,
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
            notifications=notifications.polars(),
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
