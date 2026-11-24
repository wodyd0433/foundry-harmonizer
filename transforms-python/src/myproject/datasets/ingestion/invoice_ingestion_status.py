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

Four design rules keep the output trustworthy:

* Readiness is decided by the *presence of the rows themselves* in each stage dataset,
  never by whether a build or schedule succeeded. A green build that produced the wrong
  rows cannot report a false "ready".
* A submission whose flow is not wired into this dataset yet is reported as
  "추적 미지원", never as "인식 실패". Crying wolf would make operators distrust the
  whole screen, so an unknown flow must look different from a real failure.
* A file that was never going to climb the ladder is not measured against it. A QDAP
  warranty detail report raises no claims by design, so it reports "Info only" and is
  judged on what it is rather than on how far it got.
* A failure somebody has already dealt with stops asking to be dealt with. Where the same
  attachment arrived again later and was read, the earlier send reports "Resent" rather
  than "인식 실패": the errand is done, and a screen that keeps asking for finished work
  teaches operators to ignore the one request that is real.

Scope today is GM BOLT General / VITM, for both first-issue invoices and rebilling
responses, plus PSA RMA invoices. GM BOLT Action and E101A parse into separate recall
paths that are not mapped here, so their Original submissions are still reported as
untracked. Their Revised ones are not: a settlement outcome records the workbook it was
built from, which is direct evidence that the file reached the settlement stage, and no
customer parse layer has to be wired in to read it.

Nothing below names a customer's datasets. What arrived comes from the ingestion contract
in `submissions.py`, and how far it got comes from the per-customer layer registry in
`stages.py`; the twelve customers still to come should each cost one adapter and one
registry entry. Two places still know a specific customer on purpose, and both are marked
where they appear: the subject-line discovery net for mail no adapter claimed, which only
GM's subject convention is disciplined enough to support, and GM's resend instructions.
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

from myproject.datasets.ingestion import contract, stages

EMAIL_DATASET = "ri.foundry.main.dataset.6e070145-799f-411a-98d8-db5420ee30f5"
# One row per (GM email, spreadsheet attachment), written by the routing transform that
# actually decides which media set a file lands in. It carries the classification the
# router used - project, 구분1, 구분2 and the destination route - so reading it here keeps
# this dataset agreeing with reality instead of re-deriving the taxonomy from the subject
# line and drifting away from it.
INGESTION_SUBMISSION = (
    "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
    "Datasets/Ontology/Ingestion/Ingestion Submission"
)
GM_WARRANTY_CLAIM = "ri.foundry.main.dataset.8233b34d-27d7-41f1-8641-12ddd8961b9d"
BOLT_INVOICE_PROCESSED = "ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"
# Pre-deduplication layer. "Was my workbook parsed?" must be answered here: the
# processed layer keeps only one row per transaction, so a workbook that lost the
# dedup tiebreak to a later resend vanishes from it entirely even though it parsed
# perfectly well.
BOLT_INVOICE_STACKED = "ri.foundry.main.dataset.d2407610-34b1-4132-82f7-bfd1c6ada8c0"
BOLT_REBILLING_PARSED = "ri.foundry.main.dataset.5e33b346-d9bb-418b-8b92-2fdb038d5b71"
GM_OWT_SETTLEMENT = "ri.foundry.main.dataset.f9b80669-e1fe-44d9-ad0c-8c13a49d4fcc"
# create_owt_settlement_table 이 BOLT General 재청구 반영 행에 기록하는 값.
REBILLING_MATCH_METHOD = "REBILLING_TRANSACTION_ID"
SCOPE_BOLT_GENERAL = "BOLT_GENERAL"
# PSA's harmonized claims, carrying the invoice workbook in invoice_filename exactly as
# GM's do. The two are separate tables only because each customer harmonizes separately;
# from here down they are the same shape, which is what makes one ladder serve both.
PSA_WARRANTY_CLAIM = "ri.foundry.main.dataset.f32582a0-5dbd-4ea4-b3c3-7ff9c1481726"
# PSA's parsed layer. It records a file it could not open as a row carrying a
# parse_warning rather than dropping it, so this dataset holds both claims and failures;
# stages.py says how to tell them apart, and the failures are the interesting half.
PSA_INVOICE_RMA_CLAIMS_EMAIL = "ri.foundry.main.dataset.18d31bda-aec3-4fc8-aefb-70f2bb5bac75"
WARRANTY_CLAIM = "ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"
WARRANTY_CLAIM_CONTESTABLE_COST = "ri.foundry.main.dataset.fea1da43-8dd1-4000-9cbb-8fe6385cbcf5"
AUTOMATIC_SETTLEMENT_ITEM = "ri.foundry.main.dataset.e74588a6-1ccc-4a46-8a98-93aeea7562a3"
# The settlement outcome itself, read for one field the Items do not carry: the source
# reference, which names the workbook the outcome was built from. That is the only way to
# tell that a Revised submission finished when its customer's parse layer is not wired in
# here - and it is stronger evidence than a parse layer would be, because it says the rows
# were not merely read but matched.
AUTOMATIC_SETTLEMENT = "ri.foundry.main.dataset.ad8edb26-21a7-4c7d-8b95-a1f3c4c7f26a"

OUTPUT_PATH = (
    "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
    "Datasets/Ontology/Invoice Ingestion Status"
)

# An attachment of a tracked flow still unparsed after three hours has almost certainly
# been rejected rather than merely queued.
#
# The figure comes from GM, whose extraction runs hourly, and is applied to every customer
# because no other cadence is documented. It has no effect on anything in the data today -
# every unparsed submission is months old - but it is a GM number wearing a shared name, so
# it belongs in stages.py the moment a customer's real cadence is known.
NOT_RECOGNISED_AFTER_HOURS = 3.0

# Only spreadsheet attachments can be invoice workbooks; signatures and logos are noise.
SPREADSHEET_PATTERN = r"(?i)\.xlsx?$"

# Each settlement adapter names its evidence in its own dialect, so recovering a workbook
# name means tolerating all of them rather than picking one. GM's OWT adapter records
# "20260902T074446000000Z__01a06114-...__Exhibit A-D_LG Bolt Invoice_Q3'25.xlsx"; FCA's
# and PSA's record the bare filename; HKMC's records a billing period ("HQ_202504") and
# names no file at all. Stripping the prefix where there is one, then keeping only values
# that still look like a spreadsheet, resolves all three without a per-adapter branch -
# HKMC's period codes fall out at the spreadsheet filter rather than being special-cased.
SETTLEMENT_REFERENCE_PREFIX = r"^\d{8}T\d+Z__[0-9A-Za-z-]+__"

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
# A detail report has no chain to climb. Reporting one as "1 of 5" invents four rungs it
# was never going to reach and puts a healthy file at the bottom of a progress bar.
INFO_ONLY_STAGE_LABELS = {
    1: "1. Email received",
}
ORIGINAL_STAGE_TOTAL = max(ORIGINAL_STAGE_LABELS)
REBILLING_STAGE_TOTAL = max(REBILLING_STAGE_LABELS)
INFO_ONLY_STAGE_TOTAL = max(INFO_ONLY_STAGE_LABELS)

STATUS_READY = "Ready"
STATUS_IN_PROGRESS = "In progress"
STATUS_NOT_RECOGNISED = "Not recognized"
STATUS_UNTRACKED = "Not tracked"
# A workbook that parsed but whose every row was replaced by a later send of the same
# bill. Distinct from Not recognized on purpose: nothing went wrong, so the operator
# needs no action, and reporting it as a failure would be a false alarm.
STATUS_SUPERSEDED = "Superseded"
# A workbook that never parsed, but whose document arrived again later and did.
#
# Distinct from both of its neighbours, and the distinction is the point. Not recognized
# says "go and chase this file"; Superseded says "a newer version of this bill replaced
# it". Neither is true here: the file did fail, and nobody replaced the bill - the same
# document was simply sent again in a form the parser could read. Somebody already ran the
# errand.
#
# Seven of the nine failures on screen were this, six of them PSA `.xls` attachments that
# arrived again as `.xlsx` within hours. Reporting them as failures meant the screen kept
# asking for work that was done weeks ago, which is the surest way to teach an operator to
# stop reading a colour.
#
# Kept as its own status rather than folded into Superseded because the failure is worth
# remembering: seven `.xls` files failing and being resent is evidence of a format problem
# at the sending end, and collapsing it into "replaced by a later send" would erase the
# only trace of it.
STATUS_RESENT = "Resent"
# A workbook that is not a claim ledger at all, and so is never judged against the claim
# pipeline.
#
# A QDAP warranty detail report supplements an invoice with what its ledger leaves out. It
# raises no claims by design, which makes every rung above Received unreachable for it and
# every verdict about its progress meaningless. Until now it fell through to Not tracked,
# and only because its route happens to have no stages mapped - the moment one did, a
# perfectly healthy detail report would have started reporting Not recognized, a failure
# that never happened. Deciding this on 구분2 rather than on the route says what is
# actually true about the file.
STATUS_INFO_ONLY = "Info only"

# 구분2. A claim ledger raises claims; a QDAP detail report explains them.
CATEGORY2_QDAP = "QDAP"

SUBMISSION_INVOICE = "INVOICE"
SUBMISSION_REBILLING = "REBILLING"

# 구분3. Original submissions raise claims; the other kind answers claims that already
# exist.
#
# The second is named "Revised", not "Rebilling". Customers say it differently in
# conversation - GM rebilling, HKMC revised invoice, PSA final invoice - but it is one
# concept, and the data already settled on this word: GM's own route keys end in
# "_REVISED" and HKMC's settlement adapter is named hkmc-vaatz-revised-invoice. Carrying
# fourteen synonyms for one thing would mean every consumer learning all of them.
CHANNEL_ORIGINAL = contract.FLOW_ORIGINAL
CHANNEL_REBILLING = contract.FLOW_REVISED

@dataclass(frozen=True)
class Route:
    """Finds mail that the adapters did not classify, so failures stay visible.

    This is a discovery net, not a classifier: a mail its customer's router could not read
    never reaches a media set, so no adapter reports it and nothing else downstream would
    show it at all. That is exactly the case an operator has to chase, which is why a
    subject-line rule earns its place here and nowhere else.

    It is GM-only because GM's subject convention is the only one in the estate with any
    discipline behind it. PSA's mails arrive as "RMA 2026-09", "PSA 8월 invoice",
    "PSA invocie 6월" and "August warranty 2026" - a rule loose enough to catch those would
    catch half the mailbox. PSA submissions are found by their attachments instead, which
    means a PSA invoice sent under a name its parser does not recognise is invisible here.
    Recorded as a known gap rather than papered over with a guess.
    """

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


def _classification(submissions: pl.DataFrame) -> pl.DataFrame:
    """The taxonomy each customer's adapter reported, keyed by email and attachment.

    Read rather than re-derived. The subject line is not a reliable signal for this: GM's
    router also reads the mail body, so a bill sent as "GM OWT Bill 309740 수정본 반영
    부탁드립니다" is correctly routed to the rebilling media set even though the word
    rebilling never appears in its subject.

    Reads the ingestion contract rather than one customer's notification table, so adding
    a customer is adding an adapter and nothing here changes. Project, 구분1 and 구분2 are
    null for customers whose intake does not record them - today that is everyone except
    GM - and null is carried through rather than guessed at.
    """
    project = pl.col("project").cast(pl.String).str.to_uppercase()
    category1 = pl.col("category1").cast(pl.String).str.to_uppercase()
    route_key = pl.col("route_key").cast(pl.String)
    # 구분3 now arrives already decided, as the contract's flow. Each customer's adapter
    # works it out from its own intake, so this transform no longer needs to know that GM
    # happens to encode it as a "_REVISED" suffix on the route key and that the next
    # customer will encode it some other way.
    channel = pl.col("flow").cast(pl.String)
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
    return submissions.select(
        # Already normalised by the adapter, which is where knowledge of one router's
        # suffix habits belongs.
        pl.col("email_base_id").alias("_email_base_id"),
        pl.col("source_filename").cast(pl.String).str.strip_chars().alias("source_filename"),
        pl.col("customer_id").cast(pl.String).alias("_classified_customer"),
        project.alias("project"),
        category1.alias("category1"),
        pl.col("category2").cast(pl.String).str.to_uppercase().alias("category2"),
        channel.alias("category3"),
        route_key.alias("route_key"),
        pl.col("route_name").cast(pl.String).alias("route_name"),
        scope.alias("submission_scope"),
        pl.when(channel == pl.lit(CHANNEL_REBILLING))
        .then(pl.lit(SUBMISSION_REBILLING))
        .otherwise(pl.lit(SUBMISSION_INVOICE))
        .alias("submission_type"),
        # Survives the join as the marker for "an adapter accounted for this attachment".
        # Classification used to mean "the router recorded a route", which was true for GM
        # and false for every intake that records no destination - PSA's submissions would
        # all have been reported as mail the router could not read.
        pl.lit(True).alias("_has_contract"),
    ).unique(subset=["_email_base_id", "source_filename"], keep="first")


def _claim_pk_flag(frame: pl.DataFrame, alias: str) -> pl.DataFrame:
    """Distinct claim_pk keys present in a stage dataset, marked with a boolean flag."""
    return (
        frame.select(pl.col("claim_pk").cast(pl.String))
        .drop_nulls()
        .unique()
        .with_columns(pl.lit(True).alias(alias))
    )


def _settlement_workbooks(
    settlements: pl.DataFrame, settlement_items: pl.DataFrame
) -> pl.DataFrame:
    """Workbooks a customer settlement outcome was built from, with their matched claims.

    Every other rung is read by following a workbook down through its customer's parse
    and harmonize layers. A Revised submission on a route with no such layer wired in here
    has nothing to follow, which is why GM's recall rebilling files reported "추적 미지원"
    while their settlements sat finished in the Ontology - 1,376 and 4,598 items matched,
    247 of them already waiting on a reviewer, none of it visible on the screen that
    exists to say where a submission got to.

    The outcome names its own source, so it can be read from the other end instead. That
    is a stronger statement than a parse layer makes: a parsed row was read, whereas a
    settlement Item was read *and* matched against the invoice it answers.

    Counting claims here rather than only setting a flag keeps the count column honest.
    Following the invoice would need the Invoice table joined in to translate settlement
    keys into the invoice_id the rest of this dataset speaks, so the Items are counted
    directly and the figure means what it says: claims of this workbook present in
    settlement.
    """
    workbooks = (
        settlements.filter(pl.col("is_current").fill_null(value=False))
        .select(
            pl.col("automatic_settlement_pk").cast(pl.String),
            pl.col("source_reference_id")
            .cast(pl.String)
            .str.replace(SETTLEMENT_REFERENCE_PREFIX, "")
            .str.strip_chars()
            .alias("source_filename"),
        )
        .filter(pl.col("source_filename").str.contains(SPREADSHEET_PATTERN))
    )
    return (
        workbooks.join(
            settlement_items.select(
                pl.col("automatic_settlement_pk").cast(pl.String),
                pl.col("claim_pk").cast(pl.String),
            ),
            on="automatic_settlement_pk",
            how="left",
        )
        .group_by("source_filename")
        .agg(pl.col("claim_pk").drop_nulls().n_unique().alias("_settlement_claims"))
        .with_columns(pl.lit(True).alias("_settlement_workbook"))
    )


def _claim_state(
    harmonized: list[pl.DataFrame],
    ontology_claims: pl.DataFrame,
    contestable: pl.DataFrame,
    settlement_items: pl.DataFrame,
) -> pl.DataFrame:
    """Every harmonized claim with flags for how far down the pipeline it reached.

    One frame per customer, because each customer harmonizes into its own table before the
    merged one picks them all up. They are stacked rather than ranked: a claim belongs to
    exactly one customer, so there is nothing to resolve between them.
    """
    claims = pl.concat(
        [
            frame.select(
                pl.col("invoice_id").cast(pl.String),
                pl.col("claim_pk").cast(pl.String),
                pl.col("customer_id").cast(pl.String),
                pl.col("project").cast(pl.String),
                pl.col("invoice_date").cast(pl.Date, strict=False),
                pl.col("total_cost_usd").cast(pl.Float64, strict=False),
                pl.col("invoice_filename")
                .cast(pl.String)
                .str.strip_chars()
                .alias("source_filename"),
            )
            for frame in harmonized
        ],
        how="vertical",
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


def _layer_filenames(
    frames: dict[str, pl.DataFrame], layers: tuple[stages.ClaimLayer, ...]
) -> list[pl.DataFrame]:
    """One filename column per declared layer, with failed-parse records removed.

    A parser that records a file it could not open as a row is doing the right thing - the
    failure is written down instead of vanishing - but those rows are not claims. Counting
    them would report a workbook that could not be opened at all as parsed, which is the
    precise inversion of what this dataset is for. PSA has thirteen of them today, all
    MediaItemNotFound on `.xls` attachments.
    """
    selected = []
    for layer in layers:
        frame = frames[layer.input_name]
        error = (
            pl.col(layer.parse_error_column).cast(pl.String)
            if layer.parse_error_column
            else pl.lit(None, dtype=pl.String)
        )
        selected.append(
            frame.select(
                pl.col(layer.filename_column)
                .cast(pl.String)
                .str.strip_chars()
                .alias("source_filename"),
                error.alias("_parse_error"),
            )
            .filter(
                pl.col("_parse_error").is_null()
                | ~pl.col("_parse_error").str.starts_with(layer.parse_error_prefix)
            )
            .drop("_parse_error")
        )
    return selected


def _parsed_counts(frames: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Rows parsed out of each workbook, before deduplication.

    This answers "was my file read at all?", so it must come from the pre-dedup layer.
    """
    return _row_counts_per_file(
        _layer_filenames(frames, stages.parsed_layers()), "claim_count_parsed"
    )


def _current_counts(frames: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Rows still attributed to each workbook after deduplication.

    A workbook with parsed rows but no current rows was entirely replaced by a later
    send of the same bill.
    """
    return _row_counts_per_file(
        _layer_filenames(frames, stages.current_layers()), "claim_count_current"
    )


def _submissions(
    emails: pl.DataFrame, contract_submissions: pl.DataFrame, known_filenames: list[str]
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
            _classification(contract_submissions),
            on=["_email_base_id", "source_filename"],
            how="left",
        )
        .filter(
            # Kept when an adapter accounted for it, when the subject matches a discovery
            # route, or when a customer pipeline already knows the filename. The last two
            # are what keep failures visible; the first used to be "the router recorded a
            # route", which silently excluded every intake that records no destination.
            pl.col("_has_contract").fill_null(value=False)
            | pl.col("_subject_routed")
            | pl.col("source_filename").is_in(known_filenames)
        )
        .with_columns(
            # A missing route means the router could not classify the mail, so the file
            # never entered any media set. Recorded rather than guessed at: inventing a
            # classification here would hide the one failure mode the operator can fix by
            # resending with a correct subject.
            pl.col("_has_contract").fill_null(value=False).alias("is_classified"),
            pl.col("project").fill_null("UNKNOWN"),
            pl.col("category1").fill_null("UNKNOWN"),
            pl.col("category2").fill_null("UNKNOWN"),
            pl.col("category3").fill_null(CHANNEL_ORIGINAL),
            # "Not routed" is a fault; "No destination recorded" is not. An adapter that
            # classified a submission without naming a route did so because its customer's
            # intake has no destination to name, and showing that as a routing failure
            # would put every PSA submission on the operator's list of things to chase.
            pl.when(pl.col("route_name").is_not_null())
            .then(pl.col("route_name"))
            .when(pl.col("_has_contract").fill_null(value=False))
            .then(pl.lit("No destination recorded"))
            .otherwise(pl.lit("Not routed"))
            .alias("route_name"),
            pl.col("submission_scope").fill_null("OTHER"),
            pl.col("submission_type").fill_null(SUBMISSION_INVOICE),
        )
        .drop("_email_base_id")
    )


def _owt_rebilling_reflected(owt_settlement: pl.DataFrame) -> pl.DataFrame:
    """BOLT General 재청구가 Settlement 에 **실제로 반영된** 원본 파일명 목록.

    기존에는 재청구 제출물의 SETTLEMENT 단계를 ``_settlement_workbook``, 즉 "그 파일명으로
    정산 산출물이 만들어졌는지"로만 판정했다. BOLT General 은 재청구 결과를 Settlement 에
    반영하는 경로 자체가 없었기 때문에, 파일이 파싱만 되어도 "Settlement matched" 로 표시되고
    정산 숫자는 원본 그대로였다. 2026-08-26 이후 접수된 32개 인보이스가 모두 그 상태였고
    CS 가 반복 문의한 원인이 되었다.

    이제 ``create_owt_settlement_table`` 이 반영 행에 ``match_method`` 와 재청구 원본
    파일명(``latest_source_file``)을 기록하므로, 그 기록을 근거로 판정한다.
    """
    empty = pl.DataFrame(
        schema={"source_filename": pl.Utf8, "_owt_rebilling_reflected": pl.Boolean}
    )
    required = {"match_method", "latest_source_file"}
    if owt_settlement.height == 0 or required.difference(owt_settlement.columns):
        return empty

    return (
        owt_settlement.filter(pl.col("match_method") == pl.lit(REBILLING_MATCH_METHOD))
        .select(
            pl.col("latest_source_file").cast(pl.Utf8).str.strip_chars().alias("source_filename")
        )
        .filter(pl.col("source_filename").is_not_null() & (pl.col("source_filename") != ""))
        .unique()
        .with_columns(pl.lit(True).alias("_owt_rebilling_reflected"))
    )


def build_invoice_ingestion_status(
    emails: pl.DataFrame,
    submissions: pl.DataFrame,
    gm_claims: pl.DataFrame,
    bolt_processed: pl.DataFrame,
    stacked: pl.DataFrame,
    rebilling: pl.DataFrame,
    psa_claims: pl.DataFrame,
    psa_parsed: pl.DataFrame,
    ontology_claims: pl.DataFrame,
    contestable: pl.DataFrame,
    settlement_items: pl.DataFrame,
    settlements: pl.DataFrame,
    owt_settlement: pl.DataFrame,
    now: datetime,
) -> pl.DataFrame:
    """Join each emailed workbook to how far it has travelled through the pipeline.

    The per-customer inputs are named here and wired together by stages.py, so the logic
    below never mentions a customer's datasets. Adding one is adding a registry entry, an
    input, and a line in this dict.
    """
    layers = {
        "gm_claims": gm_claims,
        "bolt_processed": bolt_processed,
        "stacked": stacked,
        "rebilling": rebilling,
        "psa_claims": psa_claims,
        "psa_parsed": psa_parsed,
    }
    claim_state = _claim_state(
        [layers[name] for name in stages.harmonized_inputs()],
        ontology_claims,
        contestable,
        settlement_items,
    )
    file_to_invoice = _file_to_invoice(claim_state, rebilling, stacked)
    invoice_state = _invoice_level_state(file_to_invoice, claim_state)
    parsed = _parsed_counts(layers)
    current = _current_counts(layers)
    settlement_workbooks = _settlement_workbooks(settlements, settlement_items)
    owt_rebilling = _owt_rebilling_reflected(owt_settlement)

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
        _submissions(emails, submissions, known_filenames)
        .join(invoice_state, on="source_filename", how="left")
        .join(parsed, on="source_filename", how="left")
        .join(current, on="source_filename", how="left")
        .join(settlement_workbooks, on="source_filename", how="left")
        .join(owt_rebilling, on="source_filename", how="left")
        .with_columns(
            pl.col("_settlement_workbook").fill_null(value=False),
            pl.col("_owt_rebilling_reflected").fill_null(value=False),
            pl.col("_settlement_claims").fill_null(0).cast(pl.Int64),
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
    # Judged on what the file is, not on where it was routed. A detail report is a detail
    # report whether or not its destination ever gets stages mapped.
    is_info_only = pl.col("category2") == pl.lit(CATEGORY2_QDAP)

    # A Revised workbook that a settlement outcome was built from finished its chain,
    # whether or not its parse layer is wired in here.
    #
    # Restricted to Revised deliberately. The same workbook name also arrives as an
    # Original - Exhibit A-D Q3'25 Revision.xlsx was sent down both routes a day apart -
    # and only the Revised send produced this outcome. Crediting the Original with it
    # would report a misdirected file as progressing, which is the opposite of what its
    # sender needs to be told.
    #
    # BOLT General 은 예외다. 이 스코프의 재청구는 정산 산출물 워크북을 만들지 않고
    # GM OWT Settlement 행에 직접 반영되므로, 파일명으로 산출물을 찾는 방식으로는
    # "반영됨"을 알 수 없다. 반영 경로가 아예 없던 기간에도 이 판정이 참이 되어
    # Settlement matched 로 표시되었고, 실제 정산 금액은 원본 그대로였다.
    # 그래서 BOLT General 만 OWT Settlement 의 실제 반영 기록으로 판정한다.
    is_bolt_general = pl.col("submission_scope") == pl.lit(SCOPE_BOLT_GENERAL)
    settled_by_own_outcome = is_rebilling & (
        pl.when(is_bolt_general)
        .then(pl.col("_owt_rebilling_reflected"))
        .otherwise(pl.col("_settlement_workbook"))
    )

    # A workbook whose customer processed layer is not wired in here still proves it was
    # parsed by virtue of reaching the harmonized table, or of a settlement outcome having
    # been built from it.
    stage_parsed = (
        (pl.col("claim_count_parsed") > 0)
        | (pl.col("claim_count_harmonized") > 0)
        | settled_by_own_outcome
    )
    stage_settlement = (pl.col("claim_count_settlement") > 0) | settled_by_own_outcome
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
        # The attachment's identity with the spreadsheet extension removed, so the same
        # document resent in a readable format can be recognised as the same document.
        #
        # Extension only. Nothing else about the name is normalised, because the rest of
        # it carries meaning: "P006381 1 Justificatifs AME2606-021 SUB" and "P006381
        # Justificatifs AME2606-021 SUB" arrive in the same mail and are different
        # attachments, and any rule loose enough to merge `.xls` with `.xlsx` and also
        # merge those two would credit one file's success to the other's failure.
        pl.col("source_filename")
        .str.replace(SPREADSHEET_PATTERN, "")
        .str.strip_chars()
        .str.to_lowercase()
        .alias("_filename_stem"),
        stage_parsed.alias("stage_parsed"),
        stage_harmonized.alias("stage_harmonized"),
        stage_ontology.alias("stage_ontology"),
        stage_validated.alias("stage_validated"),
        stage_settlement.alias("stage_settlement"),
        # The invoice-level count is 0 for a Revised workbook that could not be mapped to
        # an invoice_id, so the outcome's own matched Items stand in. Taken as the larger
        # of the two rather than replacing one with the other: where both are available
        # they agree, and where they do not, the count must not fall.
        pl.max_horizontal(
            pl.col("claim_count_settlement"),
            pl.when(is_rebilling)
            .then(pl.col("_settlement_claims"))
            .otherwise(pl.lit(0, dtype=pl.Int64)),
        ).alias("claim_count_settlement"),
        hours_since_received.cast(pl.Float64).alias("hours_since_received"),
        pl.coalesce(
            # The adapter's own word first. A classified submission was routed by that
            # customer's router, which is a stronger signal than a subject-line tag - and
            # unlike the tag, it stays correct as customers are added.
            pl.col("_classified_customer"),
            pl.col("_routed_customer"),
            pl.col("_pipeline_customer_id"),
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
        pl.when(is_info_only)
        .then(pl.lit(1))
        .when(is_rebilling)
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
        pl.when(is_info_only)
        .then(pl.lit(INFO_ONLY_STAGE_TOTAL))
        .when(is_rebilling)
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
    #
    # The middle clause covers customers whose intake records no destination. For them
    # "is this route tracked?" has no answer at all, and asking it would report every
    # submission as untracked - so being classified by that customer's adapter, which is
    # the strongest statement their intake can make, stands in for it.
    is_tracked = (
        pl.col("route_key").is_in(list(stages.tracked_route_keys()))
        | (
            pl.col("_classified_customer").is_in(list(stages.route_free_customers()))
            & pl.col("route_key").is_null()
        )
        | pl.col("stage_parsed")
    )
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

    # Never read, but the same document arrived again afterwards and was read.
    #
    # Scoped to one customer as well as one filename. Attachment names are only unique
    # within the sender who chose them, and "Bill 309740.xlsx" is exactly the shape of
    # name two customers could both pick; matching across them would let one customer's
    # successful send close out another's failure.
    #
    # Strictly later, not merely elsewhere. A file that failed *after* the readable copy
    # arrived is a new event and still needs chasing - it is not evidence that anybody has
    # dealt with it.
    latest_parsed_at = (
        pl.when(pl.col("stage_parsed"))
        .then(pl.col("received_at"))
        .otherwise(pl.lit(None, dtype=pl.Datetime("us")))
        .max()
        .over(["customer_id", "_filename_stem"])
    )
    resolved_by_resend = (
        ~pl.col("stage_parsed")
        & latest_parsed_at.is_not_null()
        & (latest_parsed_at > pl.col("received_at"))
    )

    # Each customer's extraction runs on its own cadence, so telling an operator what to
    # wait for means naming the right pipeline. A generic fallback covers a submission
    # discovered by subject or filename before any adapter claimed it.
    waiting_note = pl.lit("Waiting for the extraction pipeline.")
    for customer_id, note in stages.waiting_notes():
        waiting_note = (
            pl.when(pl.col("customer_id") == pl.lit(customer_id))
            .then(pl.lit(note))
            .otherwise(waiting_note)
        )

    return (
        staged.with_columns(
            stage_name.alias("current_stage_name"),
            is_tracked.alias("is_tracked_flow"),
            is_superseded.alias("is_superseded"),
            resolved_by_resend.alias("is_resent"),
            # First, because it is a statement about what the file is rather than about
            # how far it got. Every verdict below asks a question that does not apply to
            # a detail report.
            pl.when(is_info_only)
            .then(pl.lit(STATUS_INFO_ONLY))
            .when(is_superseded)
            .then(pl.lit(STATUS_SUPERSEDED))
            .when(reached_terminal)
            .then(pl.lit(STATUS_READY))
            # Ahead of every remaining verdict, because all of them describe something
            # still outstanding and nothing here is. It outranks Not tracked as well: if a
            # later copy of this document parsed, then whatever route it travelled is
            # evidently carrying files, and "no tracking on this route" would be a worse
            # answer than the one the resend already gave us.
            .when(resolved_by_resend)
            .then(pl.lit(STATUS_RESENT))
            .when(~is_tracked)
            .then(pl.lit(STATUS_UNTRACKED))
            .when(~pl.col("stage_parsed") & aged_out)
            .then(pl.lit(STATUS_NOT_RECOGNISED))
            .otherwise(pl.lit(STATUS_IN_PROGRESS))
            .alias("overall_status"),
            pl.when(is_info_only)
            .then(
                pl.lit(
                    "A warranty detail report, not a claim ledger. It supplements the "
                    "invoice rather than raising claims of its own, so there is no "
                    "pipeline for it to travel and no action to take."
                )
            )
            .when(is_superseded)
            .then(
                pl.lit(
                    "Parsed, then fully replaced by a later send of the same bill. "
                    "No action needed - check the invoice itself for its current state."
                )
            )
            .when(reached_terminal)
            .then(pl.lit(None, dtype=pl.String))
            # Placed to match the status chain above, and in particular ahead of the
            # resend instructions: telling someone to resend a file they have already
            # resent successfully is the one piece of advice this screen must not give.
            .when(resolved_by_resend)
            .then(
                pl.lit(
                    "This copy was never parsed, but the same attachment arrived again "
                    "later and was processed. No action needed - the resend already "
                    "carried it through."
                )
            )
            .when(~pl.col("is_classified") & (pl.col("customer_id") == pl.lit(GM_CUSTOMER_ID)))
            .then(
                pl.lit(
                    "The email could not be classified, so the attachment was never "
                    "routed to a media set. Resend it using the standard subject: "
                    "[GM] {BOLT|VITM|E101A} {General|Action} {Invoice|QDAP} "
                    "{Raw Data|Rebilling}."
                )
            )
            # The resend instructions above are GM's subject convention, and quoting them
            # at someone whose customer has no such convention would be advice they cannot
            # follow.
            .when(~pl.col("is_classified"))
            .then(
                pl.lit(
                    "No customer adapter recognised this attachment, so nothing has picked "
                    "it up. Check that it was sent on the expected route for its customer."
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
            .then(waiting_note)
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
            "is_resent",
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
    submissions=Input(INGESTION_SUBMISSION),
    gm_claims=Input(GM_WARRANTY_CLAIM),
    bolt_processed=Input(BOLT_INVOICE_PROCESSED),
    stacked=Input(BOLT_INVOICE_STACKED),
    rebilling=Input(BOLT_REBILLING_PARSED),
    psa_claims=Input(PSA_WARRANTY_CLAIM),
    psa_parsed=Input(PSA_INVOICE_RMA_CLAIMS_EMAIL),
    ontology_claims=Input(WARRANTY_CLAIM),
    contestable=Input(WARRANTY_CLAIM_CONTESTABLE_COST),
    settlement_items=Input(AUTOMATIC_SETTLEMENT_ITEM),
    settlements=Input(AUTOMATIC_SETTLEMENT),
    owt_settlement=Input(GM_OWT_SETTLEMENT),
)
def compute(
    output: LightweightOutput,
    emails: LightweightInput,
    submissions: LightweightInput,
    gm_claims: LightweightInput,
    bolt_processed: LightweightInput,
    stacked: LightweightInput,
    rebilling: LightweightInput,
    psa_claims: LightweightInput,
    psa_parsed: LightweightInput,
    ontology_claims: LightweightInput,
    contestable: LightweightInput,
    settlement_items: LightweightInput,
    settlements: LightweightInput,
    owt_settlement: LightweightInput,
) -> None:
    output.write_table(
        build_invoice_ingestion_status(
            emails=emails.polars(),
            submissions=submissions.polars(),
            gm_claims=gm_claims.polars(),
            bolt_processed=bolt_processed.polars(),
            stacked=stacked.polars(),
            rebilling=rebilling.polars(),
            psa_claims=psa_claims.polars(),
            psa_parsed=psa_parsed.polars(),
            ontology_claims=ontology_claims.polars(),
            contestable=contestable.polars(),
            settlement_items=settlement_items.polars(),
            settlements=settlements.polars(),
            owt_settlement=owt_settlement.polars(),
            now=datetime.now(timezone.utc).replace(tzinfo=None),
        )
    )
