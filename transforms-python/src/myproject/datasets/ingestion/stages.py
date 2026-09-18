"""Where each customer's submissions can actually be observed on their way down.

The ladder itself is customer agnostic - Received, Parsed, Harmonized, Ontology,
Validated and Settlement mean the same thing for everyone. The datasets underneath it are
not. GM parses into the Bolt stacked layer and harmonizes into its own warranty claim
table; PSA parses into `PSA_Invoice_RMA_Claims_Email` and harmonizes into a different one.
Both then flow into the same merged claim table, the same contestable cost table and the
same settlement items, which is why only the first two rungs need a per-customer answer.

The ingestion contract answers "what arrived". This answers "how far did it get", and it
is the same arrangement: a customer is added by adding one entry here plus its inputs on
the transform, rather than by adding another branch through the status logic.

Two things are deliberately shared rather than declared per customer.

Stages 4 to 6 read the merged tables, so they need no entry: a claim that reaches the
Ontology dataset is in the Ontology whoever sent it. And the counts are joined on filename
alone rather than on (customer, filename), which is how the GM-only version worked. Two
customers would have to send workbooks with byte-identical names for that to matter, and
nothing in the estate comes close - GM's are "Exhibit A-D...xlsx" and PSA's are
"P006381 Justificatifs AME2601-019 Sub.xls". Revisit if that ever stops being true.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClaimLayer:
    """One dataset a customer's parsed rows land in, and how to read a workbook out of it.

    `input_name` is the transform input the frame arrives on, so this registry can name a
    layer without importing it.
    """

    input_name: str
    filename_column: str
    # Some parsers record a failed file as a row rather than dropping it, so that the
    # failure is not silent. Those rows must not be counted as parsed claims - doing so
    # would report a file that could not be opened at all as successfully parsed, which is
    # the exact inversion of what the tracker is for.
    parse_error_column: str | None = None
    parse_error_prefix: str = "ERROR:"


@dataclass(frozen=True)
class CustomerStages:
    """The customer-specific half of the ladder."""

    customer_id: str
    # Harmonized claims for this customer: claim_pk, invoice_id, invoice_filename.
    harmonized_input: str
    # Pre-deduplication. "Was my workbook read at all?" is answered here, because a
    # post-dedup layer forgets a workbook that lost a tiebreak to a later resend.
    parsed_layers: tuple[ClaimLayer, ...]
    # Post-deduplication. A workbook with parsed rows and no current rows was entirely
    # replaced by a later send of the same bill.
    current_layers: tuple[ClaimLayer, ...]
    # Routes whose pipeline is wired in above. None means this customer's intake records
    # no destination at all, so every submission it classifies is as tracked as it can be.
    tracked_route_keys: tuple[str, ...] | None
    # Shown while a submission is waiting to be parsed. Per customer because the cadences
    # differ and an operator reading "runs hourly" against a monthly pipeline would chase
    # a delay that is not one.
    waiting_note: str


GM = CustomerStages(
    customer_id="GM",
    harmonized_input="gm_claims",
    parsed_layers=(
        ClaimLayer(input_name="stacked", filename_column="source_file"),
        ClaimLayer(input_name="rebilling", filename_column="source_attachment_name"),
    ),
    current_layers=(
        ClaimLayer(input_name="bolt_processed", filename_column="source_file"),
        ClaimLayer(input_name="rebilling", filename_column="source_attachment_name"),
    ),
    # QDAP is deliberately absent: those workbooks are detail reports rather than claim
    # ledgers, so they never produce claims and must not be judged against a claim
    # pipeline. They no longer rely on that absence to escape judgement, though - the
    # status logic reports them as Info only on the strength of 구분2, so wiring a QDAP
    # route in here later cannot turn a healthy detail report into a reported failure. BOLT Action and E101A parse into separate recall paths not mapped here, so
    # their Original submissions stay untracked. Their Revised ones need no entry: the
    # settlement outcome built from a workbook records which workbook that was, and the
    # status logic already counts anything the pipeline demonstrably picked up as tracked
    # whatever its declared route says.
    tracked_route_keys=(
        "BOLT_GENERAL_INVOICE",
        "VITM_GENERAL_INVOICE",
        "BOLT_GENERAL_INVOICE_REVISED",
    ),
    waiting_note="Waiting for the extraction pipeline. GM extraction runs hourly.",
)

PSA = CustomerStages(
    customer_id="PSA",
    harmonized_input="psa_claims",
    # PSA's parser deduplicates files by name as it reads them, keeping the latest media
    # item per filename, so there is no separate post-dedup layer - the same frame answers
    # both questions and a PSA submission is therefore never reported as superseded.
    # Supersession happens for PSA at invoice level instead: a corrected month arrives as a
    # differently named workbook carrying the same invoice.
    parsed_layers=(
        ClaimLayer(
            input_name="psa_parsed",
            filename_column="source_file",
            parse_error_column="parse_warning",
        ),
    ),
    current_layers=(
        ClaimLayer(
            input_name="psa_parsed",
            filename_column="source_file",
            parse_error_column="parse_warning",
        ),
    ),
    # PSA's intake records no destination, so there is no route to declare tracked.
    tracked_route_keys=None,
    waiting_note="Waiting for the PSA RMA extraction pipeline.",
)

CUSTOMERS = (GM, PSA)


def harmonized_inputs() -> tuple[str, ...]:
    """Transform input names carrying a customer's harmonized claim table."""
    return tuple(customer.harmonized_input for customer in CUSTOMERS)


def parsed_layers() -> tuple[ClaimLayer, ...]:
    """Every pre-dedup layer across all customers, deduplicated by input name.

    A layer shared by two customers would otherwise be counted twice.
    """
    return _unique(layer for customer in CUSTOMERS for layer in customer.parsed_layers)


def current_layers() -> tuple[ClaimLayer, ...]:
    """Every post-dedup layer across all customers, deduplicated by input name."""
    return _unique(layer for customer in CUSTOMERS for layer in customer.current_layers)


def tracked_route_keys() -> tuple[str, ...]:
    """Every route with a pipeline behind it, across all customers."""
    return tuple(
        key
        for customer in CUSTOMERS
        for key in (customer.tracked_route_keys or ())
    )


def route_free_customers() -> tuple[str, ...]:
    """Customers whose intake records no destination.

    For these, "is this route tracked?" has no answer, and asking it would report every
    submission as untracked. Being classified by the adapter is the strongest statement
    their intake can make, so it is the one the tracker uses.
    """
    return tuple(
        customer.customer_id for customer in CUSTOMERS if customer.tracked_route_keys is None
    )


def waiting_notes() -> tuple[tuple[str, str], ...]:
    """(customer_id, note) pairs shown while a submission is waiting to be parsed."""
    return tuple((customer.customer_id, customer.waiting_note) for customer in CUSTOMERS)


def _unique(layers) -> tuple[ClaimLayer, ...]:
    seen: dict[str, ClaimLayer] = {}
    for layer in layers:
        seen.setdefault(layer.input_name, layer)
    return tuple(seen.values())
