"""PSA's RMA invoice mail, mapped onto the ingestion contract.

This adapter was written to test whether the contract survives an intake unlike GM's. It
does - but only after the first attempt at it was wrong, and the way it was wrong is worth
recording, because it was wrong in the direction of giving up too early.

The first version read PSA's own notification table and concluded that PSA's intake cannot
say which attachment is the invoice: the table is one row per mail, its `media_item_rid` is
the mail's own media item rather than an attachment's, and PSA mails carry several
spreadsheets - "P006381 Justificatifs AME2601-019 Sub.xls" arrives beside
"019 26 48P_Historique_pour_VIN_List.xlsx", a VIN history that is supporting material and
was never meant to parse as claims. So it reported one submission per mail with a null
filename, and lost per-file resolution.

That was wrong twice over.

**The knowledge exists, in the parser rather than the intake.** PSA's claim parser already
decides which attachment is an invoice, in `_is_rma_claim_list_file`: Justificatifs and AME
in the name, and neither Invoice_details nor Historique. That is not a habit guessed at
from filenames - it is the definition of what PSA parses, and copying it here is what makes
the tracker agree with the parser by construction rather than by coincidence. If it drifts,
it drifts loudly: files start appearing as unparsed.

**And the filenames exist, in a table this repository already reads.** PSA's parser takes
its attachments from the shared Customer Service mail table, which is the same table the
tracker reads for GM, and which carries `attachment_details` - filename and media item RID
per attachment - for all eleven PSA mails. The PSA notification table holds three of those
eleven. Reading the mail table gives attachment grain, matching GM, and eight more mails.

What that buys: thirteen PSA `.xls` attachments currently fail to parse with
`MediaItemNotFound` and are recorded as error rows inside the parsed layer, where nobody is
looking. At attachment grain the tracker reports them as unparsed submissions. At mail
grain it could not have.

One thing the earlier version got wrong on its own terms, too. It read "Corrected Data for
Invoice AME2512-018" as the contract's Revised flow, by analogy with GM rebilling. That is
the wrong analogy: GM's rebilling answers claims that already exist and delivers none of
its own, whereas PSA's corrected data is a re-issue of the invoice that delivers claims -
"P006381-1 Justificatifs AME2512-018 sub.xlsx" parsed 117 of them. Putting it on the
settlement ladder would have reported a finished submission as stuck. PSA's actual
settlement response is the RMA final invoice, a different intake that is not wired here.
So every submission this adapter emits is Original, and the fact that one supersedes
another is left to `is_latest_submission`, which is what that field is for.
"""

from __future__ import annotations

import polars as pl
from transforms import expectations as E
from transforms.api import Check, Input, LightweightInput, LightweightOutput, Output, transform

from myproject.datasets.ingestion import contract

ADAPTER_ID = "psa-rma-email"
CUSTOMER_ID = "PSA"

# The shared Customer Service mailbox, and the same dataset PSA's claim parser reads its
# attachments from. Reading what the parser reads is the point: anything this adapter
# reports as a submission is a file the parser will have attempted.
EMAIL_DATASET = "ri.foundry.main.dataset.6e070145-799f-411a-98d8-db5420ee30f5"

OUTPUT_PATH = (
    "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
    "Datasets/Ontology/Ingestion/PSA RMA Email Adapter"
)

ATTACHMENT_SCHEMA = pl.List(
    pl.Struct(
        {
            "filename": pl.String,
            "media_set_rid": pl.String,
            "media_item_rid": pl.String,
        }
    )
)

SPREADSHEET_PATTERN = r"(?i)\.xlsx?$"


def _is_rma_claim_list(filename: pl.Expr) -> pl.Expr:
    """PSA's own test for "is this attachment an invoice?", kept identical on purpose.

    Copied from `_is_rma_claim_list_file` in PSA's claim parser rather than invented here.
    The two must agree: a file this predicate accepts and the parser rejects would be
    reported as a parsing failure forever, and a file the parser accepts and this rejects
    would be parsed without ever appearing on the tracker. A shared library would be
    better than a copy, but the parser lives in another repository owned by another team,
    and a silent copy with no comment would be worse than either.

    Justificatifs and AME identify a claim list. Invoice_details is the cost summary that
    accompanies it, and Historique is the VIN history; both are supporting material.
    """
    upper = filename.str.to_uppercase()
    return (
        upper.str.contains("JUSTIFICATIFS", literal=True)
        & upper.str.contains("AME", literal=True)
        & ~upper.str.contains("INVOICE_DETAILS", literal=True)
        & ~upper.str.contains("INVOICE DETAILS", literal=True)
        & ~upper.str.contains("HISTORIQUE", literal=True)
    )


def to_contract(emails: pl.DataFrame) -> pl.DataFrame:
    """One contract row per (PSA mail, invoice attachment).

    A mail is PSA's precisely when it carries an attachment the PSA parser would treat as a
    claim list. There is no sender or subject rule, because neither is reliable: these
    mails arrive as "RMA 2026-09", "PSA 8월 invoice", "PSA invocie 6월" and
    "August warranty 2026", one of them misspelt, and the attachment convention has held
    where the subject convention plainly has not.
    """
    attachments = (
        emails.select(
            pl.col("email_id").cast(pl.String),
            contract.email_base_id().alias("email_base_id"),
            # A handful of archived mails carry no send date; ingestion time is the closest
            # honest substitute and keeps ageing and ordering well defined.
            pl.coalesce(
                pl.col("date").cast(pl.Datetime(time_unit="us"), strict=False),
                pl.col("processed_at").cast(pl.Datetime(time_unit="us"), strict=False),
            ).alias("received_at"),
            pl.col("attachment_details")
            .cast(pl.String)
            .str.json_decode(ATTACHMENT_SCHEMA)
            .alias("_attachment"),
        )
        .explode("_attachment")
        .with_columns(
            pl.col("_attachment").struct.field("filename").str.strip_chars().alias(
                "source_filename"
            ),
            pl.col("_attachment").struct.field("media_item_rid").alias("media_item_rid"),
        )
        .drop("_attachment")
        .filter(
            pl.col("source_filename").is_not_null()
            & pl.col("source_filename").str.contains(SPREADSHEET_PATTERN)
            & _is_rma_claim_list(pl.col("source_filename"))
        )
    )

    mapped = attachments.with_columns(
        pl.lit(CUSTOMER_ID).alias("customer_id"),
        # Always Original: every workbook PSA sends on this path delivers claim rows,
        # including the corrected re-issues. See the module docstring.
        pl.lit(contract.FLOW_ORIGINAL).alias("flow"),
    )
    # project, category1, category2, route_key and route_name are left out and `conform`
    # fills them with null. PSA's intake has no project, no 구분1 or 구분2 and no
    # destination, and inventing any of them would group submissions under headings that
    # do not exist.
    return contract.conform(mapped, adapter_id=ADAPTER_ID).unique(
        subset=["submission_pk"], keep="first"
    )


@transform.using(
    output=Output(
        OUTPUT_PATH,
        checks=[
            Check(
                E.primary_key("submission_pk"),
                "PSA ingestion adapter PK",
                on_error="FAIL",
            ),
            Check(
                E.col("flow").is_in(*contract.FLOWS),
                "PSA ingestion adapter flow is contractual",
                on_error="FAIL",
            ),
            # The grain this adapter exists to provide. A null filename would mean it had
            # silently fallen back to mail grain, and every stage join downstream would
            # quietly miss.
            Check(
                E.col("source_filename").non_null(),
                "PSA submissions name their attachment",
                on_error="FAIL",
            ),
        ],
    ),
    emails=Input(EMAIL_DATASET),
)
def compute(output: LightweightOutput, emails: LightweightInput) -> None:
    output.write_table(to_contract(emails.polars()))
