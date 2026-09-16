"""The shape every customer's inbound submissions are reduced to before tracking.

Eleven customer-specific notification tables already exist, one per intake, each written
in its own repository by whoever built that customer. They agree on almost nothing. The
attachment filename is `filename` for GM, `attachment_filename` for VW and
`xls_attachment_filenames` for JLR; PSA carries no filename at all and a `billing_cycle`
instead; JLR has three columns and no `email_id`. Only GM carries the routing taxonomy,
and only because it was added there this week.

Tracking ingestion for one customer meant reading that customer's table directly. Doing
that for fourteen would mean fourteen branches through the status transform, each
depending on the internals of a table owned by someone else.

The settlement layer already solved this. Four adapters - `gm-owt-rebilling`,
`hkmc-vaatz-revised-invoice`, `psa-rma-final-invoice`, `fca-gsw-cost-recovery` - each map
one customer's world onto a single contract, `contract_version` 1.3, and everything
downstream reads only the contract. This module is the same idea for intake: each adapter
owns the knowledge of one customer's notification table, and the tracker reads only what
comes out here.

What deliberately is *not* in the contract is a per-customer vocabulary. Customers name
the same thing differently in conversation - GM says rebilling, HKMC revised invoice, PSA
final invoice - but the concept is one concept, and the data already agrees: GM's own
route keys end in `_REVISED`, and HKMC's settlement adapter is named for a revised
invoice. So `flow` carries `Original` or `Revised` and nothing translates.
"""

from __future__ import annotations

import polars as pl

CONTRACT_VERSION = "1.0"

# A submission that raises new claims, against one that answers claims already raised.
# This is the only distinction the tracker needs, because it decides where a submission
# finishes: an Original ends when its claims are validated, a Revised when its rows are
# matched into settlement.
FLOW_ORIGINAL = "Original"
FLOW_REVISED = "Revised"
FLOWS = (FLOW_ORIGINAL, FLOW_REVISED)

# Nullable on purpose. GM is the only customer whose intake carries a project and the
# 구분1 / 구분2 taxonomy; PSA, VW and JLR have no equivalent. An adapter must leave these
# empty rather than invent them - a fabricated project would group a submission under a
# heading that does not exist, which is worse than admitting the intake does not say.
CONTRACT_SCHEMA: dict[str, pl.DataType] = {
    # adapter_id + email + filename. Stable across rebuilds so the tracker can key on it.
    "submission_pk": pl.String,
    "customer_id": pl.String,
    "project": pl.String,
    "category1": pl.String,
    "category2": pl.String,
    "flow": pl.String,
    # The destination the router chose, where the intake records one. Free-form because
    # it means something different per customer; carried for display and debugging only,
    # never branched on.
    "route_key": pl.String,
    "route_name": pl.String,
    "email_id": pl.String,
    # The mail identity with any per-router suffix removed, so the tracker can join to the
    # mail table without knowing each router's habits. GM labels a forwarded attachment
    # "<rid>__fwd0" while the mail table calls the same mail "<rid>__orig"; joining raw
    # values drops precisely the forwarded submissions, which is where misrouting is most
    # likely and least visible. Each adapter is responsible for its own normalisation.
    "email_base_id": pl.String,
    "source_filename": pl.String,
    "media_item_rid": pl.String,
    "received_at": pl.Datetime(time_unit="us"),
    "adapter_id": pl.String,
    "contract_version": pl.String,
}

CONTRACT_COLUMNS = tuple(CONTRACT_SCHEMA)


def email_base_id(column: str = "email_id") -> pl.Expr:
    """Mail identity with a router's attachment-origin suffix removed.

    Media item RIDs never contain "__", so cutting at the first one cannot truncate a real
    identifier. Offered here rather than reimplemented per adapter because getting it
    wrong fails silently: the join simply returns fewer rows.
    """
    return pl.col(column).cast(pl.String).str.replace(r"__.*$", "")


def submission_pk(adapter_id: str) -> pl.Expr:
    """A stable key for one attachment on one mail.

    The filename is part of the key because a single mail can carry several attachments,
    and the mail id is part of it because the same filename genuinely arrives twice by
    different routes - "Exhibit A-D_LG Bolt Invoice_Q3'25_6.22.26 Revision.xlsx" is in the
    data today on both the Original and the Revised path. Keying on either alone would
    collapse two real submissions into one.
    """
    return pl.concat_str(
        [
            pl.lit(adapter_id),
            pl.col("email_base_id").fill_null(pl.lit("")),
            pl.col("source_filename").fill_null(pl.lit("")),
        ],
        # Not "|": these keys are read constantly in previews and CSV exports, both of
        # which are pipe-delimited, and a key containing the delimiter makes every row
        # look mis-parsed.
        separator="::",
    )


def conform(frame: pl.DataFrame, *, adapter_id: str) -> pl.DataFrame:
    """Casts an adapter's output to the contract, filling absent columns with null.

    Adapters declare only what their customer's intake actually provides. Anything missing
    becomes an explicit null here rather than being the adapter author's problem, which
    keeps a three-column intake like JLR's from having to name ten fields it does not
    have.
    """
    present = set(frame.columns)
    selected = [
        (pl.col(name).cast(dtype) if name in present else pl.lit(None, dtype=dtype)).alias(name)
        for name, dtype in CONTRACT_SCHEMA.items()
        if name not in ("adapter_id", "contract_version", "submission_pk")
    ]
    conformed = frame.select(selected).with_columns(
        pl.lit(adapter_id, dtype=pl.String).alias("adapter_id"),
        pl.lit(CONTRACT_VERSION, dtype=pl.String).alias("contract_version"),
    )
    return conformed.with_columns(submission_pk(adapter_id).alias("submission_pk")).select(
        CONTRACT_COLUMNS
    )
