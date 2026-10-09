"""JLR Invoice — Groups warranty claims by invoice_date + project to produce Invoice objects."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check, Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink
from ...schemas.customer import Customer

# Manually-maintained override table (CS team edits via Foundry UI, same pattern as
# "TF Rate Conditions") mapping invoice_id -> a human-readable display label (e.g.
# "2025 Q3&Q4" for composite quarters, or to fix date/quarter mismatches). This value
# always takes priority over the computed default below.
_INVOICE_NAMING_OVERRIDES_RID = "ri.foundry.main.dataset.755ac79a-5a2c-4066-8e88-0ff3f54eca2e"

# 2026-10: code-level fallback for known default-label mismatches, kept in addition
# to (and lower priority than) the manual override table above. The manual table has
# remained EMPTY for over a month since this exact mismatch was identified and
# documented as "CS 조치 필요" (PROJECT_PLAN.md "## 0-C") — relying solely on a
# manual Foundry-UI data entry that nobody has made yet left the wrong label
# ("2026 Q3") visible in ClaimGuard this whole time. Hardcoding these two already-
# confirmed corrections here means ClaimGuard shows the right label immediately,
# while the manual table (if/when populated) still wins via the coalesce order below.
#   - MRMAQTR260331: invoice_date is 2026-08-31 (the email *received* date — the
#     original "Invoice Date" metadata was missing from the resent email body, see
#     PROJECT_PLAN.md's write-up of the MRMAQTR260831 collision incident), but the
#     invoice's actual content is 2026 Q1 data (original email subject: "Global Q1
#     2026"). The naive quarter-from-invoice_date default therefore computes
#     "2026 Q3", which is wrong.
#   - MRMAQTR251231: covers a composite "Q3&Q4" period, which the simple
#     one-quarter-per-invoice default label logic cannot represent.
_KNOWN_LABEL_CORRECTIONS: dict[str, str] = {
    "MRMAQTR260331": "2026 Q1",
    "MRMAQTR251231": "2025 Q3&Q4",
}

_PERIOD_LABEL_SCHEMA = pl.Schema(
    {
        "invoice_pk": pl.Utf8,
        "invoice_id": pl.Utf8,
        "invoice_period_label": pl.Utf8,
    }
)


def _default_invoice_period_label(claims_df: pl.DataFrame) -> pl.DataFrame:
    """Compute a default, human-readable period label per invoice_id.

    This is only a *default* — it is NOT meant to be perfectly accurate for every
    historical invoice_id (e.g. composite quarters like "Q3&Q4", invoice_date/quarter
    mismatches, or same-day ties within a type). Those exceptions are expected to be
    corrected via the manually-maintained override table (`invoice_naming` column),
    which always takes priority over this computed value — see `compute()`.

    Rules:
    - Quarterly (`MRMAQTR*` / `MH441QTR*`): "{year} Q{quarter}" derived from invoice_date.
    - Sample Market (`MRMASM*` / `MH441SM*`): "{year} SM{n}" — the n-th Sample Market
      invoice of that year, ordered by invoice_date then invoice_id (deterministic
      tie-break).
    - Pack (`PRMAPACK*` / `PH441PACK*`): "{year} Pack{n}" — same ordinal logic as SM.
    - Anything else: falls back to the invoice_id itself.
    """
    base = (
        claims_df.select("invoice_id", "invoice_date")
        .drop_nulls(["invoice_id", "invoice_date"])
        .unique(subset=["invoice_id"], keep="first")
        .with_columns(
            pl.col("invoice_date").dt.year().alias("_year"),
            pl.col("invoice_date").dt.month().alias("_month"),
        )
        .with_columns(
            pl.when(
                pl.col("invoice_id").str.starts_with("MRMAQTR")
                | pl.col("invoice_id").str.starts_with("MH441QTR")
            )
            .then(pl.lit("quarterly"))
            .when(
                pl.col("invoice_id").str.starts_with("MRMASM")
                | pl.col("invoice_id").str.starts_with("MH441SM")
            )
            .then(pl.lit("sm"))
            .when(
                pl.col("invoice_id").str.starts_with("PRMAPACK")
                | pl.col("invoice_id").str.starts_with("PH441PACK")
            )
            .then(pl.lit("pack"))
            .otherwise(pl.lit("other"))
            .alias("_type"),
        )
    )

    quarterly = base.filter(pl.col("_type") == "quarterly").with_columns(
        (
            pl.col("_year").cast(pl.Utf8)
            + pl.lit(" Q")
            + (((pl.col("_month") - 1) // 3) + 1).cast(pl.Utf8)
        ).alias("default_label")
    )

    def _ordinal(frame: pl.DataFrame, prefix: str) -> pl.DataFrame:
        return (
            frame.sort(["_year", "invoice_date", "invoice_id"]).with_columns(
                (pl.int_range(pl.len()).over("_year") + 1).alias("_seq")
            )
        ).with_columns(
            (
                pl.col("_year").cast(pl.Utf8)
                + pl.lit(f" {prefix}")
                + pl.col("_seq").cast(pl.Utf8)
            ).alias("default_label")
        )

    sm = _ordinal(base.filter(pl.col("_type") == "sm"), "SM")
    pack = _ordinal(base.filter(pl.col("_type") == "pack"), "Pack")
    other = base.filter(pl.col("_type") == "other").with_columns(
        pl.col("invoice_id").alias("default_label")
    )

    return pl.concat([quarterly, sm, pack, other], how="diagonal_relaxed").select(
        "invoice_id", "default_label"
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.3d22479b-36e0-4cab-b6de-07dc9cc53c51",
        checks=Invoice.checks(),
    ),
    output_link=Output(
        "ri.foundry.main.dataset.afb24dbd-1d66-4c00-9f67-3e6b2746feb5",
        checks=InvoiceClaimLink.checks(),
    ),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.46778757-fe36-4bc1-8889-0993cd77f2e0",
        checks=InvoiceProjectLink.checks(),
    ),
    output_period_label=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/JLR/2) Harmonized/JLR Invoice Period Label",
        checks=[
            Check(E.primary_key("invoice_pk"), "JLR Invoice Period Label Primary key", on_error="FAIL"),
            Check(E.schema().equals(_PERIOD_LABEL_SCHEMA), "JLR Invoice Period Label Schema", on_error="FAIL"),
        ],
    ),
    jlr_warranty_claim=Input("ri.foundry.main.dataset.b6938b84-01bb-4e32-a575-94cae12f777e"),
    invoice_naming_overrides=Input(_INVOICE_NAMING_OVERRIDES_RID),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    output_period_label: LightweightOutput,
    jlr_warranty_claim: LightweightInput,
    invoice_naming_overrides: LightweightInput,
):
    claims_df = jlr_warranty_claim.polars()
    claims_df = claims_df.filter(pl.col("invoice_date").is_not_null())

    claims_with_pk = claims_df.with_columns(
        pl.when(pl.col("invoice_id").is_not_null())
        .then(
            pl.lit(Customer.JLR) + pl.lit("-") + pl.col("project").fill_null("") + pl.lit("-") + pl.col("invoice_date").cast(pl.Utf8) + pl.lit("-") + pl.col("invoice_id").cast(pl.Utf8)
        )
        .otherwise(
            pl.lit(Customer.JLR) + pl.lit("-") + pl.col("project").fill_null("") + pl.lit("-") + pl.col("invoice_date").cast(pl.Utf8) + pl.lit("-1")
        )
        .alias("invoice_pk"),
    )

    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    # Invoice-Project Link (N:M, unique invoice_pk <-> project_pk pairs)
    inv_proj_link = (
        claims_with_pk
        .select(
            pl.col("invoice_pk"),
            (Customer.JLR + pl.lit("-") + pl.col("project").fill_null("")).alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )
    output_invoice_project_link.write_table(inv_proj_link)

    # invoice_period_label: default computed label, overridden by the manually-maintained
    # "Invoice ID Naming" table (CS team edits `invoice_naming` directly in Foundry UI,
    # no code deploy needed). invoice_id itself is left completely untouched everywhere
    # else — this is purely an additional display label.
    overrides_df = (
        invoice_naming_overrides.polars()
        .select(
            pl.col("invoice_id"),
            pl.col("invoice_naming"),
        )
        .filter(pl.col("invoice_id").is_not_null() & pl.col("invoice_naming").is_not_null())
        # Defensive dedup: if the CS team accidentally enters the same invoice_id twice
        # in the manually-edited override table, keep the last row rather than letting
        # the join fan out and break the invoice_id primary key check below.
        .unique(subset=["invoice_id"], keep="last")
    )
    _corrections_df = pl.DataFrame(
        {
            "invoice_id": list(_KNOWN_LABEL_CORRECTIONS.keys()),
            "hardcoded_label": list(_KNOWN_LABEL_CORRECTIONS.values()),
        },
        schema={"invoice_id": pl.Utf8, "hardcoded_label": pl.Utf8},
    )
    period_label_df = (
        _default_invoice_period_label(claims_df)
        .join(overrides_df, on="invoice_id", how="left")
        .join(_corrections_df, on="invoice_id", how="left")
        .with_columns(
            # 우선순위: 수동 오버라이드 테이블(CS 직접 관리) > 코드 하드코딩 보정
            # (_KNOWN_LABEL_CORRECTIONS, 아래 참고) > 기본 계산값.
            pl.coalesce([
                pl.col("invoice_naming"), pl.col("hardcoded_label"), pl.col("default_label"),
            ]).alias("invoice_period_label")
        )
        .select("invoice_id", "invoice_period_label")
    )
    # NOTE: output_period_label is written further below (after joining onto
    # `invoices`), once `invoice_pk` is available alongside invoice_id + label.
    # This lets downstream consumers (e.g. the JLR Excel export pipeline) recover
    # the ORIGINAL raw invoice_id for a given invoice_pk even after the Invoice
    # object's own `invoice_id` property is swapped for the display label below.

    invoices = claims_with_pk.group_by("invoice_date", "project", "invoice_pk").agg(
        pl.col("invoice_id").first().alias("invoice_id"),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost_tf").sum().alias("labor_cost"),
        pl.col("part_cost_tf").sum().alias("part_cost"),
        pl.col("extra_cost_tf").sum().alias("extra_cost"),
        pl.col("total_cost_tf").sum().alias("total_cost"),
        pl.col("currency_code").drop_nulls().mode().first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").mean().alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd_tf").sum().alias("labor_cost_usd"),
        pl.col("part_cost_usd_tf").sum().alias("part_cost_usd"),
        pl.col("extra_cost_usd_tf").sum().alias("extra_cost_usd"),
        pl.col("total_cost_usd_tf").sum().alias("total_cost_usd"),
        pl.col("claim_category").drop_nulls().unique().sort().alias("claim_categories"),
    )

    # ⚠️ IMPORTANT (design note): `invoice_pk` was already built ABOVE (in
    # `claims_with_pk`, before this point) from the RAW invoice_id, and is carried
    # forward unchanged as its own column from here on — it is NOT recomputed here.
    # Below, we swap only the separately-selected `invoice_id` column for the
    # human-readable display label. Consequences:
    #   - Object identity (invoice_pk) and every link built from it (InvoiceClaimLink,
    #     InvoiceProjectLink, and downstream Settlement/Billing Entry links) are
    #     completely unaffected — no object recreation, no broken links.
    #   - `JLR Warranty Claim`'s own invoice_id field (consumed by Claim Validation's
    #     JLR-specific rules, e.g. detect_labor_time_cap.py's YYMMDD-from-invoice_id
    #     slicing, detect_extra_cost_cap.py's string prefix/range checks on invoice_id,
    #     detect_labor_cost_oldcap_jlr.py's hardcoded invoice_id matches) lives in a
    #     completely separate upstream dataset that this file never writes to — those
    #     rules keep operating on the original raw IDs, unaffected by this change.
    #   - Only the *displayed* invoice_id on the final "JLR Invoice" (and, via
    #     merge_invoice.py, the common "Invoice") Ontology object changes — which is
    #     exactly the existing "Invoice" column ClaimGuard's Explorer table already
    #     renders, so no Ontology schema change or widget code change is needed.
    invoices = invoices.join(
        period_label_df, on="invoice_id", how="left"
    ).with_columns(
        pl.coalesce([pl.col("invoice_period_label"), pl.col("invoice_id")]).alias(
            "invoice_id_display"
        )
    )

    # invoice_pk + RAW invoice_id + display label, keyed by invoice_pk. Written here
    # (not earlier) so it can carry invoice_pk — the stable join key downstream
    # consumers (e.g. jlr/excel_export.py in the JLR Invoice Parser repo) should use
    # to recover the original raw invoice_id once the Invoice object's own
    # `invoice_id` property holds the display label instead.
    output_period_label.write_table(
        invoices.select(
            pl.col("invoice_pk"),
            pl.col("invoice_id"),
            pl.col("invoice_id_display").alias("invoice_period_label"),
        )
        .select(_PERIOD_LABEL_SCHEMA.names())
        .cast(_PERIOD_LABEL_SCHEMA)
    )

    result = invoices.select(
        pl.col("invoice_pk").alias(Invoice.invoice_pk),
        pl.col("invoice_id_display").alias(Invoice.invoice_id),
        pl.lit(Customer.JLR).alias(Invoice.customer_id),
        pl.when(pl.col("project").is_not_null())
        .then(pl.concat_list(pl.col("project")))
        .otherwise(pl.lit([], dtype=pl.List(pl.Utf8)))
        .alias(Invoice.project),
        pl.when(pl.col("project").is_not_null())
        .then(pl.concat_list(pl.lit(Customer.JLR) + pl.lit("-") + pl.col("project")))
        .otherwise(pl.lit([], dtype=pl.List(pl.Utf8)))
        .alias(Invoice.project_pk),
        pl.col("invoice_date").alias(Invoice.invoice_date),
        pl.col("claim_count").alias(Invoice.claim_count),
        pl.col("labor_cost").alias(Invoice.labor_cost),
        pl.col("part_cost").alias(Invoice.part_cost),
        pl.col("extra_cost").alias(Invoice.extra_cost),
        pl.col("total_cost").alias(Invoice.total_cost),
        pl.col("currency_code").alias(Invoice.currency_code),
        pl.col("exchange_rate_to_usd").alias(Invoice.exchange_rate_to_usd),
        pl.col("labor_cost_usd").alias(Invoice.labor_cost_usd),
        pl.col("part_cost_usd").alias(Invoice.part_cost_usd),
        pl.col("extra_cost_usd").alias(Invoice.extra_cost_usd),
        pl.col("total_cost_usd").alias(Invoice.total_cost_usd),
        pl.col("claim_categories").alias(Invoice.claim_categories),
        (pl.lit(Customer.JLR) + pl.lit(" Invoice ") + pl.col("project").fill_null("") + pl.lit(" ") + pl.col("invoice_date").cast(pl.Utf8)).alias(Invoice.title),
    )

    output_dataset.write_table(
        result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )
