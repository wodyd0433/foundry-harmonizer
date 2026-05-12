"""PAG Claim Part Item — Join NonRequested + Analysed with Job Documentation + Job Parts."""
from datetime import timedelta
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem

_ZERO_VIN = "0" * 17


def _build_doc_parts(doc_j1, doc_12v, parts_j1, parts_12v):
    """Build warranty-relevant doc_parts: Doc INNER JOIN Parts, grouped."""
    doc = pl.concat([
        doc_j1.polars().select("debit_note_number", "customerStatementId", "warrantyFlag"),
        doc_12v.polars().select("debit_note_number", "customerStatementId", "warrantyFlag"),
    ]).filter(pl.col("warrantyFlag").is_in(["RELEVANT_CREDITED", "RELEVANT"])
    ).select("debit_note_number", "customerStatementId").unique()

    parts = pl.concat([
        parts_j1.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId", "cor_part_partNo", "cor_part_name", "cor_part_amount"),
        parts_12v.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId", "cor_part_partNo", "cor_part_name", "cor_part_amount"),
    ])

    dp = parts.join(doc, on=["debit_note_number", "customerStatementId"], how="inner")
    return dp.group_by(["vin", "claimNo", "cor_part_partNo", "debit_note_number"]).agg(
        pl.col("cor_part_name").first(),
        pl.col("cor_part_amount").sum(),
    )


def _join_doc_parts(source_df, doc_parts):
    """LEFT JOIN doc_parts onto source on dbn+vin+claimNo+partNoBuildin."""
    dp = doc_parts.select(
        pl.col("vin").alias("_dp_vin"), pl.col("claimNo").alias("_dp_claimNo"),
        pl.col("cor_part_partNo").alias("_dp_cor_part_partNo"),
        pl.col("debit_note_number").alias("_dp_dbn"),
        pl.col("cor_part_partNo"), pl.col("cor_part_name"), pl.col("cor_part_amount"),
    )
    return source_df.join(
        dp,
        left_on=["debit_note_number", "vin", "claimNo", "partNoBuildin"],
        right_on=["_dp_dbn", "_dp_vin", "_dp_claimNo", "_dp_cor_part_partNo"],
        how="left",
    )


def _add_pk_helpers(df):
    """Add _pk_vin and _pk_id columns for PK/claim_pk generation."""
    return df.with_columns(
        pl.when(pl.col("vin").is_not_null()).then(pl.col("vin")).otherwise(pl.lit('NoVIN')).alias("_pk_vin"),
        pl.when(pl.col("vin").is_not_null()).then(pl.col("repairStartDateFormatted"))
          .when(pl.col("claimNo").is_not_null()).then(pl.col("claimNo"))
          .otherwise(pl.col("debit_note_number")).alias("_pk_id"),
    )


def _apply_exchange_rate(df, exchange_rate):
    """Apply 10-day rolling average exchange rate."""
    ex = exchange_rate.polars()
    ud = df.select(pl.col("repair_date").unique().alias("repair_date")).drop_nulls()
    dr = ud.join(ex, how="cross").filter(
        (pl.col("date") >= pl.col("repair_date") - timedelta(days=9)) & (pl.col("date") <= pl.col("repair_date"))
    )
    ra = dr.group_by("repair_date").agg(
        (pl.col("KRW_USD_1000").mean() / 1000).alias("rate_KRW"),
        pl.col("EUR_USD").mean().alias("rate_EUR"),
        pl.col("PLN_USD").mean().alias("rate_PLN"),
        pl.col("CNY_USD").mean().alias("rate_CNY"),
        pl.col("GBP_USD").mean().alias("rate_GBP"),
    )
    df = df.join(ra, on="repair_date", how="left")
    df = df.with_columns(
        pl.when(pl.col("currency_code") == "USD").then(1.0)
          .when(pl.col("currency_code") == "KRW").then(pl.col("rate_KRW"))
          .when(pl.col("currency_code") == "EUR").then(pl.col("rate_EUR"))
          .when(pl.col("currency_code") == "PLN").then(pl.col("rate_PLN"))
          .when(pl.col("currency_code") == "CNY").then(pl.col("rate_CNY"))
          .when(pl.col("currency_code") == "GBP").then(pl.col("rate_GBP"))
          .otherwise(pl.lit(None).cast(pl.Float64)).alias("exchange_rate_to_usd"),
    )
    return df.with_columns(
        (pl.col("part_cost") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("part_cost_usd"),
        (pl.col("part_cost_tf") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("part_cost_usd_tf"),
    )


_FINAL_COLS = [
    "claim_part_item_pk", "claim_pk", "vin", "customer_id",
    "part_number", "part_description", "quantity",
    "part_cost", "currency_code", "exchange_rate_to_usd", "part_cost_usd",
    "paid_date", "technical_factor", "part_cost_tf", "part_cost_usd_tf", "project",
    "component",
]


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.4a20fa4a-cf32-41d6-b13f-b672b1ff4bd3",
        checks=ClaimPartItem.checks(),
    ),
    nr_j1=Input("ri.foundry.main.dataset.36d0a6c0-0aa0-468a-9216-1e294a00d34d"),
    nr_12v=Input("ri.foundry.main.dataset.5a293ea0-e361-463c-b8a0-2ca96f8271fa"),
    an_j1=Input("ri.foundry.main.dataset.f76c24f2-a5a6-469f-aa05-3a6937fa54a3"),
    an_12v=Input("ri.foundry.main.dataset.de4ab5e5-3b1a-436f-acbb-7d8abd710dd7"),
    doc_j1=Input("ri.foundry.main.dataset.0faf420b-80dc-41c8-91d8-251f067aacfa"),
    doc_12v=Input("ri.foundry.main.dataset.c1d72ff3-f71f-4190-9894-fc53fe400030"),
    parts_j1=Input("ri.foundry.main.dataset.69e35b6f-5539-446b-a9e7-15ae161f9402"),
    parts_12v=Input("ri.foundry.main.dataset.1e4411d7-d068-45cc-8172-1bedab3ab1b9"),
    pdf_invoice=Input("ri.foundry.main.dataset.2f92347a-7eed-45f6-a6ad-572300f6ba60"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
)
def compute(output_dataset, nr_j1, nr_12v, an_j1, an_12v, doc_j1, doc_12v, parts_j1, parts_12v, pdf_invoice, exchange_rate):
    # ── Shared: doc_parts and invoice ──
    doc_parts = _build_doc_parts(doc_j1, doc_12v, parts_j1, parts_12v)

    inv = pdf_invoice.polars().filter(
        pl.col("transaction_type") == "invoice"
    ).select("debit_note_number", "service_date").group_by("debit_note_number").agg(
        pl.col("service_date").max().alias("paid_date"),
    )

    # ══════════════════════════════════════════════════════════════
    # A. NonRequested
    # ══════════════════════════════════════════════════════════════
    nr = pl.concat([
        nr_j1.polars().select("vin", "claimNo", "debit_note_number", "repairStartDateFormatted", "dateOfSaleFormatted", "partNo", "partNoBuildin", "share", "factorOfAcceptance", "material", "currency", "supplierNo", pl.col("quantityOfParts").cast(pl.Float64)),
        nr_12v.polars().select("vin", "claimNo", "debit_note_number", "repairStartDateFormatted", "dateOfSaleFormatted", "partNo", "partNoBuildin", "share", "factorOfAcceptance", "material", "currency", "supplierNo", pl.col("quantityOfParts").cast(pl.Float64)),
    ])
    # Filter out share=0 or factorOfAcceptance=0
    nr = nr.filter(
        (pl.col("factorOfAcceptance") != 0) & (pl.col("share") != 0)
    )
    nr = _add_pk_helpers(nr)
    nr = _join_doc_parts(nr, doc_parts)
    nr = nr.join(inv, on="debit_note_number", how="left")

    nr = nr.with_columns(
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_pk_vin") + pl.lit("-") + pl.col("claimNo").fill_null("") + pl.lit("-")
         + pl.col("debit_note_number").fill_null("") + pl.lit("-")
         + pl.col("partNo").fill_null("") + pl.lit("-")
         + pl.col("partNoBuildin").fill_null("")).alias("claim_part_item_pk"),
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_pk_vin") + pl.lit("-") + pl.col("claimNo").fill_null("") + pl.lit("-")
         + pl.col("debit_note_number").fill_null("")).alias("claim_pk"),
        pl.lit(Customer.PAG).alias("customer_id"),
        pl.col("partNoBuildin").alias("part_number"),
        pl.col("cor_part_name").alias("part_description"),
        pl.col("quantityOfParts").cast(pl.Int64, strict=False).alias("quantity"),
        pl.col("currency").alias("currency_code"),
        pl.when(pl.col("supplierNo") == "796710").then(pl.lit("J1")).when(pl.col("supplierNo") == "890460").then(pl.lit("12V")).otherwise(pl.lit(None).cast(pl.Utf8)).alias("project"),
        (pl.col("share") / 100 * pl.col("factorOfAcceptance") / 100).alias("technical_factor"),
        (pl.col("material") / pl.col("share") / pl.col("factorOfAcceptance") * 10000).fill_nan(None).alias("part_cost"),
        pl.coalesce(
            pl.col("repairStartDateFormatted").str.to_date("%Y-%m-%d", strict=False),
            pl.col("dateOfSaleFormatted").str.to_date("%Y-%m-%d", strict=False),
        ).alias("repair_date"),
    )
    nr = nr.with_columns(
        (pl.col("part_cost") * pl.col("technical_factor")).fill_nan(None).alias("part_cost_tf"),
    )
    nr_result = nr
    nr_result = _apply_exchange_rate(nr_result, exchange_rate)
    nr_result = nr_result.with_columns(pl.lit("Pack").alias("component"))
    nr_result = nr_result.select(_FINAL_COLS)

    # ══════════════════════════════════════════════════════════════
    # B. Analysed (share=100, foa=100 → technical_factor=1, part_cost=material)
    # ══════════════════════════════════════════════════════════════
    an = pl.concat([
        an_j1.polars().select("vin", "claimNo", "debit_note_number", "repairStartDateFormatted", "dateOfSaleFormatted", "partNo", "partNoBuildin", "material", "currency", "supplierNo"),
        an_12v.polars().select("vin", "claimNo", "debit_note_number", "repairStartDateFormatted", "dateOfSaleFormatted", "partNo", "partNoBuildin", "material", "currency", "supplierNo"),
    ])
    # GROUP BY (vin, claimNo, partNoBuildin, debit_note_number) → material SUM, quantity = row count excluding material=0
    an = an.group_by(["vin", "claimNo", "partNoBuildin", "debit_note_number"]).agg(
        pl.col("repairStartDateFormatted").first(),
        pl.col("dateOfSaleFormatted").first(),
        pl.col("partNo").first(),
        pl.col("material").sum(),
        pl.col("currency").first(),
        pl.col("supplierNo").first(),
        (pl.col("material") != 0).sum().alias("_an_qty"),
    )

    an = _add_pk_helpers(an)
    an = _join_doc_parts(an, doc_parts)
    an = an.join(inv, on="debit_note_number", how="left")


    an = an.with_columns(
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_pk_vin") + pl.lit("-") + pl.col("claimNo").fill_null("") + pl.lit("-")
         + pl.col("debit_note_number").fill_null("") + pl.lit("-")
         + pl.col("partNo").fill_null("") + pl.lit("-")
         + pl.col("partNoBuildin").fill_null("")).alias("claim_part_item_pk"),
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_pk_vin") + pl.lit("-") + pl.col("claimNo").fill_null("") + pl.lit("-")
         + pl.col("debit_note_number").fill_null("")).alias("claim_pk"),
        pl.lit(Customer.PAG).alias("customer_id"),
        pl.col("partNoBuildin").alias("part_number"),
        pl.col("cor_part_name").alias("part_description"),
        pl.col("_an_qty").cast(pl.Int64, strict=False).alias("quantity"),
        pl.col("currency").alias("currency_code"),
        pl.when(pl.col("supplierNo") == "796710").then(pl.lit("J1")).when(pl.col("supplierNo") == "890460").then(pl.lit("12V")).otherwise(pl.lit(None).cast(pl.Utf8)).alias("project"),
        pl.lit(1.0).alias("technical_factor"),
        pl.col("material").cast(pl.Float64).fill_nan(None).alias("part_cost"),
        pl.coalesce(
            pl.col("repairStartDateFormatted").str.to_date("%Y-%m-%d", strict=False),
            pl.col("dateOfSaleFormatted").str.to_date("%Y-%m-%d", strict=False),
        ).alias("repair_date"),
    )
    an = an.with_columns(
        (pl.col("part_cost") * pl.col("technical_factor")).fill_nan(None).alias("part_cost_tf"),
    )
    an_result = _apply_exchange_rate(an, exchange_rate)
    an_result = an_result.with_columns(pl.lit("Pack").alias("component"))
    an_result = an_result.select(_FINAL_COLS)

    # ══════════════════════════════════════════════════════════════
    # C. Concat & output
    # ══════════════════════════════════════════════════════════════
    result = pl.concat([nr_result, an_result], how="vertical_relaxed").unique(subset=["claim_part_item_pk"], keep="first")

    # Rounding
    result = result.with_columns(
        pl.col("part_cost").round(4),
        pl.col("part_cost_usd").round(4),
        pl.col("part_cost_tf").round(4),
        pl.col("part_cost_usd_tf").round(4),
        pl.col("technical_factor").round(4),
        pl.col("exchange_rate_to_usd").round(10),
    )

    result = result.sort(["claim_pk", "claim_part_item_pk"])
    output_dataset.write_table(result)
