"""VW FA Harmonized — VW_FA_Combined → Harmonizer preprocessing.

The Downloader owns the atomic FA invoice provenance and APOS contracts. This transform
validates and preserves those contracts without deriving invoice, source, campaign, or
labor identities. Technical provenance is retained only in this harmonized dataset;
ontology-shaped outputs do not expose it.
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from . import _constants as C

_DEFAULT_TF_PERCENT = 100.0
_REQUIRED_INVOICE_PROVENANCE = (
    "source_file_id",
    "invoice_group_key",
    "invoice_id_source",
)
_REQUIRED_APOS_FIELDS = (
    "campaign_code",
    "labor_code",
    "labor_description",
)


def _clean_string(column: str) -> pl.Expr:
    value = pl.col(column).cast(pl.Utf8, strict=False).str.strip_chars()
    return pl.when(value == "").then(pl.lit(None, dtype=pl.Utf8)).otherwise(value)


def _normalized_invoice_id(column: str = "invoice_id") -> pl.Expr:
    """Return the Downloader-compatible comparison identity for an actual invoice ID."""
    return _clean_string(column).str.replace_all(r"\s+", "").str.to_uppercase()


def require_invoice_technical_fields(df: pl.LazyFrame) -> pl.LazyFrame:
    """Atomically require and validate the upstream FA invoice provenance contract.

    No fallback is permitted. In particular, raw invoice IDs and source file identities
    must never be promoted into ``invoice_group_key`` in this repository.
    """
    columns = set(df.collect_schema().names())
    missing = [column for column in _REQUIRED_INVOICE_PROVENANCE if column not in columns]
    if missing:
        raise ValueError(
            "VW FA invoice provenance contract is missing required upstream columns: "
            + ", ".join(missing)
        )
    if "invoice_id" not in columns:
        raise ValueError(
            "VW FA invoice provenance contract is missing business column: invoice_id"
        )

    normalized = df.with_columns(
        _clean_string("source_file_id").alias("source_file_id"),
        _clean_string("invoice_group_key").alias("invoice_group_key"),
        _clean_string("invoice_id_source").alias("invoice_id_source"),
        _clean_string("invoice_id").alias("invoice_id"),
    ).with_columns(_normalized_invoice_id().alias("_normalized_invoice_id"))

    actual_present = pl.col("_normalized_invoice_id").is_not_null()
    valid_group = pl.when(actual_present).then(
        pl.col("invoice_group_key")
        == pl.concat_str([pl.lit("ID-"), pl.col("_normalized_invoice_id")])
    ).otherwise(
        pl.col("invoice_group_key").str.contains(r"^FILE-[0-9a-f]{64}$")
    )
    valid_source = pl.when(actual_present).then(
        pl.col("invoice_id_source") == "source_report_metadata"
    ).otherwise(pl.col("invoice_id_source") == "absent")

    failures = normalized.select(
        pl.col("source_file_id").is_null().sum().alias("missing_source_file_id"),
        pl.col("invoice_group_key").is_null().sum().alias("missing_invoice_group_key"),
        pl.col("invoice_id_source").is_null().sum().alias("missing_invoice_id_source"),
        (~valid_group.fill_null(False)).sum().alias("invalid_invoice_group_key"),
        (~valid_source.fill_null(False)).sum().alias("invalid_invoice_id_source"),
    ).collect().row(0, named=True)
    invalid = {name: count for name, count in failures.items() if count}
    if invalid:
        details = ", ".join(f"{name}={count}" for name, count in invalid.items())
        raise ValueError(f"Invalid VW FA invoice provenance contract: {details}")

    return normalized.drop("_normalized_invoice_id")


def require_apos_fields(df: pl.LazyFrame) -> pl.LazyFrame:
    """Require the Downloader's exact additive APOS contract without normalizing it."""
    columns = set(df.collect_schema().names())
    missing = [column for column in _REQUIRED_APOS_FIELDS if column not in columns]
    if missing:
        raise ValueError(
            "VW FA APOS contract is missing required upstream columns: "
            + ", ".join(missing)
        )
    return df


def _back_calculate_to_tf100(cost_col: str) -> pl.Expr:
    """cost(post-TF) → TF=100 baseline; null/zero TF is treated as 100."""
    safe_tf = (
        pl.when(pl.col("tf").is_null() | (pl.col("tf") == 0))
        .then(pl.lit(_DEFAULT_TF_PERCENT))
        .otherwise(pl.col("tf").cast(pl.Float64).abs())
    )
    return pl.col(cost_col).cast(pl.Float64) / (safe_tf / 100.0)


def build_harmonized(
    vw_fa_combined: pl.LazyFrame,
    module_pn_master: pl.LazyFrame,
) -> pl.LazyFrame:
    """Build the harmonized FA frame while preserving canonical APOS values verbatim."""
    base = require_apos_fields(
        require_invoice_technical_fields(vw_fa_combined)
    ).filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
    df = base.with_columns(
        pl.col("country_ISO_alpha2")
        .cast(pl.Utf8, strict=False)
        .alias("country_ISO_alpha2"),
        pl.col("country_name").cast(pl.Utf8, strict=False).alias("country_name"),
        C.customer_id_expr(base).alias("customer_id"),
        _back_calculate_to_tf100("part_cost").alias("part_cost_tf100"),
        _back_calculate_to_tf100("labor_cost").alias("labor_cost_tf100"),
        _back_calculate_to_tf100("extra_cost").alias("extra_cost_tf100"),
        _back_calculate_to_tf100("total_cost").alias("total_cost_tf100"),
    ).with_columns(C.repair_event_pk_expr().alias("repair_event_pk"))
    return C.add_demounted_mounted_pjt(df, module_pn_master)


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.0f8ade2a-344f-4c7d-bea2-90146830148d"),
    vw_fa_combined=Input("ri.foundry.main.dataset.caa967f9-2a9a-4f5d-b5fe-32378461009c"),
    module_pn_master=Input("ri.foundry.main.dataset.73164a57-a637-44e7-ba0c-8f1b7d63fad5"),
)
def compute(
    vw_fa_combined: LightweightInput,
    module_pn_master: LightweightInput,
    output_dataset: LightweightOutput,
) -> None:
    output_dataset.write_table(
        build_harmonized(
            vw_fa_combined.polars(lazy=True),
            module_pn_master.polars(lazy=True),
        )
    )
