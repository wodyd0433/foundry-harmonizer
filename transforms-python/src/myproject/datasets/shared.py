"""Shared constants and utilities used across all customer dataset transforms."""

import polars as pl

from myproject.schemas.enums import DEFAULT_MILEAGE_TYPE, MILEAGE_TYPE_SET


def prepare_country_lookup(
    df: pl.DataFrame,
    iso_col: str = "iso_alpha2",
    name_col: str = "country_name_en_QMS",
) -> pl.DataFrame:
    """Return a validated one-row-per-ISO-alpha2 country lookup.

    ISO codes are normalized before validation. Conflicting QMS names for the
    same code fail fast so a lookup join can never fan out source rows.
    """
    lookup = (
        df.select(
            pl.col(iso_col).cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("country_ISO_alpha2"),
            pl.col(name_col).cast(pl.Utf8).str.strip_chars().alias("country_name"),
        )
        .filter(pl.col("country_ISO_alpha2").is_not_null() & (pl.col("country_ISO_alpha2") != ""))
    )
    conflicts = (
        lookup.group_by("country_ISO_alpha2")
        .agg(pl.col("country_name").drop_nulls().n_unique().alias("_name_count"))
        .filter(pl.col("_name_count") > 1)
    )
    if conflicts.height:
        raise ValueError(
            "Country Code (NEW) contains conflicting country_name_en_QMS values for ISO keys: "
            f"{conflicts['country_ISO_alpha2'].to_list()}"
        )
    return lookup.unique(subset=["country_ISO_alpha2"], keep="first")


def sanitize_nan(df: pl.DataFrame) -> pl.DataFrame:
    """Replace NaN with null in all Float64 columns.

    The Ontology rejects NaN as an invalid Double value, so this should be
    called before writing any DataFrame that may contain NaN in numeric columns.
    """
    float_cols = [name for name, dtype in df.schema.items() if dtype == pl.Float64]
    if not float_cols:
        return df
    return df.with_columns(
        pl.when(pl.col(c).is_nan()).then(None).otherwise(pl.col(c)).alias(c) for c in float_cols
    )

# Repair shop(정비소/딜러) 코드에서 "값 없음"을 뜻하는 자리 표시자들.
# Excel/CSV 파싱 단계에서 빈 셀이 문자열로 남는 경우가 많아 null로 되돌린다.
REPAIR_SHOP_ID_NULL_TOKENS = ("", "NAN", "NA", "N/A", "NONE", "NULL", "-", "--")


def repair_shop_id_expr(col: str) -> pl.Expr:
    """원천 정비소 코드를 Warranty Claim의 repair_shop_id 형태로 정규화한다.

    공백을 제거하고 자리 표시자 값은 null로 만든다. Excel 파싱에서 숫자 코드가
    "36443.0"처럼 실수로 읽히는 경우가 있어 소수부도 떼어낸다.
    """
    normalized = (
        pl.col(col)
        .cast(pl.Utf8, strict=False)
        .str.strip_chars()
        .str.replace(r"\.0+$", "")
    )
    return (
        pl.when(normalized.str.to_uppercase().is_in(REPAIR_SHOP_ID_NULL_TOKENS))
        .then(pl.lit(None, dtype=pl.Utf8))
        .otherwise(normalized)
    )


def repair_shop_pk_expr(
    customer_id: "str | pl.Expr",
    repair_shop_id: "str | pl.Expr" = "repair_shop_id",
) -> pl.Expr:
    """Repair Shop 객체를 가리키는 FK: "{customer_id}-{repair_shop_id}".

    정비소 코드는 OEM마다 독립적으로 발급되어 서로 충돌하므로 customer_id를 접두어로
    붙인다. PAG(`pag/_pk.pag_repair_shop_pk_expr`)가 먼저 쓰던 규약과 동일하다.

    customer_id가 행마다 다른 고객사(VW 그룹의 브랜드별 customer_id 등)는 문자열 대신
    컬럼 식을 넘긴다. repair_shop_id도 컬럼 이름 대신 식을 넘길 수 있어, 원본 코드를
    가공해야 하는 고객사(GM의 BAC 추출 등)가 같은 규약을 그대로 쓸 수 있다.

    정비소 코드가 null이면 concat_str가 null을 전파해 FK도 null이 되고, 정비소를 알 수
    없는 claim은 링크되지 않는다.
    """
    prefix = pl.lit(customer_id) if isinstance(customer_id, str) else customer_id
    shop_id = pl.col(repair_shop_id) if isinstance(repair_shop_id, str) else repair_shop_id
    return pl.concat_str([prefix, shop_id], separator="-")


# Maps raw mileage type codes from source systems to ECMA-402 unit identifiers.
# These values are used by the Mileage property's unitsPropertyId display formatting
# on the Repair Event and Warranty Claim object types.
#   "mile"      → displays as "mi"  (Foundry Intl.NumberFormat, short form)
#   "kilometer" → displays as "km"  (Foundry Intl.NumberFormat, short form)
MILEAGE_TYPE_MAP: dict[str, str] = {
    "M": "mile",
    "K": "kilometer",
    "km": "kilometer",
    "kilometer": "kilometer",  # BMW uses full word
    "kilometers": "kilometer",  # Handle plural form
    "mls": "mile",
    "mile": "mile",  # Handle full word
    "miles": "mile",  # Handle plural form
}

def sanitize_mileage_type(df: pl.DataFrame, col: str = "mileage_type") -> pl.DataFrame:
    """Normalize mileage_type values from upstream customer repos.

    1. Strips whitespace and lowercases for fuzzy matching.
    2. Maps known aliases via MILEAGE_TYPE_MAP (e.g. "km" → "kilometer").
    3. Replaces null / empty strings with DEFAULT_MILEAGE_TYPE.
    4. Raises ValueError if unknown values remain after mapping, so the
       build fails loudly instead of silently pushing bad data to the Ontology.
    """
    if col not in df.columns:
        return df

    # Normalize: strip + lowercase, then map
    normalized = pl.col(col).str.strip_chars().str.to_lowercase()

    # Build a when/then chain from MILEAGE_TYPE_MAP
    expr = pl.when(normalized.is_null() | (normalized == "")).then(pl.lit(DEFAULT_MILEAGE_TYPE))
    for raw_val, clean_val in MILEAGE_TYPE_MAP.items():
        expr = expr.when(normalized == raw_val.lower()).then(pl.lit(clean_val))
    expr = expr.otherwise(normalized)  # keep original (will be caught below)

    df = df.with_columns(expr.alias(col))

    # Validate: reject any value not in the allowed set
    remaining = df.filter(~pl.col(col).is_in(MILEAGE_TYPE_SET))
    if remaining.height > 0:
        bad_vals = remaining[col].unique().to_list()
        raise ValueError(
            f"Found {remaining.height} rows with unknown {col} values after mapping: {bad_vals}. "
            f"Add them to MILEAGE_TYPE_MAP in shared.py."
        )

    return df
