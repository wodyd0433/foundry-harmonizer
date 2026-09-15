"""PAG Claim Part Item — Join NonRequested + Analysed with Job Documentation + Job Parts."""
from datetime import timedelta
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem
from ._pk import pag_claim_part_item_pk_expr, pag_claim_pk_expr, pag_vin_expr

# ── project → component 매핑 ──
# 청구 대상물의 단위다. J1 계열(J1/J1PA)은 배터리 모듈 단위로, 12V는 팩(제품)
# 단위로 교체·청구된다.
#
# 이 규칙의 원본은 Common Table(create_common_table.py의 _COMPONENT_BY_PROJECT)이며
# Claim Labor/Extra Item은 Common Table의 component 컬럼을 그대로 가져다 쓴다.
# 이 transform만 Common Table을 입력으로 받지 않고 Page1 원본을 직접 읽기 때문에
# 같은 표를 여기에 한 번 더 둔다(두 리포지토리라 코드 공유가 불가). 규칙을 바꿀 때는
# 두 곳을 함께 고쳐야 한다.
_COMPONENT_BY_PROJECT = {"J1": "Module", "J1PA": "Module", "12V": "Pack"}

# ── supplierNo → project 1차 분류 ──
# Common Table(create_common_table.py의 _SUPPLIER_PROJECT_MAP)과 동일하게 유지할 것.
_SUPPLIER_PROJECT_MAP = {"796710": "J1", "890460": "12V"}


def pag_component_expr(col: str = "project") -> pl.Expr:
    """project를 component로 바꾸는 표현식. 미등록 프로젝트는 null."""
    expr = None
    for project, component in _COMPONENT_BY_PROJECT.items():
        cond = pl.col(col) == project
        expr = pl.when(cond).then(pl.lit(component)) if expr is None else expr.when(cond).then(pl.lit(component))
    if expr is None:
        return pl.lit(None, dtype=pl.Utf8)
    return expr.otherwise(pl.lit(None, dtype=pl.Utf8)).cast(pl.Utf8)


def pag_project_expr(supplier_col: str = "supplierNo", part_project_col: str = "_part_project") -> pl.Expr:
    """최종 project. supplierNo 기반 1차 분류 위에 부품 마스터 값을 덮어쓴다.

    supplierNo만으로는 J1과 J1PA를 구분할 수 없다(둘 다 796710). Common Table
    6단계와 같은 방식으로 장착 부품번호를 [Master Data] Part Lists of LGES battery와
    대조해 project를 확정하고, 마스터에 없는 부품은 supplierNo 기반 값을 유지한다.
    """
    expr = None
    for supplier, project in _SUPPLIER_PROJECT_MAP.items():
        cond = pl.col(supplier_col) == supplier
        expr = pl.when(cond).then(pl.lit(project)) if expr is None else expr.when(cond).then(pl.lit(project))
    supplier_project = (
        pl.lit(None, dtype=pl.Utf8) if expr is None else expr.otherwise(pl.lit(None, dtype=pl.Utf8))
    )
    return pl.coalesce(pl.col(part_project_col), supplier_project).cast(pl.Utf8)


def _prepare_part_project_lookup(df, part_col="PartNo", project_col="project"):
    """부품 마스터를 부품번호당 1행 lookup으로 만든다.

    Common Table 리포의 _helpers.prepare_part_project_lookup과 같은 규칙이다
    (두 리포지토리라 코드 공유가 불가능하므로 바꿀 때는 함께 고쳐야 한다).
    부품번호 하나가 서로 다른 project로 등록되어 있으면 조인 결과가 조용히
    뻥튀기되거나 임의의 값이 선택되므로 즉시 실패시킨다.
    """
    lookup = (
        df.select(
            pl.col(part_col).cast(pl.Utf8).str.strip_chars().alias("part_no"),
            pl.col(project_col).cast(pl.Utf8).str.strip_chars().alias("_part_project"),
        )
        .filter(pl.col("part_no").is_not_null() & (pl.col("part_no") != ""))
    )
    conflicts = (
        lookup.group_by("part_no")
        .agg(pl.col("_part_project").drop_nulls().n_unique().alias("_project_count"))
        .filter(pl.col("_project_count") > 1)
    )
    if conflicts.height:
        raise ValueError(
            "Part Lists of LGES battery contains conflicting project values for part numbers: "
            f"{conflicts['part_no'].to_list()}"
        )
    return lookup.unique(subset=["part_no"], keep="first")


def _build_doc_parts(doc_j1, doc_12v, parts_j1, parts_12v):
    """Build warranty-relevant doc_parts: Doc INNER JOIN Parts, grouped."""
    doc = pl.concat([
        doc_j1.polars().select("debit_note_number", "customerStatementId", "warrantyFlag"),
        doc_12v.polars().select("debit_note_number", "customerStatementId", "warrantyFlag"),
    ]).filter(pl.col("warrantyFlag").is_in(["RELEVANT_CREDITED", "RELEVANT"])
    ).select("debit_note_number", "customerStatementId").unique()

    parts = pl.concat([
        parts_j1.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId", "cor_part_partNo", "cor_part_name"),
        parts_12v.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId", "cor_part_partNo", "cor_part_name"),
    ])

    dp = parts.join(doc, on=["debit_note_number", "customerStatementId"], how="inner")
    return dp.group_by(["vin", "claimNo", "cor_part_partNo", "debit_note_number"]).agg(
        pl.col("cor_part_name").first(),
    )


def _join_doc_parts(source_df, doc_parts):
    """LEFT JOIN doc_parts onto source on dbn+vin+claimNo+partNoBuildin."""
    dp = doc_parts.select(
        pl.col("vin").alias("_dp_vin"), pl.col("claimNo").alias("_dp_claimNo"),
        pl.col("cor_part_partNo").alias("_dp_cor_part_partNo"),
        pl.col("debit_note_number").alias("_dp_dbn"),
        pl.col("cor_part_partNo"), pl.col("cor_part_name"),
    )
    return source_df.join(
        dp,
        left_on=["debit_note_number", "vin", "claimNo", "partNoBuildin"],
        right_on=["_dp_dbn", "_dp_vin", "_dp_claimNo", "_dp_cor_part_partNo"],
        how="left",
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
    part_list=Input("ri.foundry.main.dataset.a2133fba-3696-4ab1-9db7-68c29f1e055a"),
)
def compute(output_dataset, nr_j1, nr_12v, an_j1, an_12v, doc_j1, doc_12v, parts_j1, parts_12v, pdf_invoice, exchange_rate, part_list):
    # ── Shared: doc_parts, invoice, part master ──
    doc_parts = _build_doc_parts(doc_j1, doc_12v, parts_j1, parts_12v)
    part_project = _prepare_part_project_lookup(part_list.polars())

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
    nr = _join_doc_parts(nr, doc_parts)
    # 장착 부품번호로 project를 확정한다(J1 / J1PA 구분). 부품 마스터는 부품번호당
    # 1행이라 조인이 행을 늘리지 않는다.
    nr = nr.join(part_project, left_on="partNoBuildin", right_on="part_no", how="left")
    nr = nr.join(inv, on="debit_note_number", how="left")

    nr = nr.with_columns(
        pag_claim_part_item_pk_expr().alias("claim_part_item_pk"),
        pag_claim_pk_expr().alias("claim_pk"),
        # 원본을 직접 읽으므로 Common Table과 동일하게 자리 표시자 VIN을 채운다
        pag_vin_expr().alias("vin"),
        pl.lit(Customer.PAG).alias("customer_id"),
        pl.col("partNoBuildin").alias("part_number"),
        pl.col("cor_part_name").alias("part_description"),
        pl.col("quantityOfParts").cast(pl.Int64, strict=False).alias("quantity"),
        pl.col("currency").alias("currency_code"),
        pag_project_expr().alias("project"),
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
    nr_result = nr_result.with_columns(pag_component_expr().alias("component"))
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

    an = _join_doc_parts(an, doc_parts)
    # NR과 동일하게 장착 부품번호로 project를 확정한다(J1 / J1PA 구분).
    an = an.join(part_project, left_on="partNoBuildin", right_on="part_no", how="left")
    an = an.join(inv, on="debit_note_number", how="left")

    an = an.with_columns(
        pag_claim_part_item_pk_expr().alias("claim_part_item_pk"),
        pag_claim_pk_expr().alias("claim_pk"),
        # 원본을 직접 읽으므로 Common Table과 동일하게 자리 표시자 VIN을 채운다
        pag_vin_expr().alias("vin"),
        pl.lit(Customer.PAG).alias("customer_id"),
        pl.col("partNoBuildin").alias("part_number"),
        pl.col("cor_part_name").alias("part_description"),
        pl.col("_an_qty").cast(pl.Int64, strict=False).alias("quantity"),
        pl.col("currency").alias("currency_code"),
        pag_project_expr().alias("project"),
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
    an_result = an_result.with_columns(pag_component_expr().alias("component"))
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