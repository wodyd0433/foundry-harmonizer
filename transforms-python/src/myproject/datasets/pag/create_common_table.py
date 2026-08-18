"""PAG Common Table — unified NR+AN base with exchange rate, dealer, job parts, serial numbers, DTC."""
from datetime import timedelta
import polars as pl
from transforms.api import transform, Input, Output
from ..shared import prepare_country_lookup
from ._pk import pag_vin_expr

_SHARED_COLS = [
    "supplierNo", "debit_note_number", "vin", "claimNo",
    "repairStartDateFormatted", "currency", "dealId", "dealerCountry",
    "mileage", "mileageType", "modelYear", "orderTypeDesignation",
    "dateOfManufactureFormatted", "dateOfSaleFormatted", "customerDeliveryDateFormatted",
    "partNo", "partNoBuildin",
    "wage", "material", "handling", "landing", "total",
]
_NR_EXTRA = ["share", "factorOfAcceptance", "quantityOfParts"]
_AN_EXTRA = ["barcode", "deliveryOrderNo"]
_CURRENCY_COL_MAP = {
    "KRW": ("KRW_USD_1000", 1000.0), "EUR": ("EUR_USD", 1.0),
    "PLN": ("PLN_USD", 1.0), "CNY": ("CNY_USD", 1.0), "GBP": ("GBP_USD", 1.0),
}

# ── Serial Number → Module ID mapping tables ──
_DAY_MAP = {
    '1': '01', '2': '02', '3': '03', '4': '04', '5': '05',
    '6': '06', '7': '07', '8': '08', '9': '09', 'A': '10',
    'B': '11', 'C': '12', 'D': '13', 'E': '14', 'F': '15',
    'G': '16', 'H': '17', 'J': '18', 'K': '19', 'L': '20',
    'M': '21', 'N': '22', 'P': '23', 'R': '24', 'S': '25',
    'T': '26', 'V': '27', 'W': '28', 'X': '29', 'Y': '30',
    '0': '31',
}
_MONTH_MAP = {
    '1': '01', '2': '02', '3': '03', '4': '04', '5': '05',
    '6': '06', '7': '07', '8': '08', '9': '09', 'A': '10',
    'B': '11', 'C': '12',
}
# 연도 코드는 혼동 문자(I, O, Q, U)를 건너뛰는 규칙을 따른다. 2026년 이후
# 생산분이 들어와도 조용히 변환 실패하지 않도록 미리 확장해 둔다.
_YEAR_MAP = {
    '7': '17', '8': '18', '9': '19', 'A': '20', 'B': '21',
    'C': '22', 'D': '23', 'E': '24', 'F': '25', 'G': '26',
    'H': '27', 'J': '28', 'K': '29', 'L': '30',
}
_NM_MAP = {'1': 'PNF', '2': 'PMF'}
_LINE_MAP = {'4': 'F', '6': 'S', '8': 'E', '9': 'Q', '0': 'R'}


def _transform_serial(sn):
    """Transform a single serial number to module_id format."""
    if sn is None:
        return None
    # 원본에 공백/소문자가 섞여 들어오는 경우가 있어 먼저 정규화한다.
    # (정규화 전에는 소문자 시리얼이 매핑 실패로 원본 그대로 남았다.)
    sn = sn.strip().upper()
    if not sn.startswith("09"):
        return sn
    if len(sn) != 24:
        return "invalid SerialNo"
    # Extract characters (1-indexed positions → 0-indexed)
    day_chr = sn[16]    # 17th
    month_chr = sn[15]  # 16th
    year_chr = sn[14]   # 15th
    nm_chr = sn[18]     # 19th
    line_chr = sn[17]   # 18th
    index_val = sn[20:24]  # 21~24th (4-digit)
    # Map each extracted character
    day = _DAY_MAP.get(day_chr)
    month = _MONTH_MAP.get(month_chr)
    year = _YEAR_MAP.get(year_chr)
    nm = _NM_MAP.get(nm_chr)
    line = _LINE_MAP.get(line_chr)
    if any(v is None for v in [day, month, year, nm, line]):
        return sn
    return f"LGC-POL{day}.{month}.{year}{nm}{line}{index_val}"

@transform.using(
    output=Output("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
    nr_j1=Input("ri.foundry.main.dataset.36d0a6c0-0aa0-468a-9216-1e294a00d34d"),
    nr_12v=Input("ri.foundry.main.dataset.5a293ea0-e361-463c-b8a0-2ca96f8271fa"),
    an_j1=Input("ri.foundry.main.dataset.f76c24f2-a5a6-469f-aa05-3a6937fa54a3"),
    an_12v=Input("ri.foundry.main.dataset.de4ab5e5-3b1a-436f-acbb-7d8abd710dd7"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
    dealer=Input("ri.foundry.main.dataset.cbd6123e-fd40-4e82-bdf0-dc76af8419e9"),
    country_code=Input("ri.foundry.main.dataset.d7b99c8b-1d48-4cf3-a49b-19d30d7a4bf0"),
    pdf_invoice=Input("ri.foundry.main.dataset.2f92347a-7eed-45f6-a6ad-572300f6ba60"),
    doc_j1=Input("ri.foundry.main.dataset.0faf420b-80dc-41c8-91d8-251f067aacfa"),
    doc_12v=Input("ri.foundry.main.dataset.c1d72ff3-f71f-4190-9894-fc53fe400030"),
    parts_j1=Input("ri.foundry.main.dataset.69e35b6f-5539-446b-a9e7-15ae161f9402"),
    parts_12v=Input("ri.foundry.main.dataset.1e4411d7-d068-45cc-8172-1bedab3ab1b9"),
    sn_j1=Input("ri.foundry.main.dataset.da863737-2476-4647-8d36-dcbea5feb6bb"),
    sn_12v=Input("ri.foundry.main.dataset.157d577f-07ca-4ed7-ae7e-8e765f714d1d"),
    va_j1=Input("ri.foundry.main.dataset.8ab39520-5e8e-41bc-ad2f-cd1b41b4dfc5"),
    va_12v=Input("ri.foundry.main.dataset.4b9a580c-54ac-4b84-8738-e6af40a6053d"),
    fc_j1=Input("ri.foundry.main.dataset.9065ddc3-42ac-4738-9b92-fc5b14a65db1"),
    fc_12v=Input("ri.foundry.main.dataset.ade4249a-132f-4421-848c-1e8d264f6913"),
    vi_j1=Input("ri.foundry.main.dataset.0a47b8fd-41e8-4bf7-aec6-863a223565ff"),
    vi_12v=Input("ri.foundry.main.dataset.7a8b4862-4126-4cd6-a1cf-94e1fb4723ef"),
)
def compute(output, nr_j1, nr_12v, an_j1, an_12v, exchange_rate, dealer, country_code,
            pdf_invoice, doc_j1, doc_12v, parts_j1, parts_12v, sn_j1, sn_12v,
            va_j1, va_12v, fc_j1, fc_12v, vi_j1, vi_12v):
    # ── 1. NonRequested ──
    nr = pl.concat([
        nr_j1.polars().select(_SHARED_COLS + _NR_EXTRA),
        nr_12v.polars().select(_SHARED_COLS + _NR_EXTRA),
    ], how="vertical_relaxed").filter(
        (pl.col("factorOfAcceptance") != 0) & (pl.col("share") != 0)
    )
    nr = nr.with_columns(
        (pl.col("wage") / pl.col("share") / pl.col("factorOfAcceptance") * 10000).fill_nan(None).alias("wage_origin"),
        (pl.col("material") / pl.col("share") / pl.col("factorOfAcceptance") * 10000).fill_nan(None).alias("material_origin"),
        (pl.col("handling") / pl.col("share") / pl.col("factorOfAcceptance") * 10000).fill_nan(None).alias("handling_origin"),
        (pl.col("landing") / pl.col("share") / pl.col("factorOfAcceptance") * 10000).fill_nan(None).alias("landing_origin"),
        (pl.col("share") * pl.col("factorOfAcceptance") / 10000).alias("_tf_row"),
        pl.lit("Nonrequested").alias("type"),
        pl.when(pl.col("supplierNo") == "796710").then(pl.lit("J1"))
          .when(pl.col("supplierNo") == "890460").then(pl.lit("12V"))
          .otherwise(pl.col("supplierNo")).alias("project"),
    )
    _GK = ["vin", "claimNo", "debit_note_number"]
    nr_agg = nr.group_by(_GK).agg(
        pl.col("type").first(), pl.col("project").first(),
        pl.col("repairStartDateFormatted").first(), pl.col("currency").first(),
        pl.col("dealId").first(), pl.col("dealerCountry").first(),
        pl.col("mileage").first(), pl.col("mileageType").first(),
        pl.col("modelYear").first(),
        pl.col("orderTypeDesignation").first().alias("model"),
        pl.col("dateOfManufactureFormatted").first(),
        pl.col("dateOfSaleFormatted").first(),
        pl.col("customerDeliveryDateFormatted").first(),
        pl.col("partNo").alias("part_removed"),
        pl.col("partNoBuildin").unique().alias("part_installed"),
        pl.col("quantityOfParts").first().alias("result_parts_cnt"),
        pl.col("share"), pl.col("factorOfAcceptance"),
        pl.col("wage").sum().alias("wage_sum"), pl.col("material").sum().alias("material_sum"),
        pl.col("handling").sum().alias("handling_sum"), pl.col("landing").sum().alias("landing_sum"),
        pl.col("total").sum().alias("total_sum"),
        pl.col("wage_origin").mean(), pl.col("material_origin").mean(),
        pl.col("handling_origin").mean(), pl.col("landing_origin").mean(),
        pl.col("_tf_row").sum().alias("technical_factor"),
    )
    nr_agg = nr_agg.with_columns(
        pl.lit(None).cast(pl.List(pl.Utf8)).alias("barcode"),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias("deliveryOrderNo"),
    )

    # ── 2. Analysed ──
    an = pl.concat([
        an_j1.polars().select(_SHARED_COLS + _AN_EXTRA),
        an_12v.polars().select(_SHARED_COLS + _AN_EXTRA),
    ], how="vertical_relaxed")
    an = an.with_columns(
        pl.col("wage").cast(pl.Float64).alias("wage_origin"),
        pl.col("material").cast(pl.Float64).alias("material_origin"),
        pl.col("handling").cast(pl.Float64).alias("handling_origin"),
        pl.col("landing").cast(pl.Float64).alias("landing_origin"),
        pl.lit("Analysed").alias("type"),
        pl.when(pl.col("supplierNo") == "796710").then(pl.lit("J1"))
          .when(pl.col("supplierNo") == "890460").then(pl.lit("12V"))
          .otherwise(pl.col("supplierNo")).alias("project"),
    )
    an_agg = an.group_by(_GK).agg(
        pl.col("type").first(), pl.col("project").first(),
        pl.col("repairStartDateFormatted").first(), pl.col("currency").first(),
        pl.col("dealId").first(), pl.col("dealerCountry").first(),
        pl.col("mileage").first(), pl.col("mileageType").first(),
        pl.col("modelYear").first(),
        pl.col("orderTypeDesignation").first().alias("model"),
        pl.col("dateOfManufactureFormatted").first(),
        pl.col("dateOfSaleFormatted").first(),
        pl.col("customerDeliveryDateFormatted").first(),
        pl.col("barcode"),
        pl.col("deliveryOrderNo"),
        pl.col("partNo").alias("part_removed"),
        pl.col("partNoBuildin").unique().alias("part_installed"),
        (pl.count() - (pl.col("material") == 0).sum()).cast(pl.Int64).alias("result_parts_cnt"),
        pl.col("wage").sum().alias("wage_sum"), pl.col("material").sum().alias("material_sum"),
        pl.col("handling").sum().alias("handling_sum"), pl.col("landing").sum().alias("landing_sum"),
        pl.col("total").sum().alias("total_sum"),
        pl.col("wage_origin").sum(), pl.col("material_origin").sum(),
        pl.col("handling_origin").sum(), pl.col("landing_origin").sum(),
        pl.lit(1.0).alias("technical_factor"),
        pl.count().alias("_rc"),
    )
    an_agg = an_agg.with_columns(
        pl.col("_rc").map_elements(lambda n: [1.0] * n, return_dtype=pl.List(pl.Float64)).alias("share"),
        pl.col("_rc").map_elements(lambda n: [1.0] * n, return_dtype=pl.List(pl.Float64)).alias("factorOfAcceptance"),
    ).drop("_rc")

    # ── 3. Union ──
    _UC = [
        "vin", "claimNo", "debit_note_number", "type", "project",
        "repairStartDateFormatted", "currency", "dealId", "dealerCountry",
        "mileage", "mileageType", "modelYear", "model",
        "dateOfManufactureFormatted", "dateOfSaleFormatted", "customerDeliveryDateFormatted",
        "barcode", "deliveryOrderNo", "part_removed", "part_installed", "result_parts_cnt",
        "share", "factorOfAcceptance",
        "wage_sum", "material_sum", "handling_sum", "landing_sum", "total_sum",
        "wage_origin", "material_origin", "handling_origin", "landing_origin",
        "technical_factor",
    ]
    combined = pl.concat([nr_agg.select(_UC), an_agg.select(_UC)], how="vertical_relaxed").with_columns(
        pl.lit("PAG").alias("customer_id"),
        pl.col("result_parts_cnt").cast(pl.Int64),
    ).filter(pl.col("total_sum") != 0)

    # ── 4. Exchange Rate ──
    combined = combined.with_columns(
        pl.coalesce(
            pl.col("repairStartDateFormatted").str.to_date("%Y-%m-%d", strict=False),
            pl.col("dateOfSaleFormatted").str.to_date("%Y-%m-%d", strict=False),
        ).alias("_rd"),
    )
    er = exchange_rate.polars()
    def _er(df, er_df):
        rows = []
        for r in df.iter_rows(named=True):
            cur, rd = r["currency"], r["_rd"]
            if cur is None or rd is None:
                rows.append(None)
            elif cur == "USD":
                rows.append(1.0)
            elif cur in _CURRENCY_COL_MAP:
                c, d = _CURRENCY_COL_MAP[cur]
                s = er_df.filter((pl.col("date") >= rd - timedelta(days=9)) & (pl.col("date") <= rd)).select(c)
                rate = s[c].mean() if len(s) > 0 else None
                rows.append(rate / d if rate is not None else None)
            else:
                rows.append(None)
        return df.with_columns(pl.Series("exchange_rate_to_usd", rows, dtype=pl.Float64))
    combined = _er(combined, er)
    for c in ["wage", "material", "handling", "landing", "total"]:
        combined = combined.with_columns((pl.col(f"{c}_sum") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias(f"{c}_sum_usd"))
    for c in ["wage", "material", "handling", "landing"]:
        combined = combined.with_columns((pl.col(f"{c}_origin") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias(f"{c}_origin_usd"))

    # ── 4b. PDF Invoice (service_date, warranty_costs_month, transaction_number) ──
    inv_df = pdf_invoice.polars().filter(
        pl.col("transaction_type") == "invoice"
    ).select(
        "debit_note_number",
        pl.col("service_date"),
        pl.col("warranty_costs_month"),
        pl.col("transaction_number"),
        pl.col("filename").alias("invoice_filename"),
    ).unique(subset=["debit_note_number"])
    combined = combined.join(inv_df, on="debit_note_number", how="left")

    # ── 4c. Vehicle Info (customerComplaintDate, vehicleAcceptanceDate) ──
    vi = pl.concat([
        vi_j1.polars().select("vin", "claimNo", "debit_note_number", "customerComplaintDate", "vehicleAcceptanceDate"),
        vi_12v.polars().select("vin", "claimNo", "debit_note_number", "customerComplaintDate", "vehicleAcceptanceDate"),
    ], how="vertical_relaxed").unique(subset=["vin", "claimNo", "debit_note_number"])
    combined = combined.join(vi, on=["vin", "claimNo", "debit_note_number"], how="left")

    # ── 5. Dealer Address + Country Code (NEW) ──
    # Dealer and country lookups are both reduced to one row per key before
    # joining, preventing either lookup from multiplying claim rows.
    country_lookup = prepare_country_lookup(country_code.polars())
    dl = (
        dealer.polars()
        .select(
            pl.col("Dealer_ID").cast(pl.Utf8).alias("dealId"),
            pl.col("Region").alias("region"),
            pl.col("Country_ISO_alpha2")
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("country_ISO_alpha2"),
            pl.col("City").alias("city"),
        )
        .unique(subset=["dealId"], keep="first")
        .join(country_lookup, on="country_ISO_alpha2", how="left")
    )
    combined = combined.join(dl, on="dealId", how="left")

    # ── 6. Job Parts ──
    doc = pl.concat([
        doc_j1.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId", "warrantyFlag"),
        doc_12v.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId", "warrantyFlag"),
    ], how="vertical_relaxed").filter(pl.col("warrantyFlag").is_in(["RELEVANT", "RELEVANT_CREDITED"]))
    parts = pl.concat([
        parts_j1.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId", "cor_part_partNo", "cor_part_amount"),
        parts_12v.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId", "cor_part_partNo", "cor_part_amount"),
    ], how="vertical_relaxed")
    doc_job = doc.join(parts, on=["vin", "claimNo", "debit_note_number", "customerStatementId"], how="inner") \
        .group_by(["vin", "claimNo", "debit_note_number", "cor_part_partNo"]) \
        .agg(pl.col("cor_part_amount").sum().alias("job_parts_cnt"))
    # Explode part_installed list to join, then re-aggregate
    _list_cols = {"part_installed", "barcode", "deliveryOrderNo", "part_removed", "share", "factorOfAcceptance"}
    comb_exp = combined.with_row_index("_idx").explode("part_installed")
    comb_exp = comb_exp.join(doc_job, left_on=["vin", "claimNo", "debit_note_number", "part_installed"],
                             right_on=["vin", "claimNo", "debit_note_number", "cor_part_partNo"], how="left")
    _reagg = [pl.col("job_parts_cnt").sum().cast(pl.Int64)]
    for c in combined.columns:
        if c == "_idx":
            continue
        if c == "part_installed":
            _reagg.append(pl.col(c).unique())
        elif c in _list_cols:
            _reagg.append(pl.col(c).first())
        else:
            _reagg.append(pl.col(c).first())
    combined = comb_exp.group_by("_idx").agg(_reagg).drop("_idx")

    # ── 7. Serial Numbers ──
    sn = pl.concat([
        sn_j1.polars().select("vin", "claimNo", "debit_note_number", "partNumber", "removedSerialNumber"),
        sn_12v.polars().select("vin", "claimNo", "debit_note_number", "partNumber", "removedSerialNumber"),
    ], how="vertical_relaxed")
    sn = sn.unique(subset=["vin", "claimNo", "debit_note_number", "partNumber", "removedSerialNumber"])
    # 같은 시리얼이 partNumber만 다르게 여러 번 실려 오므로 claim 단위로 한 번 더
    # 중복을 제거한다. null 원소도 함께 걷어내고, cnt는 중복 제거 후 기준으로 센다.
    sn_agg = sn.group_by(["vin", "claimNo", "debit_note_number"]).agg(
        pl.col("removedSerialNumber").drop_nulls().unique(maintain_order=True).alias("removed_serial"),
        pl.col("removedSerialNumber").drop_nulls().n_unique().alias("removed_serial_cnt"),
    )
    combined = combined.join(sn_agg, on=["vin", "claimNo", "debit_note_number"], how="left")
    # Convert [null] removed_serial to null
    combined = combined.with_columns(
        pl.when(pl.col("removed_serial").list.eval(pl.element().is_not_null()).list.sum() == 0)
          .then(pl.lit(None).cast(pl.List(pl.Utf8)))
          .otherwise(pl.col("removed_serial"))
          .alias("removed_serial"),
    )

    # ── 7b. Transform removed_serial → serial_number (module_id) ──
    combined = combined.with_columns(
        pl.col("removed_serial").map_elements(
            lambda lst: [_transform_serial(s) for s in lst] if lst is not None else None,
            return_dtype=pl.List(pl.Utf8),
        ).alias("serial_number"),
    )

    # ── 8. Vehicle Analysis + Fault Codes DVAL → ecu, dtc, description, dtc_cnt ──
    va = pl.concat([
        va_j1.polars().select("fapId", "vin", "claimNo", "debit_note_number", "protocolType"),
        va_12v.polars().select("fapId", "vin", "claimNo", "debit_note_number", "protocolType"),
    ], how="vertical_relaxed").filter(pl.col("protocolType") == "BEFOREREP").select("fapId", "vin", "claimNo", "debit_note_number")

    fc = pl.concat([
        fc_j1.polars().select("fapId", "ecu", "value", "description"),
        fc_12v.polars().select("fapId", "ecu", "value", "description"),
    ], how="vertical_relaxed").filter(
        (pl.col("ecu") == "BATTERIEMANAGER_HV") & (pl.col("description").str.contains("CMC"))
    )

    # Join VA + FC on fapId, then carry vin/claimNo/dbn from VA
    va_fc = va.join(fc, on="fapId", how="inner")

    # Deduplicate: keep only unique (dtc, dtc_description) pairs per claim
    va_fc = va_fc.unique(subset=["vin", "claimNo", "debit_note_number", "value", "description"])

    # Extract module number from description (format: CMC_XX or CMCXX where XX is a number)
    # Count distinct modules per repair event, not total DTC codes
    # e.g. CMC_2_Selftest → "2", Diag_F_CMC20_Performance_SDD → "20"
    va_fc = va_fc.with_columns(
        pl.col("description").str.extract(r"CMC_?(\d+)", 1).alias("_module_number"),
    )

    # Group by vin+claimNo+dbn → arrays
    dval = va_fc.group_by(["vin", "claimNo", "debit_note_number"]).agg(
        pl.col("ecu").alias("ecu"),
        pl.col("value").alias("dtc"),
        pl.col("description").alias("dtc_description"),
        pl.col("_module_number").drop_nulls().n_unique().alias("dtc_cnt"),
    )

    # Convert empty/null arrays to null
    for col in ["ecu", "dtc", "dtc_description"]:
        dval = dval.with_columns(
            pl.when(pl.col(col).list.eval(pl.element().is_not_null()).list.sum() == 0)
              .then(pl.lit(None).cast(pl.List(pl.Utf8)))
              .otherwise(pl.col(col))
              .alias(col),
        )

    combined = combined.join(dval, on=["vin", "claimNo", "debit_note_number"], how="left")
    combined = combined.with_columns(pl.col("dtc_cnt").fill_null(0))

    # ── 8b. VOC (from Job Documentation) ──
    _voc_cols = ["vin", "claimNo", "debit_note_number", "customerStatementId",
                 "cau_location_fes5Id", "cau_location_locationTextBezeichnung",
                 "cau_symptom_schadensArtId", "cau_symptom_symptomTextBezeichnung"]
    doc_voc = pl.concat([
        doc_j1.polars().select(_voc_cols + ["warrantyFlag"]),
        doc_12v.polars().select(_voc_cols + ["warrantyFlag"]),
    ], how="vertical_relaxed").filter(
        pl.col("warrantyFlag").is_in(["RELEVANT", "RELEVANT_CREDITED"])
    ).unique(subset=["vin", "claimNo", "debit_note_number", "customerStatementId"])

    doc_voc = doc_voc.with_columns(
        (pl.lit("Location: ") + pl.col("cau_location_fes5Id").fill_null("") + pl.lit(" ")
         + pl.col("cau_location_locationTextBezeichnung").fill_null("")
         + pl.lit(" \nSymptom: ") + pl.col("cau_symptom_schadensArtId").fill_null("") + pl.lit(" ")
         + pl.col("cau_symptom_symptomTextBezeichnung").fill_null("")
        ).alias("_voc_entry"),
    )

    voc_agg = doc_voc.group_by(["vin", "claimNo", "debit_note_number"]).agg(
        pl.col("_voc_entry").alias("_voc_list"),
    ).with_columns(
        pl.col("_voc_list").list.join(",\n").alias("voc"),
    ).select("vin", "claimNo", "debit_note_number", "voc")

    combined = combined.join(voc_agg, on=["vin", "claimNo", "debit_note_number"], how="left")

    # ── 9. Rounding ──
    _R4 = ["wage_sum", "material_sum", "handling_sum", "landing_sum", "total_sum",
            "wage_origin", "material_origin", "handling_origin", "landing_origin",
            "wage_sum_usd", "material_sum_usd", "handling_sum_usd", "landing_sum_usd", "total_sum_usd",
            "wage_origin_usd", "material_origin_usd", "handling_origin_usd", "landing_origin_usd",
            "technical_factor"]
    combined = combined.with_columns([pl.col(c).round(4) for c in _R4])
    combined = combined.with_columns(pl.col("exchange_rate_to_usd").round(10))

    # ── 10. Final select ──
    combined = combined.rename({
        "repairStartDateFormatted": "repairStartDate", "dateOfManufactureFormatted": "dateOfManufacture",
        "dateOfSaleFormatted": "dateOfSale", "customerDeliveryDateFormatted": "customerDeliveryDate",
    }).drop("_rd")

    result = combined.select(
        "customer_id", "project", "type",
        # vin을 알 수 없는 행은 자리 표시자 VIN(X * 17)으로 채운다. 다운스트림 PK가
        # 이 값을 그대로 사용하므로 null이 PK로 새어 나가지 않는다.
        pag_vin_expr().alias("vin"),
        "claimNo", "debit_note_number", "transaction_number", "service_date", "warranty_costs_month",
        "customerComplaintDate", "vehicleAcceptanceDate",
        "repairStartDate", "dateOfManufacture", "dateOfSale", "customerDeliveryDate",
        "currency", "exchange_rate_to_usd",
        "dealId", "country_name", "country_ISO_alpha2", "region", "city",
        "mileage", "mileageType", "modelYear", "model",
        "barcode", "deliveryOrderNo", "part_removed", "part_installed",
        "removed_serial", "serial_number", "ecu", "dtc", "dtc_description", "voc",
        "result_parts_cnt", "job_parts_cnt", "dtc_cnt", "removed_serial_cnt",
        "share", "factorOfAcceptance", "technical_factor",
        "wage_sum", "material_sum", "handling_sum", "landing_sum", "total_sum",
        "wage_origin", "material_origin", "handling_origin", "landing_origin",
        "wage_sum_usd", "material_sum_usd", "handling_sum_usd", "landing_sum_usd", "total_sum_usd",
        "wage_origin_usd", "material_origin_usd", "handling_origin_usd", "landing_origin_usd",
        "invoice_filename",
    ).sort(["vin", "claimNo", "debit_note_number"])

    output.write_table(result)
