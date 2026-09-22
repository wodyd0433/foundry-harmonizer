"""PAG Claim Labor Item — Common table joined with Job Documentation + Job Labor."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_labor_item import ClaimLaborItem
from ._pk import pag_claim_labor_item_pk_expr, pag_claim_pk_expr

# Job Documentation 필터 조건. 보증 관련 문서 중 수리 문서만 공임 대상이다.
WARRANTY_RELEVANT_FLAGS = ["RELEVANT_CREDITED", "RELEVANT"]
REPAIR_DOCU_TYPE_CLUSTER = "REPARATUR"

# 우리 회사로 청구되는 공임은 고장 위치(cau_location_fes5Id)가 우리 부품 그룹인
# 문서의 labor만이다. J1/J1PA는 2708(고전압 배터리), 12V는 2706 그룹을 사용한다.
# 실데이터 값은 J1: 2708G/27080/2708D..., 12V: 27060/2706L... 처럼 앞 4자리에
# 그룹 코드가 오고 뒤에 세부 코드가 붙는다. J1 문서에도 2706 값(160행), 12V 문서에도
# 2708 값(14행)이 존재하므로 소스별로 서로 다른 조건을 적용해야 한다.
CAU_LOCATION_ID_J1 = "2708"
CAU_LOCATION_ID_12V = "2706"

# PPN 작업시간 단위(TU) → 시간 환산. final TU 1개 = 0.01 hour이므로 100으로 나눈다.
# 이전에는 TU를 '분'으로 보고 60으로 나눴는데, 그러면 환산 시간이 실제보다 1.67배
# 길어져 시간당 단가(cost_per_hour)가 그만큼 낮게 나왔다. USD로 청구되는 J1 기준
# 중앙값이 91/h로 계산되던 것이 이 수정 후 152/h가 되어 딜러 공임 단가와 맞는다.
TU_PER_HOUR = 100.0

_FINAL_COLS = [
    "claim_labor_item_pk", "claim_pk", "vin", "customer_id",
    "labor_code", "labor_description", "labor_hours",
    "labor_cost", "cost_per_hour", "currency_code",
    "exchange_rate_to_usd", "labor_cost_usd",
    "paid_date", "technical_factor", "labor_cost_tf", "labor_cost_usd_tf", "project",
    "component",
]


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f05e2752-7c63-4715-9c05-1404b7633473",
        checks=ClaimLaborItem.checks(),
    ),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
    doc_j1=Input("ri.foundry.main.dataset.0faf420b-80dc-41c8-91d8-251f067aacfa"),
    doc_12v=Input("ri.foundry.main.dataset.c1d72ff3-f71f-4190-9894-fc53fe400030"),
    # cor_labor_text 가 영어로 번역된 Job Labor 데이터셋을 쓴다.
    # labor_description 이 이 텍스트를 그대로 사용하므로 번역본이 필수다.
    labor_j1=Input("ri.foundry.main.dataset.b9691424-9968-4119-a83e-6e5628a7b778"),
    labor_12v=Input("ri.foundry.main.dataset.9b53e5ce-717c-46e5-9d21-69b0ca1861f7"),
)
def compute(output_dataset, common, doc_j1, doc_12v, labor_j1, labor_12v):
    # ══════════════════════════════════════════════════════════════
    # 1. Build doc_labor (Job Doc INNER JOIN Job Labor)
    # ══════════════════════════════════════════════════════════════
    # 보증 관련 문서 중 수리(REPARATUR) 문서만 남긴다. AKTION(캠페인/리콜 작업)이나
    # DOKUMENTATION / INSPEKTION 문서의 작업 라인은 수리 공임이 아니므로 제외한다.
    # 여기에 더해 고장 위치가 우리 부품 그룹(J1/J1PA=2708, 12V=2706)인 문서만 남겨
    # 우리 회사로 청구되는 labor만 남긴다. 소스별 조건이 다르므로 concat 이전에
    # 각 소스에서 개별적으로 필터링한다.
    doc = pl.concat([
        billable_documents(doc_j1.polars(), CAU_LOCATION_ID_J1),
        billable_documents(doc_12v.polars(), CAU_LOCATION_ID_12V),
    ]).unique()

    labor = pl.concat([
        labor_j1.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId",
                                  "cor_labor_labrOpNo", "cor_labor_text", "cor_labor_calcTuWoSublabo"),
        labor_12v.polars().select("vin", "claimNo", "debit_note_number", "customerStatementId",
                                   "cor_labor_labrOpNo", "cor_labor_text", "cor_labor_calcTuWoSublabo"),
    ])

    doc_labor = labor.join(doc, on=["debit_note_number", "customerStatementId"], how="inner")

    # Filter out rows where cor_labor_calcTuWoSublabo == 0
    doc_labor = doc_labor.filter(pl.col('cor_labor_calcTuWoSublabo') != 0)

    # No group_by — keep all individual rows, drop customerStatementId
    doc_labor = doc_labor.drop("customerStatementId")

    # labor_ratio = individual / total per (vin, claimNo, dbn) using window function
    # 분모(_labor_total)는 위의 REPARATUR·cau_location·TU!=0 필터를 통과한 행만으로
    # 계산한다. 따라서 cau_location 필터로 대상 행이 줄면 분모도 함께 줄어, claim의
    # wage 전액이 우리 청구 대상 labor에 재분배되고 sum(labor_cost) = wage_origin이
    # 그대로 유지된다. 즉
    # 공임 분배 대상 집합이 바뀌면 분모도 함께 바뀌고, claim별 sum(labor_cost)는 항상
    # wage_origin과 같아진다(전수 검증 완료). 딜러별 시간당 단가 대조에서도 REPARATUR
    # 기준 분모가 해당 딜러 표준 단가와 일치(비율 중앙값 1.00)해, Page1 wage가 수리
    # 공임에 대응함을 확인했다. 분모를 AKTION 포함 전체 TU로 바꾸면 0.90으로 어긋난다.
    doc_labor = doc_labor.with_columns(
        pl.col("cor_labor_calcTuWoSublabo").sum().over(["vin", "claimNo", "debit_note_number"]).alias("_labor_total"),
    )
    doc_labor = doc_labor.with_columns(
        pl.when(pl.col("_labor_total") == 0).then(0.0)
          .otherwise(pl.col("cor_labor_calcTuWoSublabo") / pl.col("_labor_total"))
          .fill_nan(0.0).alias("_labor_ratio"),
    )

    # ══════════════════════════════════════════════════════════════
    # 2. Load common table
    # ══════════════════════════════════════════════════════════════
    cm = common.polars().select(
        "vin", "claimNo", "debit_note_number",
        "repairStartDate", "currency", "exchange_rate_to_usd",
        "wage_origin", "wage_sum", "technical_factor",
        # component는 Common Table이 project로부터 확정한다(J1/J1PA=Module, 12V=Pack).
        # 여기서 다시 계산하지 않고 그대로 가져온다.
        "project", "component", "customer_id", "service_date",
    ).rename({"currency": "currency_code", "service_date": "paid_date"})

    # ══════════════════════════════════════════════════════════════
    # 3. INNER JOIN common + doc_labor
    # ══════════════════════════════════════════════════════════════
    joined = cm.join(
        doc_labor,
        on=["vin", "claimNo", "debit_note_number"],
        how="inner",
    )

    # ══════════════════════════════════════════════════════════════
    # 4. Compute columns
    # ══════════════════════════════════════════════════════════════
    joined = joined.with_columns(
        # labor_cost = wage_origin_avg * labor_ratio
        (pl.col("wage_origin") * pl.col("_labor_ratio")).fill_nan(None).alias("labor_cost"),
        # labor_hours = calcTuWoSublabo(TU) × 0.01 hour
        (pl.col("cor_labor_calcTuWoSublabo").cast(pl.Float64) / TU_PER_HOUR).alias("labor_hours"),
        # labor_cost_tf = wage_sum * labor_ratio
        (pl.col("wage_sum") * pl.col("_labor_ratio")).fill_nan(None).alias("labor_cost_tf"),
        # labor_code, labor_description
        pl.col("cor_labor_labrOpNo").alias("labor_code"),
    )

    # labor_description은 Job Labor 원본 텍스트를 그대로 사용한다. Master Data의
    # labor_text는 코드 단위 대표 텍스트(자유 기술 코드는 변이 전체 배열)라서 행 단위
    # 작업 설명으로 쓰면 실제 수행 작업과 달라진다. 특히 끝 2자리가 99인 자유 기술
    # 코드는 한 코드에 수백 개의 서로 다른 설명이 존재한다.
    # 입력이 번역본이므로 이 텍스트는 이미 영어다(원문은 cor_labor_text_source).
    joined = joined.with_columns(
        pl.col("cor_labor_text").alias("labor_description"),
    )

    # Assign row number within each (vin, claimNo, dbn, labor_code) group for unique PK
    joined = joined.with_columns(
        pl.col("labor_code").cum_count().over(["vin", "claimNo", "debit_note_number", "labor_code"]).cast(pl.Utf8).alias("_row_num"),
    )

    # PK — 규칙은 _pk 모듈이 소유한다. vin이 null이면 null이 그대로 전파된다.
    joined = joined.with_columns(
        pag_claim_labor_item_pk_expr(sequence_col="_row_num").alias("claim_labor_item_pk"),
        pag_claim_pk_expr().alias("claim_pk"),
    )

    # ══════════════════════════════════════════════════════════════
    # 5. USD conversions + cost_per_hour
    # ══════════════════════════════════════════════════════════════
    joined = joined.with_columns(
        (pl.col("labor_cost") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("labor_cost_usd"),
        (pl.col("labor_cost_tf") * pl.col("exchange_rate_to_usd")).fill_nan(None).alias("labor_cost_usd_tf"),
    )
    # cost_per_hour는 **청구 통화 기준** 시간당 단가다: labor_cost / labor_hours.
    # 이전에는 분자만 labor_cost_usd(USD)를 써서, 같은 행의 labor_cost(KRW/EUR)와
    # 단위가 어긋났다(비-USD 행 28,369건 = 전체의 24%). 예: labor_cost 32,766 KRW ÷
    # 0.94h = 34,857 KRW/h인데 저장값은 26.5(USD/h)였다. 또 FCA/JLR/PSA/VW 등 다른
    # 고객사는 모두 현지 통화 기준으로 계산하고 있어 공통 Claim Labor Item 스키마
    # 안에서 PAG만 단위가 달랐다. 통화 단위는 같은 행의 currency_code가 가리킨다.
    joined = joined.with_columns(
        pl.when(pl.col("labor_hours") == 0)
          .then(0.0)
          .otherwise(pl.col("labor_cost") / pl.col("labor_hours"))
          .fill_nan(None).alias("cost_per_hour"),
    )

    # ══════════════════════════════════════════════════════════════
    # 6. Rounding
    # ══════════════════════════════════════════════════════════════
    joined = joined.with_columns(
        pl.col("labor_hours").round(4),
        pl.col("labor_cost").round(4),
        pl.col("cost_per_hour").round(4),
        pl.col("labor_cost_usd").round(4),
        pl.col("labor_cost_tf").round(4),
        pl.col("labor_cost_usd_tf").round(4),
        pl.col("technical_factor").round(4),
        pl.col("exchange_rate_to_usd").round(10),
    )

    # ══════════════════════════════════════════════════════════════
    # 7. Final select + sort
    # ══════════════════════════════════════════════════════════════
    # PK는 (vin, claimNo, debit_note_number, labor_code, 순번)으로 이미 유일하므로
    # unique()로 걸러낼 것이 없다. 오히려 vin이 null이면 PK도 null이 되어 null PK
    # 행들이 한 행으로 조용히 합쳐지는 위험만 있어 제거한다.
    result = joined.select(_FINAL_COLS).sort(["claim_pk", "claim_labor_item_pk"])
    output_dataset.write_table(result)


def billable_documents(doc: pl.DataFrame, cau_location_id: str) -> pl.DataFrame:
    """우리 회사로 청구되는 Job Documentation 키만 남긴다.

    보증 관련(RELEVANT/RELEVANT_CREDITED) + 수리(REPARATUR) 문서 중 고장 위치
    (cau_location_fes5Id)가 해당 소스의 부품 그룹으로 시작하는 문서만 대상이다.
    """
    return doc.filter(
        pl.col("warrantyFlag").is_in(WARRANTY_RELEVANT_FLAGS)
        & (pl.col("docuTypeCluster") == REPAIR_DOCU_TYPE_CLUSTER)
        & pl.col("cau_location_fes5Id").fill_null("").str.contains(cau_location_id, literal=True)
    ).select("debit_note_number", "customerStatementId").unique()
