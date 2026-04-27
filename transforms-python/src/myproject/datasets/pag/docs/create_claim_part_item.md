# PAG Claim Part Item (부품 항목)

## 개요
NR+AN 원본 데이터와 Job Documentation, Job Parts를 조인하여 하모나이즈된 부품 항목 행을 생성. 각 행은 수리 이벤트에서 교체된 단일 부품을 나타냄. **Common Table을 사용하지 않고 원본 NR/AN 데이터를 직접 처리** (예외 케이스).

## 출력
`ri.foundry.main.dataset.4a20fa4a-cf32-41d6-b13f-b672b1ff4bd3`

## 입력 소스 (10개)

| 소스 | RID | 용도 |
|---|---|---|
| J1 NonRequested | `ri.foundry.main.dataset.36d0a6c0-...` | NR 부품 데이터 |
| 12V NonRequested | `ri.foundry.main.dataset.5a293ea0-...` | NR 부품 데이터 |
| J1 Analysed | `ri.foundry.main.dataset.f76c24f2-...` | AN 부품 데이터 |
| 12V Analysed | `ri.foundry.main.dataset.de4ab5e5-...` | AN 부품 데이터 |
| J1 Job Documentation | `ri.foundry.main.dataset.0faf420b-...` | 보증 플래그 필터 |
| 12V Job Documentation | `ri.foundry.main.dataset.c1d72ff3-...` | 보증 플래그 필터 |
| J1 Job Parts | `ri.foundry.main.dataset.69e35b6f-...` | 부품 수량 (cor_part_amount) |
| 12V Job Parts | `ri.foundry.main.dataset.1e4411d7-...` | 부품 수량 (cor_part_amount) |
| PDF Invoice | `ri.foundry.main.dataset.2f92347a-...` | paid_date (service_date max) |
| Exchange Rate | `ri.foundry.main.dataset.c62eac99-...` | 환율 변환 |

## 처리 파이프라인

```
[doc_parts 생성]
  Job Documentation (warrantyFlag = RELEVANT / RELEVANT_CREDITED)
    INNER JOIN Job Parts (dbn + customerStatementId 기준)
    GROUP BY (vin, claimNo, cor_part_partNo, dbn)
      → SUM(cor_part_amount), FIRST(cor_part_name)

[A. NonRequested]
  J1+12V NR 합산
    │  FILTER: share ≠ 0 AND factorOfAcceptance ≠ 0
    │  LEFT JOIN doc_parts (dbn + vin + claimNo + partNoBuildin = cor_part_partNo)
    │  LEFT JOIN Invoice (dbn 기준, max service_date)
    │  part_cost = material / share / factorOfAcceptance * 10000
    │  technical_factor = share/100 * factorOfAcceptance/100
    │  quantity = quantityOfParts
    └─→ NR 결과

[B. Analysed]
  J1+12V AN 합산
    │  GROUP BY (vin, claimNo, partNoBuildin, dbn)
    │    → SUM(material), FIRST(partNo, currency, ...)
    │    → quantity = material ≠ 0인 행 수
    │  LEFT JOIN doc_parts (동일 조건)
    │  LEFT JOIN Invoice
    │  part_cost = material (as-is)
    │  technical_factor = 1.0
    └─→ AN 결과

CONCAT [A] + [B]
  │  PK 중복 제거 (first 유지)
  │  반올림
  └─→ 최종 출력
```

## 핵심 로직

### NR vs AN 차이

| 항목 | NonRequested | Analysed |
|---|---|---|
| **필터** | share≠0 AND foa≠0 | 없음 |
| **그룹화** | 없음 (행 유지) | (vin, claimNo, partNoBuildin, dbn) |
| **part_cost** | `material / share / foa * 10000` | `SUM(material)` |
| **technical_factor** | `share/100 * foa/100` | `1.0` |
| **quantity** | `quantityOfParts` | `material ≠ 0인 행 수` |
| **part_cost_tf** | `part_cost * technical_factor` | `part_cost * 1.0` |

### doc_parts 조인
- Job Documentation에서 `warrantyFlag = RELEVANT / RELEVANT_CREDITED` 필터
- Job Parts와 `(dbn, customerStatementId)` 기준 INNER JOIN
- `(vin, claimNo, cor_part_partNo, dbn)` 기준 GROUP BY → `SUM(cor_part_amount)`
- NR/AN과 `(dbn, vin, claimNo, partNoBuildin = cor_part_partNo)` 기준 LEFT JOIN

### quantity 계산
- NR: `quantityOfParts` (원본 값 그대로)
- AN: `material ≠ 0인 행 수` (그룹 내 material이 0이 아닌 행의 개수)

### 환율 계산
- 10일 롤링 평균 (repair_date - 9일 ~ repair_date)
- repair_date = coalesce(repairStartDateFormatted, dateOfSaleFormatted)
- 통화 매핑: KRW→KRW_USD_1000/1000, EUR→EUR_USD, PLN→PLN_USD, CNY→CNY_USD, GBP→GBP_USD

### PK 형식
```
claim_part_item_pk: PAG-{vin}-{claimNo}-{dbn}-{partNo}-{partNoBuildin}
claim_pk: PAG-{vin}-{claimNo}-{dbn}
```
- vin이 null이면 → `NoVIN`

### part_number
- `partNoBuildin` 컬럼 사용

### 반올림 기준

| 컬럼 | 소수점 자리 |
|---|---|
| part_cost, part_cost_usd, part_cost_tf, part_cost_usd_tf, technical_factor | 4 |
| exchange_rate_to_usd | 10 |

## 데이터 품질 체크
- PK 유일성 (`claim_part_item_pk`) — FAIL
- 스키마 일치 `ClaimPartItem.SCHEMA` — FAIL

## 출력 컬럼 (16개)
`claim_part_item_pk`, `claim_pk`, `vin`, `customer_id`, `part_number`, `part_description`, `quantity`, `part_cost`, `currency_code`, `exchange_rate_to_usd`, `part_cost_usd`, `paid_date`, `technical_factor`, `part_cost_tf`, `part_cost_usd_tf`, `project`

## 정렬
`claim_pk → claim_part_item_pk` 오름차순

## 비고
- **Common Table 미사용**: 부품 항목은 행 레벨 share/foa 처리가 필요하여 원본 NR/AN 데이터를 직접 처리
- NR+AN concat 후 PK 중복 시 첫 번째 행 유지 (`.unique(subset=["claim_part_item_pk"], keep="first")`)
