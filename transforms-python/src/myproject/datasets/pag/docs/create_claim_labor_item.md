# PAG Claim Labor Item (노무 항목)

## 개요
Common Table과 Job Documentation, Job Labor, Labor Master 데이터를 조인하여 하모나이즈된 노무 항목 행을 생성. 각 행은 수리 이벤트에서 수행된 단일 노무 작업을 나타냄.

## 출력
`ri.foundry.main.dataset.f05e2752-7c63-4715-9c05-1404b7633473`

## 입력 소스

| 소스 | RID | 용도 |
|---|---|---|
| Common Table | `ri.foundry.main.dataset.4e9de603-...` | 사전 집계된 NR+AN (환율, 비용, 프로젝트 포함) |
| J1 Job Documentation | `ri.foundry.main.dataset.0faf420b-...` | 보증 플래그 필터 |
| 12V Job Documentation | `ri.foundry.main.dataset.c1d72ff3-...` | 보증 플래그 필터 |
| J1 Job Labor | `ri.foundry.main.dataset.9514bac9-...` | 노무 작업 데이터 |
| 12V Job Labor | `ri.foundry.main.dataset.8f0f75c7-...` | 노무 작업 데이터 |
| Labor Master | `ri.foundry.main.dataset.964fe77a-...` | labor_description (labor_text) |

## 처리 파이프라인

```
Job Documentation (warrantyFlag = RELEVANT / RELEVANT_CREDITED)
  │
  INNER JOIN Job Labor (debit_note_number + customerStatementId 기준)
  │
  FILTER: cor_labor_calcTuWoSublabo == 0 제외
  │
  GROUP BY (vin, claimNo, cor_labor_labrOpNo, debit_note_number)
  │  → SUM(cor_labor_calcTuWoSublabo), FIRST(cor_labor_text)
  │
  └── doc_labor + labor_ratio (개별/전체 비율)
        │
        INNER JOIN Common Table (vin, claimNo, debit_note_number 기준)
        │
        LEFT JOIN Labor Master (labor_code = labor_op_no) → labor_description
        │
        비용 계산 → 반올림 → 최종 선택
```

## 핵심 로직

### doc_labor 그룹화
- 키: `(vin, claimNo, cor_labor_labrOpNo, debit_note_number)` — **customerStatementId 제외**
- 집계: `SUM(cor_labor_calcTuWoSublabo)`, `FIRST(cor_labor_text)`

### labor_ratio (노무 비율)
```
labor_ratio = cor_labor_calcTuWoSublabo / SUM(cor_labor_calcTuWoSublabo per vin+claimNo+dbn)
```
분모가 0이면 ratio = 0.

### labor_description
- Labor Master 테이블과 `labor_code = labor_op_no` 기준 LEFT JOIN
- `labor_text` 컬럼을 `labor_description`으로 사용

### 비용 계산

| 컬럼 | 산식 |
|---|---|
| `labor_hours` | `cor_labor_calcTuWoSublabo / 60` |
| `labor_cost` | `wage_origin × labor_ratio` |
| `labor_cost_tf` | `wage_sum × labor_ratio` |
| `labor_cost_usd` | `labor_cost × exchange_rate_to_usd` |
| `labor_cost_usd_tf` | `labor_cost_tf × exchange_rate_to_usd` |
| `cost_per_hour` | `labor_cost_usd / labor_hours` (hours=0이면 0) |

### PK 형식
```
claim_labor_item_pk: PAG-{vin}-{claimNo}-{debit_note_number}-{labor_code}
```
- vin이 null이면 → `NoVIN`

### claim_pk 형식
```
PAG-{vin}-{claimNo}-{debit_note_number}
```
- vin이 null이면 → `NoVIN`

### 반올림 기준

| 컬럼 | 소수점 자리 |
|---|---|
| labor_hours, labor_cost, cost_per_hour, labor_cost_usd, labor_cost_tf, labor_cost_usd_tf, technical_factor | 4 |
| exchange_rate_to_usd | 10 |

## 데이터 품질 체크
- PK 유일성 (`claim_labor_item_pk`) — FAIL
- 스키마 일치 `ClaimLaborItem.SCHEMA` — FAIL

## 출력 컬럼 (17개)
`claim_labor_item_pk`, `claim_pk`, `vin`, `customer_id`, `labor_code`, `labor_description`, `labor_hours`, `labor_cost`, `cost_per_hour`, `currency_code`, `exchange_rate_to_usd`, `labor_cost_usd`, `paid_date`, `technical_factor`, `labor_cost_tf`, `labor_cost_usd_tf`, `project`

## 정렬
`claim_pk → claim_labor_item_pk` 오름차순
