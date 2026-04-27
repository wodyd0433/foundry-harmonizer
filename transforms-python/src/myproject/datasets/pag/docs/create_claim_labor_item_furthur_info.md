# PAG Claim Labor Item Further Info (노무 항목 상세)

## 개요
Claim Labor Item의 확장 버전으로, Job Documentation에서 15개 추가 컬럼(불만/원인/수리 상세)을 포함. 각 노무 작업에 대한 불만 위치, 증상, 원인, 수리 정보를 제공. LLM 번역은 적용하지 않음.

## 출력
`ri.foundry.main.dataset.76b494e2-8fbf-4d09-a122-7d3b2c735eed`

## 입력 소스

| 소스 | RID | 용도 |
|---|---|---|
| Common Table | `ri.foundry.main.dataset.4e9de603-...` | 사전 집계된 NR+AN (환율, 비용, 프로젝트 포함) |
| J1 Job Documentation | `ri.foundry.main.dataset.0faf420b-...` | 보증 필터 + 추가 문서 컬럼 |
| 12V Job Documentation | `ri.foundry.main.dataset.c1d72ff3-...` | 보증 필터 + 추가 문서 컬럼 |
| J1 Job Labor | `ri.foundry.main.dataset.9514bac9-...` | 노무 작업 데이터 |
| 12V Job Labor | `ri.foundry.main.dataset.8f0f75c7-...` | 노무 작업 데이터 |
| Labor Master | `ri.foundry.main.dataset.964fe77a-...` | labor_description (labor_text) |

## 처리 파이프라인

```
Job Documentation (warrantyFlag = RELEVANT / RELEVANT_CREDITED)
  │  + 추가 컬럼 (docuTypeCluster, location, symptom, cause 등)
  │
  INNER JOIN Job Labor (debit_note_number + customerStatementId 기준)
  │
  FILTER: cor_labor_calcTuWoSublabo == 0 제외
  │
  GROUP BY (vin, claimNo, cor_labor_labrOpNo, debit_note_number, customerStatementId)
  │  → SUM(calcTuWoSublabo), FIRST(cor_labor_text)
  │
  LEFT JOIN doc_extra (dbn + customerStatementId 기준) → 추가 컬럼 연결
  │
  INNER JOIN Common Table (vin, claimNo, debit_note_number 기준)
  │
  LEFT JOIN Labor Master (labor_code = labor_op_no) → labor_description
  │
  비용 계산 → 반올림 → 최종 선택
```

## 추가 컬럼 (15개) — Job Documentation 소스

| 출력 컬럼 | 원본 컬럼 | 설명 |
|---|---|---|
| `customerStatementId` | `customerStatementId` | 고객 진술 ID |
| `docType` | `docuTypeCluster` | 문서 유형 |
| `warrantyFlag` | `warrantyFlag` | 보증 플래그 |
| `breakdown` | `breakdownRelevant` | 고장 관련 여부 |
| `complaint_location_code` | `location_fes5Id` | 불만 위치 코드 |
| `complaint_location_text` | `location_locationTextBezeichnung` | 불만 위치 텍스트 |
| `complaint_symptom_code` | `symptom_schadensArtId` | 불만 증상 코드 |
| `complaint_symptom_text` | `symptom_symptomTextBezeichnung` | 불만 증상 텍스트 |
| `complaint_furthur_information` | `additionalInformation` | 불만 추가 정보 |
| `cause_location_code` | `cau_location_fes5Id` | 원인 위치 코드 |
| `cause_location_text` | `cau_location_locationTextBezeichnung` | 원인 위치 텍스트 |
| `cause_symptom_code` | `cau_symptom_schadensArtId` | 원인 증상 코드 |
| `cause_symptom_text` | `cau_symptom_symptomTextBezeichnung` | 원인 증상 텍스트 |
| `cause_furthur_information` | `cau_additionalInformation` | 원인 추가 정보 |
| `repair_furthur_information` | `cor_description` | 수리 추가 정보 |

## 핵심 로직

### Claim Labor Item과의 차이점
- doc_labor 그룹화: `(vin, claimNo, cor_labor_labrOpNo, dbn, customerStatementId)` — **customerStatementId 포함**
- labor_ratio: `개별 / 전체 (vin, claimNo, dbn 기준)` — 동일
- Common ↔ doc_labor: **INNER JOIN** — 동일
- 비용 계산: 동일 산식 (wage_origin × labor_ratio 등)

### labor_description
- Labor Master 테이블과 `labor_code = labor_op_no` 기준 LEFT JOIN
- `labor_text` 컬럼을 `labor_description`으로 사용

### 추가 문서 컬럼 처리
- doc_labor 그룹화 후 `(debit_note_number, customerStatementId)` 레벨로 다시 조인
- `customerStatementId`는 그룹 키에 포함되므로 직접 사용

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

## 출력 컬럼 (32개)
`claim_labor_item_pk`, `claim_pk`, `vin`, `customer_id`,
**`customerStatementId`, `docType`, `warrantyFlag`, `breakdown`,
`complaint_location_code`, `complaint_location_text`,
`complaint_symptom_code`, `complaint_symptom_text`, `complaint_furthur_information`,
`cause_location_code`, `cause_location_text`,
`cause_symptom_code`, `cause_symptom_text`, `cause_furthur_information`,
`repair_furthur_information`**,
`labor_code`, `labor_description`, `labor_hours`, `labor_cost`, `cost_per_hour`,
`currency_code`, `exchange_rate_to_usd`, `labor_cost_usd`,
`paid_date`, `technical_factor`, `labor_cost_tf`, `labor_cost_usd_tf`, `project`

## 정렬
`claim_pk → claim_labor_item_pk` 오름차순
