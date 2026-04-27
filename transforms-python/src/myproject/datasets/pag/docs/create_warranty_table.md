# PAG Warranty Claim (보증 클레임)

## 개요
Common Table과 Job Documentation, Dealer Address를 조인하여 하모나이즈된 보증 클레임 행을 생성. `vin + claimNo` 기준으로 그룹화하며, VOC(불만 정보)는 Job Documentation에서 별도 생성.

## 출력
`ri.foundry.main.dataset.7292073b-61db-47c8-bdac-41c2e9af1ece`

## 입력 소스

| 소스 | RID | 용도 |
|---|---|---|
| Common Table | `ri.foundry.main.dataset.4e9de603-...` | 사전 집계된 NR+AN (환율, 비용, 시리얼, DTC 포함) |
| Dealer Address | `ri.foundry.main.dataset.cbd6123e-...` | country, market |
| J1 Job Documentation | `ri.foundry.main.dataset.0faf420b-...` | VOC 생성 |
| 12V Job Documentation | `ri.foundry.main.dataset.c1d72ff3-...` | VOC 생성 |

## 처리 파이프라인

```
Common Table
  │
  GROUP BY (vin, claimNo)
  │  → 비용 집계 (origin→cost, sum→tf)
  │  → 메타데이터 first()
  │
  LEFT JOIN VOC (Job Doc에서 생성)
  │
  LEFT JOIN Dealer Address (dealId 기준)
  │
  PK 생성 → 반올림 → 최종 선택
```

## 핵심 로직

### 그룹화 기준
`vin + claimNo`

### PK 형식
| PK | 형식 |
|---|---|
| `claim_pk` | `PAG-{vin}-{claimNo}-{debit_note_number}` (vin이 null이면 `NoVIN`) |
| `repair_event_pk` | `PAG-{vin}-{repair_date}` (vin null → `NoVIN`, repair_date null → `claimNo` 대체) |
| `claim_id` | `claimNo` |

### 비용 매핑

| 출력 컬럼 | Common Table 소스 | 설명 |
|---|---|---|
| `labor_cost` | `wage_origin` | 원본 비용 (sum across groups) |
| `part_cost` | `material_origin` | 원본 비용 |
| `extra_cost` | `handling_origin + landing_origin` | 원본 비용 |
| `total_cost` | 4개 origin 합계 | 원본 비용 |
| `labor_cost_tf` | `wage_sum` | TF 반영 비용 |
| `part_cost_tf` | `material_sum` | TF 반영 비용 |
| `extra_cost_tf` | `handling_sum + landing_sum` | TF 반영 비용 |
| `total_cost_tf` | `total_sum` | TF 반영 비용 |

각 비용에 대해 `{cost}_usd` = `{cost} × exchange_rate_to_usd`, `{cost}_usd_tf` = `{cost}_tf × exchange_rate_to_usd`

### VOC (불만 정보)
- Job Documentation에서 `warrantyFlag` = RELEVANT / RELEVANT_CREDITED 필터
- `vin, claimNo, customerStatementId` 기준 중복 제거
- 형식: `Location: {cau_location_fes5Id} {locationText} \nSymptom: {schadensArtId} {symptomText}`
- 여러 건은 `,\n`으로 구분 (쉼표 후 줄바꿈)

### 기타 컬럼 매핑

| 출력 컬럼 | 소스 |
|---|---|
| `invoice_id` | Common Table `transaction_number` |
| `invoice_date` | Common Table `service_date` |
| `occurrence_date` | Common Table `customerComplaintDate` |
| `received_date` | Common Table `vehicleAcceptanceDate` |
| `serial_number` | Common Table `removed_serial` |
| `dtc` | Common Table `dtc` |
| `country`, `market` | Dealer Address 테이블 |
| `city` | Common Table `city` |

### 반올림 기준

| 컬럼 | 소수점 자리 |
|---|---|
| 모든 비용 컬럼 (cost, usd, tf, usd_tf) | 4 |
| exchange_rate_to_usd | 10 |

## 데이터 품질 체크
- PK 유일성 (`claim_pk`) — FAIL
- 스키마 일치 `WarrantyClaim.SCHEMA` — FAIL

## 출력 컬럼 (38개)
`claim_pk`, `claim_id`, `vin`, `customer_id`, `repair_event_pk`,
`mileage`, `mileage_type`, `repair_date`, `occurrence_date`, `received_date`,
`country`, `market`, `invoice_id`, `invoice_date`, `project`,
`labor_cost`, `part_cost`, `extra_cost`, `total_cost`,
`currency_code`, `exchange_rate_to_usd`,
`labor_cost_usd`, `part_cost_usd`, `extra_cost_usd`, `total_cost_usd`,
`labor_cost_tf`, `part_cost_tf`, `extra_cost_tf`, `total_cost_tf`,
`labor_cost_usd_tf`, `part_cost_usd_tf`, `extra_cost_usd_tf`, `total_cost_usd_tf`,
`serial_number`, `dtc`, `voc`, `city`, `state`

## 정렬
`claim_pk` 오름차순
