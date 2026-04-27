# PAG Repair Event Table — Transform 명세서

## 개요

PAG(Porsche) **Common Table**을 기반으로 수리 이벤트 테이블을 생성하는 트랜스폼. vin이 있는 행은 `vin + repairStartDate`로 그룹화하고, vin이 null인 행은 `claimNo`를 추가하여 행이 합쳐지지 않도록 분리 처리.

- **파일 위치**: `transforms-python/src/myproject/datasets/pag/create_repair_event_table.py`
- **엔진**: Lightweight (Polars)
- **스키마**: `myproject.schemas.repair_event.RepairEvent`

---

## 입력 테이블

| 별칭 | Dataset RID | 이름 | 용도 |
|---|---|---|---|
| `common` | `ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357` | PAG Common Table | 통합 기반 테이블 (NR+AN, 환율, 딜러, 부품 등 포함) |

## 출력 테이블

| Dataset RID | 이름 |
|---|---|
| `ri.foundry.main.dataset.1ba08e29-6127-4af3-a798-b1285ff4f13c` | PAG Repair Event |

---

## 그룹화 전략 (vin-present vs vin-null 분리)

| 조건 | 그룹화 기준 | 설명 |
|---|---|---|
| **vin 존재** | `(vin, repairStartDate)` | 동일 차량의 동일 날짜 수리를 하나로 합침 |
| **vin null** | `(vin, repairStartDate, claimNo)` | claimNo를 추가하여 각 클레임이 별도 행으로 유지 |

분리 후 동일한 집계 로직을 적용하고 CONCAT으로 합침.

---

## Primary Key (`repair_event_pk`)

| 조건 | PK 형식 |
|---|---|
| `vin` 존재, `repair_date` 존재 | `PAG-{vin}-{repair_date}` |
| `vin` 존재, `repair_date` 없음 | `PAG-{vin}-{claimNo}` |
| `vin` 없음 | `PAG-NoVIN-{claimNo}` |

---

## 컬럼 매핑 상세

### 기본 컬럼 (Common Table에서 group_by 집계)

| 출력 컬럼 | 소스 (Common Table) | 집계 방식 | 설명 |
|---|---|---|---|
| `vin` | vin | first | 원본 값 유지 (null 가능) |
| `customer_id` | customer_id | first | `"PAG"` |
| `project` | project | first | `"J1"` 또는 `"12V"` |
| `repair_date` | repairStartDate | first → Date 변환 | `%Y-%m-%d` → Date |
| `received_date` | vehicleAcceptanceDate | first → Date 변환 | 차량 입고 날짜 |
| `mileage` | mileage | first → Int64 | 주행 거리 |
| `mileage_type` | mileageType | first | `km` 또는 `mls` |
| `currency_code` | currency | first | 통화 코드 |
| `exchange_rate_to_usd` | exchange_rate_to_usd | first | USD 환율 |
| `claim_count` | — | len() → Int64 | 그룹 내 클레임 수 |
| `latest_invoice_date` | service_date | max | 최종 청구 날짜 (paid_date) |
| `title` | 조합 | — | 아래 참조 |

### title 생성

| 조건 | title 형식 |
|---|---|
| vin 존재 | `{vin} ({repair_date})` |
| vin null | `NoVIN ({claimNo})` |

### 비용 계산

그룹화 후 비용 집계:

#### 원본 비용 (origin 컬럼 사용)

| 출력 컬럼 | 계산 원본 컬럼 | 집계 방식 |
|---|---|---|
| `labor_cost` | `wage_origin` | SUM |
| `part_cost` | `material_origin` | SUM |
| `extra_cost` | `handling_origin + landing_origin` | SUM |
| `total_cost` | `labor_cost + part_cost + extra_cost` | 합산 |

#### TF 비용 (_sum 컬럼 사용)

| 출력 컬럼 | 계산 원본 컬럼 | 집계 방식 |
|---|---|---|
| `labor_cost_tf` | `wage_sum` | SUM |
| `part_cost_tf` | `material_sum` | SUM |
| `extra_cost_tf` | `handling_sum + landing_sum` | SUM |
| `total_cost_tf` | `labor_cost_tf + part_cost_tf + extra_cost_tf` | 합산 |

#### USD 비용

`{cost}_usd = {cost} × exchange_rate_to_usd` (NaN → null)

TF USD: `{cost}_usd_tf = {cost}_tf × exchange_rate_to_usd` (NaN → null)

### 반올림 (Rounding)

| 대상 | 소수점 자릿수 |
|---|---|
| 비용 컬럼 (origin, tf, usd, usd_tf) | `.round(4)` |
| `exchange_rate_to_usd` | `.round(10)` |

---

## 처리 흐름

```
Common Table (ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357)
       │
       ├─ [1] repairStartDate → repair_date (Date 변환)
       ├─ [2] SPLIT: vin 존재 / vin null 분리
       │    ├─ vin 존재: group_by(vin, repairStartDate)
       │    └─ vin null: group_by(vin, repairStartDate, claimNo)
       ├─ [3] CONCAT → 비용 SUM, 기본 컬럼 first
       ├─ [4] total_cost = labor + part + extra (origin & tf)
       ├─ [5] received_date Date 변환, mileage Int64 변환
       ├─ [6] repair_event_pk 생성
       ├─ [7] USD 비용 계산
       ├─ [8] Rounding (.round(4) 비용, .round(10) 환율)
       ├─ [9] title 생성
       └─ [10] Final SELECT → 출력
```

---

## Data Quality Checks

| Check | 설명 | on_error |
|---|---|---|
| `E.primary_key(repair_event_pk)` | PK 유일성 검증 | FAIL |
| `E.schema().equals(RepairEvent.SCHEMA)` | 출력 스키마 일치 검증 | FAIL |

---

## 출력 스키마

| 컬럼 | 타입 | 비고 |
|---|---|---|
| `repair_event_pk` | Utf8 (PK) | 위 PK 형식 참조 |
| `vin` | Utf8 | 원본 값 (null 가능) |
| `customer_id` | Utf8 | `"PAG"` |
| `project` | Utf8 | `"J1"` 또는 `"12V"` |
| `received_date` | Date | 차량 입고 날짜 |
| `repair_date` | Date | 수리 시작 날짜 |
| `mileage` | Int64 | 주행 거리 |
| `mileage_type` | Utf8 | `km` 또는 `mls` |
| `claim_count` | Int64 | 그룹 내 클레임 수 |
| `labor_cost` | Float64 | 공임비 (현지 통화) |
| `part_cost` | Float64 | 부품비 (현지 통화) |
| `extra_cost` | Float64 | 기타비용 (현지 통화) |
| `total_cost` | Float64 | 총비용 (현지 통화) |
| `currency_code` | Utf8 | 통화 코드 |
| `exchange_rate_to_usd` | Float64 | USD 환율 |
| `labor_cost_usd` | Float64 | 공임비 (USD) |
| `part_cost_usd` | Float64 | 부품비 (USD) |
| `extra_cost_usd` | Float64 | 기타비용 (USD) |
| `total_cost_usd` | Float64 | 총비용 (USD) |
| `labor_cost_tf` | Float64 | 공임비 TF (현지 통화) |
| `part_cost_tf` | Float64 | 부품비 TF (현지 통화) |
| `extra_cost_tf` | Float64 | 기타비용 TF (현지 통화) |
| `total_cost_tf` | Float64 | 총비용 TF (현지 통화) |
| `labor_cost_usd_tf` | Float64 | 공임비 TF (USD) |
| `part_cost_usd_tf` | Float64 | 부품비 TF (USD) |
| `extra_cost_usd_tf` | Float64 | 기타비용 TF (USD) |
| `total_cost_usd_tf` | Float64 | 총비용 TF (USD) |
| `latest_invoice_date` | Date | 최종 청구 날짜 (service_date의 max) |
| `title` | Utf8 | 위 title 형식 참조 |
