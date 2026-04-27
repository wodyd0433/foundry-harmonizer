# PAG Share & FoA Validation (4개 비용 항목)

## 개요
Common Table에서 비용별 Share×FoA 검증을 수행하는 4개 테이블. 각 비용 유형(Wage/Material/Handling/Landing)에 대해 원본 비용, 계산된 비용, 실제 합계 간의 차이 비율을 산출.

## 출력 테이블

| 테이블 | RID | 비용 유형 |
|---|---|---|
| Labor Cost | `ri.foundry.main.dataset.9ab4a9d2-...` | Wage (노무) |
| Material Cost | `ri.foundry.main.dataset.b776e2db-...` | Material (자재) |
| Handling Cost | `ri.foundry.main.dataset.6cdcac3e-...` | Handling (취급) |
| Landing Cost | `ri.foundry.main.dataset.637bdc74-...` | Landing (착륙) |

## 입력 소스

| 소스 | RID | 용도 |
|---|---|---|
| Common Table | `ri.foundry.main.dataset.4e9de603-...` | 사전 집계된 모든 데이터 |

## 처리 파이프라인 (공통)

```
Common Table
  │  → {cost}_origin (이미 계산됨)
  │  → {cost}_calculated = {cost}_origin × technical_factor
  │  → {cost}_sum (이미 계산됨)
  │  → diff_percent = |{cost}_sum - {cost}_calculated| / {cost}_sum × 100
  │
  반올림 → 최종 선택
```

## 핵심 로직

### 비용 계산 (4개 유형 공통)

| 컬럼 | 산식 |
|---|---|
| `{cost}_origin` | Common Table에서 직접 사용 |
| `technical_factor` | Common Table에서 직접 사용 |
| `{cost}_calculated` | `{cost}_origin × technical_factor` |
| `{cost}_sum` | Common Table에서 직접 사용 |
| `diff_percent` | `|{cost}_sum - {cost}_calculated| / {cost}_sum × 100` (sum=0이면 0) |

### 반올림 기준

| 컬럼 | 소수점 자리 |
|---|---|
| origin, calculated, sum 컬럼 | 4 |
| technical_factor | 11 |
| diff_percent | 3 |

## 출력 컬럼 (공통 구조, 16개)

```
project, type, debit_note_number, vin, claimNo,
currency, dealId, region, country, dealer_country,
{cost}_origin, technical_factor, {cost}_calculated, {cost}_sum,
result_parts_cnt, diff_percent
```

### 기존 대비 변경사항

| 항목 | 기존 | 변경 후 |
|---|---|---|
| **Input** | NR J1/12V, AN J1/12V, Dealer Address (6개) | **Common Table** (1개) |
| **barcode** | 포함 | **제거** |
| **result_parts_cnt** | 미포함 | **추가** |

## 정렬
`vin → claimNo → debit_note_number` 오름차순
