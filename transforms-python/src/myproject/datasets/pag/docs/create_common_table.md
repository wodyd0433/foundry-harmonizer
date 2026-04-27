# PAG Common Table (공통 테이블)

## 개요
J1+12V NonRequested 및 Analysed 데이터를 통합한 기본 테이블. 환율, 딜러 정보, Job Parts, 시리얼 번호, DTC 고장코드, 인보이스 정보, 차량 정보(VI)를 포함하며, 모든 하위 PAG 하모나이즈 테이블의 단일 소스로 사용됨.

## 출력
`ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357`

## 입력 소스

| 소스 | RID | 용도 |
|---|---|---|
| J1 NonRequested | `ri.foundry.main.dataset.36d0a6c0-...` | NR 클레임 데이터 |
| 12V NonRequested | `ri.foundry.main.dataset.5a293ea0-...` | NR 클레임 데이터 |
| J1 Analysed | `ri.foundry.main.dataset.f76c24f2-...` | AN 클레임 데이터 |
| 12V Analysed | `ri.foundry.main.dataset.de4ab5e5-...` | AN 클레임 데이터 |
| Exchange Rate | `ri.foundry.main.dataset.c62eac99-...` | 환율 변환 |
| Dealer Address | `ri.foundry.main.dataset.cbd6123e-...` | 지역, 딜러 국가, 도시 |
| PDF Invoice | `ri.foundry.main.dataset.2f92347a-...` | transaction_number, service_date, warranty_costs_month |
| J1/12V Job Documentation | `ri.foundry.main.dataset.0faf420b-...` / `c1d72ff3-...` | Job parts 카운트 |
| J1/12V Job Parts | `ri.foundry.main.dataset.69e35b6f-...` / `1e4411d7-...` | cor_part_amount |
| J1/12V Serial Numbers | `ri.foundry.main.dataset.da863737-...` / `157d577f-...` | 제거된 시리얼 번호 |
| J1/12V Vehicle Analysis | `ri.foundry.main.dataset.8ab39520-...` / `4b9a580c-...` | DTC 고장코드 |
| J1/12V Fault Codes DVAL | `ri.foundry.main.dataset.9065ddc3-...` / `ade4249a-...` | DTC 값 + 설명 |
| J1 Vehicle Information | `ri.foundry.main.dataset.0a47b8fd-...` | customerComplaintDate, vehicleAcceptanceDate |
| 12V Vehicle Information | `ri.foundry.main.dataset.7a8b4862-...` | customerComplaintDate, vehicleAcceptanceDate |

## 처리 파이프라인

```
[NR J1+12V] ─share≠0, foa≠0 필터─→ GROUP BY (vin,claimNo,dbn) ─┐
[AN J1+12V] ────────────────────→ GROUP BY (vin,claimNo,dbn) ──┤
                                                                 ├─→ CONCAT
                                                                 │
LEFT JOIN PDF Invoice (dbn 기준, transaction_type="invoice") ────┤
  → transaction_number, service_date, warranty_costs_month       │
환율 계산 (10일 롤링 평균, repairStartDate 없으면 dateOfSale 대체) ┤
LEFT JOIN Vehicle Info (vin+claimNo+dbn 기준) ───────────────────┤
  → customerComplaintDate, vehicleAcceptanceDate                 │
LEFT JOIN Dealer Address (dealId 기준) → region, dealer_country, city ┤
LEFT JOIN Job Doc+Parts (warrantyFlag=RELEVANT) ─────────────────┤
LEFT JOIN Serial Numbers (dbn+partNumber 기준) ──────────────────┤
LEFT JOIN Vehicle Analysis + Fault Codes DVAL ───────────────────┘
    (protocolType=BEFOREREP, ecu=BATTERIEMANAGER_HV, description에 CMC 포함)
```

## 핵심 로직

### NonRequested vs Analysed 차이

| 항목 | NonRequested | Analysed |
|---|---|---|
| **필터** | share≠0 AND foa≠0 | 없음 |
| **wage_origin** | avg(wage/share/foa×10000) | sum(wage) |
| **material_origin** | avg(material/share/foa×10000) | sum(material) |
| **handling_origin** | avg(handling/share/foa×10000) | sum(handling) |
| **landing_origin** | avg(landing/share/foa×10000) | sum(landing) |
| **technical_factor** | sum(share×foa/10000) | 1.0 |
| **result_parts_cnt** | first(quantityOfParts) | count() - count(material==0) |
| **barcode** | null | 리스트 (중복 미제거) |
| **share** | 리스트 (중복 미제거) | [1.0] × 행수 |
| **factorOfAcceptance** | 리스트 (중복 미제거) | [1.0] × 행수 |

### 환율 계산
- 기준일로부터 9일 전까지의 10일 롤링 평균
- 대체: repairStartDate가 null이면 dateOfSale 사용
- 통화 매핑: KRW→KRW_USD_1000/1000, EUR→EUR_USD, PLN→PLN_USD, CNY→CNY_USD, GBP→GBP_USD

### 반올림 기준
- 비용 컬럼 + technical_factor: `.round(4)` (소수점 4자리)
- exchange_rate_to_usd: `.round(10)` (소수점 10자리)

## 출력 컬럼 (58개)

| 카테고리 | 컬럼 |
|---|---|
| **식별** | customer_id, project, type |
| **키** | vin, claimNo, debit_note_number |
| **인보이스** | transaction_number, service_date, warranty_costs_month |
| **차량정보(VI)** | customerComplaintDate, vehicleAcceptanceDate |
| **날짜** | repairStartDate, dateOfManufacture, dateOfSale, customerDeliveryDate |
| **통화** | currency, exchange_rate_to_usd |
| **딜러** | dealId, country, region, dealer_country, city |
| **차량** | mileage, mileageType, modelYear, model |
| **부품 (리스트)** | barcode, part_removed, part_installed (중복제거) |
| **DTC (리스트)** | removed_serial, ecu, dtc, dtc_description |
| **카운트** | result_parts_cnt, job_parts_cnt, dtc_cnt, removed_serial_cnt |
| **Share (리스트)** | share, factorOfAcceptance |
| **기술인자** | technical_factor |
| **비용 (원화)** | wage_sum, material_sum, handling_sum, landing_sum, total_sum |
| **비용 (origin)** | wage_origin, material_origin, handling_origin, landing_origin |
| **비용 (USD)** | wage_sum_usd, material_sum_usd, handling_sum_usd, landing_sum_usd, total_sum_usd |
| **비용 (origin USD)** | wage_origin_usd, material_origin_usd, handling_origin_usd, landing_origin_usd |

## 정렬
`vin → claimNo → debit_note_number` 오름차순
