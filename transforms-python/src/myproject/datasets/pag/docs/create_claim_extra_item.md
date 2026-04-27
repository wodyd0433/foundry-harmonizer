# PAG Claim Extra Item (기타 비용 항목)

## 개요
Common Table과 Mobility 정보를 조인하여 하모나이즈된 기타 비용(handling + landing) 항목을 생성. 각 행은 수리 이벤트에 대한 handling/landing 비용과 모빌리티 서비스 이용 내역을 나타냄.

## 출력
`ri.foundry.main.dataset.3dc458c2-a999-4d24-a9f1-d8193a88253c`

## 입력 소스

| 소스 | RID | 용도 |
|---|---|---|
| Common Table | `ri.foundry.main.dataset.4e9de603-...` | 사전 집계된 NR+AN (환율, 비용, 프로젝트 포함) |
| J1 Mobility | `ri.foundry.main.dataset.8b3f5f23-...` | 모빌리티 서비스 정보 |
| 12V Mobility | `ri.foundry.main.dataset.0258072d-...` | 모빌리티 서비스 정보 |

## 처리 파이프라인

```
Common Table
  │  → extra_cost = handling_origin + landing_origin
  │  → extra_cost_tf = handling_sum + landing_sum
  │  → USD 변환
  │
  LEFT JOIN Mobility Info (vin, claimNo, dbn 기준)
  │
  PK 생성 → 반올림 → 최종 선택
```

## 핵심 로직

### 비용 계산

| 컬럼 | 산식 | 설명 |
|---|---|---|
| `extra_cost` | `landing_origin + handling_origin` | 원본 비용 (NR: 평균, AN: 합계) |
| `extra_cost_tf` | `handling_sum + landing_sum` | 기술인자 반영 비용 |
| `extra_cost_usd` | `extra_cost × exchange_rate_to_usd` | USD 변환 |
| `extra_cost_usd_tf` | `extra_cost_tf × exchange_rate_to_usd` | USD 변환 (TF 반영) |

### 모빌리티 정보 처리

1. J1+12V Mobility 테이블 합산
2. 날짜 파싱: `entry_handOverDate`, `entry_returnDate` → `YYYY-MM-DD` 앞 10자리 추출
3. 대여 기간: `entry_returnDate - entry_handOverDate` (일수)
4. 행별 사전 계산 후 `(vin, claimNo, dbn)` 기준 그룹화

### extra_description 형식

```
Mobility Total: {Normal+Plus+Voucher 합계} times, {Normal+Plus 일수 합계}days
Voucher: {횟수} times
Mobility Normal: {횟수} times, {일수} days
Mobility Plus: {횟수} times, {일수} days
Reason: {사유1}, {사유2}, ...
```

- 모빌리티 데이터가 없으면 `null` (빈 문자열 아님)
- `entry_reason`은 25번째 글자부터 파싱

### PK 형식
```
claim_extra_item_pk: PAG-{vin}-{claimNo}-{debit_note_number}-extra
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
| extra_cost, extra_cost_usd, extra_cost_tf, extra_cost_usd_tf, technical_factor | 4 |
| exchange_rate_to_usd | 10 |

## 데이터 품질 체크
- PK 유일성 (`claim_extra_item_pk`) — FAIL
- 스키마 일치 `ClaimExtraItem.SCHEMA` — FAIL

## 출력 컬럼 (15개)
`claim_extra_item_pk`, `claim_pk`, `vin`, `customer_id`, `extra_code`, `extra_description`, `extra_cost`, `currency_code`, `exchange_rate_to_usd`, `extra_cost_usd`, `paid_date`, `technical_factor`, `extra_cost_tf`, `extra_cost_usd_tf`, `project`

## 정렬
`claim_pk → claim_extra_item_pk` 오름차순
