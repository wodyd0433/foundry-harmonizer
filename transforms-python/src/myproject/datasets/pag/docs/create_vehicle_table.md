# PAG Vehicle Table — Transform 명세서

## 개요

PAG(Porsche) **Common Table**에서 차량 정보를 추출하여 **Vehicle** 스키마에 맞는 차량 테이블을 생성하는 트랜스폼.

- **파일 위치**: `transforms-python/src/myproject/datasets/pag/create_vehicle_table.py`
- **엔진**: Lightweight (Polars)
- **스키마**: `myproject.schemas.vehicle.Vehicle`
- **그룹화 기준**: `vin` (PK) — 동일 vin의 모든 행에서 `first()` 선택

---

## 입력 테이블

| 별칭 | Dataset RID | 이름 | 용도 |
|---|---|---|---|
| `common` | `ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357` | PAG Common Table | NR+AN 통합 기반 테이블 (차량 정보 포함) |

## 출력 테이블

| Dataset RID | 이름 |
|---|---|
| `ri.foundry.main.dataset.1e2cd922-5b0e-4f50-b866-3d5a628313f4` | PAG Vehicle |

---

## 컬럼 매핑

| 출력 컬럼 | 타입 | 소스 컬럼 (Common Table) | 설명 |
|---|---|---|---|
| `vin` (PK) | Utf8 | `vin` | group_by 기준, null 제외 |
| `model_year` | Utf8 | `modelYear` | first() |
| `model` | Utf8 | `model` | first() |
| `assembly_date` | Date | `dateOfManufacture` | `%Y-%m-%d` → Date, first() |
| `warranty_start_date` | Date | `dateOfSale` | `%Y-%m-%d` → Date, first() |
| `sold_date` | Date | `dateOfSale` | `%Y-%m-%d` → Date, first() |
| `customer_delivery_date` | Date | `customerDeliveryDate` | `%Y-%m-%d` → Date, first() |

> `warranty_start_date`와 `sold_date`는 동일 소스(`dateOfSale`)에서 가져옴.

---

## 처리 흐름

```
Common Table (NR+AN 통합)
       │
       ├── 6개 컬럼 select (vin, modelYear, model, dateOfManufacture, dateOfSale, customerDeliveryDate)
       ├── vin IS NOT NULL 필터
       ├── group_by(vin) → first() 집계
       ├── 컬럼 rename + Date 변환
       └── output
```

---

## Data Quality Checks

| Check | 설명 | on_error |
|---|---|---|
| `E.primary_key(vin)` | PK 유일성 검증 | FAIL |
| `E.schema().equals(Vehicle.SCHEMA)` | 출력 스키마 일치 검증 | FAIL |
