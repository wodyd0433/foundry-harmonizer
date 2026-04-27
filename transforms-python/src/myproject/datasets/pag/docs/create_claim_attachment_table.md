# PAG Claim Attachment Table — Transform 명세서

## 개요

PAG(Porsche) PDF Invoice 첨부파일을 클레임 PK 및 수리 이벤트 PK와 연결하여 **ClaimAttachment** 스키마에 맞는 첨부파일 테이블을 생성하는 트랜스폼.

- **파일 위치**: `transforms-python/src/myproject/datasets/pag/create_claim_attachment_table.py`
- **엔진**: Lightweight (Polars)
- **스키마**: `myproject.schemas.claim_attachment.ClaimAttachment`
- **그룹화 기준**: `media_item_rid` (PK) — PDF Invoice의 각 첨부파일 행 기준

---

## 입력 테이블

| 별칭 | Dataset RID | 이름 | 용도 |
|---|---|---|---|
| `pdf_invoice` | `ri.foundry.main.dataset.2f92347a-7eed-45f6-a6ad-572300f6ba60` | PDF Invoice Parsed | 첨부파일 정보 (filename, media_reference 등) |
| `nr_j1` | `ri.foundry.main.dataset.36d0a6c0-0aa0-468a-9216-1e294a00d34d` | Page1_J1_NonRequested | debit_note_number → PK 매핑 |
| `an_j1` | `ri.foundry.main.dataset.f76c24f2-a5a6-469f-aa05-3a6937fa54a3` | Page1_J1_Analysed | debit_note_number → PK 매핑 |
| `nr_12v` | `ri.foundry.main.dataset.5a293ea0-e361-463c-b8a0-2ca96f8271fa` | Page1_12V_NonRequested | debit_note_number → PK 매핑 |
| `an_12v` | `ri.foundry.main.dataset.de4ab5e5-3b1a-436f-acbb-7d8abd710dd7` | Page1_12V_Analysed | debit_note_number → PK 매핑 |

## 출력 테이블

| Dataset RID | 이름 |
|---|---|
| `ri.foundry.main.dataset.7a6ce21d-9061-4853-bc9f-b7e2189a1fcd` | PAG Claim Attachment |

---

## 컬럼 매핑

| 출력 컬럼 | 타입 | 소스 | 설명 |
|---|---|---|---|
| `claim_attachment_pk` (PK) | Utf8 | `media_item_rid` | PDF Invoice의 미디어 아이템 RID |
| `filename` | Utf8 | `filename` | 파일명 |
| `media_reference` | Utf8 | `media_reference` | 미디어 참조 경로 |
| `media_item_rid` | Utf8 | `media_item_rid` | 미디어 아이템 RID |
| `source` | Utf8 | `transaction_type` | 트랜잭션 유형 (invoice, credit note 등) |
| `linked_pks` | List[Utf8] | debit_note_number 매핑 | claim_pk + repair_event_pk 리스트 (아래 참조) |

---

## linked_pks 생성 로직

linked_pks는 두 종류의 PK를 포함하여 첨부파일을 클레임과 수리 이벤트 모두에 연결합니다.

### 1. claim_pk 형식
```
PAG-{vin or NoVIN}-{claimNo}
```
- `vin`이 null이면 `NoVIN` 사용
- **주의**: Warranty Claim 테이블의 `claim_pk`와 형식이 다름 (Warranty는 `PAG-{vin}-{claimNo}-{dbn}` 포함)

### 2. repair_event_pk 형식
```
PAG-{vin or NoVIN}-{repair_date or claimNo}
```
- `vin`이 null이면 `NoVIN` 사용
- `repairStartDateFormatted`를 Date로 파싱 후 문자열 변환 (YYYY-MM-DD)
- `repair_date`가 null이면 `claimNo`로 대체
- Repair Event 테이블의 `repair_event_pk`와 동일한 형식

### 처리 흐름

```
PDF Invoice (media_item_rid, debit_note_number)
       │
       ├── LEFT JOIN pk_map
       │       │
       │       └── Analysed + NonRequested (J1 + 12V)
       │               debit_note_number → (vin, claimNo, repairStartDateFormatted)
       │               │
       │               ├── claim_pk:  "PAG-{vin|NoVIN}-{claimNo}"
       │               ├── repair_pk: "PAG-{vin|NoVIN}-{repair_date|claimNo}"
       │               └── 두 PK를 합쳐서 unique per debit_note_number
       │
       └── Final SELECT
```

---

## Data Quality Checks

| Check | 설명 | on_error |
|---|---|---|
| `E.primary_key(claim_attachment_pk)` | PK 유일성 검증 | FAIL |
| `E.col(filename).non_null()` | 파일명 null 검증 | WARN |
| `E.col(media_reference).non_null()` | 미디어 참조 null 검증 | WARN |
| `E.col(source).non_null()` | 소스 null 검증 | FAIL |
