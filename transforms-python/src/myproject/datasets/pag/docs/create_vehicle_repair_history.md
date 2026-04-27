# PAG Vehicle Repair History

## 개요

번역된 작업 문서(Translated Job Documentation) 데이터를 차량별 수리 이력 포맷으로 변환하는 Transform입니다.  
입력 데이터의 각 행을 최대 3개의 리포트 행(complaint, cause, repair)으로 unpivot하여 차량 수리 이력을 생성합니다.

## 소스 파일

`transforms-python/src/myproject/datasets/pag/create_vehicle_repair_history.py`

## 입출력 데이터셋

| 구분 | 데이터셋 | RID |
|------|----------|-----|
| Input | PAG Translated Job Documentation | `ri.foundry.main.dataset.b3a8ff86-4d1d-4fef-8412-84a924071fff` |
| Output | PAG Vehicle Repair History | `ri.foundry.main.dataset.80be7b92-969d-47f9-ae83-bbe07d4eb5b4` |

## 출력 스키마

| 컬럼명 | 타입 | 설명 |
|--------|------|------|
| `vehicle_repair_history_pk` | STRING | Primary Key. 형식: `PAG-{vin}-{debit_note_number}_{customerStatementId}-{report_id}` |
| `vin` | STRING | 차량 식별 번호 (Vehicle Identification Number) |
| `report_id` | STRING | 리포트 유형. `complaint`, `cause`, `repair` 중 하나 |
| `mileage` | STRING | 주행거리 (현재 null) |
| `date` | STRING | 수리 날짜 (입력의 `repair_date`) |
| `comment` | STRING | 리포트 내용 (LLM으로 영어 번역됨) |

## 변환 로직

### 1. Unpivot (행 분할)

입력 데이터의 각 행을 3개의 리포트 유형으로 분할합니다:

| report_id | comment 소스 컬럼 |
|-----------|-------------------|
| `complaint` | `complaint_furthur_information` |
| `cause` | `cause_furthur_information` |
| `repair` | `repair_furthur_information` |

### 2. Primary Key 생성

`vehicle_repair_history_pk`는 다음 형식으로 생성됩니다:

```
PAG-{vin}-{debit_note_number}_{customerStatementId}-{report_id}
```

**예시:** `PAG-WP0ZZZY1ZNSA04307-9600056362_20068971774-complaint`

### 3. Null 필터링

`comment` 컬럼이 null인 행은 최종 결과에서 **제외**됩니다.  
이로 인해 입력 행당 최대 3행이 생성되지만, 실제로는 comment가 존재하는 리포트 유형에 대해서만 행이 생성됩니다.

## 의존성

- **업스트림:** `create_translate_job_docu.py` — GPT-5.4 nano LLM으로 다국어 텍스트를 영어로 번역한 데이터
- **엔진:** PySpark (`@transform_df`)

## 참고사항

- `mileage` 컬럼은 현재 데이터 소스에 해당 정보가 없어 null로 설정되어 있습니다.
- comment는 업스트림 Transform에서 이미 GPT-5.4 nano로 영어 번역이 완료된 상태입니다.
