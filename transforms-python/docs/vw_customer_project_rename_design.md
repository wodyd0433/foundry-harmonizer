# VW Customer / Project 재개편 — 실행 설계서 (Draft)

> 상태: **설계(draft)**. 온톨로지 **승인 필요** 변경 포함. 남은 미결정은 §7.
> 이 문서는 데이터 변경을 수반하지 않는 설계 문서입니다.
> 2026-07-15 갱신: 사용자 결정 O1/O2/O3/O4 반영(§2, §3.1, §7).

## 0. 배경

VW 계열은 현재 **3개 스트림**으로 개발 중이다.
1. 전 브랜드 **Field Specific** (`datasets/vw/`)
2. **AUDI Field General** (`datasets/audi_general/`)
3. AUDI 제외 3개 브랜드 **Field General** (`datasets/vw/vw_fg/`)

문제: Harmonizer 가 만드는 온톨로지가 모두 단일 `customer_id = "VW"` 로 되어 있어,
브랜드(AUDI/SKODA/SEAT) 구분이 `project` 접미사에 접혀 있고, Field Specific/General
구분은 PK prefix(`VW-` vs `VW-FG-`)에 인코딩되어 있다.

## 1. As-Is → To-Be

| 축 | As-Is | To-Be |
|---|---|---|
| 제조사 `customer_id` | 항상 `VW` | **`VW(VW)` / `VW(AUDI)` / `VW(SKODA)` / `VW(SEAT)`** (VW그룹 표기, 4개) |
| 프로젝트 `project` | `MEB_VW`, `MEB_SKODA`, `MEB_AUDI`, `Invalid_VW` … (브랜드 접미사) | `MEB`, `EVO`, `eUp`, `Invalid` (접미사 제거) |
| FA/FG(카테고리) 구분 | PK prefix `VW-` vs `VW-FG-` | `claim_category` 컬럼(`Specific`/`Action`/`General`) + **충돌 우려 PK 끝의 category suffix**(§3.1) |

- `customer_id` 원천은 이미 존재하는 `brand` 컬럼(VW Downloader `vw_combined.py` 가 소스별 부여).
- **확정(O1)**: `customer_id` = **`VW(브랜드)` 복합 표기** (예: `VW(AUDI)`). ⚠️ 기존 `audi_general`(현 `customer_id="AUDI"`) 및 Customer 레퍼런스 테이블(현 `VW`/`AUDI` 행)도 이 복합 표기로 **이관** 필요. 괄호가 PK 문자열에 포함되므로 표시/조인/URL 인코딩 유의.

## 2. 확정된 설계 결정

사용자 확정 (초기 D1~D6 + 신규 O1~O4):

- **D1** *(O3/O4로 갱신, §3.1 참조)*: FA/FG repair event 병합 여부는 §3.1 의 Option X/Y 로 대체.
- **D2/O2**: 중복 충돌 시 **keep-first**(먼저/우선순위 높은 스트림 우선).
- **D3**: 온톨로지 변경 **최소화**.
- **D4**: AUDI 네임스페이스 공유 허용.
- **D5**: `MEB_VW_USA → MEB` 등 project/region 정리는 **다른 담당자**.
- **D6**: 3인 공동 소유 + 감시자(리뷰) 체제.
- **O1**: `customer_id = VW(브랜드)` (§1).
- **O3/O4**: 충돌 우려 PK 끝에 **category suffix** (§3.1).

## 3. PK 재설계

| Object Type | As-Is PK | To-Be PK (§3.1 컨벤션) |
|---|---|---|
| Repair Event | FA `VW-{vin}-{date}` / FG `VW-FG-{vin}-{date}` | `VW(브랜드)-{vin}-{date}[-{category}]` (suffix 여부 = §3.1 Option) |
| Warranty Claim | FA `VW-{vin}-{date}-{key}` / FG `VW-FG-{vin}-{note}-{run}` | `VW(브랜드)-{vin}-{date}-{natural_key}-{category}` |
| Claim Part/Labor/Extra Item | `VW-…-PART/LABOR/EXTRA` | `VW(브랜드)-…-{category}-PART/LABOR/EXTRA` |
| Invoice | FA `VW-{project}-{date}[-id]` / FG `VW-FG-{project}-{date}-{note}` | `VW(브랜드)-{project}-{date}-{id/note}-{category}` |
| Project (AcpProject) | `{customer}-{project}` = `VW-MEB_SKODA` | `{customer}-{project}` = `VW(SKODA)-MEB` |
| Vehicle (AcpVehicle) | PK=`vin` (불변), `customer_id=VW` | PK=`vin` (불변), `customer_id`=`VW(브랜드)` (컬럼값만) |

### 3.1 확정된 PK 컨벤션 (2026-07-15)

- `customer_id` = `VW(브랜드)` (O1).
- **충돌 우려 PK 는 끝에 category suffix** 를 붙인다 (O3/O4): `…-{Specific|Action|General}`.
  예) `VW(AUDI)-{vin}-{repair_date}-Specific`. 이로써 FA/FG/카테고리 간 PK 충돌을 구조적으로
  방지하고, `audi_general` 의 기존 `-{grp}` 포맷도 category suffix 로 **통일**한다.
- 중복 충돌 시 **keep-first**(O2). 위 suffix 로 대부분 분리되므로 keep-first 는 안전망 역할.

**🔴 확인 필요 (D1 재확인) — 코드 착수 전 유일한 gating 항목**
category suffix 를 **`repair_event_pk` 에도** 붙이면 FA 와 FG 가 **서로 다른 repair event** 가 된다(이전 D1 "같은 repair event" 와 상충). 두 선택지:
- **Option X (기본 해석)**: `repair_event_pk` 에도 category 포함 → FA/FG = 별도 이벤트.
  keep-first 시 비용 손실 없음. (D1 을 "카테고리별 분리"로 변경)
- **Option Y**: `repair_event_pk` 는 `VW(브랜드)-{vin}-{date}` 유지(category 미포함), category 는
  `claim/invoice/item` PK 에만 → FA/FG = 같은 이벤트(D1 유지). 단 keep-first 가 그 이벤트의
  한쪽 스트림 집계 비용을 버림.

> 자연키(claim_key / note_number 등)는 라벨이 아니라 유일성 확보용이므로 **유지**한다.

## 4. 코드 변경 대상 (데이터 레이어)

### 4.1 Harmonizer (`ri.stemma.main.repository.17b0b8ee-…`)
3개 constants + 각 create_* 를 일관되게 변경 (3인 협조 hotspot):

- `datasets/vw/_constants.py` (FA): `customer_id` → `VW(brand)`, `project` 접미사 제거,
  `claim_pk_expr`/`repair_event_pk`(prefix `VW-` 제거 + `VW(brand)` + category suffix),
  `invoice_date_expr`(project 접미사가 아니라 **brand 기준** 판정), `line_seq_pk_expr`.
- `datasets/vw/vw_fg/_constants.py` (FG): `PK_PREFIX="VW-FG"` 제거 → `VW(brand)` + category(`General`) suffix,
  `customer_id` VW→`VW(brand)`, 각 pk expr.
- `datasets/audi_general/*`: `customer_id` `AUDI`→`VW(AUDI)`. `repair_event_pk` 의 `-{grp}` → category suffix 로 통일(§3.1), project 정리.
- 각 스트림 `create_warranty_table`/`create_repair_event_table`/`create_invoice_table`/
  `create_vehicle_table`/`create_*_item*`: `customer_id`, `project`, category suffix 라인.
- ~~`datasets/merge/merge_project.py`~~: **제거됨(2026-09)**. VW Project 출력(`ri.foundry.main.dataset.744520da-…`)과
  transform, `schemas/project.py` 모두 삭제되어 Phase 2 대상이 아니다. `AcpProject` 는 별도의
  "[Master] Create Project Table" 파이프라인이 단독으로 제공한다.
- 그 외 merge_* : generic concat 이라 코드 변경 없이 재빌드. (Vehicle 은 `dedup_by_priority` 로 vin dedup — **rename 후에도 재작업 불필요**, vin 기준.)
- `schemas/customer.py`: 4개 복합 상수 추가/조정 (`VW(VW)`/`VW(AUDI)`/`VW(SKODA)`/`VW(SEAT)`).
- **Customer 레퍼런스 데이터셋** `ri.foundry.main.dataset.c9b26397-18e2-4bab-9458-79eb21004db4`:
  현 `VW`/`AUDI` 행을 복합 표기로 이관 + `VW(SKODA)`/`VW(SEAT)` 추가.

### 4.2 Claim Validation (`ri.stemma.main.repository.1fb0fce7-…`)
- `validation_configs/vw.py`: `VW_PROJECTS` → **`{VW(VW),VW(AUDI),VW(SKODA),VW(SEAT)} × {MEB,EVO,eUp,Invalid}`** 크로스곱. `CustomerConfig(customer_id="VW(brand)", project=clean, …)`.
- `schemas/customer.py`(해당 repo): 복합 상수 반영.
- **detect_vw_*.py (11개): 코드 변경 불필요** — `(customer_id, project)` inner-join 데이터 주도.
- `create_repair_history_keys`/history rule: VIN+repair_date 기반 → 영향 없음.
- 다운스트림 집계: 재빌드. `"VW"` 하드코딩 grep 확인.

## 5. 온톨로지 변경 대상 (승인 필요)

**PK 재생성(re-key) → 재인덱스 필요**:
- Warranty Claim `9e40f504`, Repair Event `2206bffe`, Invoice `21d9a430`, Project(AcpProject) `efe1fbf0`,
  Claim Part Item `0220e691`, Claim Labor Item `b00296ea`, Claim Extra Item `4bfa91d2`,
  Claim Validation Result `e679516d`, Repair Event Validation Summary `5c708328`, Claim Validation Configuration `386a3414`.

**컬럼 값만 변경 (PK 불변)**: Vehicle(AcpVehicle) `1bad7415` — `customer_id`/`project` 값.

**신규/이관 행**: Customer(AcpCustomer) `a7e5f0ad` — 현 `VW`/`AUDI` → 복합 4개(`VW(VW)`/`VW(AUDI)`/`VW(SKODA)`/`VW(SEAT)`).

**영향 없음**: Claim Validation Rule, Build Status, Vehicle Repair History.

**Join 테이블 재생성**: Invoice↔Claim/Project/Repair Event.

**🔴 편집 상태 마이그레이션 (최대 리스크)**: edits-enabled OT 의 사용자 편집이 바뀌는 PK 에 묶여 orphan.
- Repair Event Validation Summary Edits `ri.foundry.main.dataset.2d5f4deb-7b02-49ea-a3b6-034c69dcba98` (`repair_event_pk` 키)
- Claim Validation Result 편집
- → **old→new PK 매핑 테이블**로 편집 데이터 이관 필요.

**앱 검토 (Workshop)**: ClaimGuard `c1c0e8f2`, Claim Validate Page `e2e05988`, Contest Page `ed702a7c`,
Claim Exploration Page `518b2c9f`, [LEGACY] Validation Table — `customer_id="VW"` 하드코딩 필터/드롭다운/템플릿 PK 점검.

## 6. 마이그레이션 순서 (권장)

| Phase | 내용 | 승인 |
|---|---|---|
| **0. 결정 확정** | §3.1 Option X/Y 확정, 3 스트림 오너 정렬 | — |
| **1. (독립·완료) Vehicle dedup** | `dedup_by_priority` + `merge_vehicle` (본 브랜치) | 불필요 |
| **2. 코드 rename** | 3개 constants + create_* 를 `VW(brand)` + clean project + category-suffix PK 로. customer.py/Customer 행. **모든 PK 변경 한 번에.** | 코드 리뷰 |
| **3. 온톨로지 재인덱스 + 편집 마이그레이션** | old→new PK 매핑 편집 이관, 링크 재빌드, 앱 필터 점검 | **온톨로지 승인** |
| **4. Validation config + 다운스트림** | `vw.py` 재작성, 집계 재빌드 | 코드 리뷰 |

## 7. 결정 로그 / 남은 미결정

- **O1 (customer_id 표기)** — ✅ 확정: `VW(브랜드)` 복합(예 `VW(AUDI)`). audi_general·Customer 테이블 이관 포함.
- **O2 (충돌 처리/비용)** — ✅ 확정: **keep-first**. (Option Y 채택 시 병합 이벤트에서 비용 손실 감수)
- **O3/O4 (PK 충돌·AUDI 포맷)** — ✅ 확정: 충돌 우려 PK 끝에 **category suffix**(`-Specific/-Action/-General`), §3.1. AUDI `-{grp}` 도 통일.
- **🔴 남은 미결정 (D1 재확인)**: `repair_event_pk` 에 category 포함(Option X: FA/FG 별도 이벤트) vs 미포함(Option Y: 같은 이벤트, keep-first 비용손실). **이것만 정하면 Phase 2 코드 착수 가능.** (기본 해석 = X)

## 8. 리스크

1. PK 재키 = object identity 변경 → 저장된 링크/북마크/**사람 검토 편집** orphan → 편집 마이그레이션 필수.
2. Option Y 채택 시 병합 repair event 비용 왜곡(진 스트림 비용 손실).
3. 3개 constants·3인 동시 변경 → 조율 실패 시 충돌(감시자 리뷰 필수). **부분 rename 금지**(전 스트림 일관되지 않으면 merged 데이터에 `VW`와 `VW(brand)`가 섞여 깨짐).
4. region 정보(예: USA) 소실 가능 — D5 담당자와 정리.
5. 온톨로지 승인 지연이 전체 블로킹.
6. `customer_id` 괄호(`VW(AUDI)`) — PK/URL/조인에서 특수문자 취급 확인.

## 9. 검증 계획

- 각 스트림 output: per-input PK 체크(현행 `checks(prefix=…)`) 유지.
- 통합 후: 각 backing dataset PK 유일성(`COUNT(*) == COUNT(DISTINCT pk)`).
- `customer_id` 분포 = {`VW(VW)`,`VW(AUDI)`,`VW(SKODA)`,`VW(SEAT)`} 만 존재.
- (Option 별) 같은 `(vin, date)` 의 FA/FG 가 X=별도 / Y=동일 `repair_event_pk` 인지 표본 검증.
- 앱(ClaimGuard 등) 브랜드/프로젝트 필터 동작 확인.
- 편집 마이그레이션 후 리뷰 상태/담당자 보존 확인.

## 10. 구현 현황 (branch: vehicle-merge-vin-dedup)

Phase 2(전면 rename) 이전에 **Vehicle 데이터 품질**만 선반영(안전, 온톨로지 변경 없음):
- `datasets/vw/create_vehicle_table.py`: VW Vehicle 을 **VW FA + VW FG + AUDI FG Vehicle
  (`eb4ddd57`)** 3소스 통합. VIN keep-first dedup(FA>VWFG>AUDIFG). **Model/Model_Year 는
  AUDI FG 최우선** coalesce(AUDI FG 는 두 컬럼 100% 채워진 신뢰 소스).
- `datasets/merge/merge_vehicle.py`: 전-OEM 공용이라 dedup 없이 단순 concat 유지
  (다른 제조사 미변경). VW 그룹 VIN dedup 은 상류(create_vehicle_table)에서 종료.
- 검증: VW Vehicle `34,337=34,337`(무중복), 병합 Vehicle `435,918=435,918`(무중복),
  AUDI FG `5,117 VIN 전부 적재`, model/model_year `5117/5117` AUDI FG 출처.

**발견 (Phase 2 에 중요)**: AUDI FG 스트림(`audi_general`)은 이미 `customer_id="VW_AUDI"` +
클린 project(MEB/Audi 48V/C-BEV/J1/MEB EVO…)로 마이그레이션되어 있음 — 목표 네이밍이 AUDI
스트림엔 이미 적용됨. FA/VW FG 는 아직 `customer_id="VW"`.
- 현재 VW Vehicle 은 앱 필터 정합성을 위해 **customer_id 를 "VW" 로 통일 정규화**(AUDI FG
  원본 VW_AUDI 도 VW 로) 하여 적재. VW_{brand} 전면 전환은 Phase 2 에서 전 스트림 +
  Customer 테이블 + 앱 필터를 함께 변경(부분 적용 시 Vehicle↔Claim customer_id 불일치로
  앱 필터가 깨질 수 있어 분리).
- ⚠️ Phase 2 작업량 절감 포인트: AUDI FG 는 이미 `VW_AUDI`/클린 project 이므로, FA/VW FG 를
  `VW_{brand}` 로 끌어올리고 Customer 테이블의 기존 `AUDI`/`VW` 행을 `VW_{brand}` 로 이관하면 됨.
