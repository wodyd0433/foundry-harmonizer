"""[REMOVED] VW Project 생성 로직은 Pipeline Builder 로 이관되었습니다.

이 모듈은 더 이상 transform 을 정의하지 않는다 (tombstone). 파일 삭제 예정.

[기존]
    이 모듈이 병합 Warranty Claim(2a81761b) 에서 VW 그룹(customer_id LIKE 'VW_%')
    distinct 프로젝트를 뽑아 "VW Project"(744520da) 를 생성했다.
    → Project 차원(마스터)을 **Harmonizer 안에서 청구 데이터로부터 역산 생성**하는
      구조라 결합도가 높았다(= 기준 차원을 결과 데이터에서 만들어내는 역방향 의존).

[현재]
    Pipeline Builder "Create VW Project"
        ri.eddie.main.pipeline.d6da4af7-f3ef-4e6d-afd5-024b7b65075d
    → 출력: Datasets/Customers/VW/00. Master/VW_Project
        ri.foundry.main.dataset.95381a5b-fb39-42f3-b922-023a10ab5894
    HKMC 패턴("Create HKMC Project" → Customers/HKMC/2_Harmonized/HKMC_Project) 과 동일.
    로직은 기존과 동일(필터 VW_ prefix → project_id/project_pk 파생 → distinct).

[전환 완료 상태]
    - "[Master] Create Project Table"(c5967772) 입력을 신규 VW_Project 로 교체 후 배포 완료.
    - 검증: Project(ef497de9) = 89행 / distinct PK 89 / VW 20행 — 기존과 동일, 회귀 없음.
    - 구 "VW Project"(744520da) 는 소비자가 없어졌으므로 아카이브/삭제 대상.
"""
