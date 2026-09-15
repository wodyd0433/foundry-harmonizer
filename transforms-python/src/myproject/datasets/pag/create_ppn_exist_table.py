"""이 transform은 다른 저장소로 이동했다 — 여기에는 더 이상 정의가 없다.

이동 위치
  저장소 : [Repo] 8. PAG Invoice Detailed Cost Mapping Analysis
  경로   : transforms-python/src/myproject/datasets/create_ppn_exist_table.py

출력 데이터셋 'PDF Invoice PPN Exist'는 그대로 유지되며, 이제 위 저장소가
빌드한다. 하나의 데이터셋을 두 저장소가 동시에 출력할 수 없으므로 이 파일에서
transform 정의를 제거했다.

이동과 함께 변경된 내용
  · 비교 대상을 [Common] Concat Analysed & Nonrequested 에서
    [J1] / [12V] Page1_Search Result_Analysed / _NonRequested 로 교체
  · Analysed는 deliveryOrderNo 조인 실패 시 barcode로 fallback
  · Nonrequested는 total 합계와 그룹 행 수(count)를 함께 비교
  · flag 사유를 설명하는 validation_detail 컬럼 추가

이 stub 파일은 언제든 안전하게 삭제할 수 있다.
"""
