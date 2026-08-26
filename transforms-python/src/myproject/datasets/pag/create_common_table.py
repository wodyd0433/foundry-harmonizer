# 이 transform은 다른 리포로 이관되었다.
#
#   이관 위치: [Repo] Create PPN Mergerd Dataset
#             /LG Energy Solution-33d359/[application] Agentic Claim Processing
#             /Logic/Pipelines/PAG/[Repo] Create PPN Mergerd Dataset
#             transforms-python/src/myproject/datasets/create_common_table.py
#
#   산출물:   [Common] Concat Analysed & Nonrequested
#             ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357
#
# 같은 출력 데이터셋을 두 리포가 동시에 선언하면 job spec이 충돌하므로 이곳의
# transform 정의는 제거했다. Harmonizer의 나머지 PAG transform들은 위 데이터셋을
# 입력으로 계속 사용한다.
#
# ⚠ 이 파일 자체는 삭제되어야 한다. 빈 파일로 남겨두면 discover_transforms가
#   아무 transform도 등록하지 않으므로 동작상 문제는 없지만, 정리 차원에서
#   파일을 지우는 것이 맞다.
