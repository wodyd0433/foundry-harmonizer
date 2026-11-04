# AGENT.md

## Primary key 변경 시 함께 수정해야 하는 저장소

`claim_pk` 규칙은 이 저장소 밖에서도 다시 계산된다. 아래 규칙을 바꾸면 **반드시 연동 저장소를 같은 브랜치에서 함께 수정**하고, 수정 후 공통 Warranty Claim(`ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d`)과 claim_pk가 100% 일치하는지 확인한다.

| 고객사 | 이 저장소의 규칙 | 연동 저장소 | 연동 위치 |
|---|---|---|---|
| VOLVO | `transforms-python/src/myproject/datasets/volvo/_pk.py` `volvo_claim_pk_expr()` (`VOLVO-{vin}-{claim_number}-{period}-{project}-{part_key}`), `_pk.py` `volvo_part_key_expr()` (EV `failing_part` / PHEV `fitted_part`), `_union_ev_phev.py` | [Repo] QMS Mass Upload (`ri.stemma.main.repository.97d7b1a2-1da6-466d-a834-9a6c554253fc`) | `transforms-python/src/myproject/lib/staging/volvo_claim_grain.py` → `Volvo QMS EF Cost Additional` |

확인 쿼리 예시 (QMS EF Cost Staging에서 Volvo Additional 누락 여부):

```sql
SELECT COUNT(*) FROM `ri.foundry.main.dataset.5d4a1718-d0ed-4c5d-b120-db29142e9906`
WHERE customer_id = 'VOLVO' AND qms_D IS NULL
```
