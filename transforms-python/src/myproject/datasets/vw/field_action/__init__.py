"""VW Field Action (FA) Harmonizer 서브패키지.

VW Field Specific(`vw/`)의 스키마·PK·PN→PJT·협의 TF 로직을 그대로 재사용하되
`claim_category="Action"` 과 FA 전용 입출력만 바꾼다. (Option X: FA repair event 는
category suffix `-Action` 으로 FS/FG 와 분리)
"""
