"""Deprecated. Volvo PK/컬럼 계약은 ._pk 로 모두 이동했다.

새 코드는 myproject.datasets.volvo._pk 에서 직접 import 한다.
이 모듈은 기존 import 경로를 깨지 않기 위한 재export만 남긴다.
"""

from ._pk import (  # noqa: F401
    volvo_claim_pk_expr,
    volvo_part_desc_expr,
    volvo_part_key_expr,
)

__all__ = [
    "volvo_claim_pk_expr",
    "volvo_part_desc_expr",
    "volvo_part_key_expr",
]
