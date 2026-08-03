"""Data Expectation 조합을 위한 공통 helper."""

from transforms import expectations as E


def check_label(prefix: str) -> str:
    return f"{prefix} - " if prefix else ""


def nullable_is_in(column: str, values: tuple[str, ...]):
    return E.any(
        E.col(column).is_null(),
        E.col(column).is_in(*values),
    )


def required_is_in(column: str, values: tuple[str, ...]):
    return E.all(
        E.col(column).non_null(),
        E.col(column).is_in(*values),
    )
