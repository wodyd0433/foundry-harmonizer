from unittest.mock import MagicMock, call, patch

from myproject.schemas._checks import check_label, nullable_is_in, required_is_in


def test_check_label_formats_optional_prefix():
    assert check_label("") == ""
    assert check_label("VW") == "VW - "


def test_nullable_is_in_preserves_null_or_allowed_value_semantics():
    values = ("OPEN", "CLOSED")

    with patch("myproject.schemas._checks.E") as expectations:
        column = MagicMock()
        null_expectation = object()
        allowed_expectation = object()
        combined_expectation = object()
        expectations.col.return_value = column
        column.is_null.return_value = null_expectation
        column.is_in.return_value = allowed_expectation
        expectations.any.return_value = combined_expectation

        actual = nullable_is_in("status", values)

        assert actual is combined_expectation
        assert expectations.col.call_args_list == [call("status"), call("status")]
        column.is_null.assert_called_once_with()
        column.is_in.assert_called_once_with(*values)
        expectations.any.assert_called_once_with(null_expectation, allowed_expectation)

    assert values == ("OPEN", "CLOSED")


def test_required_is_in_preserves_non_null_and_allowed_value_semantics():
    values = ("kilometer", "mile")

    with patch("myproject.schemas._checks.E") as expectations:
        column = MagicMock()
        non_null_expectation = object()
        allowed_expectation = object()
        combined_expectation = object()
        expectations.col.return_value = column
        column.non_null.return_value = non_null_expectation
        column.is_in.return_value = allowed_expectation
        expectations.all.return_value = combined_expectation

        actual = required_is_in("mileage_type", values)

        assert actual is combined_expectation
        assert expectations.col.call_args_list == [
            call("mileage_type"),
            call("mileage_type"),
        ]
        column.non_null.assert_called_once_with()
        column.is_in.assert_called_once_with(*values)
        expectations.all.assert_called_once_with(
            non_null_expectation,
            allowed_expectation,
        )

    assert values == ("kilometer", "mile")
