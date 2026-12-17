from datetime import date

import pytest

from egyptian_id.nid import (
    is_valid_national_id,
    national_ids_match,
    normalize_digits,
    parse_national_id,
)

VALID = "29901010123453"  # century 2, 1999-01-01, Cairo (01), sequence 2345 -> odd 13th digit


def test_parses_well_formed_number():
    info = parse_national_id(VALID)
    assert info is not None
    assert info.birth_date == date(1999, 1, 1)
    assert info.governorate == "Cairo"
    assert info.gender == "male"


def test_even_thirteenth_digit_is_female():
    assert parse_national_id("29901010123423").gender == "female"


def test_century_three_is_2000s():
    assert parse_national_id("30506150212343").birth_date == date(2005, 6, 15)


def test_arabic_indic_digits_are_normalised():
    assert normalize_digits("٢٩٩٠١٠١٠١٢٣٤٥٣") == VALID
    assert is_valid_national_id("٢٩٩٠١٠١٠١٢٣٤٥٣")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "123",
        "2990101012345",  # 13 digits
        "299010101234530",  # 15 digits
        "19901010123453",  # century digit 1
        "29913010123453",  # month 13
        "29902300123453",  # 30 February
    ],
)
def test_rejects_malformed_numbers(bad):
    assert parse_national_id(bad) is None


def test_unknown_governorate_is_reported_not_rejected():
    info = parse_national_id("29901019923453")
    assert info is not None and info.governorate is None


def test_match_requires_equal_and_well_formed():
    assert national_ids_match(VALID, "٢٩٩٠١٠١٠١٢٣٤٥٣")
    assert not national_ids_match(VALID, "29901010123454")
    assert not national_ids_match("123", "123")


def test_rejects_birth_date_in_the_future():
    assert parse_national_id("30001010123453", today=date(1999, 12, 31)) is None
    assert parse_national_id("39901010123453", today=date(2026, 1, 1)) is None
