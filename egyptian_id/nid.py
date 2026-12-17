"""Egyptian national ID number helpers (pure Python, no heavy dependencies).

Structure of the 14-digit number: century (1 digit: 2 = 1900s, 3 = 2000s), birth date
YYMMDD (6), governorate code (2), sequence (4, whose last digit is odd for males and
even for females) and a final check digit (1).

These checks verify that a number is *well-formed*. They cannot prove that an ID card
is genuine, and the check digit is not verified.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_EXTENDED_ARABIC_INDIC = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

GOVERNORATES: dict[str, str] = {
    "01": "Cairo",
    "02": "Alexandria",
    "03": "Port Said",
    "04": "Suez",
    "11": "Damietta",
    "12": "Dakahlia",
    "13": "Sharqia",
    "14": "Qalyubia",
    "15": "Kafr El Sheikh",
    "16": "Gharbia",
    "17": "Monufia",
    "18": "Beheira",
    "19": "Ismailia",
    "21": "Giza",
    "22": "Beni Suef",
    "23": "Fayoum",
    "24": "Minya",
    "25": "Assiut",
    "26": "Sohag",
    "27": "Qena",
    "28": "Aswan",
    "29": "Luxor",
    "31": "Red Sea",
    "32": "New Valley",
    "33": "Matrouh",
    "34": "North Sinai",
    "35": "South Sinai",
    "88": "Born outside Egypt",
}


@dataclass(frozen=True)
class NationalIdInfo:
    number: str
    birth_date: date
    gender: str  # "male" or "female"
    governorate_code: str
    governorate: str | None  # None when the code is not in GOVERNORATES


def normalize_digits(text: str) -> str:
    """Convert Arabic-Indic digits to ASCII and drop everything that is not a digit."""
    text = text.translate(_ARABIC_INDIC).translate(_EXTENDED_ARABIC_INDIC)
    return re.sub(r"\D", "", text)


def parse_national_id(value: str, today: date | None = None) -> NationalIdInfo | None:
    """Return the decoded fields of a well-formed national ID, or ``None``."""
    number = normalize_digits(value)
    if len(number) != 14 or number[0] not in "23":
        return None
    century = 1900 if number[0] == "2" else 2000
    try:
        birth = date(century + int(number[1:3]), int(number[3:5]), int(number[5:7]))
    except ValueError:
        return None
    if birth > (today or date.today()):
        return None
    code = number[7:9]
    return NationalIdInfo(
        number=number,
        birth_date=birth,
        gender="male" if int(number[12]) % 2 else "female",
        governorate_code=code,
        governorate=GOVERNORATES.get(code),
    )


def is_valid_national_id(value: str) -> bool:
    return parse_national_id(value) is not None


def national_ids_match(entered: str, extracted: str) -> bool:
    """Exact comparison of two numbers after digit normalisation.

    Both numbers must be well-formed; two identical garbage strings do not match.
    """
    a, b = normalize_digits(entered), normalize_digits(extracted)
    return a == b and is_valid_national_id(a)
