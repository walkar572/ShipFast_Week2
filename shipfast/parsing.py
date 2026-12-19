"""T1–T3: parsing helpers. Rules: TASKS.md and DATASET.md."""
from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal, InvalidOperation

TASHKENT = dt.timezone(dt.timedelta(hours=5))

# ---------------------------------------------------------------- T1: money

_EMPTY_TOKENS = {"", "-", "n/a", "na", "null", "none"}
_CURRENCY_TOKENS = re.compile(r"so'm|som|uzs|usd|kzt", re.IGNORECASE)
_THOUSANDS_GROUPS = re.compile(r"\d{1,3}(?:,\d{3})*")      # checked after replacing the separator by ","
_TWO_PLACES = Decimal("0.01")


def _check_groups(integer_part: str, sep: str) -> str:
    """'1.250.000' with sep '.' -> '1250000'. ValueError if the grouping is wrong."""
    if not _THOUSANDS_GROUPS.fullmatch(integer_part.replace(sep, ",")):
        raise ValueError(f"bad thousands grouping: {integer_part!r}")
    return integer_part.replace(sep, "")


def _to_two_places(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError(f"not a finite amount: {value!r}")
    if value.as_tuple().exponent < -2 and value != value.quantize(_TWO_PLACES):
        raise ValueError(f"more than 2 decimals: {value!r}")
    return value.quantize(_TWO_PLACES)


def parse_amount(value) -> Decimal | None:
    """T1. A money string (or int/Decimal) -> Decimal with exactly 2 decimals, None if empty, ValueError if invalid."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"not an amount: {value!r}")
    if isinstance(value, int):
        return Decimal(value).quantize(_TWO_PLACES)
    if isinstance(value, Decimal):
        return _to_two_places(value)
    if not isinstance(value, str):
        raise ValueError(f"unsupported type for an amount: {type(value).__name__}")

    if value.strip().lower() in _EMPTY_TOKENS:
        return None

    # Remove every kind of whitespace (str.split also splits on U+00A0, U+202F, U+2009), "$" and currency tokens.
    s = "".join(value.split()).replace("$", "")
    s = _CURRENCY_TOKENS.sub("", s)

    negative = s.startswith("-")
    if negative:
        s = s[1:]
    if not s or not re.fullmatch(r"[0-9.,]+", s) or not s[0].isdigit():
        raise ValueError(f"not an amount: {value!r}")

    if "." in s and "," in s:
        dec_sep = "." if s.rfind(".") > s.rfind(",") else ","
        thou_sep = "," if dec_sep == "." else "."
        integer_part, _, fraction = s.rpartition(dec_sep)
        if thou_sep in fraction or dec_sep in integer_part:
            raise ValueError(f"bad separators: {value!r}")
        if not re.fullmatch(r"\d{1,2}", fraction):
            raise ValueError(f"the decimal part must have 1-2 digits: {value!r}")
        integer_part = _check_groups(integer_part, thou_sep)
    elif "." in s or "," in s:
        sep = "." if "." in s else ","
        parts = s.split(sep)
        if len(parts) == 2 and re.fullmatch(r"\d{1,2}", parts[1]):
            integer_part, fraction = parts             # decimal separator: 12,50
            if not integer_part:
                raise ValueError(f"not an amount: {value!r}")
        elif len(parts) > 2 or len(parts[1]) == 3:
            integer_part, fraction = _check_groups(s, sep), ""    # thousands separator: 125,000
        else:
            raise ValueError(f"ambiguous separator: {value!r}")
    else:
        integer_part, fraction = s, ""

    number = integer_part + ("." + fraction if fraction else "")
    try:
        result = Decimal(number)
    except InvalidOperation as e:
        raise ValueError(f"not an amount: {value!r}") from e
    return (-result if negative else result).quantize(_TWO_PLACES)


# ---------------------------------------------------------------- T2: datetimes and dates

_TIME = r"(?P<H>\d{2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?"
_DATETIME_FORMATS = [
    re.compile(r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})[ T]" + _TIME),
    re.compile(r"(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4}) " + _TIME),
    re.compile(r"(?P<m>\d{2})/(?P<d>\d{2})/(?P<y>\d{4}) " + _TIME),
]
_DATE_FORMATS = [
    re.compile(r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})"),
    re.compile(r"(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4})"),
    re.compile(r"(?P<m>\d{2})/(?P<d>\d{2})/(?P<y>\d{4})"),
]
_TZ_SUFFIX = re.compile(r"(?P<z>[Zz])$|(?P<sign>[+-])(?P<oh>\d{2}):?(?P<om>\d{2})$")
_EPOCH = re.compile(r"\d{9,11}")


def _to_tashkent(moment: dt.datetime) -> dt.datetime:
    """Aware datetime -> naive Tashkent time."""
    return moment.astimezone(TASHKENT).replace(tzinfo=None)


def parse_datetime(value) -> dt.datetime | None:
    """T2. Any supported timestamp -> NAIVE datetime in Tashkent local time (UTC+5). None if empty."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return _to_tashkent(value) if value.tzinfo else value
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"not a datetime: {value!r}")
    s = str(value).strip()
    if not s:
        return None

    if _EPOCH.fullmatch(s):
        return _to_tashkent(dt.datetime.fromtimestamp(int(s), tz=dt.timezone.utc))

    tz = None
    m = _TZ_SUFFIX.search(s)
    if m and len(s) > 10:                       # never mistake the "-DD" of a bare date for an offset
        if m.group("z"):
            tz = dt.timezone.utc
        else:
            offset = dt.timedelta(hours=int(m.group("oh")), minutes=int(m.group("om")))
            tz = dt.timezone(offset if m.group("sign") == "+" else -offset)
        s = s[:m.start()]

    for fmt in _DATETIME_FORMATS:
        p = fmt.fullmatch(s)
        if p:
            try:
                moment = dt.datetime(int(p["y"]), int(p["m"]), int(p["d"]),
                                     int(p["H"]), int(p["M"]), int(p["S"] or 0), tzinfo=tz)
            except ValueError as e:
                raise ValueError(f"impossible datetime: {value!r}") from e
            return _to_tashkent(moment) if tz else moment
    raise ValueError(f"not a datetime: {value!r}")


def parse_date(value) -> dt.date | None:
    """T2. YYYY-MM-DD, DD.MM.YYYY or MM/DD/YYYY -> date. None if empty."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        raise ValueError(f"a datetime is not a date: {value!r}")
    if isinstance(value, dt.date):
        return value
    if not isinstance(value, str):
        raise ValueError(f"not a date: {value!r}")
    s = value.strip()
    if not s:
        return None
    for fmt in _DATE_FORMATS:
        p = fmt.fullmatch(s)
        if p:
            try:
                return dt.date(int(p["y"]), int(p["m"]), int(p["d"]))
            except ValueError as e:
                raise ValueError(f"impossible date: {value!r}") from e
    raise ValueError(f"not a date: {value!r}")


# ---------------------------------------------------------------- T3: weight and phone

_WEIGHT = re.compile(r"(?P<num>\d+(?:[.,]\d+)?)\s?(?P<unit>kg|g)?", re.IGNORECASE)


def parse_weight(value) -> float | None:
    """T3. '1.5', '1,5', '2.25 kg', '1500g' -> kilograms rounded to 3 decimals. None if empty."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"not a weight: {value!r}")
    if isinstance(value, (int, float)):
        return round(float(value), 3)
    if not isinstance(value, str):
        raise ValueError(f"not a weight: {value!r}")
    s = value.strip()
    if not s:
        return None
    m = _WEIGHT.fullmatch(s)
    if not m:
        raise ValueError(f"not a weight: {value!r}")
    number = float(m["num"].replace(",", "."))
    if (m["unit"] or "kg").lower() == "g":
        number /= 1000
    return round(number, 3)


def normalize_phone(value) -> str | None:
    """T3. Any Uzbek phone spelling -> '+998XXXXXXXXX', or None if it isn't a valid Uzbek number."""
    if value is None:
        return None
    digits = re.sub(r"\D", "", str(value))
    if len(digits) == 12 and digits.startswith("998"):
        return "+" + digits
    if len(digits) == 9:
        return "+998" + digits
    if len(digits) == 10 and digits.startswith("8"):
        return "+998" + digits[1:]
    return None
