"""T4: shipment cleaning."""
from __future__ import annotations

import json
import pathlib

import pandas as pd

from .parsing import normalize_phone, parse_amount, parse_date, parse_datetime, parse_weight  # noqa: F401

CLEAN_COLUMNS = ["shipment_id", "customer_phone", "carrier_code", "origin_city", "dest_city", "created_at",
                 "promised_date", "weight_kg", "cost", "currency", "status", "updated_at"]


def load_reference(data_dir) -> tuple[list[dict], dict]:
    """Given: returns (carriers, cities) from carriers.json and cities.json."""
    d = pathlib.Path(data_dir)
    carriers = json.loads((d / "carriers.json").read_text(encoding="utf-8"))["carriers"]
    cities = json.loads((d / "cities.json").read_text(encoding="utf-8"))
    return carriers, cities


def read_shipments(path) -> pd.DataFrame:
    """Given: every column as a string, empty cells as "" (not NaN)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


REJECT_COLUMNS = ["row", "shipment_id", "reason"]
VALID_STATUSES = {"created", "in_transit", "delivered", "cancelled", "lost"}


def normalize_status(value) -> str:
    """' In-Transit ' -> 'in_transit', 'Canceled' -> 'cancelled' (DATASET.md §1)."""
    s = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return "cancelled" if s == "canceled" else s


def city_lookup(cities: dict) -> dict:
    """Case-folded canonical name or alias -> canonical name."""
    lookup = {}
    for canonical, aliases in cities.items():
        lookup[canonical.strip().casefold()] = canonical
        for alias in aliases or []:
            lookup[str(alias).strip().casefold()] = canonical
    return lookup


def _text(value) -> str:
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)


def _ok(parser, value):
    """(True, parsed) or (False, None) if the parser raises ValueError."""
    try:
        return True, parser(value)
    except ValueError:
        return False, None


def _validate(rec: dict, carrier_codes: set, cities: dict):
    """Returns (reason, None) for an invalid row, or (None, clean_record)."""
    ok, created_at = _ok(parse_datetime, _text(rec.get("created_at")))
    if not ok or created_at is None:
        return "BAD_DATE", None
    ok, promised = _ok(parse_date, _text(rec.get("promised_date")))
    if not ok:
        return "BAD_DATE", None

    ok, weight = _ok(parse_weight, _text(rec.get("weight_kg")))
    if not ok or weight is None or weight <= 0:
        return "BAD_WEIGHT", None

    ok, cost = _ok(parse_amount, _text(rec.get("cost")))
    if not ok or cost is None or cost <= 0:
        return "BAD_COST", None

    carrier = _text(rec.get("carrier_code")).strip().upper()
    if carrier not in carrier_codes:
        return "UNKNOWN_CARRIER", None

    origin = cities.get(_text(rec.get("origin_city")).strip().casefold())
    dest = cities.get(_text(rec.get("dest_city")).strip().casefold())
    if origin is None or dest is None:
        return "UNKNOWN_CITY", None

    status = normalize_status(_text(rec.get("status")))
    if status not in VALID_STATUSES:
        return "BAD_STATUS", None

    return None, {
        "shipment_id": rec["_id"],
        "customer_phone": normalize_phone(_text(rec.get("customer_phone"))),
        "carrier_code": carrier,
        "origin_city": origin,
        "dest_city": dest,
        "created_at": created_at,
        "promised_date": promised,
        "weight_kg": weight,
        "cost": cost,
        "currency": _text(rec.get("currency")).strip().upper(),
        "status": status,
        "updated_at": rec["_updated"],
    }


def clean_shipments(raw: pd.DataFrame, carriers: list[dict], cities: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """T4. Returns (clean, rejects). See TASKS.md for the exact rules, columns and order."""
    carrier_codes = {str(c["code"]).strip().upper() for c in carriers}
    city_map = city_lookup(cities)
    rejects = []

    # Step 1: rows without an id are rejected; the rest are grouped by trimmed id.
    latest: dict[str, dict] = {}
    for n, rec in enumerate(raw.to_dict("records"), start=1):
        sid = _text(rec.get("shipment_id")).strip()
        if not sid:
            rejects.append({"row": n, "shipment_id": "", "reason": "MISSING_ID"})
            continue
        rec["_id"], rec["_row"] = sid, n
        ok, rec["_updated"] = _ok(parse_datetime, _text(rec.get("updated_at")))
        # Step 2: keep the greatest updated_at; on a tie the later row (bigger n) wins.
        best = latest.get(sid)
        if best is None or _newer_or_equal(rec["_updated"], best["_updated"]):
            latest[sid] = rec

    # Step 3: validate only the kept version.
    clean = []
    for rec in latest.values():
        reason, row = _validate(rec, carrier_codes, city_map)
        if reason:
            rejects.append({"row": rec["_row"], "shipment_id": rec["_id"], "reason": reason})
        else:
            clean.append(row)

    clean_df = pd.DataFrame(clean, columns=CLEAN_COLUMNS)
    clean_df = clean_df.sort_values("shipment_id", kind="stable").reset_index(drop=True)
    for col in ("created_at", "updated_at"):
        clean_df[col] = pd.to_datetime(clean_df[col])
    clean_df["weight_kg"] = clean_df["weight_kg"].astype(float)
    for col in ("customer_phone", "promised_date", "cost"):
        clean_df[col] = clean_df[col].astype(object).where(clean_df[col].notna(), None)

    rejects_df = pd.DataFrame(rejects, columns=REJECT_COLUMNS)
    rejects_df = rejects_df.sort_values("row", kind="stable").reset_index(drop=True)
    rejects_df["row"] = rejects_df["row"].astype(int)
    return clean_df, rejects_df


def _newer_or_equal(a, b) -> bool:
    """updated_at comparison; a value that can't be parsed never beats a parsed one."""
    if b is None:
        return True
    if a is None:
        return False
    return a >= b
