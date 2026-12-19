"""T8: carrier report."""
from __future__ import annotations

import datetime as dt

import pandas as pd

REPORT_COLUMNS = ["carrier_code", "carrier_name", "shipments", "delivered", "on_time_rate",
                  "avg_transit_hours", "revenue_usd"]


def _missing(value) -> bool:
    return value is None or (not isinstance(value, (str, bool)) and pd.isna(value))


def _day(value) -> dt.date:
    if isinstance(value, dt.datetime):          # also pd.Timestamp
        return value.date()
    if isinstance(value, dt.date):
        return value
    return pd.Timestamp(value).date()


def carrier_report(clean: pd.DataFrame, metrics: pd.DataFrame, carriers: list[dict], get_rate) -> pd.DataFrame:
    """T8. One row per carrier in carriers.json, sorted by carrier_code. get_rate(date, currency) -> float."""
    data = clean[clean["status"] != "cancelled"]
    data = data.merge(metrics[["shipment_id", "delivered_at", "transit_hours", "on_time"]],
                      on="shipment_id", how="left")
    by_carrier = {code: group for code, group in data.groupby("carrier_code")}

    rate_cache = {}

    def rate(day, currency):
        key = (day, currency)
        if key not in rate_cache:
            rate_cache[key] = float(get_rate(day, currency))
        return rate_cache[key]

    rows = []
    for carrier in sorted(carriers, key=lambda c: str(c["code"]).strip().upper()):
        code = str(carrier["code"]).strip().upper()
        group = by_carrier.get(code, data.iloc[0:0])

        delivered = [d for d in group["delivered_at"] if not _missing(d)]
        on_time = [v for v in group["on_time"] if not _missing(v)]
        transit = [t for d, t in zip(group["delivered_at"], group["transit_hours"])
                   if not _missing(d) and not _missing(t)]
        revenue = sum(float(cost) / rate(_day(created), str(currency).strip().upper())
                      for cost, created, currency in zip(group["cost"], group["created_at"], group["currency"]))

        rows.append({
            "carrier_code": code,
            "carrier_name": carrier.get("name"),
            "shipments": int(len(group)),
            "delivered": int(len(delivered)),
            "on_time_rate": round(sum(bool(v) for v in on_time) / len(on_time), 4) if on_time else None,
            "avg_transit_hours": round(sum(float(t) for t in transit) / len(transit), 2) if transit else None,
            "revenue_usd": round(float(revenue), 2),
        })

    report = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    for col in ("on_time_rate", "avg_transit_hours"):        # keep None (not NaN) for "no value"
        report[col] = pd.Series([r[col] for r in rows], dtype=object, index=report.index)
    return report
