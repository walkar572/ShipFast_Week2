"""T10: the pipeline.

    python -m shipfast.main --data data --out out --api-url http://localhost:8000 --api-key dev-key [--dsn ...]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys

import pandas as pd

from .api import ApiClient
from .cleaning import clean_shipments, load_reference, read_shipments
from .events import delivery_metrics, read_events
from .report import carrier_report


def _missing(value) -> bool:
    return value is None or (not isinstance(value, (str, bool)) and pd.isna(value))


def _fmt_datetime(value) -> str:
    return "" if _missing(value) else pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_date(value) -> str:
    if _missing(value):
        return ""
    if isinstance(value, dt.datetime):
        value = value.date()
    return value.isoformat() if isinstance(value, dt.date) else str(value)


def _fmt_number(decimals: int):
    return lambda value: "" if _missing(value) else f"{float(value):.{decimals}f}"


def _fmt_bool(value) -> str:
    return "" if _missing(value) else ("true" if value else "false")


def _fmt_text(value) -> str:
    return "" if _missing(value) else str(value)


def _write_csv(df: pd.DataFrame, path: pathlib.Path, formats: dict) -> None:
    """Format every column as text (None -> empty) and write the CSV."""
    out = pd.DataFrame({col: [formats.get(col, _fmt_text)(v) for v in df[col]] for col in df.columns},
                       columns=list(df.columns))
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-url", required=True)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--dsn", help="optional: also load the clean shipments into PostgreSQL")
    a = ap.parse_args(argv)

    data_dir, out_dir = pathlib.Path(a.data), pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reference data and shipments (T4).
    carriers, cities = load_reference(data_dir)
    raw = read_shipments(data_dir / "shipments.csv")
    clean, rejects = clean_shipments(raw, carriers, cities)

    # 2. Events and delivery metrics (T5, T6).
    events, event_stats = read_events(data_dir / "events")
    metrics = delivery_metrics(clean, events)

    # 3. Carrier report with rates from the API (T7, T8).
    client = ApiClient(a.api_url, a.api_key)
    report = carrier_report(clean, metrics, carriers, client.get_rate)

    # 4. All customers (T7).
    customers = client.get_all_customers()

    # 5. Optional load into PostgreSQL (T9).
    if a.dsn:
        from .load import load_shipments          # psycopg is only needed with --dsn
        load_shipments(clean, a.dsn)

    _write_csv(clean, out_dir / "clean_shipments.csv", {
        "created_at": _fmt_datetime, "updated_at": _fmt_datetime, "promised_date": _fmt_date,
        "weight_kg": _fmt_number(3), "cost": _fmt_number(2)})
    _write_csv(rejects, out_dir / "rejects.csv", {})
    _write_csv(metrics, out_dir / "delivery_metrics.csv", {
        "delivered_at": _fmt_datetime, "transit_hours": _fmt_number(2), "on_time": _fmt_bool})
    _write_csv(report, out_dir / "carrier_report.csv", {
        "on_time_rate": _fmt_number(4), "avg_transit_hours": _fmt_number(2), "revenue_usd": _fmt_number(2)})

    reasons = rejects["reason"].value_counts()
    summary = {
        "rows_read": int(len(raw)),
        "clean": int(len(clean)),
        "rejected": int(len(rejects)),
        "rejects_by_reason": {reason: int(n) for reason, n in sorted(reasons.items()) if n > 0},
        "events": {k: int(v) for k, v in event_stats.items()},
        "customers": len(customers),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
