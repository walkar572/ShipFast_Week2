"""T5–T6: tracking events and delivery metrics."""
from __future__ import annotations

import datetime as dt
import json
import pathlib

import pandas as pd

from .parsing import parse_datetime

EVENT_FIELDS = ("event_id", "shipment_id", "type", "ts")
METRIC_COLUMNS = ["shipment_id", "delivered_at", "transit_hours", "on_time"]


def _parse_event(line: str):
    """A valid event as a dict with a naive Tashkent `ts`, or None for a bad line (DATASET.md §3)."""
    try:
        obj = json.loads(line)
    except ValueError:                         # json.JSONDecodeError is a ValueError
        return None
    if not isinstance(obj, dict):
        return None
    event = {}
    for field in EVENT_FIELDS:
        value = obj.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        event[field] = value
    if not isinstance(event["ts"], str):
        return None
    try:
        event["ts"] = parse_datetime(event["ts"])
    except ValueError:
        return None
    return event if event["ts"] is not None else None


def read_events(folder) -> tuple[pd.DataFrame, dict]:
    """T5. Read every *.jsonl file in folder -> (events DataFrame, stats dict)."""
    files = sorted((p for p in pathlib.Path(folder).glob("*.jsonl") if p.is_file()), key=lambda p: p.name)
    stats = {"files": len(files), "lines": 0, "bad_lines": 0, "duplicates": 0, "events": 0}
    seen: set = set()
    events = []
    for path in files:
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue                    # blank lines are skipped and not counted
                stats["lines"] += 1
                event = _parse_event(line)
                if event is None:
                    stats["bad_lines"] += 1
                elif event["event_id"] in seen:
                    stats["duplicates"] += 1    # keep the first occurrence only
                else:
                    seen.add(event["event_id"])
                    events.append(event)

    df = pd.DataFrame(events, columns=list(EVENT_FIELDS))
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values(["ts", "event_id"], kind="stable").reset_index(drop=True)
    stats["events"] = len(df)
    return df, stats


def _none_if_missing(value):
    return None if value is None or pd.isna(value) else value


def delivery_metrics(clean: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """T6. One row per clean shipment: shipment_id, delivered_at, transit_hours, on_time."""
    ships = clean[["shipment_id", "created_at"]].copy()
    ships["created_at"] = pd.to_datetime(ships["created_at"])
    ships["promised_date"] = clean["promised_date"] if "promised_date" in clean else None
    ships["status"] = clean["status"] if "status" in clean else ""

    # Earliest "delivered" event per shipment that is not before the shipment was created.
    delivered = events.loc[events["type"] == "delivered", ["shipment_id", "ts"]].copy()
    delivered["ts"] = pd.to_datetime(delivered["ts"])
    delivered = delivered.merge(ships[["shipment_id", "created_at"]], on="shipment_id")
    delivered = delivered[delivered["ts"] >= delivered["created_at"]]
    first = delivered.groupby("shipment_id")["ts"].min()

    rows = []
    for rec in ships.sort_values("shipment_id", kind="stable").itertuples(index=False):
        delivered_at = None
        if str(rec.status) != "cancelled" and rec.shipment_id in first.index:
            delivered_at = first[rec.shipment_id].to_pydatetime()
        created_at = rec.created_at.to_pydatetime()
        promised = _none_if_missing(rec.promised_date)
        if isinstance(promised, dt.datetime):          # also covers pd.Timestamp
            promised = promised.date()
        transit = round((delivered_at - created_at).total_seconds() / 3600, 2) if delivered_at else None
        on_time = (delivered_at.date() <= promised) if delivered_at and promised is not None else None
        rows.append((rec.shipment_id, delivered_at, transit, on_time))

    out = pd.DataFrame({col: pd.Series([r[i] for r in rows], dtype=object)
                        for i, col in enumerate(METRIC_COLUMNS)})
    out["shipment_id"] = out["shipment_id"].astype(str)
    return out
