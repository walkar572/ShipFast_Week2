"""My own tests: one for each rule in DATASET.md / TASKS.md.  Run:  pytest -q"""
import datetime as dt
import json
from decimal import Decimal

import pandas as pd
import pytest
import requests

from shipfast import api
from shipfast.api import ApiClient, ApiError
from shipfast.cleaning import clean_shipments
from shipfast.events import delivery_metrics, read_events
from shipfast.parsing import normalize_phone, parse_amount, parse_date, parse_datetime, parse_weight
from shipfast.report import carrier_report

CARRIERS = [{"code": "SWF", "name": "Swift Cargo"}, {"code": "ORZ", "name": "Orzu Express"}]
CITIES = {"Tashkent": ["toshkent", "ташкент"], "Bukhara": ["buxoro"]}


# ---------------------------------------------------------------- T1
@pytest.mark.parametrize("raw, expected", [
    ("125 000", "125000.00"), ("1,250.50", "1250.50"), ("1.250,50", "1250.50"), ("$12.50", "12.50"),
    ("98 000 so'm", "98000.00"), ("12,5", "12.50"), ("125,000", "125000.00"), ("1.250.000", "1250000.00"),
    ("-12.50", "-12.50"), ("1\u00a0250,50", "1250.50"), ("100 USD", "100.00"), (125, "125.00"),
])
def test_amount_valid(raw, expected):
    assert parse_amount(raw) == Decimal(expected)
    assert parse_amount(raw).as_tuple().exponent == -2


@pytest.mark.parametrize("raw", [None, "", "  ", "-", "n/a", "NA", "null", "None"])
def test_amount_empty(raw):
    assert parse_amount(raw) is None


@pytest.mark.parametrize("raw", ["abc", "1,25.50", "1,250.505", "12,5000", "1234,567", "1.2.3", "12.5.0,1"])
def test_amount_invalid(raw):
    with pytest.raises(ValueError):
        parse_amount(raw)


# ---------------------------------------------------------------- T2
@pytest.mark.parametrize("raw, expected", [
    ("2026-11-03 14:22:05", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("2026-11-03T14:22", dt.datetime(2026, 11, 3, 14, 22)),
    ("03.11.2026 14:22", dt.datetime(2026, 11, 3, 14, 22)),
    ("11/03/2026 14:22:01", dt.datetime(2026, 11, 3, 14, 22, 1)),
    ("2026-11-03T09:22:05Z", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("2026-11-03T12:22:05+03:00", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("1795879181", dt.datetime(2026, 11, 28, 20, 19, 41)),
    ("  2026-11-03 14:22  ", dt.datetime(2026, 11, 3, 14, 22)),
])
def test_datetime_valid(raw, expected):
    result = parse_datetime(raw)
    assert result == expected and result.tzinfo is None


@pytest.mark.parametrize("raw", ["31.11.2026 10:00", "2026-11-03", "yesterday", "12345678", "2026-13-01 10:00"])
def test_datetime_invalid(raw):
    with pytest.raises(ValueError):
        parse_datetime(raw)


def test_dates():
    assert parse_date("2026-11-05") == parse_date("05.11.2026") == parse_date("11/05/2026") == dt.date(2026, 11, 5)
    assert parse_date("") is None
    with pytest.raises(ValueError):
        parse_date("2026-11-05 10:00")


# ---------------------------------------------------------------- T3
def test_weight():
    assert parse_weight("1,5") == 1.5
    assert parse_weight("2.25 kg") == 2.25
    assert parse_weight("0.7KG") == 0.7
    assert parse_weight("1234g") == 1.234
    assert parse_weight("") is None
    with pytest.raises(ValueError):
        parse_weight("1.5 lbs")


def test_phone():
    assert normalize_phone("+998 90 123 45 67") == "+998901234567"
    assert normalize_phone("8 90 123-45-67") == "+998901234567"
    assert normalize_phone("n/a") is None
    assert normalize_phone("12345") is None


# ---------------------------------------------------------------- T4
def _row(**kw):
    row = {"shipment_id": "SF-1", "customer_phone": "901234567", "carrier_code": " swf ", "origin_city": "TOSHKENT",
           "dest_city": " buxoro ", "created_at": "2026-11-03 10:00", "promised_date": "", "weight_kg": "1,5",
           "cost": "125 000", "currency": " uzs ", "status": " In-Transit ", "updated_at": "2026-11-03 10:00:00"}
    row.update(kw)
    return row


def test_clean_shipments_rules():
    raw = pd.DataFrame([
        _row(shipment_id=" "),                                                       # 1 MISSING_ID
        _row(shipment_id="SF-1", status="created"),                                  # 2 older version, dropped
        _row(shipment_id="SF-1", updated_at="2026-11-04 10:00:00"),                  # 3 latest, valid
        _row(shipment_id="SF-2", weight_kg="0"),                                     # 4 BAD_WEIGHT
        _row(shipment_id="SF-3", created_at="", weight_kg="0"),                      # 5 BAD_DATE wins (first rule)
        _row(shipment_id="SF-4", status="Canceled", updated_at="2026-11-05 00:00:00"),
        _row(shipment_id="SF-4", status="Canceled", carrier_code="XXX", updated_at="2026-11-05 00:00:00"),  # 7 tie
    ], dtype=str)
    clean, rejects = clean_shipments(raw, CARRIERS, CITIES)
    assert rejects.to_dict("records") == [
        {"row": 1, "shipment_id": "", "reason": "MISSING_ID"},
        {"row": 4, "shipment_id": "SF-2", "reason": "BAD_WEIGHT"},
        {"row": 5, "shipment_id": "SF-3", "reason": "BAD_DATE"},
        {"row": 7, "shipment_id": "SF-4", "reason": "UNKNOWN_CARRIER"},
    ]
    assert list(clean["shipment_id"]) == ["SF-1"]
    rec = clean.iloc[0]
    assert (rec.carrier_code, rec.origin_city, rec.dest_city, rec.status, rec.currency) == \
        ("SWF", "Tashkent", "Bukhara", "in_transit", "UZS")
    assert rec.cost == Decimal("125000.00") and rec.weight_kg == 1.5 and rec.promised_date is None
    assert rec.customer_phone == "+998901234567"


# ---------------------------------------------------------------- T5
def test_read_events(tmp_path):
    good = {"event_id": "E1", "shipment_id": "SF-1", "type": "delivered", "ts": "2026-11-03T09:00:00Z"}
    (tmp_path / "2026-11-02.jsonl").write_text("\n".join([
        json.dumps(good), "", '{"event_id": "E2", "ship', "[1, 2]",
        json.dumps({**good, "event_id": "E3", "ts": "nonsense"}), json.dumps({**good, "event_id": "E4", "type": ""}),
    ]), encoding="utf-8")
    (tmp_path / "2026-11-03.jsonl").write_text(json.dumps({**good, "ts": "2026-11-04T00:00:00+03:00"}) + "\n")
    (tmp_path / "notes.txt").write_text("ignored")
    events, stats = read_events(tmp_path)
    assert stats == {"files": 2, "lines": 6, "bad_lines": 4, "duplicates": 1, "events": 1}
    assert events.loc[0, "ts"] == dt.datetime(2026, 11, 3, 14, 0)


# ---------------------------------------------------------------- T6
def test_delivery_metrics():
    clean = pd.DataFrame({
        "shipment_id": ["SF-1", "SF-2", "SF-3"],
        "created_at": pd.to_datetime(["2026-11-03 10:00", "2026-11-03 10:00", "2026-11-03 10:00"]),
        "promised_date": [dt.date(2026, 11, 3), None, dt.date(2026, 11, 5)],
        "status": ["in_transit", "delivered", "cancelled"],
    })
    events = pd.DataFrame({
        "event_id": ["a", "b", "c", "d"], "shipment_id": ["SF-1", "SF-1", "SF-1", "SF-3"],
        "type": ["delivered", "delivered", "delivered", "delivered"],
        "ts": pd.to_datetime(["2026-11-03 09:00", "2026-11-04 01:30", "2026-11-05 00:00", "2026-11-04 00:00"]),
    })
    m = delivery_metrics(clean, events)
    assert m.loc[0, "delivered_at"] == dt.datetime(2026, 11, 4, 1, 30)   # the 09:00 event is before creation
    assert m.loc[0, "transit_hours"] == 15.5 and m.loc[0, "on_time"] is False
    assert m.loc[1, "delivered_at"] is None and m.loc[1, "on_time"] is None
    assert m.loc[2, "delivered_at"] is None                                  # cancelled


# ---------------------------------------------------------------- T7
class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}

    def json(self):
        return self._body


def _fake_get(monkeypatch, answers):
    calls = []

    def fake(url, params=None, headers=None, timeout=None):
        calls.append((url, params))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(api.requests, "get", fake)
    return calls


def test_api_retries_and_backoff(monkeypatch):
    calls = _fake_get(monkeypatch, [FakeResponse(503), FakeResponse(429, headers={"Retry-After": "3"}),
                                    requests.Timeout(), FakeResponse(200, {"ok": 1})])
    sleeps = []
    assert ApiClient("http://x", "k", sleep=sleeps.append).get_json("/a") == {"ok": 1}
    assert sleeps == [0.5, 3.0, 2.0] and len(calls) == 4


def test_api_gives_up_and_no_retry_on_401(monkeypatch):
    _fake_get(monkeypatch, [requests.ConnectionError()] * 3)
    with pytest.raises(ApiError) as e:
        ApiClient("http://x", "k", max_retries=2, sleep=lambda s: None).get_json("/a")
    assert e.value.status is None
    calls = _fake_get(monkeypatch, [FakeResponse(401)])
    with pytest.raises(ApiError) as e:
        ApiClient("http://x", "k", sleep=lambda s: None).get_json("/a")
    assert e.value.status == 401 and len(calls) == 1


def test_rates_fallback_cache_and_customers(monkeypatch):
    calls = _fake_get(monkeypatch, [FakeResponse(404), FakeResponse(200, {"rates": {"UZS": 12800.0}})])
    client = ApiClient("http://x", "k", sleep=lambda s: None)
    assert client.get_rate(dt.date(2026, 11, 15), "UZS") == 12800.0
    assert client.get_rates(dt.date(2026, 11, 15)) == {"UZS": 12800.0}
    assert client.get_rate(dt.date(2026, 11, 15), "USD") == 1.0
    assert [p["date"] for _, p in calls] == ["2026-11-15", "2026-11-14"]

    _fake_get(monkeypatch, [FakeResponse(200, {"items": [1, 2], "next_page": 2}),
                            FakeResponse(200, {"items": [3], "next_page": None})])
    assert client.get_all_customers() == [1, 2, 3]


# ---------------------------------------------------------------- T8
def test_carrier_report():
    clean = pd.DataFrame({
        "shipment_id": ["SF-1", "SF-2", "SF-3"], "carrier_code": ["SWF", "SWF", "SWF"],
        "created_at": pd.to_datetime(["2026-11-03 10:00"] * 3), "status": ["delivered", "lost", "cancelled"],
        "cost": [Decimal("25600.00"), Decimal("10.00"), Decimal("999.00")], "currency": ["UZS", "USD", "USD"],
    })
    metrics = pd.DataFrame({"shipment_id": ["SF-1", "SF-2", "SF-3"],
                            "delivered_at": [dt.datetime(2026, 11, 4), None, None],
                            "transit_hours": [14.0, None, None], "on_time": [True, None, None]})
    report = carrier_report(clean, metrics, CARRIERS, lambda day, cur: {"UZS": 12800.0, "USD": 1.0}[cur])
    assert list(report["carrier_code"]) == ["ORZ", "SWF"]
    orz, swf = report.to_dict("records")
    assert orz["shipments"] == 0 and orz["on_time_rate"] is None and orz["revenue_usd"] == 0.0
    assert swf["shipments"] == 2 and swf["delivered"] == 1 and swf["on_time_rate"] == 1.0
    assert swf["avg_transit_hours"] == 14.0 and swf["revenue_usd"] == 12.0
