"""T7: client for the ShipFast partner API (mock_api/server.py)."""
from __future__ import annotations

import datetime as dt
import time

import requests

RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_DAYS_BACK = 7


class ApiError(Exception):
    """Raised for API failures. `status` is the HTTP status code, or None for a timeout/connection error."""

    def __init__(self, status, message=""):
        super().__init__(f"API error {status}: {message}")
        self.status = status


def _as_date(day) -> dt.date:
    if isinstance(day, dt.datetime):
        return day.date()
    if isinstance(day, dt.date):
        return day
    return dt.date.fromisoformat(str(day))


def _retry_after(response) -> float | None:
    """The Retry-After header in seconds, or None if it is absent or not a number."""
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return max(seconds, 0.0)


class ApiClient:
    def __init__(self, base_url, api_key, timeout=2.0, max_retries=4, backoff=0.5, sleep=time.sleep):
        """Keep every argument. Always wait with self.sleep (never time.sleep directly): tests replace it."""
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.sleep = sleep
        self._day_cache: dict[dt.date, dict | None] = {}     # one API answer per day (None = 404)
        self._rates_cache: dict[dt.date, dict] = {}         # final answer of get_rates(day)

    def _url(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return self.base_url.rstrip("/") + path

    def get_json(self, path, params=None):
        """GET base_url + path with retries. Returns the parsed JSON body."""
        url = self._url(path)
        headers = {"X-API-Key": self.api_key}
        status = None
        for attempt in range(self.max_retries + 1):
            wait = self.backoff * 2 ** attempt
            try:
                response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError):
                status = None                                   # retried below
            else:
                status = response.status_code
                if status == 200:
                    return response.json()
                if status not in RETRY_STATUSES:
                    raise ApiError(status, f"GET {path} failed")  # 401, 404, ...: no retry
                retry_after = _retry_after(response)
                if retry_after is not None:
                    wait = retry_after
            if attempt < self.max_retries:
                self.sleep(wait)
        raise ApiError(status, f"GET {path} failed after {self.max_retries} retries")

    def _rates_of_one_day(self, day: dt.date) -> dict | None:
        """The rates published on `day`, or None if the API answers 404. Cached."""
        if day not in self._day_cache:
            try:
                body = self.get_json("/rates", {"date": day.isoformat()})
                self._day_cache[day] = body["rates"]
            except ApiError as e:
                if e.status != 404:
                    raise
                self._day_cache[day] = None
        return self._day_cache[day]

    def get_rates(self, day: dt.date) -> dict:
        """Rates for `day` (or the closest earlier day that has rates, at most 7 days back). Cached."""
        day = _as_date(day)
        if day in self._rates_cache:
            return self._rates_cache[day]
        for back in range(MAX_DAYS_BACK + 1):
            rates = self._rates_of_one_day(day - dt.timedelta(days=back))
            if rates is not None:
                self._rates_cache[day] = rates
                return rates
        raise ApiError(404, f"no rates for {day} or the {MAX_DAYS_BACK} days before")

    def get_rate(self, day: dt.date, currency: str) -> float:
        """Units of `currency` per 1 USD on `day`. USD is always 1.0 (no request)."""
        currency = str(currency).strip().upper()
        if currency == "USD":
            return 1.0
        rates = self.get_rates(day)
        if currency not in rates:
            raise ApiError(None, f"no rate for {currency} on {day}")
        return float(rates[currency])

    def get_all_customers(self) -> list:
        """Every customer, following next_page until it is null."""
        customers = []
        page = 1
        while page is not None:
            body = self.get_json("/customers", {"page": page})
            customers.extend(body.get("items") or [])
            page = body.get("next_page")
        return customers
