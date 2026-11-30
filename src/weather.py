"""
REAL weather for Babcock University (Ilishan-Remo), from the free Open-Meteo API.

- history(): daily rain and temperature since 2022, cached in data/external/ so it is only
  downloaded once (and topped up with new days later).
- forecast(): the next days' forecast, used to plan the coming week.
- normals(): long-run monthly averages, used when there is no internet connection.
"""
import io
import urllib.request
from datetime import date, timedelta

import pandas as pd

from src import config as C

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
COLUMNS = ["date", "rain_mm", "temperature_c"]

# Used only when the API cannot be reached (rough Ogun State climate)
MONTH_TEMP = {1: 28.0, 2: 29.0, 3: 29.0, 4: 28.5, 5: 27.5, 6: 26.5, 7: 25.5, 8: 25.5,
              9: 26.0, 10: 26.8, 11: 27.8, 12: 27.8}


def _get_csv(url: str, timeout: int = 60) -> pd.DataFrame:
    lines = urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("time"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = COLUMNS
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna()


def _query(start, end) -> str:
    return (f"?latitude={C.LATITUDE}&longitude={C.LONGITUDE}&start_date={start}&end_date={end}"
            "&daily=precipitation_sum,temperature_2m_mean&timezone=Africa%2FLagos&format=csv")


def history(start=C.DATA_START, end=None, refresh: bool = False):
    """Daily weather between start and end (default: yesterday). Returns None if offline and no cache."""
    end = pd.Timestamp(end or date.today() - timedelta(days=1)).date()
    start = pd.Timestamp(start).date()
    cached = None
    if C.WEATHER_PATH.exists() and not refresh:
        cached = pd.read_csv(C.WEATHER_PATH, parse_dates=["date"])
        if cached["date"].min().date() <= start and cached["date"].max().date() >= end:
            return cached[(cached["date"] >= str(start)) & (cached["date"] <= str(end))].reset_index(drop=True)
    fetch_from = start if cached is None else max(start, cached["date"].max().date() + timedelta(days=1))
    try:
        new = _get_csv(ARCHIVE_URL + _query(fetch_from, end))
    except Exception:
        return cached
    data = pd.concat([cached, new]) if cached is not None else new
    data = data.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    C.WEATHER_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(C.WEATHER_PATH, index=False)
    return data[(data["date"] >= str(start)) & (data["date"] <= str(end))].reset_index(drop=True)


def forecast(days: int = 14):
    """Forecast for today and the next days; None if offline."""
    url = (f"{FORECAST_URL}?latitude={C.LATITUDE}&longitude={C.LONGITUDE}"
           f"&daily=precipitation_sum,temperature_2m_mean&timezone=Africa%2FLagos"
           f"&forecast_days={min(days, 16)}&format=csv")
    try:
        return _get_csv(url, timeout=20)
    except Exception:
        return None


def normals(d) -> dict:
    """Typical weather for the date's month (fallback when there is no forecast)."""
    month = pd.Timestamp(d).month
    if C.WEATHER_PATH.exists():
        hist = pd.read_csv(C.WEATHER_PATH, parse_dates=["date"])
        same = hist[hist["date"].dt.month == month]
        if len(same):
            return {"rain_probability": float((same["rain_mm"] >= C.RAIN_THRESHOLD_MM).mean()),
                    "temperature_c": round(float(same["temperature_c"].mean()), 1)}
    return {"rain_probability": 0.25, "temperature_c": MONTH_TEMP[month]}
