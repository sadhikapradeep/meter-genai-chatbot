"""
The 'meter activity learning' layer.

This module turns raw 15-minute meter readings into:
  - learned per-user baseline usage profiles (average kWh by hour-of-day)
  - anomaly flags (days that deviate meaningfully from the learned baseline)
  - detected EV charging events (sustained high-power blocks inferred from
    the meter stream itself, not from a separate ground-truth file)
  - plain usage summaries over a date range

Everything here is deliberately dependency-light (pandas only) so it's easy
to read, but the structure (learn a profile -> compare new data to it ->
surface deviations) is the same pattern used in real NILM / anomaly-detection
systems, just simplified for a portfolio project.
"""
from __future__ import annotations
import os
from functools import lru_cache
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
READINGS_PATH = os.path.join(DATA_DIR, "meter_readings.csv")

# kWh in a single 15-min slot above this is treated as "high power" -
# roughly the floor for a level-2 EV charger (3.7kW * 0.25h ≈ 0.9 kWh/slot)
EV_POWER_THRESHOLD_KWH = 0.6
MIN_EV_SESSION_SLOTS = 4  # at least 1 hour of sustained high draw
RATE_PER_KWH = 0.16


@lru_cache(maxsize=1)
def _load() -> pd.DataFrame:
    df = pd.read_csv(READINGS_PATH, parse_dates=["timestamp"])
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    return df


def list_users() -> list[str]:
    return sorted(_load()["user_id"].unique().tolist())


def _user_df(user_id: str) -> pd.DataFrame:
    df = _load()
    sub = df[df["user_id"] == user_id]
    if sub.empty:
        raise ValueError(f"No data for user_id={user_id!r}. Known users: {list_users()}")
    return sub


def learn_baseline_profile(user_id: str) -> dict:
    """'Learns' a per-user profile: average kWh per hour-of-day, plus
    overall daily average and std dev used later for anomaly detection."""
    sub = _user_df(user_id)
    hourly = sub.groupby("hour")["kwh"].mean().round(4).to_dict()
    daily_totals = sub.groupby("date")["kwh"].sum()
    return {
        "user_id": user_id,
        "avg_hourly_kwh_profile": {int(k): float(v) for k, v in hourly.items()},
        "avg_daily_kwh": float(round(daily_totals.mean(), 2)),
        "std_daily_kwh": float(round(daily_totals.std(), 2)),
        "peak_hour": int(max(hourly, key=hourly.get)),
        "days_observed": len(daily_totals),
    }


def get_usage_summary(user_id: str, start_date: str | None = None, end_date: str | None = None) -> dict:
    """Total / average / peak usage over an optional date range (YYYY-MM-DD)."""
    sub = _user_df(user_id)
    if start_date:
        sub = sub[sub["date"] >= pd.to_datetime(start_date).date()]
    if end_date:
        sub = sub[sub["date"] <= pd.to_datetime(end_date).date()]
    if sub.empty:
        return {"user_id": user_id, "message": "No readings in that date range."}

    daily = sub.groupby("date")["kwh"].sum()
    return {
        "user_id": user_id,
        "start_date": str(sub["date"].min()),
        "end_date": str(sub["date"].max()),
        "total_kwh": float(round(sub["kwh"].sum(), 2)),
        "avg_daily_kwh": float(round(daily.mean(), 2)),
        "estimated_cost_usd": float(round(sub["kwh"].sum() * RATE_PER_KWH, 2)),
        "peak_day": str(daily.idxmax()),
        "peak_day_kwh": float(round(daily.max(), 2)),
    }


def detect_anomalies(user_id: str, z_threshold: float = 2.0) -> dict:
    """Flags days whose total usage deviates from the learned baseline by
    more than z_threshold standard deviations."""
    profile = learn_baseline_profile(user_id)
    sub = _user_df(user_id)
    daily = sub.groupby("date")["kwh"].sum()
    mean, std = profile["avg_daily_kwh"], profile["std_daily_kwh"]
    if not std:
        return {"user_id": user_id, "anomalies": []}

    anomalies = []
    for day, total in daily.items():
        z = (total - mean) / std
        if abs(z) >= z_threshold:
            anomalies.append({
                "date": str(day),
                "total_kwh": float(round(total, 2)),
                "z_score": float(round(z, 2)),
                "direction": "spike" if z > 0 else "unusually low",
            })
    return {"user_id": user_id, "baseline_avg_daily_kwh": mean, "anomalies": anomalies}


def detect_ev_charging_events(user_id: str, start_date: str | None = None, end_date: str | None = None) -> dict:
    """Infers EV charging sessions directly from the meter stream: runs of
    consecutive 15-min slots with unusually high draw, long enough to be a
    charging session rather than noise (a kettle, an oven, etc.)."""
    sub = _user_df(user_id).sort_values("timestamp").reset_index(drop=True)
    if start_date:
        sub = sub[sub["date"] >= pd.to_datetime(start_date).date()]
    if end_date:
        sub = sub[sub["date"] <= pd.to_datetime(end_date).date()]

    high = sub["kwh"] >= EV_POWER_THRESHOLD_KWH
    sessions = []
    run_start = None
    run_kwh = 0.0
    prev_ts = None

    for is_high, row in zip(high, sub.itertuples()):
        if is_high:
            if run_start is None:
                run_start = row.timestamp
                run_kwh = 0.0
            run_kwh += row.kwh
            prev_ts = row.timestamp
        else:
            if run_start is not None:
                slots = int((prev_ts - run_start).total_seconds() // 900) + 1
                if slots >= MIN_EV_SESSION_SLOTS:
                    sessions.append({
                        "start": run_start.isoformat(),
                        "end": (prev_ts + pd.Timedelta(minutes=15)).isoformat(),
                        "duration_hours": float(round(slots * 0.25, 2)),
                        "energy_kwh": float(round(run_kwh, 2)),
                        "estimated_cost_usd": float(round(run_kwh * RATE_PER_KWH, 2)),
                    })
                run_start = None

    if run_start is not None and prev_ts is not None:
        slots = int((prev_ts - run_start).total_seconds() // 900) + 1
        if slots >= MIN_EV_SESSION_SLOTS:
            sessions.append({
                "start": run_start.isoformat(),
                "end": (prev_ts + pd.Timedelta(minutes=15)).isoformat(),
                "duration_hours": float(round(slots * 0.25, 2)),
                "energy_kwh": float(round(run_kwh, 2)),
                "estimated_cost_usd": float(round(run_kwh * RATE_PER_KWH, 2)),
            })

    total_kwh = sum(s["energy_kwh"] for s in sessions)
    return {
        "user_id": user_id,
        "num_sessions": len(sessions),
        "total_ev_kwh": float(round(total_kwh, 2)),
        "total_ev_cost_usd": float(round(total_kwh * RATE_PER_KWH, 2)),
        "sessions": sessions[:20],  # cap payload size
    }


def compare_periods(user_id: str, period1: tuple[str, str], period2: tuple[str, str]) -> dict:
    """Compares total usage between two date ranges, e.g. this month vs last month."""
    s1 = get_usage_summary(user_id, *period1)
    s2 = get_usage_summary(user_id, *period2)
    if "total_kwh" not in s1 or "total_kwh" not in s2:
        return {"user_id": user_id, "message": "Not enough data in one of the periods."}
    delta = s1["total_kwh"] - s2["total_kwh"]
    pct = (delta / s2["total_kwh"] * 100) if s2["total_kwh"] else 0
    return {
        "user_id": user_id,
        "period1": s1,
        "period2": s2,
        "delta_kwh": float(round(delta, 2)),
        "pct_change": float(round(pct, 1)),
    }
