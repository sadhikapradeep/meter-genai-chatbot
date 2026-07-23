"""
Generates two synthetic datasets used by the rest of the app:

1. meter_readings.csv  - 15-minute interval kWh readings per household
2. ev_events.csv        - derived EV charging sessions (start/end/kWh/cost)

Run:  python data/generate_data.py
"""
import csv
import random
from datetime import datetime, timedelta

random.seed(42)

OUT_DIR = "data"
NUM_HOUSEHOLDS = 5
NUM_DAYS = 60
INTERVAL_MIN = 15
RATE_PER_KWH = 0.16  # $/kWh, used for cost estimates

HOUSEHOLDS = [f"user_{i+1}" for i in range(NUM_HOUSEHOLDS)]
# not every household owns an EV
EV_OWNERS = {"user_1", "user_2", "user_4"}

START = datetime(2026, 5, 1, 0, 0)


def base_load(hour: float) -> float:
    """Typical household baseline curve (kWh per 15-min slot)."""
    # low overnight, morning bump, evening peak
    morning = 0.35 * max(0, 1 - abs(hour - 7.5) / 2.5)
    evening = 0.55 * max(0, 1 - abs(hour - 19.5) / 3.0)
    overnight = 0.08
    return overnight + morning + evening


def maybe_ev_session(day_index: int, user: str):
    """Randomly decide if this household charges its EV today, and return
    (start_hour, duration_hours, charge_rate_kw) or None."""
    if user not in EV_OWNERS:
        return None
    # ~65% of days they charge, usually overnight, occasionally daytime
    if random.random() > 0.65:
        return None
    if random.random() < 0.8:
        start_hour = random.uniform(21, 23.5)  # overnight charging
    else:
        start_hour = random.uniform(9, 16)  # daytime top-up
    duration = random.uniform(2.5, 7.0)
    charge_rate_kw = random.choice([3.7, 7.0, 7.4, 11.0])
    return start_hour, duration, charge_rate_kw


def generate():
    readings = []  # (user, timestamp, kwh)
    ev_truth = []  # ground-truth sessions for reference (not required by app)

    for user in HOUSEHOLDS:
        ev_today = {}
        for d in range(NUM_DAYS):
            session = maybe_ev_session(d, user)
            if session:
                ev_today[d] = session

        for slot in range(NUM_DAYS * 24 * 60 // INTERVAL_MIN):
            ts = START + timedelta(minutes=slot * INTERVAL_MIN)
            day_index = (ts - START).days
            hour = ts.hour + ts.minute / 60.0

            usage = base_load(hour) * random.uniform(0.85, 1.15)

            session = ev_today.get(day_index)
            if session:
                s_hour, duration, rate_kw = session
                # handle sessions crossing midnight by checking window in hours-of-day terms
                in_window = s_hour <= hour < min(s_hour + duration, 24)
                if in_window:
                    usage += rate_kw * (INTERVAL_MIN / 60.0) * random.uniform(0.95, 1.05)
                # spillover past midnight
                elif s_hour + duration > 24 and hour < (s_hour + duration - 24):
                    usage += rate_kw * (INTERVAL_MIN / 60.0) * random.uniform(0.95, 1.05)

            usage = round(max(usage, 0.01), 4)
            readings.append((user, ts.isoformat(), usage))

    with open(f"{OUT_DIR}/meter_readings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "timestamp", "kwh"])
        w.writerows(readings)

    print(f"Wrote {len(readings)} meter readings for {NUM_HOUSEHOLDS} households "
          f"over {NUM_DAYS} days to {OUT_DIR}/meter_readings.csv")


if __name__ == "__main__":
    generate()
