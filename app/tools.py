"""
LangChain tools that expose the analytics/learning layer to the agent.
Each tool takes simple string/number args (LLM-friendly) and returns JSON,
which the agent reads and turns into a natural-language answer.
"""
import json
from langchain_core.tools import tool
from . import analytics


def _dump(obj) -> str:
    return json.dumps(obj, default=str)


@tool
def list_users() -> str:
    """List all household/user IDs available in the system."""
    return _dump(analytics.list_users())


@tool
def get_usage_summary(user_id: str, start_date: str = "", end_date: str = "") -> str:
    """Get total, average daily, peak day, and estimated cost of electricity
    usage for a user over an optional date range. Dates are YYYY-MM-DD.
    Leave start_date/end_date empty to summarize all available history."""
    return _dump(analytics.get_usage_summary(user_id, start_date or None, end_date or None))


@tool
def learn_baseline_profile(user_id: str) -> str:
    """Get the learned baseline usage profile for a user: average kWh by
    hour of day, average/std daily kWh, and their peak usage hour. This
    reflects the household's normal, learned behavior pattern."""
    return _dump(analytics.learn_baseline_profile(user_id))


@tool
def detect_anomalies(user_id: str, z_threshold: float = 2.0) -> str:
    """Find days where a user's usage deviated significantly (by
    z_threshold standard deviations, default 2.0) from their learned
    baseline - useful for explaining unusually high or low bills."""
    return _dump(analytics.detect_anomalies(user_id, z_threshold))


@tool
def detect_ev_charging_events(user_id: str, start_date: str = "", end_date: str = "") -> str:
    """Detect EV charging sessions for a user by finding sustained
    high-power blocks in their meter data (inferred directly from the
    smart-meter stream, not from separate EV data). Returns session count,
    total EV energy/cost, and a list of individual sessions with start,
    end, duration, energy, and estimated cost."""
    return _dump(analytics.detect_ev_charging_events(user_id, start_date or None, end_date or None))


@tool
def compare_periods(user_id: str, period1_start: str, period1_end: str,
                     period2_start: str, period2_end: str) -> str:
    """Compare a user's total usage between two date ranges (e.g. this
    month vs last month) and return the kWh delta and percent change."""
    return _dump(analytics.compare_periods(
        user_id, (period1_start, period1_end), (period2_start, period2_end)
    ))


ALL_TOOLS = [
    list_users,
    get_usage_summary,
    learn_baseline_profile,
    detect_anomalies,
    detect_ev_charging_events,
    compare_periods,
]
