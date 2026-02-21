"""
Mirage Temporal Generator
Generates realistic timestamps with business-hour weighting,
weekday peaks, timezone awareness, and user-churn temporal patterns.
"""

import random
from datetime import datetime, timedelta, timezone
from typing import Optional
import pytz


# Hour-of-day weights (0-23), US Eastern baseline
# Peak: 9am-12pm and 2pm-5pm business hours, plus evening 7-10pm
_HOUR_WEIGHTS = [
    0.5,  # 0  midnight
    0.3,  # 1
    0.2,  # 2
    0.2,  # 3
    0.3,  # 4
    0.5,  # 5
    1.0,  # 6
    2.0,  # 7  morning commute
    3.5,  # 8
    5.0,  # 9  business hours start
    6.0,  # 10
    6.5,  # 11
    5.5,  # 12 lunch
    4.5,  # 13
    5.5,  # 14
    6.0,  # 15
    6.0,  # 16
    5.0,  # 17 evening starts
    4.0,  # 18
    5.0,  # 19
    5.5,  # 20
    5.0,  # 21
    3.5,  # 22
    1.5,  # 23
]

# Day-of-week weights (0=Monday … 6=Sunday)
_DOW_WEIGHTS = [
    5.0,  # Monday
    6.0,  # Tuesday
    6.0,  # Wednesday
    5.5,  # Thursday
    5.0,  # Friday
    3.0,  # Saturday
    2.5,  # Sunday
]


def _weighted_time(rng: random.Random, start: datetime, end: datetime) -> datetime:
    """
    Sample a datetime between start and end with business-hour and weekday weighting.
    Uses rejection sampling capped at 500 attempts, then falls back to uniform.
    """
    span = (end - start).total_seconds()
    max_weight = max(_HOUR_WEIGHTS) * max(_DOW_WEIGHTS)

    for _ in range(500):
        offset = rng.uniform(0, span)
        candidate = start + timedelta(seconds=offset)
        hour = candidate.hour
        dow = candidate.weekday()
        weight = _HOUR_WEIGHTS[hour] * _DOW_WEIGHTS[dow]
        if rng.uniform(0, max_weight) < weight:
            return candidate

    # Fallback: uniform
    offset = rng.uniform(0, span)
    return start + timedelta(seconds=offset)


def generate_timestamp(
    rng: random.Random,
    window_days: int = 90,
    end_date: Optional[datetime] = None,
    timezone_str: str = "America/New_York",
    scenario: Optional[str] = None,
    user_tenure_months: int = 12,
) -> str:
    """
    Generate a realistic ISO-8601 timestamp for a feedback record.

    Temporal patterns applied:
    - Business-hour and weekday weighting
    - support_crisis clusters near a 2-week window (simulating incidents)
    - churning_smb feedback skews toward end of window (last-ditch)
    - happy_trial feedback skews toward first 30 days

    Returns ISO-8601 string with UTC offset.
    """
    if end_date is None:
        end_date = datetime.now(tz=pytz.UTC)

    start_date = end_date - timedelta(days=window_days)

    # Scenario-specific temporal biases
    if scenario == "support_crisis":
        # Cluster within a random 2-week incident window
        incident_start = start_date + timedelta(
            days=rng.randint(0, window_days - 14)
        )
        incident_end = incident_start + timedelta(days=14)
        ts = _weighted_time(rng, incident_start, incident_end)

    elif scenario == "churning_smb":
        # Skew toward last 20% of window (user is about to leave)
        late_start = start_date + timedelta(days=int(window_days * 0.8))
        ts = _weighted_time(rng, late_start, end_date)

    elif scenario == "happy_trial":
        # Skew toward first 30 days
        trial_end = min(start_date + timedelta(days=30), end_date)
        ts = _weighted_time(rng, start_date, trial_end)

    else:
        ts = _weighted_time(rng, start_date, end_date)

    # Convert to user's timezone and return as ISO string
    try:
        tz = pytz.timezone(timezone_str)
        ts_local = ts.astimezone(tz)
    except Exception:
        ts_local = ts

    return ts_local.isoformat()


def distribute_timestamps(
    count: int,
    rng: random.Random,
    window_days: int = 90,
    end_date: Optional[datetime] = None,
    scenario: Optional[str] = None,
    timezone_str: str = "America/New_York",
    user_tenure_months: int = 12,
) -> list[str]:
    """Generate `count` distributed timestamps for a batch of records."""
    return [
        generate_timestamp(
            rng=rng,
            window_days=window_days,
            end_date=end_date,
            timezone_str=timezone_str,
            scenario=scenario,
            user_tenure_months=user_tenure_months,
        )
        for _ in range(count)
    ]
