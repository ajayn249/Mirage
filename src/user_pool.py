"""
Mirage User Pool Manager
Generates and caches a pool of synthetic user profiles for an industry.
Users are seeded deterministically so the same pool can be reused across runs.
"""

import random
import hashlib
from typing import List, Optional
from faker import Faker

from .models import UserProfile, GenerationConfig


# Per-segment company sizes (for B2B segments)
COMPANY_SIZE_MAP = {
    "enterprise":  ["500-2000", "2000-10000", "10000+"],
    "smb":         ["10-50", "50-200", "200-500"],
    "startup":     ["1-10", "10-50"],
    "agency":      ["10-50", "50-200"],
}

# Timezone distribution (US-weighted)
TIMEZONES = [
    ("America/New_York",    0.35),
    ("America/Chicago",     0.15),
    ("America/Denver",      0.08),
    ("America/Los_Angeles", 0.25),
    ("Europe/London",       0.07),
    ("Europe/Berlin",       0.05),
    ("Asia/Tokyo",          0.03),
    ("Asia/Kolkata",        0.02),
]


def _weighted_choice(rng: random.Random, population: list, weights: list):
    return rng.choices(population, weights=weights, k=1)[0]


def _pick_timezone(rng: random.Random) -> str:
    tzs, wts = zip(*TIMEZONES)
    return _weighted_choice(rng, list(tzs), list(wts))


def _company_for_segment(rng: random.Random, segment: str) -> Optional[str]:
    """Return a plausible company name for B2B segments."""
    sizes = COMPANY_SIZE_MAP.get(segment)
    if not sizes:
        return None
    return rng.choice(sizes)


def generate_user_pool(
    config: GenerationConfig,
    pool_size: int = 500,
    seed: int = 42,
) -> List[UserProfile]:
    """
    Generate a stable pool of synthetic user profiles.

    The pool is seeded so it's reproducible; users maintain consistent
    communication styles and segments across runs.
    """
    fake = Faker()
    fake.seed_instance(seed)
    rng = random.Random(seed)

    # Build weighted pool entry list from config
    pool_entries = []
    for pool_def in config.user_pools:
        pool_entries.append({
            "segment": pool_def["id"],
            "roles": pool_def["roles"],
            "communication_style": pool_def["communication_style"],
            "tenure_range": pool_def.get("tenure_range", [1, 36]),
            "weight": pool_def.get("weight", 1.0),
        })

    weights = [e["weight"] for e in pool_entries]

    users: List[UserProfile] = []
    for i in range(pool_size):
        entry = _weighted_choice(rng, pool_entries, weights)

        name = fake.name()
        email_name = name.lower().replace(" ", ".") + str(rng.randint(1, 999))
        domain = fake.domain_name()
        email = f"{email_name}@{domain}"

        tenure = rng.randint(entry["tenure_range"][0], entry["tenure_range"][1])
        role = rng.choice(entry["roles"])
        segment = entry["segment"]

        # company_size only for B2B segments
        company_size = _company_for_segment(rng, segment)
        company_name = fake.company() if company_size else None

        # Deterministic persona seed for consistent LLM persona
        persona_seed = int(hashlib.md5(f"{seed}:{i}:{email}".encode()).hexdigest(), 16) % 10_000

        users.append(UserProfile(
            id=f"user_{seed}_{i:04d}",
            name=name,
            email=email,
            segment=segment,
            role=role,
            tenure_months=tenure,
            communication_style=entry["communication_style"],
            company_size=company_size,
            company_name=company_name,
            timezone=_pick_timezone(rng),
            persona_seed=persona_seed,
        ))

    return users


def sample_user(
    pool: List[UserProfile],
    rng: random.Random,
    segment_filter: Optional[str] = None,
) -> UserProfile:
    """
    Sample a user from the pool, optionally filtered by segment.
    """
    if segment_filter:
        candidates = [u for u in pool if u.segment == segment_filter]
        if not candidates:
            candidates = pool
    else:
        candidates = pool
    return rng.choice(candidates)
