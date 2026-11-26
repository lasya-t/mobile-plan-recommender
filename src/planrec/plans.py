"""The plan catalogue and the bill a subscriber would get on each plan for one month of usage."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Plan:
    name: str
    price: float
    data_gb: float | None          # None = unlimited
    overage_per_gb: float          # charged per started GB above the allowance
    hotspot_gb: float              # hotspot included; above it, hotspot is cut off (counted as a bad month)
    intl_included: bool            # international days included
    intl_day_pass: float = 10.0    # otherwise each day abroad costs this


CATALOG = [
    Plan("Basic 5GB", 35, 5, 10, 0, False),
    Plan("Plus 15GB", 50, 15, 10, 5, False),
    Plan("Unlimited", 65, None, 0, 15, False),
    Plan("Unlimited Premium", 85, None, 0, 50, True),
]
BY_NAME = {p.name: p for p in CATALOG}


def monthly_bill(plan: Plan, data_gb: float, hotspot_gb: float, intl_days: int) -> tuple[float, bool]:
    """Returns (cost, bad_month). A bad month is an overage charge or hitting the hotspot cap."""
    cost = plan.price
    bad = False
    if plan.data_gb is not None and data_gb > plan.data_gb:
        import math
        cost += math.ceil(data_gb - plan.data_gb) * plan.overage_per_gb
        bad = True
    if hotspot_gb > plan.hotspot_gb:
        bad = True
    if not plan.intl_included:
        cost += intl_days * plan.intl_day_pass
    return cost, bad
