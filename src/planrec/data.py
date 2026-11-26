"""Nine months of monthly usage for 8,000 subscribers, and the plan each one is on today.

Usage comes from a few customer types with their own habits, a personal level, seasonality (more data and
travel in summer) and noise. Today's plan reflects how plans get sold: stores push Unlimited, and people
rarely downgrade, so many are on more plan than they use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from planrec.plans import CATALOG, monthly_bill

MONTHS = pd.period_range("2024-01", periods=9, freq="M")
TYPES = {  # median data GB, hotspot GB, monthly chance of a trip abroad, share of subscribers
    "light": (2.5, 0.0, 0.02, 0.30),
    "moderate": (9, 1.0, 0.04, 0.30),
    "heavy": (35, 6, 0.05, 0.22),
    "remote_worker": (60, 30, 0.04, 0.10),
    "traveller": (12, 2, 0.35, 0.08),
}


def make_usage(n: int = 8000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    kinds = rng.choice(list(TYPES), size=n, p=[t[3] for t in TYPES.values()])
    rows, subs = [], []
    for s, kind in enumerate(kinds):
        med_gb, med_hs, trip_p, _ = TYPES[kind]
        level = rng.lognormal(0, 0.35)  # this person relative to their type
        trend = rng.normal(0, 0.03)     # slowly using more or less
        for m, month in enumerate(MONTHS):
            season = 1.15 if month.month in (6, 7, 8) else 1.0
            gb = med_gb * level * season * np.exp(trend * m) * rng.lognormal(0, 0.25)
            hs = med_hs * level * rng.lognormal(0, 0.5) if med_hs else 0.0
            trip = rng.random() < trip_p * (2 if month.month in (6, 7, 8) else 1)
            rows.append((s, str(month), round(gb, 2), round(hs, 2), int(rng.integers(3, 15)) if trip else 0))
        subs.append((s, kind))
    usage = pd.DataFrame(rows, columns=["sub_id", "month", "data_gb", "hotspot_gb", "intl_days"])
    subs = pd.DataFrame(subs, columns=["sub_id", "kind"])
    subs["current_plan"] = sold_plan(usage, rng)
    return usage, subs


def sold_plan(usage: pd.DataFrame, rng) -> list[str]:
    """What people ended up on: the plan for their busiest early month, nudged up a tier by the store."""
    early = usage[usage.month <= str(MONTHS[2])].groupby("sub_id").agg(
        data_gb=("data_gb", "max"), hotspot_gb=("hotspot_gb", "max"), intl_days=("intl_days", "max"))
    names = [p.name for p in CATALOG]
    out = []
    for r in early.itertuples():
        fit = next((i for i, p in enumerate(CATALOG)
                    if not monthly_bill(p, r.data_gb, r.hotspot_gb, 0)[1]), len(CATALOG) - 1)
        if rng.random() < 0.45:  # upsold one tier
            fit = min(fit + 1, len(CATALOG) - 1)
        out.append(names[fit])
    return out
