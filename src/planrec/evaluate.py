from __future__ import annotations

import pandas as pd

from planrec.plans import BY_NAME
from planrec.recommend import bills, cheapest_on


def outcome(choice: pd.Series, future: pd.DataFrame, current: pd.Series) -> dict:
    """Bills on the plan each subscriber would be moved to, over the months that actually followed."""
    tot, bad, saved, worse = 0.0, 0, 0, 0
    for sub, u in future.groupby("sub_id"):
        c, b = bills(BY_NAME[choice[sub]], u)
        c0, _ = bills(BY_NAME[current[sub]], u)
        tot += c
        bad += b
        saved += c < c0 - 0.01
        worse += c > c0 + 0.01
    n = future.sub_id.nunique()
    months = future.month.nunique()
    return {"avg_monthly_bill": round(tot / n / months, 2), "bad_month_rate_%": round(100 * bad / n / months, 1),
            "pay_less_%": round(100 * saved / n, 1), "pay_more_%": round(100 * worse / n, 1),
            "changed_plan_%": round(100 * (choice.reindex(current.index) != current).mean(), 1)}


def hindsight(future: pd.DataFrame, penalty: float = 15.0) -> pd.Series:
    """The plan that would have been best for the months that actually happened (not knowable in advance)."""
    return cheapest_on(future, penalty)
