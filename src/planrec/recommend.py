"""Ways to pick a plan for each subscriber, using only the history months."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier

from planrec.plans import CATALOG, monthly_bill


def features(hist: pd.DataFrame) -> pd.DataFrame:
    g = hist.groupby("sub_id")
    return pd.DataFrame({
        "gb_mean": g.data_gb.mean(), "gb_max": g.data_gb.max(), "gb_last": g.data_gb.last(),
        "gb_trend": g.data_gb.apply(lambda s: np.polyfit(np.arange(len(s)), s.to_numpy(), 1)[0]),
        "hs_mean": g.hotspot_gb.mean(), "hs_max": g.hotspot_gb.max(),
        "intl_days": g.intl_days.sum(), "trips": g.intl_days.apply(lambda s: (s > 0).sum()),
    })


def bills(plan, usage: pd.DataFrame) -> tuple[float, int]:
    out = [monthly_bill(plan, r.data_gb, r.hotspot_gb, r.intl_days) for r in usage.itertuples()]
    return sum(c for c, _ in out), sum(b for _, b in out)


def cheapest_on(usage: pd.DataFrame, bad_month_penalty: float = 0.0) -> pd.Series:
    """For each subscriber, the plan with the lowest total of bills (+ a penalty per bad month) on `usage`."""
    best = {}
    for sub, u in usage.groupby("sub_id"):
        scored = []
        for p in CATALOG:
            cost, bad = bills(p, u)
            scored.append((cost + bad_month_penalty * bad, p.price, p.name))
        best[sub] = min(scored)[2]
    return pd.Series(best)


def copy_the_crowd(hist: pd.DataFrame, subs: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Learn which plan people with this usage are on today (out-of-fold, so nobody predicts themselves)."""
    from sklearn.model_selection import cross_val_predict
    X = features(hist).loc[subs.sub_id]
    clf = RandomForestClassifier(300, min_samples_leaf=5, random_state=seed, n_jobs=-1)
    pred = cross_val_predict(clf, X, subs.current_plan.to_numpy(), cv=5)
    return pd.Series(pred, index=subs.sub_id.to_numpy())


def forecast_then_optimise(hist: pd.DataFrame, horizon_months: list[str], quantile: float = 0.8,
                           bad_month_penalty: float = 15.0, seed: int = 0) -> pd.Series:
    """Forecast each subscriber's next months from their own history, then pick the cheapest plan for that.

    The data and hotspot models are trained on earlier months -> the following month, and use a high
    quantile so an unusually busy month doesn't turn into an overage charge.
    """
    months = sorted(hist.month.unique())
    train_rows = []
    for cut in range(3, len(months)):
        past = hist[hist.month < months[cut]]
        f = features(past)
        nxt = hist[hist.month == months[cut]].set_index("sub_id")
        f["month_num"] = int(months[cut][-2:])
        f["y_gb"], f["y_hs"] = nxt.data_gb, nxt.hotspot_gb
        train_rows.append(f)
    train = pd.concat(train_rows)
    Xcols = [c for c in train.columns if not c.startswith("y_")]
    models = {t: GradientBoostingRegressor(loss="quantile", alpha=quantile, n_estimators=200, max_depth=3,
                                           random_state=seed).fit(train[Xcols], train[t]) for t in ("y_gb", "y_hs")}
    f = features(hist)
    rows = []
    for m in horizon_months:
        g = f.copy()
        g["month_num"] = int(m[-2:])
        pred = pd.DataFrame({"sub_id": g.index, "month": m, "data_gb": models["y_gb"].predict(g[Xcols]),
                             "hotspot_gb": models["y_hs"].predict(g[Xcols])})
        # travel: assume the same number of trip days as the history average per month
        pred["intl_days"] = (f.intl_days / len(months)).round().to_numpy()
        rows.append(pred)
    return cheapest_on(pd.concat(rows), bad_month_penalty)
