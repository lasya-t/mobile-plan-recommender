import pandas as pd
import pytest

from planrec.data import make_usage
from planrec.evaluate import outcome
from planrec.plans import BY_NAME, monthly_bill
from planrec.recommend import cheapest_on, copy_the_crowd, forecast_then_optimise


def test_bill_overage_is_per_started_gb():
    cost, bad = monthly_bill(BY_NAME["Basic 5GB"], 6.2, 0, 0)
    assert cost == 35 + 2 * 10 and bad


def test_bill_hotspot_cap_and_travel():
    assert monthly_bill(BY_NAME["Unlimited"], 80, 20, 0) == (65, True)
    assert monthly_bill(BY_NAME["Unlimited"], 80, 10, 3) == (95, False)
    assert monthly_bill(BY_NAME["Unlimited Premium"], 80, 40, 3) == (85, False)


def test_cheapest_picks_the_lowest_total():
    u = pd.DataFrame({"sub_id": [1, 1], "month": ["a", "b"], "data_gb": [4.0, 4.5], "hotspot_gb": [0, 0],
                      "intl_days": [0, 0]})
    assert cheapest_on(u)[1] == "Basic 5GB"
    u.loc[1, "data_gb"] = 9.0  # one 9 GB month: 35 + 35 + 40 = 110 on Basic vs 100 on Plus
    assert cheapest_on(u)[1] == "Plus 15GB"


@pytest.fixture(scope="module")
def world():
    usage, subs = make_usage(1500, seed=3)
    hist, fut = usage[usage.month <= "2024-06"], usage[usage.month > "2024-06"]
    return hist, fut, subs, subs.set_index("sub_id").current_plan


def test_cheapest_on_history_saves_money_but_raises_bad_months(world):
    hist, fut, subs, cur = world
    keep, cheap = outcome(cur, fut, cur), outcome(cheapest_on(hist), fut, cur)
    assert cheap["avg_monthly_bill"] < keep["avg_monthly_bill"]
    assert cheap["bad_month_rate_%"] > keep["bad_month_rate_%"]


def test_forecasting_cuts_bad_months_versus_history(world):
    hist, fut, subs, cur = world
    hz = sorted(fut.month.unique())
    f = outcome(forecast_then_optimise(hist, hz, 0.8, 40), fut, cur)
    h = outcome(cheapest_on(hist, 40), fut, cur)
    assert f["bad_month_rate_%"] < h["bad_month_rate_%"]


def test_copying_the_crowd_barely_changes_bills(world):
    hist, fut, subs, cur = world
    keep, crowd = outcome(cur, fut, cur), outcome(copy_the_crowd(hist, subs), fut, cur)
    assert abs(crowd["avg_monthly_bill"] - keep["avg_monthly_bill"]) < 3
