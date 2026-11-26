"""python -m planrec"""
import warnings

import pandas as pd

from planrec.data import make_usage
from planrec.evaluate import hindsight, outcome
from planrec.recommend import cheapest_on, copy_the_crowd, forecast_then_optimise

warnings.filterwarnings("ignore")


def main() -> None:
    usage, subs = make_usage()
    hist, future = usage[usage.month <= "2024-06"], usage[usage.month > "2024-06"]
    horizon = sorted(future.month.unique())
    current = subs.set_index("sub_id").current_plan
    print(f"subscribers={len(subs)}  history Jan-Jun 2024, judged on Jul-Sep 2024 (summer: more data, more travel)")
    print("today's plans:", current.value_counts().to_dict())
    cands = {
        "keep current plan": current,
        "copy the crowd (classifier on today's plans)": copy_the_crowd(hist, subs),
        "cheapest on history": cheapest_on(hist),
        "cheapest on history, $15 per bad month": cheapest_on(hist, 15),
        "forecast p80, $15 per bad month": forecast_then_optimise(hist, horizon, 0.8, 15),
        "forecast p80, $40 per bad month": forecast_then_optimise(hist, horizon, 0.8, 40),
        "hindsight: best plan for what happened": hindsight(future),
    }
    rows = [{"approach": k, **outcome(v, future, current)} for k, v in cands.items()]
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print("\n== frontier: forecast quantile x penalty per bad month")
    for q in (0.5, 0.8, 0.9):
        for pen in (0, 15, 40):
            r = outcome(forecast_then_optimise(hist, horizon, q, pen), future, current)
            print(f"  q={q} penalty=${pen:<3d} bill {r['avg_monthly_bill']:6.2f}  bad months {r['bad_month_rate_%']:4.1f}%  "
                  f"pay more {r['pay_more_%']:4.1f}%")


if __name__ == "__main__":
    main()
