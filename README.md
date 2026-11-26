# mobile-plan-recommender

Recommends the right mobile plan for each subscriber from their usage, and grades every approach on what
actually happened **in the following three months**: what they'd pay, and how often they'd have a bad month
(an overage charge or hitting the hotspot cap).

## Setup

**Plans**

| Plan | Price | Data | Overage | Hotspot | International |
|---|---|---|---|---|---|
| Basic 5GB | $35 | 5 GB | $10 per started GB | none | $10/day |
| Plus 15GB | $50 | 15 GB | $10 per started GB | 5 GB | $10/day |
| Unlimited | $65 | unlimited | – | 15 GB | $10/day |
| Unlimited Premium | $85 | unlimited | – | 50 GB | included |

**Subscribers.** 8,000 subscribers with nine months of synthetic usage. There are five types (light,
moderate, heavy, remote worker, traveller), each with personal level, trend, summer seasonality and noise.
Today's plan reflects how plans are sold: people sign up for their busiest early month, and 45% get upsold
a tier.

**Evaluation.** Recommenders see January–June. They're judged on the bills from July–September, which are
summer months with more data use and more travel.

## Results (`PYTHONPATH=src python -m planrec`)

| Approach | Avg bill / month | Bad months | Pay less | Pay more | Plans changed |
|---|---|---|---|---|---|
| keep the current plan | $68.53 | 5.2% | – | – | 0% |
| copy the crowd (classifier trained on today's plans) | $67.47 | 4.6% | 24.3% | 16.8% | 41.3% |
| cheapest plan on history | $61.01 | **19.6%** | 50.4% | 8.3% | 59.2% |
| cheapest on history, $15 penalty per bad month | $61.04 | 14.6% | 48.2% | 6.6% | 55.1% |
| forecast (p80), then cheapest, $15 penalty | $61.61 | 11.1% | 45.1% | 8.5% | 54.0% |
| forecast (p80), then cheapest, $40 penalty | $66.02 | 6.3% | 29.1% | 20.6% | 50.0% |
| *hindsight: best plan for what actually happened* | *$57.79* | *11.9%* | *56.6%* | *0.7%* | *57.6%* |

- **Learning from past choices learns the sales bias.** A classifier trained on which plan people are on
  changes 41% of plans, but leaves bills almost unchanged ($67.47 vs $68.53), because it reproduces the
  upselling it learned from. The target is the problem: it should be *what fits*, not *what was sold*.
- **The cheapest plan on past usage backfires.** It saves $7.50 a month, but bad months nearly quadruple
  (5.2% → 19.6%). History ends in June, so it doesn't see the summer rise in data and travel. Whether an
  overage charge counts as "saving money" depends on whether that customer then churns.
- **Forecast first, then optimise.** Gradient-boosted quantile models predict each subscriber's next months
  at the 80th percentile, and the cheapest plan is picked for that. At the same $15 penalty, bad months drop
  from 14.6% to 11.1% for about the same bill.
- **The penalty for a bad month is the business decision.** At $40 the recommender keeps bad months near
  today's level (6.3%) and still lowers the average bill. It moves 20.6% of subscribers to a plan that costs
  them more, buying headroom for heavy and travelling users. At $15 it saves much more but doubles bad months.

The frontier (forecast quantile × penalty) is printed at the end of the report. Two things to note: going
from p80 to p90 doesn't help further at a $40 penalty, and penalties above $40 change nothing here.

**Revenue.** Every approach that saves subscribers money is a revenue cut for the carrier: $68.53 → $61.61
is about −10%. In practice the case is made on lower churn and support costs, which this repo doesn't model.

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m planrec     # a few minutes (it fits the forecast models 10 times)
pytest -q
```
