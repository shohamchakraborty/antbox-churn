# Customers worth saving

Which customers of an online retailer are about to leave, and which of them are worth paying to keep?
Built on UCI Online Retail II (about 1M rows, Dec 2009 to Dec 2011) for the AntBox Data Scientist
Intern assignment, with help from an AI assistant.

**Live app:** https://antbox-churn-shp.streamlit.app

## Recommendation for the business owner

Use policy C, which ranks customers by expected value, and stop choosing people by how long they have
been quiet. On the latest unseen quarter, contacting 260 customers for £3,900 would have made about
£3,500 net profit, while the other two policies lost most or all of their budget. The biggest risk is
the 25% save rate, which is assumed and not measured: with this same list, profit falls to zero at
about 13%, so run a small trial with a control group first.

## Run it

```
pip install -r requirements.txt     # Python 3.13
python -m src.run                   # download, clean, backtest, model, policies
python -m pytest                    # includes the leakage proof
streamlit run app/streamlit_app.py
```

`src/config.py` holds every threshold. Two full runs give byte-identical outputs.

## A. Cleaning

| Step | Rows | Revenue (£) |
|---|---:|---:|
| Raw | 1,067,371 | 19,287,250.57 |
| Same invoices exported in both sheets (1-9 Dec 2010) | -22,523 | -377,488.45 |
| Missing Customer ID | -235,287 | -2,566,093.08 |
| Not a product (postage, fees, manual, tests) | -3,652 | +68,225.71 |
| Zero price | -61 | 0.00 |
| Exact duplicate line on one invoice | -11,665 | -53,302.04 |
| Cancellation with no earlier sale in the data | -1,585 | +31,271.09 |
| Part of a cancellation larger than its sale | 0 | +2,859.52 |
| **Clean ledger** | **792,598** | **16,392,723.32** |

The script stops if rows or revenue do not add up exactly (money is stored as integers). Removing rows
can raise revenue because fees and refunds are negative.

| Trap | Handling |
|---|---|
| Missing Customer ID | Removed, since nobody can be contacted. £2.57M is reported, not hidden. |
| Cancellations | Matched to the same customer's most recent earlier purchase of that product, keeping the cancellation date. |
| Wholesale buyers | Kept and flagged (top 1% by spend, 31% of revenue). Spend is logged in the model. |
| Several countries | 12 customers; each gets the country with most orders. |
| Q4 seasonality | Every window is reported, and Q4 effects are discussed below. |

Output: `data/processed/customers.csv`, one row for each of 5,852 customers.

## B. Backtest

Six cutoffs, 90 days apart, from 17 Jun 2010 to 10 Sep 2011. Each predicts the next 90 days. Every test
trains on all earlier cutoffs only, so label windows touch but never overlap.

- **Left (churned):** no order in the next 90 days that is still standing at the end of them.
- **Active:** repeat customers with an order in the last 180 days, and one-order customers within 90.
  In windows before the final test, repeat customers quiet for 120-180 days still came back 34% of the
  time, against 23% at 180-270. One-order customers who stay silent for 90 days already meet our
  definition of having left. Evidence: `reports/active_rule.csv`.
- **Late cancellations:** features use the ledger as it stood at the cutoff. A later cancellation is
  invisible, so the order still looks normal. Dropping those orders instead would use hindsight.
  Because the brief can also be read that way, both versions were run: policy C's final-window profit is
  £3,485 as built and £3,401 with those orders dropped, and the conclusions do not change.

**Proof of zero leakage:** `tests/test_no_leakage.py` deletes every raw row on or after a cutoff, reruns
the pipeline from raw data and requires identical features, for all six cutoffs.

## C. Model against baseline

| Test window starts | Left | PR-AUC rule / model | ROC-AUC rule / model | Brier rule / model |
|---|---:|---:|---:|---:|
| 15 Sep 2010 | 34% | 0.411 / 0.533 | 0.577 / 0.703 | 0.248 / 0.216 |
| 14 Dec 2010 | 63% | 0.746 / 0.807 | 0.660 / 0.751 | 0.274 / 0.248 |
| 14 Mar 2011 | 52% | 0.641 / 0.675 | 0.652 / 0.719 | 0.238 / 0.212 |
| 12 Jun 2011 | 48% | 0.585 / 0.686 | 0.630 / 0.737 | 0.238 / 0.208 |
| **10 Sep 2011** | 35% | 0.457 / 0.521 | 0.624 / 0.710 | 0.244 / 0.224 |

The rule is days since last order. The model is L2 logistic regression with default strength, not tuned
on any test window. It wins in all five windows.

![Reliability chart](reports/reliability.png)

The model predicts too much churn in the final window: it covers the Christmas season, when more people
buy, and most training windows do not. Its ranking is useful; its exact percentages are too high.

## D. Policies on a budget (10% of customers, £15 each)

Net profit (£) using who really left. Someone contacted who was staying anyway counts as pure cost.

| Test window starts | A. Heuristic | B. Churn-only | C. Expected value |
|---|---:|---:|---:|
| 15 Sep 2010 | -3,510 | -2,607 | 5,214 |
| 14 Dec 2010 | -4,860 | -2,032 | 19,045 |
| 14 Mar 2011 | -4,185 | -2,341 | 4,592 |
| 12 Jun 2011 | -3,690 | -2,625 | 10,645 |
| **10 Sep 2011** | **-3,900** | **-3,250** | **3,485** |

A picks people quiet for over 90 days. Their last-90-day spend is zero, so by the brief's formula saving
them is worth nothing. In the final window, C's 95% bootstrap interval is £1,617 to £5,425.

**Would something simpler do?** Two checks on the same budget:

| Test window starts | Biggest recent spenders | C with the recency rule | C with the model |
|---|---:|---:|---:|
| 15 Sep 2010 | 2,667 | 2,703 | 5,214 |
| 14 Dec 2010 | 13,519 | 14,818 | 19,045 |
| 14 Mar 2011 | 2,009 | 2,266 | 4,592 |
| 12 Jun 2011 | 7,858 | 8,282 | 10,645 |
| **10 Sep 2011** | **944** | **1,018** | **3,485** |

Simply contacting the biggest spenders already beats A and B, so spend matters most. The model adds
profit on top in every window.

## Stretch

**1. Profit intervals and break-even.** Bootstrap 95% intervals for the final window (2,000 resamples of
customers; the model is not refitted, so they understate the uncertainty): A -£3,900 to -£3,900,
B -£3,398 to -£3,094, C £1,617 to £5,425. The heatmap keeps policy C's list fixed and asks what happens
if the assumptions are wrong. At a 30% margin it breaks even at a 13% save rate.

![Break-even heatmap](reports/breakeven.png)

**2. Drift** (`reports/drift.csv`, PSI and KS for every feature and window).

- In the final window no feature moved much (highest PSI 0.07, where 0.25 is usually called large), yet
  churn was 15 points lower than in training. Christmas changed what customers did, not what they looked
  like, so monitoring features alone would have missed it.
- The snapshot of 14 Dec 2010, whose recent history is the Q4 rush, had a churn rate 20 points above the
  other snapshots. Many Q4 buyers do not return in the new year.
- The largest feature shift is 14 Mar 2011 (PSI 0.56 for days since first order, 0.48 for recency).

**3. Slices, final window** (`reports/slices.csv` has every window).

| Slice | Customers | Left | Predicted | ROC-AUC | C's net profit (£) |
|---|---:|---:|---:|---:|---:|
| Wholesale | 26 | 8% | 5% | n/a (2 leavers) | -135 |
| Retail | 2,569 | 36% | 51% | 0.71 | 3,620 |
| One order | 215 | 50% | 71% | 0.59 | 920 |
| Repeat | 2,380 | 34% | 49% | 0.72 | 2,565 |
| UK | 2,339 | 36% | 51% | 0.71 | 2,160 |
| International | 256 | 32% | 47% | 0.68 | 1,324 |

The model is weakest on one-order customers, who have little history to learn from.

## Limitations

Figures quoted below are in `reports/key_numbers.csv`.

- The save rate is an assumption. No offer was ever sent in this data.
- Probabilities are not recalibrated. They are too high in the final window, which inflates expected value.
- Results lean on a few large customers: one accounts for £562 of the final window's £7,385 gross gain.
- C's forecast was too optimistic in the final window (about £7,200 expected, £3,485 achieved).
- Last-90-day spend is a rough guess at future spend, especially around Christmas.
- Sales without a Customer ID (13% of raw revenue) are outside the analysis.
- The brief's dollar defaults are applied 1:1 to pound amounts.
- Early cutoffs have less history, so some "one-order" customers may have bought before Dec 2009.
