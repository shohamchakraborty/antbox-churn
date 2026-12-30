# Customers worth saving

Which customers of an online retailer are about to leave, and which of them are worth paying to keep?
Built on UCI Online Retail II (about 1M rows, Dec 2009 to Dec 2011) for the AntBox Data Scientist
Intern assignment, with help from an AI assistant.

**Live app:** ADD_LIVE_LINK_HERE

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
  definition of having left.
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

As a check, C was rerun with the recency rule's probabilities. It still made money in every window
(£1,018 in the last), so most of the gain over A and B comes from including spend, and the model adds the rest.

## Limitations

- The save rate is an assumption. No offer was ever sent in this data.
- Results lean on a few large customers: one accounts for £562 of the final window's £7,385 gross gain.
- C's forecast was too optimistic in the final window (about £7,200 expected, £3,485 achieved).
- Last-90-day spend is a rough guess at future spend, especially around Christmas.
- Sales without a Customer ID (13% of raw revenue) are outside the analysis.
- The brief's dollar defaults are applied 1:1 to pound amounts.
- Early cutoffs have less history, so some "one-order" customers may have bought before Dec 2009.
