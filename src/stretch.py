"""Stretch items and the evidence behind README claims: break-even, drift, slices, active rule."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss, roc_auc_score
from . import config as c
from .backtest import DAY, FEATURES, churned, known_at
from .policy import choose, expected_value, outcome

ARGS = (c.COST, c.MARGIN, c.SAVE_RATE)


def default_budget(df):
    return round(len(df) * c.BUDGET_SHARE) * c.COST


def active_rule(sales, links):
    """How often customers came back within 90 days, by how long they had been quiet.

    Uses only the cutoffs before the final test, so the rule is not chosen on test results.
    """
    rows = []
    for t in c.CUTOFFS[:-1]:
        s = known_at(sales, links, t)
        s = s[s.net_qty > 0]
        g = s.groupby("customer_id").agg(orders=("invoice", "nunique"), last=("date", "max"))
        g["quiet_days"] = pd.cut((t - g["last"]) / DAY, [0, 30, 60, 90, 120, 180, 270, 720]).astype(str)
        g["type"] = np.where(g.orders > 1, "repeat", "one order")
        g["came_back"] = 1 - churned(sales, links, t, g.index)
        rows.append(g)
    out = (pd.concat(rows).groupby(["type", "quiet_days"])
           .agg(customers=("came_back", "size"), came_back=("came_back", "mean")).reset_index())
    out["start"] = out.quiet_days.str.extract(r"\((\d+)")[0].astype(int)
    return out.sort_values(["type", "start"]).drop(columns="start")


def key_numbers(test):
    budget = default_budget(test)
    picked = test[choose(test, "C", budget, *ARGS)]
    at_risk = picked.churned * picked.spend_90
    gain = at_risk * c.SAVE_RATE * c.MARGIN
    cost = len(picked) * c.COST
    return pd.Series({
        "expected_net_profit": expected_value(picked, *ARGS).sum(),
        "achieved_net_profit": gain.sum() - cost,
        "gross_gain": gain.sum(),
        "largest_single_customer_gain": gain.max(),
        "break_even_save_rate": cost / (at_risk.sum() * c.MARGIN),
        "predicted_churn": test.p_churn.mean(),
        "actual_churn": test.churned.mean(),
    }, name="value").rename_axis("number")


def breakeven_grid(test):
    """Net profit if policy C's list is fixed at the default settings but reality differs."""
    picked = choose(test, "C", default_budget(test), *ARGS)
    saves = [.05, .10, .15, .20, .25, .30, .35, .40]
    margins = [.10, .20, .30, .40, .50]
    return pd.DataFrame([[outcome(test, picked, c.COST, m, s)["net_profit"] for s in saves]
                         for m in margins], index=pd.Index(margins, name="margin"), columns=saves)


def psi(base, new, bins=10):
    """Population stability index on the base sample's deciles. Above 0.25 is a large shift."""
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                       # yes/no features
        edges = np.array([-np.inf, np.mean(edges), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    b = np.histogram(base, edges)[0] / len(base) + 1e-4
    n = np.histogram(new, edges)[0] / len(new) + 1e-4
    return float(((n - b) * np.log(n / b)).sum())


def drift(snaps):
    """Each test window against its own training data, then the post-Christmas-rush snapshot
    (14 Dec 2010, whose last 90 days are the Q4 rush) against all the others."""
    pairs = [(f"{t.date()} vs its training data", pd.concat([snaps[x] for x in c.CUTOFFS[:i]]), snaps[t])
             for i, t in enumerate(c.CUTOFFS) if i]
    q4 = c.CUTOFFS[2]
    pairs.append(("Q4 history vs rest of year", pd.concat([snaps[t] for t in c.CUTOFFS if t != q4]), snaps[q4]))
    rows = []
    for name, base, new in pairs:
        for f in FEATURES:
            ks = ks_2samp(base[f], new[f])
            rows.append({"comparison": name, "feature": f, "psi": psi(base[f], new[f]),
                         "ks": ks.statistic, "ks_p": ks.pvalue})
        rows.append({"comparison": name, "feature": "churn rate (change)",
                     "psi": np.nan, "ks": new.churned.mean() - base.churned.mean(), "ks_p": np.nan})
    return pd.DataFrame(rows)


def slices(preds):
    rows = []
    for t, d in preds.items():
        picked = choose(d, "C", default_budget(d), *ARGS)
        groups = {"Wholesale": d.is_wholesale == 1, "Retail": d.is_wholesale == 0,
                  "One order": d.is_repeat == 0, "Repeat": d.is_repeat == 1,
                  "UK": d.is_uk == 1, "International": d.is_uk == 0}
        for name, m in groups.items():
            g = d[m]
            rows.append({"test_cutoff": t.date(), "slice": name, "customers": len(g),
                         "leavers": int(g.churned.sum()),
                         "actual_churn": g.churned.mean(), "predicted_churn": g.p_churn.mean(),
                         "roc_auc": roc_auc_score(g.churned, g.p_churn) if g.churned.nunique() > 1 else np.nan,
                         "brier": brier_score_loss(g.churned, g.p_churn),
                         "contacted_by_c": int(picked[m.to_numpy()].sum()),
                         "net_profit_c": outcome(d, picked & m.to_numpy(), *ARGS)["net_profit"]})
    return pd.DataFrame(rows)


def heatmap(grid, path, plt):
    from matplotlib.colors import TwoSlopeNorm
    fig, ax = plt.subplots(figsize=(7.6, 4))
    ax.imshow(grid, cmap="PuOr", aspect="auto",
              norm=TwoSlopeNorm(0, vmin=-grid.to_numpy().max(), vmax=grid.to_numpy().max()))
    for i in range(len(grid)):
        for j in range(grid.shape[1]):
            v = grid.iloc[i, j]
            ax.text(j, i, f"{v / 1000:+.1f}k", ha="center", va="center", fontsize=9,
                    color="white" if v > .6 * grid.to_numpy().max() else "black")
    ax.set_xticks(range(grid.shape[1]), [f"{x:.0%}" for x in grid.columns])
    ax.set_yticks(range(len(grid)), [f"{x:.0%}" for x in grid.index])
    ax.set(xlabel="Save rate (share of leavers the offer keeps)", ylabel="Gross margin",
           title="Net profit (£) of policy C's list if the assumptions are wrong")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
