"""Run everything: python -m src.run"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from . import clean, config as c, download, stretch
from .backtest import DAY, folds, late_cancelled_rows, snapshot
from .model import ChurnModel, RecencyRule, reliability, score
from .policy import POLICIES, choose, outcome


def evaluate(snaps):
    metrics, policies, preds, model = [], [], {}, None
    for train_cuts, test_cut in folds():
        train, test = pd.concat([snaps[t] for t in train_cuts]), snaps[test_cut].copy()
        rule, model = RecencyRule().fit(train), ChurnModel().fit(train)
        test["p_rule"], test["p_churn"] = rule.predict(test), model.predict(test)
        base = {"test_cutoff": test_cut.date(), "test_end": (test_cut + 90 * DAY).date(),
                "customers": len(test), "churn_rate": test.churned.mean()}
        metrics.append({**base, "model": "Recency rule",
                        **score(test.churned, test.p_rule, rank=test.recency)})
        metrics.append({**base, "model": "Logistic regression", **score(test.churned, test.p_churn)})
        budget = round(len(test) * c.BUDGET_SHARE) * c.COST
        args = (c.COST, c.MARGIN, c.SAVE_RATE)
        for key, name in POLICIES.items():
            policies.append({"test_cutoff": test_cut.date(), "policy": name, "budget": budget,
                             **outcome(test, choose(test, key, budget, *args), *args)})
        # Honesty check: does policy C need the model, or would the recency rule's odds do?
        alt = test.assign(p_churn=test.p_rule)
        policies.append({"test_cutoff": test_cut.date(), "policy": "Check: C with recency rule",
                         "budget": budget, **outcome(test, choose(alt, "C", budget, *args), *args)})
        # And does it need any churn estimate at all? Just contact the biggest recent spenders.
        top = np.zeros(len(test), bool)
        top[np.argsort(-test.spend_90.to_numpy(), kind="stable")[:round(len(test) * c.BUDGET_SHARE)]] = True
        policies.append({"test_cutoff": test_cut.date(), "policy": "Check: biggest spenders",
                         "budget": budget, **outcome(test, top, *args)})
        preds[test_cut] = test
    return pd.DataFrame(metrics), pd.DataFrame(policies), preds, model


def profit_interval(test, n=2000, seed=0):
    """Resample test customers to see how much each policy's profit moves by luck alone."""
    rng = np.random.default_rng(seed)
    budget = round(len(test) * c.BUDGET_SHARE) * c.COST
    args = (c.COST, c.MARGIN, c.SAVE_RATE)
    draws = []
    for _ in range(n):
        s = test.iloc[rng.integers(0, len(test), len(test))]
        draws.append({name: outcome(s, choose(s, k, budget, *args), *args)["net_profit"]
                      for k, name in POLICIES.items()})
    return (pd.DataFrame(draws).quantile([.025, .5, .975]).T
            .set_axis(["low_95", "median", "high_95"], axis=1).rename_axis("policy"))


def main():
    download.main()
    sales, links, _, _ = clean.main()
    snaps = {t: snapshot(sales, links, t) for t in c.CUTOFFS}
    metrics, policies, preds, model = evaluate(snaps)
    metrics.to_csv(c.REPORTS / "model_metrics.csv", index=False)
    policies.to_csv(c.REPORTS / "policy_results.csv", index=False)
    model.coefficients().rename("coefficient").to_csv(c.REPORTS / "coefficients.csv",
                                                      index_label="feature")

    # Second reading of the late-cancellation rule: drop those orders altogether.
    alt = {t: snapshot(sales, links, t, drop_late_cancelled=True) for t in c.CUTOFFS}
    m2, p2, _, _ = evaluate(alt)
    late = pd.DataFrame([{"cutoff": t.date(),
                          "late_cancelled_lines": len(late_cancelled_rows(links, sales, t))}
                         for t in c.CUTOFFS])
    late.to_csv(c.REPORTS / "late_cancellations.csv", index=False)
    m2.to_csv(c.REPORTS / "sensitivity_late_cancel_metrics.csv", index=False)
    p2.to_csv(c.REPORTS / "sensitivity_late_cancel_policy.csv", index=False)

    last = preds[c.CUTOFFS[-1]]
    profit_interval(last).round(2).to_csv(c.REPORTS / "profit_interval.csv")
    cols = ["country", "recency", "orders_known", "spend_90", "spend_180", "is_repeat",
            "is_wholesale", "churned", "p_rule", "p_churn"]
    last[cols].round(6).to_csv(c.PROCESSED / "test_predictions.csv")

    stretch.active_rule(sales, links).round(4).to_csv(c.REPORTS / "active_rule.csv", index=False)
    stretch.key_numbers(last).round(4).to_csv(c.REPORTS / "key_numbers.csv")
    stretch.drift(snaps).round(4).to_csv(c.REPORTS / "drift.csv", index=False)
    stretch.slices(preds).round(4).to_csv(c.REPORTS / "slices.csv", index=False)
    grid = stretch.breakeven_grid(last)
    grid.round(2).to_csv(c.REPORTS / "breakeven.csv")
    stretch.heatmap(grid, c.REPORTS / "breakeven.png", plt)

    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1, label="Perfect")
    rel = {}
    for col, name, color in [("p_churn", "Logistic regression", "#5b2a86"),
                             ("p_rule", "Recency rule", "#d97706")]:
        r = rel[name] = reliability(last.churned, last[col])
        ax.plot(r.predicted, r.actual, "o-", color=color, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted chance of leaving",
           ylabel="Share who actually left",
           title=f"Reliability, test window {c.CUTOFFS[-1]:%d %b} to "
                 f"{c.CUTOFFS[-1] + 89 * DAY:%d %b %Y}")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(c.REPORTS / "reliability.png", dpi=150)
    pd.concat(rel, names=["model"]).reset_index(level=0).to_csv(c.REPORTS / "reliability.csv", index=False)
    return metrics, policies, m2, p2, late, model


if __name__ == "__main__":
    metrics, policies, m2, p2, late, model = main()
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(metrics.round(3).to_string(index=False))
    print(policies.round(2).to_string(index=False))
    print("Late-cancelled orders dropped:")
    print(m2.round(3).to_string(index=False)); print(p2.round(0).to_string(index=False)); print(late)
    print(model.coefficients())
