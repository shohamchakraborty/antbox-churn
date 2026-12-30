"""Part D: who to target. Pure functions, shared by the pipeline and the live app."""
import numpy as np

POLICIES = {"A": "A. Heuristic", "B": "B. Churn-only", "C": "C. Expected value"}


def expected_value(df, cost, margin, save_rate):
    return df.p_churn * save_rate * margin * df.spend_90.clip(lower=0) - cost


def choose(df, policy, budget, cost, margin, save_rate):
    """Boolean mask of customers to contact without spending more than `budget`."""
    slots = min(int(budget // cost), len(df)) if cost > 0 else len(df)
    ev = expected_value(df, cost, margin, save_rate)
    rank = {"A": df.recency, "B": df.p_churn, "C": ev}[policy]
    # stable sort on customer id order, so ties always resolve the same way
    order = np.argsort(-rank.to_numpy(), kind="stable")[:slots]
    picked = np.zeros(len(df), bool)
    picked[order] = True
    if policy == "C":
        picked &= (ev > 0).to_numpy()
    return picked


def outcome(df, picked, cost, margin, save_rate):
    """What the policy would have earned, using who really left in the test window.

    A contacted customer who was leaving is saved with probability `save_rate`, which is worth
    margin x spend. A contacted customer who was staying anyway is pure cost.
    """
    t = df[picked]
    gain = float((t.churned * t.spend_90.clip(lower=0)).sum() * save_rate * margin)
    spent = float(len(t) * cost)
    return {"contacted": len(t), "were_leaving": int(t.churned.sum()), "gross_gain": gain,
            "cost": spent, "net_profit": gain - spent,
            "roi": (gain - spent) / spent if spent else 0.0}
