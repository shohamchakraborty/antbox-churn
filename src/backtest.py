"""Part B: features that only see the past, labels that only see the next 90 days."""
import numpy as np
import pandas as pd
from . import config as c
from .clean import main_country

DAY = pd.Timedelta(days=1)
FEATURES = ["recency", "orders_180", "log_spend_180", "log_spend_90", "log_products",
            "days_since_first", "cancel_rate", "is_repeat", "is_uk"]


def known_at(sales, links, moment):
    """The ledger exactly as someone would have seen it just before `moment`.

    A cancellation counts only once it has happened. An order that is cancelled later
    still looks like a normal order here, because on that day nobody knew.
    """
    s = sales[sales.date < moment].copy()
    back = links[links.cancel_date < moment].groupby("sale_row")[["quantity", "value"]].sum()
    s["net_qty"] = s.quantity - s.row_id.map(back.quantity).fillna(0)
    s["net_value"] = (s.value - s.row_id.map(back.value).fillna(0)) / 1000
    return s


def late_cancelled_rows(links, sales, cutoff):
    """Sale rows placed before the cutoff and cancelled (even partly) on or after it."""
    placed = sales.set_index("row_id").date
    late = links[(links.cancel_date >= cutoff) & (links.sale_row.map(placed) < cutoff)]
    return set(late.sale_row)


def features(sales, links, cutoff):
    s = known_at(sales, links, cutoff)
    live = s[s.net_qty > 0]
    ever = live.groupby("customer_id").agg(orders_known=("invoice", "nunique"),
                                           last=("date", "max"))
    since = cutoff - c.LOOKBACK_DAYS * DAY
    w, lw = s[s.date >= since], live[live.date >= since]
    f = pd.DataFrame(index=ever.index)
    f["orders_known"] = ever.orders_known
    f["recency"] = (cutoff - ever["last"]) / DAY
    g = lw.groupby("customer_id")
    f["orders_180"] = g.invoice.nunique()
    f["spend_180"] = w.groupby("customer_id").net_value.sum()
    f["spend_90"] = w[w.date >= cutoff - 90 * DAY].groupby("customer_id").net_value.sum()
    f["products"] = g.stock_code.nunique()
    f["days_since_first"] = (cutoff - g.date.min()) / DAY   # within the lookback
    gross = w.groupby("customer_id").value.sum() / 1000
    f["cancel_rate"] = 1 - f.spend_180 / gross
    f = f.fillna(0.0)
    f["is_repeat"] = (f.orders_known > 1).astype(int)
    f["country"] = main_country(s).reindex(f.index)
    f["is_uk"] = (f.country == "United Kingdom").astype(int)
    f["log_spend_180"], f["log_spend_90"] = np.log1p(f.spend_180), np.log1p(f.spend_90)
    f["log_products"] = np.log1p(f.products)

    limit = np.where(f.is_repeat == 1, c.ACTIVE_REPEAT_DAYS, c.ACTIVE_SINGLE_DAYS)
    f = f[f.recency <= limit].copy()
    f["is_wholesale"] = (f.spend_180 >= f.spend_180.quantile(c.WHOLESALE_QUANTILE)).astype(int)
    return f


def churned(sales, links, cutoff, customers):
    """1 = no order in [cutoff, cutoff + 90d) that is still standing at the end of the window."""
    end = cutoff + c.HORIZON_DAYS * DAY
    s = known_at(sales, links, end)
    buyers = s.customer_id[(s.date >= cutoff) & (s.net_qty > 0)].unique()
    return pd.Series((~customers.isin(buyers)).astype(int), index=customers, name="churned")


def snapshot(sales, links, cutoff, drop_late_cancelled=False):
    past = sales
    if drop_late_cancelled:  # sensitivity check only: this uses hindsight
        past = sales[~sales.row_id.isin(late_cancelled_rows(links, sales, cutoff))]
    f = features(past, links, cutoff)
    f["churned"] = churned(sales, links, cutoff, f.index)
    f.insert(0, "cutoff", cutoff)
    return f


def folds(cutoffs=None):
    """Train on every earlier window, test on the next one."""
    cutoffs = list(cutoffs or c.CUTOFFS)
    out = []
    for i in range(1, len(cutoffs)):
        train, test = cutoffs[:i], cutoffs[i]
        assert max(train) + c.HORIZON_DAYS * DAY <= test, "training labels reach into the test window"
        out.append((train, test))
    return out
