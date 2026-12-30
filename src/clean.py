"""Part A: raw rows -> reconciled ledger -> one row per customer.

Money is held as whole thousandths of a pound (integers), so totals reconcile exactly.
"""
import zipfile
import numpy as np
import pandas as pd
from . import config as c


def load_raw():
    cache = c.INTERIM / "raw.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    with zipfile.ZipFile(c.RAW_ZIP) as z, z.open(z.namelist()[0]) as f:
        sheets = pd.read_excel(f, sheet_name=None,
                               dtype={"Invoice": str, "StockCode": str, "Description": str})
    raw = pd.concat([d.assign(sheet=i) for i, d in enumerate(sheets.values())], ignore_index=True)
    c.INTERIM.mkdir(parents=True, exist_ok=True)
    raw.to_pickle(cache)
    return raw


def match_cancellations(sales, cancels):
    """Link each cancelled unit to that customer's most recent earlier purchase of the product.

    Runs forward in time, so a match never depends on anything later than the cancellation.
    Returns one row per (cancellation, sale) link, with quantity and value.
    """
    ev = pd.concat([sales.assign(kind=0), cancels.assign(kind=1)])
    ev = ev[ev.set_index(["customer_id", "stock_code"]).index.isin(
        cancels.set_index(["customer_id", "stock_code"]).index)]
    ev = ev.sort_values(["customer_id", "stock_code", "date", "kind", "row_id"])
    links, key, stack = [], None, []
    for r in ev.itertuples(index=False):
        if (r.customer_id, r.stock_code) != key:
            key, stack = (r.customer_id, r.stock_code), []
        if r.kind == 0:
            stack.append([r.row_id, r.quantity])
            continue
        need, unit = -r.quantity, r.value // r.quantity   # unit price in thousandths
        while need and stack:
            take = min(need, stack[-1][1])
            links.append((r.row_id, stack[-1][0], r.customer_id, r.date, take, take * unit))
            stack[-1][1] -= take
            need -= take
            if stack[-1][1] == 0:
                stack.pop()
    return pd.DataFrame(links, columns=["cancel_row", "sale_row", "customer_id",
                                        "cancel_date", "quantity", "value"])


def clean(raw):
    """Returns sales lines, linked cancellations and the reconciliation table."""
    d = raw.rename(columns={"Invoice": "invoice", "StockCode": "stock_code", "Quantity": "quantity",
                            "InvoiceDate": "date", "Customer ID": "customer_id", "Country": "country"})
    d["row_id"] = np.arange(len(d))
    mills = (d.Price * 1000).round().astype("int64")
    assert np.allclose(mills / 1000, d.Price, atol=1e-9), "a price has more than 3 decimals"
    d["value"] = d.quantity * mills
    d["stock_code"] = d.stock_code.str.strip().str.upper()

    log = [("Raw rows", len(d), int(d.value.sum()))]

    def drop(d, mask, reason):
        log.append((reason, -int(mask.sum()), -int(d.value[mask].sum())))
        return d[~mask]

    # Same invoices exported in both sheets (1-9 Dec 2010): keep the second sheet's copy.
    shared = set(d.invoice[d.sheet == 0]) & set(d.invoice[d.sheet == 1])
    d = drop(d, (d.sheet == 0) & d.invoice.isin(shared), "Sheet overlap: invoice exported twice")
    d = drop(d, d.customer_id.isna(), "Missing Customer ID")
    d["customer_id"] = d.customer_id.astype("int64")
    d = drop(d, d.stock_code.isin(c.NON_PRODUCT) | d.stock_code.str.startswith(c.NON_PRODUCT_PREFIX),
             "Not a product (postage, fees, manual, tests)")
    d = drop(d, d.value == 0, "Zero price")
    d = drop(d, d.duplicated(["invoice", "stock_code", "Description", "quantity", "date", "Price",
                              "customer_id", "country"]), "Exact duplicate line on one invoice")

    is_cancel = d.invoice.str.startswith("C") | (d.quantity < 0)
    cols = ["row_id", "invoice", "stock_code", "customer_id", "country", "date", "quantity", "value"]
    sales, cancels = d.loc[~is_cancel, cols], d.loc[is_cancel, cols]
    links = match_cancellations(sales, cancels)

    orphan = ~cancels.row_id.isin(links.cancel_row)
    log.append(("Cancellation with no earlier sale in the data", -int(orphan.sum()),
                -int(cancels.value[orphan].sum())))
    matched = cancels[~orphan]
    excess = int(matched.value.sum()) + int(links.value.sum())  # links.value is positive
    log.append(("Part of a cancellation larger than its sale (value only)", 0, -excess))
    net = int(sales.value.sum() - links.value.sum())
    log.append(("Clean ledger", len(sales) + len(matched), net))

    report = pd.DataFrame(log, columns=["step", "rows", "value"])
    body = report.iloc[:-1]
    assert body.rows.sum() == report.rows.iloc[-1], "rows do not reconcile"
    assert body.value.sum() == report.value.iloc[-1], "revenue does not reconcile"
    return sales.reset_index(drop=True), links, report


def main_country(sales):
    """Country with most orders; ties go to higher spend, then alphabetical."""
    g = (sales.groupby(["customer_id", "country"])
         .agg(orders=("invoice", "nunique"), value=("value", "sum")).reset_index()
         .sort_values(["customer_id", "orders", "value", "country"],
                      ascending=[True, False, False, True]))
    return g.drop_duplicates("customer_id").set_index("customer_id").country


def customer_table(sales, links):
    back = links.groupby("sale_row")[["quantity", "value"]].sum()
    s = sales.set_index("row_id")
    s["net_value"] = s.value - back.value.reindex(s.index).fillna(0)
    s["net_qty"] = s.quantity - back.quantity.reindex(s.index).fillna(0)
    live = s[s.net_qty > 0]
    t = pd.DataFrame({
        "country": main_country(sales),
        "n_countries": sales.groupby("customer_id").country.nunique(),
        "first_order": live.groupby("customer_id").date.min(),
        "last_order": live.groupby("customer_id").date.max(),
        "orders": live.groupby("customer_id").invoice.nunique(),
        "gross_spend": s.groupby("customer_id").value.sum() / 1000,
        "net_spend": s.groupby("customer_id").net_value.sum() / 1000,
        "q4_spend": s[s.date.dt.quarter == 4].groupby("customer_id").net_value.sum() / 1000,
    })
    t["orders"] = t.orders.fillna(0).astype(int)
    t["q4_spend"] = t.q4_spend.fillna(0)
    t["cancelled_spend"] = t.gross_spend - t.net_spend
    t["is_wholesale"] = t.net_spend >= t.net_spend.quantile(c.WHOLESALE_QUANTILE)
    t["all_orders_cancelled"] = t.orders == 0
    money = ["gross_spend", "net_spend", "q4_spend", "cancelled_spend"]
    t[money] = t[money].round(3)
    return t.sort_index().rename_axis("customer_id")


def main():
    sales, links, report = clean(load_raw())
    customers = customer_table(sales, links)
    assert customers.index.is_unique
    assert round(customers.net_spend.sum(), 2) == round(report.value.iloc[-1] / 1000, 2)
    c.PROCESSED.mkdir(parents=True, exist_ok=True)
    c.REPORTS.mkdir(exist_ok=True)
    sales.to_pickle(c.INTERIM / "sales.pkl")
    links.to_pickle(c.INTERIM / "links.pkl")
    customers.to_csv(c.PROCESSED / "customers.csv")
    report.assign(revenue_gbp=report.value / 1000).drop(columns="value").to_csv(
        c.REPORTS / "data_quality.csv", index=False)
    return sales, links, report, customers


if __name__ == "__main__":
    _, _, rep, cust = main()
    print(rep.assign(value=rep.value / 1000).to_string(index=False))
    print(len(cust), "customers")
