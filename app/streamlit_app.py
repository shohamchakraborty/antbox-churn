"""One-screen app on pre-computed results. Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.policy import POLICIES, choose, expected_value, outcome  # noqa: E402

st.set_page_config(page_title="Customers worth saving", layout="wide")


@st.cache_data
def load():
    return (pd.read_csv(ROOT / "data/processed/test_predictions.csv"),
            pd.read_csv(ROOT / "reports/model_metrics.csv"),
            pd.read_csv(ROOT / "reports/policy_results.csv"))


df, metrics, history = load()

st.title("Customers worth saving")
st.caption(f"Test window: 10 Sep to 8 Dec 2011. {len(df):,} active customers the model never saw "
           "during training. Amounts are in £; the brief's $ defaults are used 1:1.")

s1, s2, s3, s4 = st.columns(4)
budget = s1.slider("Budget per quarter (£)", 0, 15000, 3900, 100,
                   help="3,900 contacts 10% of customers at £15 each")
cost = s2.slider("Offer cost per customer (£)", 1, 50, 15)
margin = s3.slider("Gross margin (%)", 5, 80, 30) / 100
save = s4.slider("Save rate (%)", 1, 60, 25,
                 help="Share of leaving customers who stay because of the offer. An assumption.") / 100

results = {k: outcome(df, choose(df, k, budget, cost, margin, save), cost, margin, save)
           for k in POLICIES}
best = max(results, key=lambda k: results[k]["net_profit"])
for col, (k, name) in zip(st.columns(3), POLICIES.items()):
    r = results[k]
    with col.container(border=True):
        profit = r["net_profit"]
        label = name + ("  (best)" if k == best and profit > 0 else "")
        st.metric(label, f"{'-' if profit < 0 else ''}£{abs(profit):,.0f}")
        st.caption(f"ROI {r['roi']:.0%} · contacted {r['contacted']:,} · "
                   f"{r['were_leaving']:,} were really leaving")
if results[best]["net_profit"] <= 0:
    st.info("No policy makes money at these settings. The best choice is not to run the offer.")

st.subheader("Look up a customer")
args = (cost, margin, save)
df = df.assign(ev=expected_value(df, *args), target=choose(df, "C", budget, *args))
start = int(df.ev.idxmax()) if "cid" not in st.session_state else 0
cid = st.selectbox("Customer ID (type to search)", df.customer_id, index=start, key="cid")
r = df[df.customer_id == cid].iloc[0]
a, b, d, e = st.columns(4)
a.metric("Chance of leaving", f"{r.p_churn:.0%}")
b.metric("Spend, last 90 days", f"£{r.spend_90:,.0f}")
d.metric("Expected value", f"{'-' if r.ev < 0 else ''}£{abs(r.ev):,.2f}")
e.metric("Policy C says", "Target" if r.target else "Skip")
if r.target:
    why = "Worth more than the offer costs, and within budget."
elif r.ev > 0:
    why = "Worth contacting, but the budget runs out on more valuable customers first."
else:
    why = "The offer costs more than this customer is expected to return."
st.caption(f"{why} Last ordered {r.recency:.0f} days before the cutoff, "
           f"{int(r.orders_known)} known orders, {r.country}. "
           f"What happened: {'left' if r.churned else 'ordered again'}.")

with st.expander("Every test window, not only this one"):
    st.write("Net profit at the default settings (£)")
    st.dataframe(history[~history.policy.str.startswith("Check")]
                 .pivot(index="test_cutoff", columns="policy", values="net_profit").round(0))
    st.write("Model quality")
    st.dataframe(metrics[["test_cutoff", "model", "churn_rate", "pr_auc", "roc_auc", "brier"]].round(3),
                 hide_index=True)
    st.caption("The model predicts too much churn in the latest window because it falls in the "
               "Christmas season. Treat the chance of leaving as a ranking, not an exact figure.")
