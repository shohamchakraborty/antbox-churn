"""Live app on pre-computed results. Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.policy import POLICIES, choose, expected_value, outcome  # noqa: E402

REPORTS = ROOT / "reports"
REPO = "https://github.com/shohamchakraborty/antbox-churn"
DEFAULTS = {"budget": 3900, "cost": 15, "margin": 30, "save": 25}
WHO = {"A": "Contacts the customers who have gone longest without ordering.",
       "B": "Contacts the customers the model thinks are most likely to leave.",
       "C": "Weighs the chance of leaving against how much the customer spends."}

st.set_page_config(page_title="Customers worth saving", layout="wide")


@st.cache_data
def load():
    read = lambda name: pd.read_csv(REPORTS / f"{name}.csv")  # noqa: E731
    return (pd.read_csv(ROOT / "data/processed/test_predictions.csv"), read("policy_results"),
            read("model_metrics"), read("slices"), read("profit_interval").set_index("policy"),
            read("key_numbers").set_index("number").value)


def pounds(x, digits=0):
    return f"{'-' if round(x, digits) < 0 else ''}£{abs(x):,.{digits}f}"


def reset():
    st.session_state.update(DEFAULTS)


df, history, metrics, slices, interval, key = load()
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)

# ---------- What this is ----------
st.title("Which customers are worth saving?")
st.markdown(
    "An online shop wants to send an offer to customers who are about to stop buying, but it can't "
    "afford to send one to everybody. This page compares **three ways to choose who gets the offer** "
    "and shows how much money each would have made.")
st.markdown(
    f"The choices are made as if today were **10 September 2011**, for {len(df):,} active customers. "
    "Each is then checked against who really ordered in the following 90 days.")

# ---------- 1. Settings ----------
st.header("1. Set up the offer")
st.write("Move any slider and everything below updates. The starting values come from the assignment brief.")
s1, s2, s3, s4 = st.columns(4)
budget = s1.slider("Total budget (£)", 0, 15000, step=100, key="budget")
s1.caption("The most you can spend on offers in 90 days.")
cost = s2.slider("Cost of one offer (£)", 1, 50, key="cost")
s2.caption("What it costs to contact one customer.")
margin = s3.slider("Profit margin (%)", 5, 80, key="margin") / 100
s3.caption("How much of each sale is profit.")
save = s4.slider("Save rate (%)", 1, 60, key="save") / 100
s4.caption("Of the customers about to leave, how many the offer keeps. This is a guess.")
st.button("Reset to starting values", on_click=reset)

args = (cost, margin, save)
picks = {k: choose(df, k, budget, *args) for k in POLICIES}
results = {k: outcome(df, picks[k], *args) for k in POLICIES}
best = max(results, key=lambda k: results[k]["net_profit"])

# ---------- 2. Comparison ----------
st.header("2. Compare the three ways to choose")
r = results[best]
if r["net_profit"] > 0:
    st.success(f"**Best choice: {POLICIES[best]}.** It contacts {r['contacted']:,} customers, "
               f"spends {pounds(r['cost'])} and makes **{pounds(r['net_profit'])}** after costs.")
else:
    st.warning("**No option makes money at these settings.** The best choice is not to send the offer.")
for col, (k, name) in zip(st.columns(3), POLICIES.items()):
    r = results[k]
    with col.container(border=True):
        st.markdown(f"**{name}**")
        st.caption(WHO[k])
        st.metric("Net profit", pounds(r["net_profit"]))
        st.markdown(f"- Contacted: **{r['contacted']:,}** customers\n"
                    f"- Really about to leave: **{r['were_leaving']:,}** of them\n"
                    f"- Return on money spent (ROI): **{r['roi']:.0%}**")
if best == "C" and results["C"]["net_profit"] > 0:
    st.markdown(
        "**Why does C win?** A and B mostly find people who had almost stopped spending, so keeping them "
        "earns little. C looks for customers whose loss would really cost money.")

# ---------- 3. One customer ----------
st.header("3. Look up one customer")
df = df.assign(ev=expected_value(df, *args), target=picks["C"])
info = df.set_index("customer_id")
at_start = expected_value(df, DEFAULTS["cost"], DEFAULTS["margin"] / 100, DEFAULTS["save"] / 100)
ids = df.customer_id.loc[at_start.sort_values(ascending=False, kind="stable").index].tolist()
cid = st.selectbox("Pick a customer, or type a customer ID", ids,
                   format_func=lambda i: f"{i}  ({info.country[i]}, spent {pounds(info.spend_90[i])} "
                                         "in the last 90 days)")
r = info.loc[cid]
spend = max(r.spend_90, 0)
left, right = st.columns([1, 2])
with left.container(border=True):
    st.metric("Decision (option C)", "Target" if r.target else "Skip")
    st.metric("Chance of leaving", f"{r.p_churn:.0%}")
    st.metric("Expected value", pounds(r.ev, 2))
with right:
    st.markdown("**How the decision is made**")
    st.markdown(
        f"| Step | Value |\n|---|---:|\n"
        f"| Spent in the last 90 days | {pounds(spend, 2)} |\n"
        f"| Profit on that at a {margin:.0%} margin | {pounds(spend * margin, 2)} |\n"
        f"| Times the chance of leaving, {r.p_churn:.1%} | {pounds(spend * margin * r.p_churn, 2)} |\n"
        f"| Times the save rate, {save:.0%} | {pounds(spend * margin * r.p_churn * save, 2)} |\n"
        f"| Minus the cost of the offer | -{pounds(cost, 2)} |\n"
        f"| **Expected value** | **{pounds(r.ev, 2)}** |")
    if r.target:
        why = "The offer is expected to earn more than it costs, and it fits the budget."
    elif r.ev > 0:
        why = "The offer would pay off, but the budget goes to more valuable customers first."
    else:
        why = "The offer is expected to cost more than it earns."
    st.markdown(f"**Why:** {why}")
    st.markdown(f"**What really happened:** this customer "
                f"{'did not order' if r.churned else 'ordered again'} in the next 90 days.")

targets = (df[df.target].sort_values("ev", ascending=False)
           [["customer_id", "country", "p_churn", "spend_90", "ev"]].round(3)
           .rename(columns={"p_churn": "chance_of_leaving", "spend_90": "spend_last_90_days",
                            "ev": "expected_value"}))
st.download_button(f"Download option C's list ({len(targets):,} customers)", targets.to_csv(index=False),
                   "customers_to_contact.csv", "text/csv")

# ---------- 4. Evidence ----------
st.header("4. Can you trust this?")
st.write("These results use the starting values and don't change with the sliders.")
t1, t2, t3, t4, t5 = st.tabs(["Other time periods", "What could go wrong", "Who it works for",
                              "How it was built", "Words explained"])
with t1:
    st.write("The same test was run on five separate 90-day periods. Option C made money in all of them.")
    h = history.assign(policy=history.policy.replace({
        "Check: biggest spenders": "Simple check: biggest spenders",
        "Check: C with recency rule": "Simple check: C without the model"}))
    table = h.pivot(index="test_cutoff", columns="policy", values="net_profit")
    table.index.name = "Period starting"
    st.dataframe(table.style.format(pounds))
    st.write("The two simple checks ask whether the model is needed at all. They make money too, "
             "but less than option C every time.")
    m = metrics.pivot(index="test_cutoff", columns="model", values="roc_auc")
    m.index.name = "Period starting"
    st.write("How well leavers are ranked above stayers (ROC-AUC: 0.5 is guessing, 1 is perfect). "
             "The recency rule only looks at days since the last order.")
    st.dataframe(m.style.format("{:.3f}"))
with t2:
    ci = interval.loc["C. Expected value"]
    st.markdown(
        f"- **The save rate is a guess.** No offer was ever sent in this data. With option C's list, "
        f"profit disappears if the offer keeps fewer than {key.break_even_save_rate:.0%} of leavers. "
        f"Run a small trial first.\n"
        f"- **Luck matters.** Resampling the customers gives option C a 95% range of "
        f"{pounds(ci.low_95)} to {pounds(ci.high_95)}.\n"
        f"- **The model is too gloomy before Christmas.** It expected {key.predicted_churn:.0%} to leave "
        f"and {key.actual_churn:.0%} did. Use the chance of leaving to rank customers, not as an exact figure.")
    a, b = st.columns(2)
    a.image(str(REPORTS / "breakeven.png"), caption="Orange loses money, purple makes money. "
            "The starting values are 30% margin and 25% save rate.")
    b.image(str(REPORTS / "reliability.png"), caption="Points below the dashed line mean the model "
            "predicted more leaving than really happened.")
with t3:
    last = slices[slices.test_cutoff == slices.test_cutoff.max()]
    st.dataframe(last[["slice", "customers", "actual_churn", "predicted_churn", "roc_auc", "net_profit_c"]]
                 .rename(columns={"slice": "Group", "customers": "Customers", "actual_churn": "Really left",
                                  "predicted_churn": "Predicted to leave", "roc_auc": "ROC-AUC",
                                  "net_profit_c": "Option C net profit"})
                 .style.format({"Really left": "{:.0%}", "Predicted to leave": "{:.0%}",
                                "ROC-AUC": "{:.2f}", "Option C net profit": pounds}), hide_index=True)
    st.write("The model is weakest for customers with only one order, because there is little history to "
             "learn from. There are only 26 wholesale customers and 2 of them left, so that row proves nothing.")
with t4:
    st.markdown(
        "1. **Clean:** about 1 million rows from the public UCI Online Retail II dataset, with every removed "
        "row and pound accounted for.\n"
        "2. **Learn from the past only:** at each date the model sees nothing from later. A test deletes the "
        "future and checks that the inputs don't change.\n"
        "3. **Predict:** a logistic regression estimates each customer's chance of not ordering for 90 days.\n"
        "4. **Choose and check:** each option spends the same budget and is scored on what really happened.\n\n"
        f"Amounts are in pounds because the data is from the UK. The brief's dollar values are used "
        f"one-for-one. Code and full report: [GitHub]({REPO})")
with t5:
    st.markdown(
        "- **Leaving (churn):** no order in the next 90 days.\n"
        "- **Active customer:** a repeat customer who ordered in the last 180 days, or a one-order customer "
        "who ordered in the last 90.\n"
        "- **Net profit:** profit kept by saving leavers, minus the cost of all offers sent.\n"
        "- **ROI:** net profit divided by the money spent. 100% means you doubled your money.\n"
        "- **Expected value:** the average gain from contacting a customer, after the cost of the offer.")
