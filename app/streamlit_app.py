"""Live app on pre-computed results. Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path
import altair as alt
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


TEAL, CORAL, GREY = "#2dd4bf", "#f28b7d", "#8fa3a5"
st.html("""<style>
[data-testid="stMain"], html {scroll-behavior: smooth;}
@media (prefers-reduced-motion: reduce) {[data-testid="stMain"], html {scroll-behavior: auto;}}
#offer, #compare, #customer, #trust {scroll-margin-top: 8rem !important;}
[data-testid="stHeader"] {background: #090d0e;}
.block-container {max-width: 1120px; padding-top: 4.5rem; padding-bottom: 6rem;}
.hero h1 {font-size: 2.9rem; line-height: 1.1; margin: 0 0 1rem; padding: 0; color: #fff;}
.hero p {color: #b9c8c9; font-size: 1.1rem; line-height: 1.6; margin: 0 0 .6rem; max-width: 46rem;}
.hero b {color: #2dd4bf;}
[data-testid="stElementContainer"]:has(.nav) {position: sticky; top: 3.6rem; z-index: 50;}
.nav {display: flex; gap: .4rem; background: #090d0e; border-bottom: 1px solid #223134; padding: .6rem 0;
      overflow-x: auto;}
.nav a {color: #b9c8c9; text-decoration: none; padding: .35rem .8rem; border-radius: 8px;
        white-space: nowrap; transition: background .2s, color .2s;}
.nav a:hover, .nav a:focus-visible {background: #14302f; color: #2dd4bf;}
.st-key-settings {background: #121a1c; border-radius: 14px; padding: 1.2rem 1.4rem;}
[class*="st-key-card_"] {background: #121a1c; border: 1px solid #223134; border-radius: 14px;
                         padding: 1.1rem 1.2rem; height: 100%;}
.st-key-card_win {background: #0d2625; border-color: #2dd4bf;}
.tag {display: inline-block; border-radius: 6px; padding: .1rem .55rem; font-size: .85rem; font-weight: 600;}
.big {font-size: 2.3rem; font-weight: 700; line-height: 1.2;}
.small {font-size: .92rem; color: #a3b4b6;}
.row {display: flex; justify-content: space-between; border-top: 1px solid rgba(255,255,255,.1);
      padding: .38rem 0;}
.banner {background: #0d2625; color: #e8f1f0; border-radius: 10px; padding: .9rem 1.2rem; font-size: 1.05rem;}
.banner b {color: #2dd4bf;}
.verdict {border-radius: 14px; padding: 1.2rem 1.4rem;}
.verdict .big {font-size: 2.6rem;}
.verdict.yes {background: #2dd4bf; color: #04201d;}
.verdict.yes .row {border-color: rgba(4,32,29,.25);}
.verdict.no {background: #1b2628;}
</style>""")


@st.cache_data
def load():
    read = lambda name: pd.read_csv(REPORTS / f"{name}.csv")  # noqa: E731
    return (pd.read_csv(ROOT / "data/processed/test_predictions.csv"), read("policy_results"),
            read("model_metrics"), read("slices"), read("profit_interval").set_index("policy"),
            read("key_numbers").set_index("number").value,
            read("breakeven"), read("reliability"))


def pounds(x, digits=0):
    return f"{'-' if round(x, digits) < 0 else ''}£{abs(x):,.{digits}f}"


def reset():
    st.session_state.update(DEFAULTS)


df, history, metrics, slices, interval, key, breakeven, reliability = load()
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)

# ---------- What this is ----------
st.html(f"""<div class="hero"><h1>Which customers are worth saving?</h1>
<p>An online shop wants to send an offer to customers who are about to stop buying, but it can't afford
to send one to everybody. This page compares <b>three ways to choose who gets the offer</b> and shows
how much money each would have made.</p>
<p>The choices are made as if today were <b>10 September 2011</b>, for {len(df):,} active customers.
Each is then checked against who really ordered in the following 90 days.</p></div>""")
st.html("""<nav class="nav"><a href="#offer">1. Set up</a><a href="#compare">2. Compare</a>
<a href="#customer">3. Look up</a><a href="#trust">4. Can you trust this?</a></nav>""")

# ---------- 1. Settings ----------
st.header("1. Set up the offer", anchor="offer")
st.write("Move any slider and everything below updates. The starting values come from the assignment brief.")
panel = st.container(key="settings")
s1, s2, s3, s4 = panel.columns(4)
budget = s1.slider("Total budget (£)", 0, 15000, step=100, key="budget")
s1.caption("The most you can spend on offers in 90 days.")
cost = s2.slider("Cost of one offer (£)", 1, 50, key="cost")
s2.caption("What it costs to contact one customer.")
margin = s3.slider("Profit margin (%)", 5, 80, key="margin") / 100
s3.caption("How much of each sale is profit.")
save = s4.slider("Save rate (%)", 1, 60, key="save") / 100
s4.caption("Of the customers about to leave, how many the offer keeps. This is a guess.")
panel.button("Reset to starting values", on_click=reset)

args = (cost, margin, save)
picks = {k: choose(df, k, budget, *args) for k in POLICIES}
results = {k: outcome(df, picks[k], *args) for k in POLICIES}
best = max(results, key=lambda k: results[k]["net_profit"])

# ---------- 2. Comparison ----------
st.header("2. Compare the three ways to choose", anchor="compare")
r = results[best]
any_profit = r["net_profit"] > 0
if any_profit:
    st.html(f"""<div class="banner"><b>Best choice: {POLICIES[best]}.</b> It contacts {r['contacted']:,}
customers, spends {pounds(r['cost'])} and makes <b>{pounds(r['net_profit'])}</b> after costs.</div>""")
else:
    st.warning("**No option makes money at these settings.** The best choice is not to send the offer.")
for col, (k, name) in zip(st.columns(3), POLICIES.items()):
    r = results[k]
    profit = r["net_profit"]
    win = any_profit and k == best
    kind = "win" if win else f"lose_{k}" if profit < 0 else f"other_{k}"
    color = TEAL if profit > 0 else CORAL if profit < 0 else GREY
    tag = ('<span class="tag" style="background:#2dd4bf;color:#04201d">Best choice</span>' if win else
           f'<span class="tag" style="background:#2b1c1b;color:{CORAL}">Loses money</span>' if profit < 0 else
           '<span class="tag" style="background:#223134;color:#c9d6d7">Not the best</span>')
    with col.container(key=f"card_{kind}"):
        st.html(f"""{tag}<div style="font-size:1.25rem;font-weight:700;margin:.5rem 0 .2rem">{name}</div>
<div class="small" style="min-height:2.9rem">{WHO[k]}</div>
<div class="small" style="margin-top:.7rem">Net profit</div>
<div class="big" style="color:{color};margin-bottom:.7rem">{pounds(profit)}</div>
<div class="row"><span>Customers contacted</span><b>{r['contacted']:,}</b></div>
<div class="row"><span>Really about to leave</span><b>{r['were_leaving']:,}</b></div>
<div class="row"><span>Return on spend (ROI)</span><b>{r['roi']:.0%}</b></div>""")
if best == "C" and results["C"]["net_profit"] > 0:
    st.markdown(
        "**Why does C win?** A and B mostly find people who had almost stopped spending, so keeping them "
        "earns little. C looks for customers whose loss would really cost money.")

# ---------- 3. One customer ----------
st.header("3. Look up one customer", anchor="customer")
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
left.html(f"""<div class="verdict {'yes' if r.target else 'no'}">
<div>Option C says</div><div class="big">{'Target' if r.target else 'Skip'}</div>
<div class="row" style="margin-top:.8rem"><span>Chance of leaving</span><b>{r.p_churn:.0%}</b></div>
<div class="row"><span>Expected value</span><b>{pounds(r.ev, 2)}</b></div></div>""")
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
st.header("4. Can you trust this?", anchor="trust")
st.write("These results use the starting values and don't change with the sliders.")
t1, t2, t3, t4, t5 = st.tabs(["Other time periods", "What could go wrong", "Who it works for",
                              "How it was built", "Words explained"])
with t1:
    st.write("The same test was run on five separate 90-day periods. Option C made money in all of them.")
    h = history.assign(policy=history.policy.replace({
        "Check: biggest spenders": "Simple check: biggest spenders",
        "Check: C with recency rule": "Simple check: C without the model"}))
    bars = h[h.policy.isin(POLICIES.values())].assign(
        period=pd.to_datetime(h.test_cutoff).dt.strftime("%d %b %Y"))
    st.altair_chart(alt.Chart(bars).mark_bar().encode(
        x=alt.X("period:N", title="90-day period starting", axis=alt.Axis(labelAngle=0),
                sort=list(bars.period.unique())),
        xOffset="policy:N",
        y=alt.Y("net_profit:Q", title="Net profit (£)", axis=alt.Axis(format=",.0f")),
        color=alt.Color("policy:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(POLICIES.values()),
                                        range=["#5d7073", "#a9babc", TEAL])),
        tooltip=[alt.Tooltip("policy", title="Option"), alt.Tooltip("period", title="Period starting"),
                 alt.Tooltip("net_profit", title="Net profit (£)", format=",.0f")],
    ).properties(height=320), width="stretch")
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
    grid = breakeven.melt("margin", var_name="save", value_name="profit").astype(float)
    grid["label"] = (grid.profit / 1000).map("{:+.1f}k".format)
    base = alt.Chart(grid).encode(
        x=alt.X("save:O", title="Save rate", axis=alt.Axis(format=".0%", labelAngle=0)),
        y=alt.Y("margin:O", title="Profit margin", axis=alt.Axis(format=".0%")))
    top = grid.profit.max()
    a.markdown("**What if the save rate or margin is different?**")
    a.altair_chart((base.mark_rect().encode(
        color=alt.Color("profit:Q", legend=None, scale=alt.Scale(
            domain=[grid.profit.min(), 0, top], range=["#b84a3c", "#141d1f", TEAL],
            interpolate="rgb")),
        tooltip=[alt.Tooltip("profit", title="Net profit (£)", format=",.0f")])
        + base.mark_text(fontSize=12).encode(
            text="label", color=alt.condition(alt.datum.profit > .6 * top, alt.value("#04201d"),
                                              alt.value("#e8f1f0")))).properties(height=300), width="stretch")
    a.caption("Net profit in thousands of pounds for option C's list. Red loses money, teal makes money. "
              "The starting values are 30% margin and 25% save rate.")
    b.markdown("**Did as many leave as the model predicted?**")
    axis = alt.Axis(format=".0%", tickCount=5)
    unit = alt.Scale(domain=[0, 1])
    line = alt.Chart(pd.DataFrame({"v": [0, 1]})).mark_line(strokeDash=[5, 5], color=GREY).encode(
        x=alt.X("v:Q", title="Predicted to leave", scale=unit, axis=axis),
        y=alt.Y("v:Q", title="Really left", scale=unit, axis=axis))
    dots = alt.Chart(reliability).mark_line(point=alt.OverlayMarkDef(size=60)).encode(
        x="predicted:Q", y="actual:Q",
        color=alt.Color("model:N", title=None, legend=alt.Legend(orient="top"), scale=alt.Scale(
            domain=["Logistic regression", "Recency rule"], range=[TEAL, "#a9babc"])),
        tooltip=[alt.Tooltip("model"), alt.Tooltip("predicted", format=".0%"),
                 alt.Tooltip("actual", format=".0%"), alt.Tooltip("customers", format=",")])
    b.altair_chart((line + dots).properties(height=300), width="stretch")
    b.caption("The dashed line is a perfect prediction. Points below it mean the model predicted more "
              "leaving than really happened.")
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
