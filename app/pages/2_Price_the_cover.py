"""Price a parametric outage cover on one Crusoe region, off the same posterior as the pricer."""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import model as M  # noqa: E402

PROVIDER = "Crusoe"
BLUE, ORANGE, RED, MUTED, GRID = "#2a78d6", "#eb6834", "#d03b3b", "#898781", "#e1e0d9"

st.set_page_config(page_title="Price the cover", page_icon=":material/payments:", layout="wide")


@st.cache_data
def fitted():
    inc = M.load()
    params, prior = M.fit(inc)
    return inc, params, prior


@st.cache_data
def quote(region, glob, rate, wait, lim_m, lim_y, load, expense):
    inc, params, prior = fitted()
    sub = M.region_incidents(inc, PROVIDER, region, glob)
    pp = M.fit_region(sub, prior, params[PROVIDER]["T"])
    cl = M.cover_losses(pp, rate, wait, lim_m, lim_y)
    pr = M.price(cl["annual"], lim_y, load, expense)
    bt, last12 = M.cover_backtest(M.replay(inc, PROVIDER, sub), rate, wait, lim_m, lim_y)
    return pp, cl, pr, bt, last12


inc, params, prior = fitted()
REGIONS = M.regions(inc, PROVIDER)
fetched = inc["fetched_at"].max()

st.title("Price the cover")
st.markdown(
    "**An insurer quoting parametric outage cover on a financed GPU cluster uses this to set "
    "the premium: expected payout from the fitted model, plus a load for the volatility.**")
st.caption(f"Same posterior as the covenant pricer — {PROVIDER} public status page, "
           f"{params[PROVIDER]['n']} incidents over {params[PROVIDER]['T']:.1f} months, "
           f"fetched {fetched:%Y-%m-%d %H:%M} UTC.")

# ------------------------------------------------------------------ the slip
with st.sidebar:
    st.header("Policy terms")
    region = st.selectbox("Region covered", REGIONS,
                          index=REGIONS.index("us-east2") if "us-east2" in REGIONS else 0)
    gpus = st.number_input("GPUs covered", 64, 20000, 1024, 64)
    gpu_rate = st.number_input("$ per GPU-hour", 0.10, 20.0, 3.02, 0.01,
                               help="Ornn H100 SXM global index, 2026-12-12")
    wait = st.select_slider("Waiting period (hours)", [1.0, 2.0, 4.0, 6.0, 8.0, 12.0], 2.0,
                            help="Parametrix writes 1 h, AIG's 2026 cloud endorsement 2 h; "
                                 "conventional business interruption is 6-12 h or more.")
    lim_m = st.number_input("Limit per month ($)", 50_000, 10_000_000, 1_000_000, 50_000)
    lim_y = st.number_input("Annual aggregate limit ($)", 100_000, 20_000_000, 3_000_000, 100_000)
    st.header("Loadings")
    load = st.slider("Risk load (x std dev)", 0.0, 1.0, 0.25, 0.05,
                     help="Standard-deviation principle: premium = (E[L] + load x sd) / (1 - expense)")
    expense = st.slider("Expense and capital ratio", 0.0, 0.5, 0.25, 0.05)
    glob = st.toggle("Untagged incidents hit every region", value=False,
                     help="On = treat the 18 untagged incidents as fleet-wide (upper bound).")

rate = gpus * gpu_rate
pp, cl, pr, bt, last12 = quote(region, glob, rate, wait, lim_m, lim_y, load, expense)
annual_rev = rate * 8760

st.info(f"**The slip.** Pay **\\${rate:,.0f} per hour** of weighted downtime in **{region}** "
        f"beyond a **{wait:.0f}-hour** waiting period, capped at **\\${lim_m:,.0f}** per month "
        f"and **\\${lim_y:,.0f}** for the year. The hourly rate is the cluster's own revenue "
        f"rate: {gpus:,} GPUs x \\${gpu_rate:.2f}/GPU-hr.")

# ------------------------------------------------------------------ the number
c1, c2, c3, c4 = st.columns(4)
c1.metric("Technical premium", f"${pr['technical']:,.0f}")
c1.caption(f"{pr['technical'] / annual_rev:.2%} of the cluster's annual revenue")
c2.metric("Rate on line", f"{pr['rol']:.1%}")
c2.caption(f"premium / ${lim_y:,.0f} limit")
c3.metric("Pure premium (expected payout)", f"${pr['expected']:,.0f}")
c3.caption(f"x{pr['multiple']:.2f} to technical")
c4.metric("P(any payout in 12 months)", f"{cl['p_year']:.0%}")
c4.caption(f"{cl['paid_months']:.1f} paying months per year on average")

with st.expander("How the premium is built", expanded=False):
    st.markdown(f"""
1. **Same model as the covenant pricer.** λ ~ Gamma({pp['alpha']:.2f}, {pp['beta']:.2f}) for
   {region} (n = {pp['n']} incidents, T = {pp['T']:.1f} months); log-duration ~
   Normal({pp['mu']:.2f}, {pp['sigma']:.2f}); each incident removes a share of capacity by impact label.
2. **Apply the policy to every simulated month.** payout = min(limit,
   max(0, downtime − {wait:.0f} h) × \\${rate:,.0f}), summed over 12 months and capped at the
   annual aggregate. {len(cl['annual']):,} simulated policy years.
3. **Pure premium** = mean annual payout = **\\${pr['expected']:,.0f}**
   (sd \\${pr['sd']:,.0f} — the volatility is {pr['sd'] / max(pr['expected'], 1):.1f}x the mean, which is why
   a load is needed at all).
4. **Technical premium** = (E[L] + {load:.2f} × sd) / (1 − {expense:.0%})
   = (\\${pr['expected']:,.0f} + \\${pr['risk_load']:,.0f}) / {1 - expense:.2f} = **\\${pr['technical']:,.0f}**.
5. **Tail.** 99th percentile year \\${pr['q99']:,.0f}; TVaR(99%) **\\${pr['tvar99']:,.0f}** — the
   capital this layer asks for, {pr['tvar99'] / max(pr['technical'], 1):.0f}x the premium.
""")

# ------------------------------------------------------------------ distribution
left, right = st.columns([3, 2])
with left:
    st.subheader("Distribution of the annual payout")
    a = cl["annual"]
    zero = float((a == 0).mean())
    pos = a[a > 0]
    hist, edges = np.histogram(pos, bins=40)
    hd = pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "share": hist / len(a)})
    bars = alt.Chart(hd).mark_bar(color=BLUE).encode(
        x=alt.X("lo:Q", bin="binned", title="Payout in a policy year ($)",
                axis=alt.Axis(format="$,.0s")), x2="hi:Q",
        y=alt.Y("share:Q", title="Share of years", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("lo:Q", title="From", format="$,.0f"),
                 alt.Tooltip("hi:Q", title="To", format="$,.0f"),
                 alt.Tooltip("share:Q", title="Share", format=".2%")])
    marks = pd.DataFrame({"x": [pr["expected"], pr["technical"], pr["tvar99"]],
                          "lab": ["Pure premium", "Technical premium", "TVaR 99%"]})
    rules = alt.Chart(marks).mark_rule(strokeDash=[4, 3], strokeWidth=2).encode(
        x="x:Q", color=alt.Color("lab:N", scale=alt.Scale(
            domain=["Pure premium", "Technical premium", "TVaR 99%"],
            range=[ORANGE, RED, MUTED]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["lab:N", alt.Tooltip("x:Q", format="$,.0f")])
    st.altair_chart((bars + rules).properties(height=320), width="stretch")
    st.caption(f"{zero:.0%} of simulated years pay nothing; the bars are the {1 - zero:.0%} that do. "
               f"A long right tail on a small mean is exactly what the risk load is charging for.")

with right:
    st.subheader("Backtest: what it would have paid")
    paid = bt[bt["payout"] > 0]
    st.caption(f"Applying these exact terms to {region}'s real incident history, month by month.")
    st.dataframe(bt.reset_index(names="month").assign(month=lambda x: x["month"].astype(str))
                 .sort_values("month", ascending=False).head(14),
                 hide_index=True, width="stretch", column_config={
                     "month": "Month",
                     "weighted_down_h": st.column_config.NumberColumn("Downtime (h)", format="%.1f"),
                     "uptime": st.column_config.NumberColumn("Uptime", format="percent"),
                     "payout": st.column_config.NumberColumn("Payout", format="dollar")})
    st.metric("Paid in the last 12 months (actual)", f"${last12:,.0f}")
    st.caption(f"{len(paid)} paying month(s) in {len(bt)} months of history. "
               f"Model says {cl['p_month']:.1%} of months pay; history says "
               f"{(bt['payout'] > 0).mean():.1%}.")

# ------------------------------------------------------------------ benchmark
st.subheader("Does this quote look like the real market?")
bm = pd.DataFrame([
    ["This quote", f"${pr['technical']:,.0f}", f"${lim_y:,.0f}", f"{wait:.0f} h", f"{pr['rol']:.1%}"],
    ["Parametrix (cloud downtime)", "$10k – $500k", "$100k – $5m (to $10m)", "1 h", "—"],
    ["AIG parametric cloud endorsement (2026)", "—", "—", "2 h, no retention", "—"],
    ["Conventional business interruption", "—", "—", "6 – 12 h (CBI 24 – 72 h)", "—"],
], columns=["Market reference", "Annual premium", "Limit", "Waiting period", "Rate on line"])
st.dataframe(bm, hide_index=True, width="stretch")
st.caption(
    "Benchmarks are public reporting on live products, not quotes: Parametrix premiums run "
    "$10k–$500k a year for $100k–$5m limits on a 1-hour waiting period (TechCrunch, Artemis); "
    "AIG launched a 2-hour-waiting-period parametric cloud outage endorsement in 2026 "
    "(Insurance Business); Parametrix placed the first LLM downtime cover in Nov 2026 "
    "(The Insurer). Parametric pricing convention: rate on line cannot fall below the "
    "probability of trigger (hyperexponential); cat risk loads commonly run 1.6–2.3x expected "
    "loss, and this quote is at "
    f"{pr['multiple']:.1f}x.")

st.caption(
    f"Assumptions: payouts are parametric on the provider's own published downtime, so no loss "
    f"adjustment and no basis-risk credit is taken; impact weights set capacity lost per "
    f"incident; 720 h month; incidents independent given λ; the GPU hourly rate is the Ornn "
    f"H100 SXM public index ($\u200b{gpu_rate:.2f}, 2026-12-12) and sets the payout rate, not a "
    f"measured revenue figure. Premium formula and loadings are on screen and adjustable.")
