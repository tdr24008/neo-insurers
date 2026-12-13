"""Outage Actuary: uptime covenant breach pricer (Plan A, region level).

Run from the repo root:  streamlit run app/app.py
"""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

DATA = ROOT / "data"
PROC, EXPLORE = DATA / "processed", DATA / "explore"
PROVIDER = "Crusoe"
BLUE, ORANGE, RED, MUTED, GRID = "#2a78d6", "#eb6834", "#d03b3b", "#898781", "#e1e0d9"

st.set_page_config(page_title="Outage Actuary", page_icon=":material/shield:", layout="wide")


def pct(x, d=0):
    return f"{x:.{d}%}"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Loan terms")
    cov = st.select_slider("Uptime covenant (monthly)", [0.95, 0.97, 0.99, 0.995, 0.999],
                           value=0.99, format_func=lambda v: f"{v:.1%}")
    months = st.slider("Loan term (months)", 3, 36, 12)
    st.header("Assumptions")
    glob = st.toggle("Untagged incidents hit every region", value=True,
                     help="18 of 50 Crusoe incidents name no region. On = treat them as "
                          "fleet-wide (upper bound). Off = ignore them (lower bound).")
    st.caption("Share of a region's capacity lost per incident, by status-page impact label")
    w_minor = st.slider("minor", 0.0, 1.0, 0.2, 0.05)
    w_major = st.slider("major", 0.0, 1.0, 0.5, 0.05)
    w_crit = st.slider("critical", 0.0, 1.0, 0.8, 0.05)
    w_none = st.slider("none", 0.0, 1.0, 0.0, 0.05)

weights = dict(M.IMPACT_W, none=w_none, minor=w_minor, low=w_minor, major=w_major,
               medium=w_major, high=w_major, critical=w_crit)


@st.cache_data
def setup(wkey):
    inc = M.load(PROC / "incidents.csv", weights=dict(wkey))
    params, prior = M.fit(inc)
    links = pd.read_csv(DATA / "raw_csv" / f"{PROVIDER}_incidents.csv")[["name", "shortlink"]]
    return inc, params, prior, links


@st.cache_data
def run(wkey, region, glob, cov, months):
    inc, params, prior, _ = setup(wkey)
    sub = M.region_incidents(inc, PROVIDER, region, glob)
    pp = M.fit_region(sub, prior, params[PROVIDER]["T"])
    sim = M.simulate(pp, thresholds=(cov,), months=months)
    rp = M.replay(inc, PROVIDER, sub)
    return pp, sim, rp, sub


wkey = tuple(sorted(weights.items()))
inc, params, prior, links = setup(wkey)
REGIONS = M.regions(inc, PROVIDER)
fetched = inc["fetched_at"].max().strftime("%Y-%m-%d %H:%M UTC")

# ------------------------------------------------------------------ header
st.title("Outage Actuary")
st.markdown(
    "**A lender financing GPUs in one Crusoe region uses this to decide whether a monthly "
    "uptime covenant is safe, and how much outage risk to price into the loan.**")
st.caption(f"Data: {PROVIDER} public status page (status.crusoecloud.com/api/v2/incidents.json), "
           f"{params[PROVIDER]['n']} incidents over {params[PROVIDER]['T']:.1f} months, "
           f"fetched {fetched}. Maintenance excluded, as SLAs exclude announced maintenance.")

region = st.selectbox("Region financed", REGIONS,
                      index=REGIONS.index("eu-iceland1") if "eu-iceland1" in REGIONS else 0)
pp, sim, rp, sub = run(wkey, region, glob, cov, months)
r = sim[cov]

# ------------------------------------------------------------------ the number
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"P(≥1 breach in {months} months)", pct(r["p_12m"]),
          help="Share of simulated loan terms with at least one month below the covenant")
c1.caption(f"90% interval {pct(r['p_12m_ci'][0])}–{pct(r['p_12m_ci'][1])}")
c2.metric("P(breach in any given month)", pct(r["p_month"]))
c2.caption(f"90% interval {pct(r['p_month_ci'][0])}–{pct(r['p_month_ci'][1])}")
actual = (rp["uptime"] < cov).mean()
c3.metric("Actual months in breach (backtest)", pct(actual),
          help="Replaying this region's real incidents month by month")
c3.caption(f"{int((rp['uptime'] < cov).sum())} of {len(rp)} full months")
c4.metric("Expected SLA credit", pct(sim["sla_credit"], 1),
          help="CoreWeave single-region tiers used as a market benchmark: 10% credit for "
               "95–99% uptime, 25% for 90–95%, 50% below 90%")
c4.caption("of the monthly bill, CoreWeave tiers as benchmark")

with st.expander("How the number is built"):
    st.markdown(f"""
1. **Frequency.** Incidents hitting {region}: n = {pp['n']} over T = {pp['T']:.1f} months.
   Rate λ ~ Gamma(α₀ + n, β₀ + T), where the prior Gamma(α₀ = {prior['alpha']:.2f}, β₀ = {prior['beta']:.3f})
   is fitted by method of moments across 6 providers. Posterior mean λ = {pp['alpha'] / pp['beta']:.2f} per month.
2. **Severity.** log(duration) ~ Normal(μ, σ = {pp['sigma']:.2f}), with μ partially pooled towards the
   all-provider mean ({pp['n_dur']} durations from this region). Median duration e^μ = {np.exp(pp['mu']):.1f} h.
3. **Impact.** Each incident removes a share of capacity set by its label (sidebar: an assumption).
4. **Monte Carlo.** 2,000 draws of λ × 500 simulated months each: N ~ Poisson(λ), sum
   duration × impact, uptime U = 1 − downtime / 720 h. Breach = U < {cov:.1%}.
   P(≥1 breach in {months} months) = 1 − (1 − p)^{months} within each λ draw; the interval is the spread across draws.
""")

# ------------------------------------------------------------------ charts
allow_h = (1 - cov) * 720
left, right = st.columns(2)

with left:
    st.subheader("Backtest: actual monthly downtime")
    st.caption(f"Weighted downtime hours per month from {region}'s real incidents. "
               f"Above the red line ({allow_h:.1f} h) = covenant breached.")
    d = rp.reset_index(names="month").assign(month=lambda x: x["month"].astype(str))
    d["status"] = np.where(d["weighted_down_h"] > allow_h, "Breach", "Within covenant")
    base = alt.Chart(d).encode(x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=-45)))
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.7}).encode(
        y=alt.Y("weighted_down_h:Q", title="Weighted downtime (h)"),
        color=alt.Color("status:N", scale=alt.Scale(domain=["Within covenant", "Breach"],
                                                    range=[BLUE, RED]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("month:O", title="Month"),
                 alt.Tooltip("weighted_down_h:Q", title="Downtime (h)", format=".1f"),
                 alt.Tooltip("uptime:Q", title="Uptime", format=".2%"),
                 alt.Tooltip("status:N", title="Status")])
    rule = alt.Chart(pd.DataFrame({"y": [allow_h]})).mark_rule(color=RED, strokeDash=[4, 3]).encode(y="y:Q")
    st.altair_chart((bars + rule).properties(height=320), width="stretch")

with right:
    st.subheader("Model: simulated monthly downtime")
    st.caption(f"Distribution of {sim['uptime'].size:,} simulated months. "
               f"Share to the right of the red line = P(breach in a month) = {pct(r['p_month'])}.")
    dh = (1 - sim["uptime"].ravel()) * 720
    cap = float(np.quantile(dh, 0.98))
    hist, edges = np.histogram(np.minimum(dh, cap), bins=40, range=(0, cap))
    hd = pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "share": hist / hist.sum()})
    h = alt.Chart(hd).mark_bar(color=BLUE, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("lo:Q", bin="binned", title="Weighted downtime in a month (h), top 2% clipped"),
        x2="hi:Q", y=alt.Y("share:Q", title="Share of months", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("lo:Q", title="From (h)", format=".1f"),
                 alt.Tooltip("hi:Q", title="To (h)", format=".1f"),
                 alt.Tooltip("share:Q", title="Share", format=".1%")])
    st.altair_chart((h + rule).properties(height=320), width="stretch")

# ------------------------------------------------------------------ regions
st.subheader("All regions: model vs actual")
st.caption(f"P(a month breaches the {cov:.1%} covenant). Close agreement means the model "
           "reproduces this provider's history.")
rows = []
for rg in REGIONS:
    p2, s2, r2, sb = run(wkey, rg, glob, cov, months)
    rows.append({"region": rg, "incidents": p2["n"], "Model": s2[cov]["p_month"],
                 "Actual": (r2["uptime"] < cov).mean(), f"P(≥1 in {months}m)": s2[cov]["p_12m"],
                 "SLA credit": s2["sla_credit"]})
reg = pd.DataFrame(rows)
long = reg.melt(id_vars="region", value_vars=["Model", "Actual"], var_name="series", value_name="p")
dots = alt.Chart(long).mark_point(filled=True, size=120, stroke="white", strokeWidth=2).encode(
    y=alt.Y("region:N", title=None, sort=list(reg.sort_values("Model", ascending=False)["region"])),
    x=alt.X("p:Q", title="P(month in breach)", axis=alt.Axis(format="%")),
    color=alt.Color("series:N", scale=alt.Scale(domain=["Model", "Actual"], range=[BLUE, ORANGE]),
                    legend=alt.Legend(orient="top", title=None)),
    shape=alt.Shape("series:N", scale=alt.Scale(domain=["Model", "Actual"],
                                                range=["circle", "diamond"]), legend=None),
    tooltip=["region", "series", alt.Tooltip("p:Q", format=".0%")])
lines = alt.Chart(reg).mark_rule(color=GRID, strokeWidth=2).encode(
    y=alt.Y("region:N", sort=list(reg.sort_values("Model", ascending=False)["region"])),
    x="Model:Q", x2="Actual:Q")
cl, cr = st.columns([3, 2])
cl.altair_chart((lines + dots).properties(height=40 * len(reg) + 40), width="stretch")
cr.dataframe(reg.style.format({"Model": "{:.0%}", "Actual": "{:.0%}",
                               f"P(≥1 in {months}m)": "{:.0%}", "SLA credit": "{:.1%}"}),
             hide_index=True, width="stretch")

# ------------------------------------------------------------------ incidents
st.subheader(f"Underlying incidents: {region}")
t = sub.merge(links, left_on="title", right_on="name", how="left")
t["regions"] = t["regions"].map(lambda r: ", ".join(r) or "(untagged: assumed fleet-wide)")
t = t.sort_values("start", ascending=False)[
    ["start", "title", "impact", "w", "duration_h", "regions", "shortlink", "fetched_at"]]
st.dataframe(t, hide_index=True, width="stretch", column_config={
    "start": st.column_config.DatetimeColumn("Start (UTC)", format="YYYY-MM-DD HH:mm"),
    "w": st.column_config.NumberColumn("Impact weight", format="%.2f"),
    "duration_h": st.column_config.NumberColumn("Duration (h)", format="%.1f"),
    "shortlink": st.column_config.LinkColumn("Source", display_text="status page"),
    "fetched_at": st.column_config.DatetimeColumn("Fetched", format="YYYY-MM-DD HH:mm")})

# ------------------------------------------------------------------ cross-check
with st.expander("Independent check: measured uptime (RunPod, Together AI)"):
    mu = pd.read_csv(EXPLORE / "monthly_uptime.csv")
    s = mu.groupby("provider")["uptime"].agg(
        component_months="size", below=lambda x: (x < cov).mean(), worst="min").reset_index()
    s[f"P(≥1 in {months}m) per component"] = 1 - (1 - s["below"]) ** months
    st.caption("Better Stack status pages publish measured daily downtime per component "
               "(monitor data, not self-reported incidents). Full months only, last 90 days. "
               f"Source: uptime.runpod.io/index.json, status.together.ai/index.json, fetched {fetched}.")
    st.dataframe(s.rename(columns={"below": f"Months < {cov:.1%}"}).style.format(
        {f"Months < {cov:.1%}": "{:.1%}", "worst": "{:.2%}",
         f"P(≥1 in {months}m) per component": "{:.0%}"}), hide_index=True)

st.caption("Assumptions: impact weights (sidebar); untagged incidents fleet-wide or ignored "
           "(sidebar); 720 h month; incidents independent given λ; durations capped at one month. "
           "Hacker News cross-check found no overlap with official incidents, so no "
           "under-reporting correction is applied.")
