"""Case study: the October 2026 Crusoe facility failure. Why this risk needs insuring."""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))
import model as M  # noqa: E402

DATA = ROOT / "data"
PROVIDER = "Crusoe"
BLUE, ORANGE, RED, MUTED, GRID = "#2a78d6", "#eb6834", "#d03b3b", "#898781", "#e1e0d9"

st.set_page_config(page_title="The event", page_icon=":material/bolt:", layout="wide")


@st.cache_data
def load():
    inc = M.load()
    raw = pd.read_csv(DATA / "raw_csv" / f"{PROVIDER}_incidents.csv")
    upd = pd.read_csv(DATA / "raw_csv" / f"{PROVIDER}_incident_updates.csv")
    return inc, raw, upd


inc, raw, upd = load()
fetched = inc["fetched_at"].max()
cr = inc[(inc["provider"] == PROVIDER) & ~inc["is_maintenance"]].dropna(subset=["end"])
year = cr[cr["start"] >= fetched - pd.Timedelta(days=365)].copy()
year["lost_h"] = year["duration_h"] * year["w"]

st.title("One event is the whole year's risk")
st.markdown(
    "**The pricer says a sub-99% month is likely. This is what one actually looked like: a real "
    "physical failure at a real data centre, on the provider's own public record.**")
st.caption(f"Source: {PROVIDER} status page (status.crusoecloud.com/api/v2/incidents.json), "
           f"{len(year)} resolved non-maintenance incidents in the 12 months to "
           f"{fetched:%Y-%m-%d}, fetched {fetched:%Y-%m-%d %H:%M} UTC.")

# pick the event: critical label first, then longest
order = year.sort_values(["impact", "duration_h"],
                         key=lambda c: c.eq("critical") if c.name == "impact" else c,
                         ascending=False)
choices = order.head(6)
labels = [f"{r.start:%Y-%m-%d} · {r.title[:62]} · {r.impact} · {r.duration_h:.0f} h"
          for r in choices.itertuples()]
pick = st.selectbox("Incident", range(len(labels)), format_func=lambda i: labels[i])
e = choices.iloc[pick]
region = (e["regions"] or ["(untagged)"])[0]
link = raw.loc[raw["name"] == e["title"], "shortlink"]
rid = raw.loc[raw["name"] == e["title"], "id"]

# ------------------------------------------------------------------ the event
st.subheader(e["title"])
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Impact (provider's own label)", e["impact"])
c2.metric("Duration", f"{e['duration_h']:.1f} h")
c3.metric("Region", region)
c4.metric("Started (UTC)", f"{e['start']:%Y-%m-%d %H:%M}")
c5.metric("Resolved (UTC)", f"{e['end']:%Y-%m-%d %H:%M}")
if len(link):
    st.caption(f"Provider's incident record: {link.iloc[0]}")

# ------------------------------------------------------------- downtime budget
st.subheader("What it did to the covenant")
days = e["end"].days_in_month
budgets = {"99.9%": 0.001, "99.5%": 0.005, "99%": 0.01, "97%": 0.03}
bud = pd.DataFrame([{"covenant": k, "budget_h": v * days * 24,
                     "event_h": e["duration_h"], "x": e["duration_h"] / (v * days * 24)}
                    for k, v in budgets.items()])
b1, b2 = st.columns([2, 3])
with b1:
    st.dataframe(bud.rename(columns={"covenant": "Monthly covenant", "budget_h": "Downtime allowed (h)",
                                     "event_h": "This event (h)", "x": "Budget used"}).style.format(
        {"Downtime allowed (h)": "{:.1f}", "This event (h)": "{:.1f}", "Budget used": "{:.0f}x"}),
        hide_index=True, width="stretch")
    st.caption(f"A {days}-day month. One incident spends the entire monthly allowance "
               f"{bud['x'].iloc[2]:.0f} times over at a 99% covenant.")
with b2:
    sub = M.region_incidents(inc, PROVIDER, region, include_global=False) \
        if region != "(untagged)" else None
    rp = M.replay(inc, PROVIDER, sub)
    d = rp.reset_index(names="month").assign(month=lambda x: x["month"].astype(str))
    d["status"] = np.where(d["uptime"] < 0.99, "Below 99%", "At or above 99%")
    bars = alt.Chart(d).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("uptime:Q", title="Monthly uptime",
                scale=alt.Scale(domain=[min(0.88, float(d["uptime"].min()) - 0.01), 1.0]),
                axis=alt.Axis(format="%")),
        color=alt.Color("status:N", scale=alt.Scale(domain=["At or above 99%", "Below 99%"],
                                                    range=[BLUE, RED]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("month:O", title="Month"),
                 alt.Tooltip("uptime:Q", title="Uptime", format=".2%"),
                 alt.Tooltip("weighted_down_h:Q", title="Downtime (h)", format=".1f")])
    rule = alt.Chart(pd.DataFrame({"y": [0.99]})).mark_rule(
        color=RED, strokeDash=[4, 3]).encode(y="y:Q")
    st.altair_chart((bars + rule).properties(height=300), width="stretch")
    st.caption(f"Monthly uptime in **{region}** from its own incidents. Mean "
               f"{rp['uptime'].mean():.2%} — underwriting on the average hides the one month "
               f"that matters. Impact weights from the model (critical = 0.8 of capacity).")

# ------------------------------------------------------------------ timeline
if len(rid):
    tl = upd[upd["incident_id"] == rid.iloc[0]].sort_values("created_at")
    if len(tl):
        st.subheader(f"The provider's own updates ({len(tl)})")
        st.caption("Verbatim from the status page. This is a physical facility failure, not a "
                   "software blip — the kind of risk that does not get engineered away.")
        for _, u in tl.iterrows():
            with st.expander(f"{u['created_at'][:16].replace('T', ' ')} UTC · {u['status']}",
                             expanded=u["status"] == "investigating"):
                st.write(u["body"])

# ------------------------------------------------------------------ the money
st.subheader("What the contract paid, and what it did not")
m1, m2, m3 = st.columns(3)
gpus = m1.number_input("GPUs financed in the region", 64, 20000, 1024, 64)
rate = m2.number_input("$ per GPU-hour", 0.10, 20.0, 3.02, 0.01,
                       help="Ornn H100 SXM global index, $3.02/GPU-hr, 2026-12-12 "
                            "(ornn.ai public index, no key)")
hours = days * 24
bill = gpus * hours * rate
tier = next(c for u, c in M.SLA if (1 - e["duration_h"] * e["w"] / hours) >= u)
credit = bill * tier
m3.metric("SLA credit owed on this month", f"${credit:,.0f}",
          help="CoreWeave single-region tiers as benchmark: 10% credit for 95-99% uptime, "
               "25% for 90-95%, 50% below 90%")
st.markdown(f"""
- The cluster bills **\\${bill:,.0f}** for the month ({gpus:,} GPUs x {hours} h x \\${rate:.2f}).
- Weighted downtime {e['duration_h'] * e['w']:.0f} h puts the month at
  **{1 - e['duration_h'] * e['w'] / hours:.2%}** uptime, a **{tier:.0%}** SLA credit:
  **\\${credit:,.0f}** of revenue the operator must hand back for one event.
- The credit is a **discount on a bill, not a payout**. It does not cover the loan payment,
  the customer that leaves, or the hours themselves. It is capped at 50% and pays nothing
  for the first 1% of downtime.
- **That is the gap.** The debt service does not pause for a cooling failure in Ohio.
""")
st.caption(f"Assumptions: impact weight {e['w']:.1f} for a '{e['impact']}' incident; "
           f"{hours} h month; CoreWeave SLA tiers as the market benchmark; GPU rate from the "
           f"Ornn public index. Price it on the next page.")
