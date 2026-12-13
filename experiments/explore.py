"""Part 1 of PLAN.md: explore the outage data. Prints answers to 1.1-1.5.

Run:  python experiments/explore.py   (writes data/explore/*.csv for the demo)
"""
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, EXPLORE = ROOT / "data" / "processed", ROOT / "data" / "explore"
EXPLORE.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 70)

inc = pd.read_csv(PROC / "incidents.csv", parse_dates=["start", "end", "fetched_at"])
NOW = inc["fetched_at"].max()
MONTH_D = 30.44


def h(t):
    print(f"\n{'=' * 8} {t} {'=' * (60 - len(t))}")


# ---------------------------------------------------------------- 1.1 Coverage
h("1.1 Coverage")
cov = inc.groupby("provider").agg(
    n=("title", "size"),
    maint=("is_maintenance", "sum"),
    with_end=("end", lambda s: s.notna().sum()),
    first=("start", "min"),
    last=("start", "max"))
cov["T_months"] = ((NOW - cov["first"]).dt.days / MONTH_D).round(2)
cov["censored"] = cov["n"] - cov["with_end"]
print(cov.to_string())
print(f"\nfetched_at = {NOW}. T = first incident -> fetch time. "
      "Statuspage caps at 50 incidents, so T is short for busy providers.")

ops = inc[~inc["is_maintenance"]].copy()

# --------------------------------------------------------------- 1.2 Frequency
h("1.2 Frequency (non-maintenance)")
freq = []
for p, g in ops.groupby("provider"):
    first = cov.loc[p, "first"]
    # whole calendar months inside the window; drop the partial first month
    months = pd.period_range(first.to_period("M"), NOW.to_period("M"), freq="M")
    counts = g["start"].dt.tz_localize(None).dt.to_period("M").value_counts().reindex(months, fill_value=0)
    full = counts.iloc[1:] if len(counts) > 2 else counts
    freq.append(dict(provider=p, n=len(g), T=cov.loc[p, "T_months"],
                     rate_per_month=round(len(g) / cov.loc[p, "T_months"], 2),
                     n_months=len(full), mean=round(full.mean(), 2), var=round(full.var(), 2),
                     disp=round(full.var() / full.mean(), 2) if full.mean() else np.nan,
                     series=" ".join(map(str, counts.values))))
freq = pd.DataFrame(freq).set_index("provider")
print(freq.to_string())
print("disp = var/mean of full monthly counts; >>1 means clustering -> negative binomial")

# ---------------------------------------------------------------- 1.3 Severity
h("1.3 Severity: impact labels")
print(pd.crosstab(ops["provider"], ops["impact"].fillna("(none given)")).to_string())

h("1.3 Severity: durations (h)")
d = ops.dropna(subset=["duration_h"])
d = d[d["duration_h"] > 0]
sev = d.groupby("provider")["duration_h"].agg(
    n="size", median="median", p90=lambda s: s.quantile(0.9), max="max",
    mean_log=lambda s: np.log(s).mean(), sd_log=lambda s: np.log(s).std(),
    skew_log=lambda s: pd.Series(np.log(s)).skew()).round(2)
print(sev.to_string())
print("skew_log near 0 -> lognormal is fine")

h("1.3 Longest five incidents (non-maintenance)")
top = d.nlargest(5, "duration_h")[["provider", "title", "impact", "start", "duration_h", "source"]]
print(top.to_string(index=False))
top.to_csv(EXPLORE / "longest.csv", index=False)

# ------------------------------------------------------------------- 1.4 Scope
h("1.4 Scope: top components / regions")
comp = (ops.dropna(subset=["components"]).assign(c=lambda x: x["components"].str.split("; "))
        .explode("c").groupby(["provider", "c"]).size().rename("n").reset_index()
        .sort_values(["provider", "n"], ascending=[True, False]).groupby("provider").head(5))
print(comp.to_string(index=False))

REGION = re.compile(r"\b([A-Z]{2,3}-[A-Z]+-\d{1,2}[A-Z]?|[a-z]{2}-[a-z]+\d?(?:-\d)?|RDU\d[A-Z]?)\b")
ops["regions"] = ops["title"].fillna("").str.findall(REGION).map(lambda r: "; ".join(sorted(set(r))))
reg = ops[ops["regions"] != ""].groupby("provider").size()
print("\nIncidents naming a region in title:\n", reg.to_string())

h("1.4 Scope: keyword counts in titles (all rows incl. maintenance)")
KW = ["power", "cooling", "network", "storage", "gpu", "degraded", "api", "login", "elevated error"]
kw = pd.DataFrame({k: inc["title"].str.lower().str.contains(k, na=False) for k in KW})
kw["provider"] = inc["provider"]
print(kw.groupby("provider").sum().to_string())

# --------------------------------------------------------- 1.5 Crowd signal (HN)
h("1.5 Crowd signal: HN")
hn = pd.read_csv(PROC / "hn.csv", parse_dates=["created_at"])
hn["t"] = hn["text"].fillna("").map(html.unescape).str.lower()
MUST = {  # filter obvious false positives
    "CoreWeave": r"coreweave",
    "Lambda": r"lambda ?labs|lambda cloud|lambdalabs|lambda\.ai",
    "RunPod": r"runpod",
    "Crusoe": r"crusoe",
    "Together AI": r"together\.ai|togetherai|together ai (api|inference|endpoint|status|is down|outage)",
}
OUT = r"\bdown\b|outage|incident|unavailable|degraded|status page|not working|503|502"
hn["keep"] = [bool(re.search(MUST.get(p, "$^"), t)) and bool(re.search(OUT, t))
              for p, t in zip(hn["provider"], hn["t"])]
print(hn.groupby("provider")["keep"].agg(raw="size", kept="sum").to_string())
hk = hn[hn["keep"]].sort_values("created_at")

# cluster HN hits within 6 h into events
WIN = pd.Timedelta(hours=6)
ev = []
for p, g in hk.groupby("provider"):
    last, cur = None, None
    for t in g["created_at"]:
        if last is None or t - last > WIN:
            cur = dict(provider=p, start=t, hits=0)
            ev.append(cur)
        cur["hits"] += 1
        last = t
ev = pd.DataFrame(ev)

cr = []
for p in sorted(set(ops["provider"]) & set(MUST)):
    s = ops[ops["provider"] == p]
    lo = s["start"].min()
    e = ev[(ev["provider"] == p) & (ev["start"] >= lo)] if len(ev) else ev
    matched = [bool(len(e) and ((e["start"] - t).abs() <= WIN).any()) for t in s["start"]]
    n_S, n_C, m = len(s), len(e), int(sum(matched))
    N_hat = (n_S + 1) * (n_C + 1) / (m + 1) - 1
    cr.append(dict(provider=p, n_S=n_S, n_C=n_C, m=m, N_hat_chapman=round(N_hat, 1),
                   capture_p=round(n_S / N_hat, 2) if N_hat else np.nan,
                   viable=m >= 3))
    if m:
        print(f"\n{p} matches:")
        print(s.loc[matched, ["start", "title"]].to_string(index=False))
cr = pd.DataFrame(cr)
print("\n", cr.to_string(index=False))
cr.to_csv(EXPLORE / "capture_recapture.csv", index=False)
hk[["provider", "created_at", "text", "url"]].to_csv(EXPLORE / "hn_filtered.csv", index=False)

# -------------------------------------------- bonus: real monthly uptime (Better Stack)
h("Bonus: measured monthly uptime per component (Better Stack daily history)")
ds = pd.read_csv(PROC / "daily_status.csv", parse_dates=["day"])
ds["month"] = ds["day"].dt.to_period("M")
mu = ds.groupby(["provider", "component", "month"]).agg(
    days=("day", "size"), down_s=("downtime_duration", "sum"))
mu = mu[mu["days"] >= 28]  # full months only
mu["uptime"] = 1 - mu["down_s"] / (mu["days"] * 86400)
summ = mu.groupby("provider")["uptime"].agg(
    component_months="size",
    below_99_9=lambda s: (s < 0.999).mean(), below_99_5=lambda s: (s < 0.995).mean(),
    below_99=lambda s: (s < 0.99).mean(), worst="min").round(3)
print(summ.to_string())
print("\nWorst component-months:")
print(mu.sort_values("uptime").head(8).round(4).to_string())
mu.reset_index().to_csv(EXPLORE / "monthly_uptime.csv", index=False)
