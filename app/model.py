"""Plan A: uptime covenant breach pricer. Closed-form Bayes + NumPy Monte Carlo (no MCMC).

fit(inc)                -> per-provider posterior params
simulate(params, prov)  -> monthly uptime draws + breach probabilities
replay(inc, prov)       -> actual monthly uptime implied by the incidents (backtest / Plan C)
cover_losses(pp, ...)   -> simulated payouts of a parametric downtime cover
price(losses, ...)      -> pure premium, technical premium and rate on line for that cover
"""
from pathlib import Path

import numpy as np
import pandas as pd

INCIDENTS = Path(__file__).resolve().parents[1] / "data" / "processed" / "incidents.csv"

MONTH_H = 720.0            # 30-day month (43,200 min), as in PLAN.md
MONTH_D = 30.44
# ASSUMPTION (shown on screen): share of capacity an incident takes out, by impact label
IMPACT_W = {"none": 0.0, "minor": 0.2, "low": 0.2, "major": 0.5, "medium": 0.5,
            "high": 0.5, "critical": 0.8}
DEFAULT_W = 0.5            # unlabeled (CoreWeave "incident", RunPod "manual", missing)
# CoreWeave single-region SLA credit tiers
SLA = [(0.99, 0.0), (0.95, 0.10), (0.90, 0.25), (0.0, 0.50)]


REGION_RE = r"\b((?:us|eu|ca|ap)-[a-z]+\d)\b"   # Crusoe-style region names


def load(path=INCIDENTS, weights=None, default_w=DEFAULT_W):
    inc = pd.read_csv(path, parse_dates=["start", "end", "fetched_at"])
    inc["w"] = inc["impact"].astype(str).str.lower().map(weights or IMPACT_W).fillna(default_w)
    inc["regions"] = ((inc["components"].fillna("") + " " + inc["title"].fillna(""))
                      .str.lower().str.findall(REGION_RE).map(lambda r: sorted(set(r))))
    return inc


def regions(inc, provider):
    s = inc[(inc["provider"] == provider) & ~inc["is_maintenance"]]
    return sorted(set().union(*map(set, s["regions"])))


def region_incidents(inc, provider, region, include_global=True):
    """Incidents tagged with `region`; plus untagged ones (assumed fleet-wide) if include_global."""
    s = inc[(inc["provider"] == provider) & ~inc["is_maintenance"]]
    hit = s["regions"].map(lambda r: region in r or (include_global and not r))
    return s[hit]


def fit_region(sub, prior, T):
    """Posterior for one region: pooled Gamma prior on rate, Normal-Normal on log-duration mean."""
    lg = np.log(sub.loc[sub["duration_h"] > 0, "duration_h"])
    k, s2 = len(lg), prior["sigma"] ** 2
    mu = ((prior["mu0"] / prior["tau2"] + lg.sum() / s2) / (1 / prior["tau2"] + k / s2)
          if k else prior["mu0"])
    w = sub["w"].to_numpy()
    return dict(n=len(sub), T=T, alpha=prior["alpha"] + len(sub), beta=prior["beta"] + T,
                mu=mu, sigma=prior["sigma"], n_dur=k,
                weights=w if len(w) else np.array([DEFAULT_W]))


def fit(inc):
    now = inc["fetched_at"].max()
    ops = inc[~inc["is_maintenance"]]
    g = ops.groupby("provider")
    T = ((now - g["start"].min()).dt.days / MONTH_D).clip(lower=1.0)
    n = g.size()
    # frequency prior: Gamma(a, b) by method of moments on provider rates
    r = n / T
    m, v = r.mean(), r.var()
    a, b = m * m / v, m / v
    # severity: log-duration Normal, partial pooling of mu_i (Normal-Normal)
    ld = np.log(ops.loc[ops["duration_h"] > 0].set_index("provider")["duration_h"])
    stats = ld.groupby(level=0).agg(["mean", "var", "size"])
    mu0 = stats["mean"].mean()
    tau2 = max(stats["mean"].var() - (stats["var"] / stats["size"]).mean(), 0.05)
    sigma2 = ld.groupby(level=0).var().mean()
    out = {}
    for p in n.index:
        if p in stats.index:
            k = stats.loc[p, "size"]
            prec = 1 / tau2 + k / sigma2
            mu = (mu0 / tau2 + stats.loc[p, "mean"] * k / sigma2) / prec
            n_dur = int(k)
        else:
            mu, n_dur = mu0, 0
        w = ops.loc[ops["provider"] == p, "w"].to_numpy()
        out[p] = dict(n=int(n[p]), T=float(T[p]), alpha=a + n[p], beta=b + T[p],
                      mu=mu, sigma=np.sqrt(sigma2), n_dur=n_dur, weights=w)
    prior = dict(alpha=a, beta=b, mu0=mu0, tau2=tau2, sigma=np.sqrt(sigma2))
    return out, prior


def downtime(pp, S=2000, M=500, seed=0):
    """S posterior draws of lambda x M simulated months: weighted downtime hours, shape (S, M)."""
    rng = np.random.default_rng(seed)
    lam = rng.gamma(pp["alpha"], 1 / pp["beta"], S)
    N = rng.poisson(lam[:, None], (S, M))
    tot = N.sum()
    dur = np.minimum(np.exp(rng.normal(pp["mu"], pp["sigma"], tot)), MONTH_H)
    w = rng.choice(pp["weights"], tot)
    month_id = np.repeat(np.arange(S * M), N.ravel())
    down = np.bincount(month_id, weights=dur * w, minlength=S * M).reshape(S, M)
    return np.minimum(down, MONTH_H), lam


def simulate(pp, thresholds=(0.999, 0.995, 0.99), S=2000, M=500, months=12, seed=0):
    """S posterior draws of lambda, M simulated months each."""
    down, lam = downtime(pp, S, M, seed)
    U = 1 - down / MONTH_H
    res = {"uptime": U, "lambda": lam}
    for t in thresholds:
        p = (U < t).mean(axis=1)                          # monthly breach prob per draw
        p12 = 1 - (1 - p) ** months
        res[t] = dict(p_month=p.mean(), p_month_ci=np.quantile(p, [0.05, 0.95]),
                      p_12m=p12.mean(), p_12m_ci=np.quantile(p12, [0.05, 0.95]))
    credit = np.select([U >= c for c, _ in SLA], [x for _, x in SLA])
    res["sla_credit"] = credit.mean()
    return res


def replay(inc, provider, sub=None):
    """Actual weighted downtime per calendar month from incidents (no maintenance).
    Pass `sub` to replay a subset (e.g. one region) over the provider's window."""
    if sub is None:
        sub = inc[(inc["provider"] == provider) & ~inc["is_maintenance"]]
    s = sub.dropna(subset=["end"])
    first = inc.loc[inc["provider"] == provider, "start"].min().tz_localize(None).to_period("M")
    rows = []
    for _, r in s.iterrows():
        # split each incident across the months it spans
        t = r["start"]
        while t < r["end"]:
            m_end = (t + pd.offsets.MonthBegin(1)).normalize()
            seg_end = min(m_end, r["end"])
            rows.append((t.tz_localize(None).to_period("M"),
                         (seg_end - t).total_seconds() / 3600 * r["w"]))
            t = seg_end
    last = inc["fetched_at"].max().tz_localize(None).to_period("M")
    months = pd.period_range(first, last, freq="M")[1:-1]       # full months only
    down = pd.DataFrame(rows, columns=["month", "h"]).groupby("month")["h"].sum() if rows \
        else pd.Series(dtype=float)
    down = down.reindex(months, fill_value=0.0)
    days = np.array([m.days_in_month for m in months])
    return pd.DataFrame({"weighted_down_h": down.round(2),
                         "uptime": (1 - np.minimum(down.values, days * 24) / (days * 24)).round(5)})


# ------------------------------------------------- parametric downtime cover (Plan A+)
def cover_losses(pp, rate, waiting_h=2.0, limit_month=None, limit_year=None,
                 months=12, S=2000, M=504, seed=1):
    """Payouts of a parametric outage cover, simulated on the same posterior as simulate().

    Trigger: weighted downtime in a calendar month above `waiting_h` hours. Real cloud
             downtime policies use a waiting period of 1 h (Parametrix) to 2 h (AIG's 2026
             endorsement), against 6-12 h for conventional business interruption.
    Payout:  `rate` per hour of downtime beyond the waiting period -- the insured nominates
             the hourly rate -- capped at `limit_month` per month and `limit_year` for the
             policy year.
    Returns the aggregate payout per simulated policy year plus the monthly detail.
    """
    M = max(M // months, 1) * months
    down, _ = downtime(pp, S, M, seed)
    pay = np.clip(down - waiting_h, 0.0, None) * rate
    if limit_month:
        pay = np.minimum(pay, limit_month)
    yr = pay.reshape(-1, months)
    agg = yr.sum(axis=1)
    if limit_year:
        agg = np.minimum(agg, limit_year)
    return dict(annual=agg, monthly=pay.ravel(), down_h=down.ravel(),
                p_month=float((pay > 0).mean()),
                p_year=float((yr > 0).any(axis=1).mean()),
                paid_months=float((yr > 0).sum(axis=1).mean()))


def price(losses, limit_year, load=0.25, expense=0.25):
    """Technical premium for a simulated loss distribution, by the standard-deviation principle.

    premium = (E[L] + load x sd[L]) / (1 - expense);  rate on line = premium / annual limit.
    The pure premium E[L] is the floor; `load` buys the volatility, `expense` the cost of
    writing it. TVaR(99%) is the capital the tail asks for.
    """
    el, sd = float(losses.mean()), float(losses.std())
    q99 = float(np.quantile(losses, 0.99))
    tail = losses[losses >= q99]
    tech = (el + load * sd) / (1 - expense)
    return dict(expected=el, sd=sd, q99=q99, tvar99=float(tail.mean()) if len(tail) else q99,
                risk_load=load * sd, expense=tech * expense, technical=tech,
                rol=tech / limit_year if limit_year else float("nan"),
                multiple=tech / el if el > 0 else float("nan"))


def cover_backtest(rp, rate, waiting_h=2.0, limit_month=None, limit_year=None, months=12):
    """What that cover would have paid on the real replayed months (rp from replay())."""
    pay = np.clip(rp["weighted_down_h"].to_numpy() - waiting_h, 0.0, None) * rate
    if limit_month:
        pay = np.minimum(pay, limit_month)
    out = rp.assign(payout=pay)
    last = out.tail(months)["payout"].sum()
    return out, min(last, limit_year) if limit_year else last


if __name__ == "__main__":
    inc = load()
    params, prior = fit(inc)
    print(f"Prior: lambda ~ Gamma({prior['alpha']:.2f}, {prior['beta']:.3f})  "
          f"log-dur mu0={prior['mu0']:.2f} tau2={prior['tau2']:.2f} sigma={prior['sigma']:.2f}\n")
    rows = []
    for p, pp in params.items():
        r = simulate(pp)
        rows.append(dict(provider=p, n=pp["n"], T=round(pp["T"], 1), n_dur=pp["n_dur"],
                         lam_mean=round(pp["alpha"] / pp["beta"], 2),
                         med_dur_h=round(np.exp(pp["mu"]), 1),
                         **{f"P12m<{t:.1%}": f"{r[t]['p_12m']:.0%} [{r[t]['p_12m_ci'][0]:.0%},{r[t]['p_12m_ci'][1]:.0%}]"
                            for t in (0.999, 0.995, 0.99)},
                         Pmonth_99=round(r[0.99]["p_month"], 3),
                         exp_credit=f"{r['sla_credit']:.1%}"))
    print(pd.DataFrame(rows).to_string(index=False))

    for p in ["Crusoe", "Anthropic"]:
        rp = replay(inc, p)
        sim = simulate(params[p])
        print(f"\nBacktest {p}: actual months below 99.5% / 99%: "
              f"{(rp['uptime'] < .995).mean():.0%} / {(rp['uptime'] < .99).mean():.0%} "
              f"(model monthly: {sim[0.995]['p_month']:.0%} / {sim[0.99]['p_month']:.0%})")
        print(rp.T.to_string())
