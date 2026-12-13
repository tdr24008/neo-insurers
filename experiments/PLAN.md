# Outage Actuary: data exploration and build plan

Brief for a coding agent (or us) working in this repo during the Algosoup FDE Hackathon, Princeps track, Challenge 2. Read the whole file before writing code. Build stops at 11:25, demos at 11:30.

## Context

**Princeps' Challenge 2 asks for:** a tool that helps one named person (lender, insurer, buyer, trader or operator) price, hedge, monitor, underwrite or settle GPU capacity, built on real public data.

**A finished demo must show:**
1. Who uses it and the decision it informs, in one sentence.
2. Real data on screen, with its source and timestamp.
3. One number the tool produces, and how it got there.

**Rules:** any model is fine; public or declared mock data only; every figure traces to a source or a stated assumption.

**Our angle:** their closest suggested build is a "Covenant monitor" using *simulated* telemetry. We use *real* public incident data and price the risk forward. Conrad (Princeps CEO) told us he wants to see creative ways of gathering data.

## Data we have

| File | What it is | Key columns |
|---|---|---|
| `data/processed/incidents.csv` | Official status-page incidents, one row each | provider, title, impact, start, end, duration_h, components, is_maintenance, source, fetched_at |
| `data/processed/hn.csv` | Hacker News stories and comments mentioning each provider with "down" or "outage" | provider, created_at, text, url, fetched_at |
| `data/raw/*` | Raw responses (Statuspage JSON, Atom feeds, Better Stack JSON, Ornn index) | Fallback and re-parsing |

## Part 1: explore the data (aim for 15 minutes, then decide)

Write `explore.py` (or a notebook) that prints the answers to these questions. Keep the outputs: some go straight into the demo.

### 1.1 Coverage
- Incidents per provider, earliest and latest start, so the **exposure window T (months)** per provider. Statuspage only returns the last 50 incidents, so T differs a lot between providers. State it.
- How many rows have an end time (usable duration) and how many are open or missing an end time (censored).
- How many rows are maintenance. Exclude them from SLA downtime: CoreWeave's terms exclude announced maintenance.

### 1.2 Frequency
- Incidents per month per provider (excluding maintenance), with a simple monthly count series.
- Mean and variance of monthly counts. If variance is much larger than the mean, events cluster (overdispersion), which supports a Gamma-Poisson (negative binomial) model rather than plain Poisson.

### 1.3 Severity
- Distribution of `impact` labels per provider (Statuspage: none/minor/major/critical; Lambda: Low/Medium/High/Critical).
- Duration summaries per provider: median, p90, max. Plot log(duration). If roughly normal, a lognormal model is fine.
- Longest five incidents overall, with titles. These are demo material (e.g. multi-day GPU node or facility power events).

### 1.4 Scope
- Top components or regions named in incidents (CoreWeave names zones such as US-EAST-15A). Can we model at region level for at least one provider? Region-level is what a lender financing a specific cluster cares about.
- Keyword counts in titles: "power", "network", "storage", "GPU", "degraded". Physical/power events are worth calling out.

### 1.5 Crowd signal (the creative bit)
- HN hits per provider and per month. Drop obvious false positives (e.g. "Lambda" meaning AWS Lambda; filter on text).
- For each official incident, check whether any HN hit falls within ±6 hours of its start. Count:
  - n_S = official incidents
  - n_C = HN "events" (cluster hits within 6 hours into one event)
  - m = events seen by both
- If m is at least 3 for one provider, capture-recapture is viable. If not, use HN as a qualitative "crowd noticed it" panel instead.

### 1.6 Decision gate (at the end of Part 1)

Write the answers into a short `FINDINGS.md`, then pick a plan:

| If the data shows | Build |
|---|---|
| CoreWeave (or another) has 20+ incidents with durations | **Plan A** |
| Decent incidents but HN matching works for at least one provider | **Plan A + Plan B** layer |
| Incidents are thin or durations mostly missing | **Plan C** |
| Status data unusable | **Plan D** (switch to the hedge pricer) |

## Part 2: ideas and plans

### Plan A: Uptime covenant breach pricer (recommended)

**User and decision:** *"A lender financing GPUs leased to a neocloud uses this to decide whether a 99% monthly uptime covenant is safe and how much to haircut the loan for outage risk."*

**The number:** probability that monthly uptime falls below 99% in at least one month of a 12-month loan, with a 90% credible interval. Secondary: expected SLA credit per month as a % of the bill, using CoreWeave's tiers.

**Model (closed form, no MCMC):**
1. Frequency, per provider i, with n_i non-maintenance incidents over T_i months:
   - Pooled prior Gamma(alpha, beta) fitted by method of moments across providers.
   - Posterior: lambda_i ~ Gamma(alpha + n_i, beta + T_i).
2. Severity: log(duration) ~ Normal(mu_i, sigma) with partial pooling of mu_i towards the overall mean (Normal-Normal update). Weight by impact: assume minor/Low affects 20% of capacity, major/Medium-High 50%, critical 80% (stated assumption, shown on screen).
3. Monte Carlo, 20,000 draws: draw lambda, draw monthly count N ~ Poisson(lambda), draw durations and impact weights, compute effective downtime minutes, uptime U = 1 - downtime / 43,200.
4. Outputs: P(U < 99%) per month; P(at least one breach in 12 months) = 1 - (1 - p)^12 within each posterior draw; credible band from the spread across draws.
5. SLA mapping (CoreWeave single region): 10% credit for 95% to 99% uptime, 25% for 90% to 94.999%, 50% below 89.999%, capped at 50%.

**Demo:** provider dropdown, covenant threshold slider (99.9 / 99.5 / 99), the breach probability as a big number, a histogram of simulated monthly uptime, and a table of the underlying incidents with source links and fetched_at.

### Plan B: Status-page honesty index (add-on to A)

**Idea:** status pages are self-reported. Measure how much each provider under-reports using an independent signal, and price it in.

- Chapman capture-recapture: N_hat = (n_S + 1)(n_C + 1) / (m + 1) - 1. Capture rate p = n_S / N_hat, with a Beta(n_S + 1, N_hat - n_S + 1) interval.
- Corrected frequency: divide the observed rate by p, and rerun Plan A. Show "official" against "corrected" breach probability side by side.
- **Say up front:** the two sources are not independent (big outages show up in both), so this is a conservative lower bound on under-reporting.
- One-liner for Conrad: "transparency priced in: an opaque status page costs you basis points."

### Plan C: Covenant monitor replay (if incident data is thin)

Princeps' own suggested build, made real where possible.
- Take the actual incidents for one provider and replay them as an uptime time series per month.
- Overlay covenant thresholds and flag the exact hour a covenant would have been breached ("the hour an uptime covenant was breached" is one of their example outputs).
- Use simulated telemetry only to fill gaps, labelled as mock data.

### Plan D: H100 hedge pricer (fallback, different data)

- Ornn daily H100 index (`data/raw/ornn_daily.json`, about three months of history, no key).
- Estimate daily log-return volatility; annualise.
- Price a 12-month forward (use the latest SemiAnalysis or Lambda 1-year rate as the forward level, stated) and a call/put with Black-76.
- User: "a neocloud buyer deciding whether to lock in a 12-month H100 rate or buy a cap". Number: fair premium for a cap at a given strike.

## Build order (from about 10:25)

1. 10:25 to 10:55: Plan A model as functions in `model.py` (fit, simulate, summarise). Test on CoreWeave.
2. 10:55 to 11:10: Streamlit `app.py`: one sentence of who/decision, the number, histogram, incident table with sources and timestamps.
3. 11:10 to 11:20: Plan B layer if HN matching worked; otherwise polish.
4. 11:20 to 11:25: freeze, screenshot backup, rehearse the 3-minute story.

## Demo script (3 minutes)

1. **Who and why (20s):** "Lenders have $118bn of GPU debt outstanding and underwrite uptime from self-reported status pages. This prices that risk."
2. **Data (40s):** the incident table, sources and timestamps; the longest incidents; different providers report on different platforms with different severity scales.
3. **The number (60s):** breach probability for a 99% covenant over 12 months, with its interval, and how it was built (Gamma-Poisson with pooling, lognormal durations, Monte Carlo). Every assumption on screen.
4. **Creative data (40s):** HN cross-check and the honesty index, or the "crowd noticed it" panel.
5. **Next (20s):** region-level modelling, three-source capture-recapture, linking to loan cash flows and LTV.

## Rules for the agent

- Every number on screen must show its source or assumption.
- Mark mock data clearly.
- No MCMC; NumPy closed-form only, to keep it fast.
- If something takes more than 10 minutes to fix, drop it and move on.
