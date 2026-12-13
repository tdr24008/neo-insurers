# Outage Actuary

Prices **uptime-covenant breach risk** for GPU cloud capacity from real, public outage data.

> A lender financing a GPU cluster in a specific Crusoe region uses this to decide whether a
> monthly uptime covenant is safe, and how much to haircut the loan for outage risk.

The headline number is `P(monthly uptime < covenant)` for a chosen region, plus the 12-month
breach probability and expected SLA credit — each shown next to a **backtest** of what the
provider's own published incidents actually did, and next to every assumption that produced it.

Built for the Algosoup FDE Hackathon (Princeps track, Challenge 2). Every figure on screen
traces to a source with a fetch timestamp, or to a stated assumption.

## Layout

| Path | What it is |
|---|---|
| `app/app.py` | Page 1 — the covenant pricer: region picker, covenant slider, the number, backtest, incident table |
| `app/pages/1_The_event.py` | Page 2 — the October 2026 us-east2 facility failure: 79 h, critical, its ten verbatim status updates, and what the SLA credit did and did not cover |
| `app/pages/2_Price_the_cover.py` | Page 3 — prices a parametric outage cover on one region off the same posterior: pure and technical premium, rate on line, TVaR(99%), backtest, market benchmarks |
| `app/model.py` | The model — Gamma-Poisson frequency with pooling, lognormal durations, NumPy Monte Carlo, SLA credit tiers, incident replay, and parametric cover pricing |
| `pipeline/get_data.py` | Pulls status pages, Atom/RSS feeds, Better Stack history and Hacker News into `data/` |
| `experiments/explore.py` | Part 1 exploration: coverage, frequency, severity, scope, crowd signal |
| `experiments/PLAN.md` | The build plan the work followed (plans A–D and the decision gate) |
| `experiments/FINDINGS.md` | What the data showed, and why Plan A at region level was chosen |
| `data/raw/`, `data/raw_csv/` | Raw provider responses, and the same data flattened to CSV |
| `data/processed/` | `incidents.csv` (one row per incident), `daily_status.csv`, `hn.csv` |
| `data/explore/` | Exploration outputs the app and demo read |

## Running it

```bash
pip install -r requirements.txt

python pipeline/get_data.py        # refresh data/ from source (optional — data is committed)
python experiments/explore.py      # exploration tables, writes data/explore/*.csv
python app/model.py                # per-provider fit + backtest, printed
streamlit run app/app.py           # the demo (all three pages)
```

Scripts resolve paths from the repo root, so they can be run from anywhere.

## Data sources

Crusoe, Anthropic and OpenAI Statuspage APIs; CoreWeave RSS; Lambda Atom; RunPod and
Together AI Better Stack indexes (measured per-component daily downtime, not self-reported
incidents); Hacker News Algolia search for crowd signal. Coverage differs sharply by provider
— Statuspage returns only the last 50 incidents, so the exposure window per provider ranges
from ~1 to ~17 months. See `experiments/FINDINGS.md` for the per-provider table.

## Key assumptions

- Impact labels map to a share of capacity lost: minor/low 0.2, major/medium/high 0.5,
  critical 0.8, none 0; unlabelled incidents 0.5. Adjustable in the app sidebar.
- Incidents not tagged with a region either hit every region (upper bound) or none (lower
  bound); both are shown.
- 720-hour month; incidents independent given λ; durations capped at one month.
- Announced maintenance is excluded from downtime, as CoreWeave's SLA terms do.
- The Hacker News cross-check found no overlap with official incidents, so no under-reporting
  correction is applied.

## Market benchmarks for the cover pricing

The premium on page 3 is built from the model, then sanity-checked against public reporting on
live products: [Parametrix](https://techcrunch.com/2023/04/21/cloud-outage-insurance/) writes
cloud-downtime cover at $10k–$500k a year for $100k–$5m limits on a one-hour waiting period and
[placed the first LLM downtime cover in November 2026](https://www.theinsurer.com/ti/news/exclusive-parametrix-places-llm-downtime-cover-and-working-on-performance-2026-11-23/);
AIG launched a two-hour-waiting-period parametric cloud outage endorsement in 2026
([Insurance Business](https://www.insurancebusinessmag.com/us/news/breaking-news/microsoft-email-teams-goes-out-globally-puts-cloud-concentration-risk-back-on-brokers-radar-597217.aspx));
conventional business interruption waits 6–12 hours, contingent BI 24–72. Pricing convention —
rate on line cannot fall below the probability of trigger, and catastrophe risk loads commonly
run 1.6–2.3× expected loss — from
[hyperexponential's parametric pricing guide](https://www.hyperexponential.com/lob-pricing-factors/parametric).
