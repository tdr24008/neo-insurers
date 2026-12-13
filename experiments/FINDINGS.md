# Findings (Part 1) and decision

Data fetched 2026-12-13 09:47 UTC. Reproduce: `python experiments/explore.py`, `python app/model.py`.

## Coverage (1.1)

| Provider | Incidents (non-maint) | Window T | Durations | Notes |
|---|---|---|---|---|
| **Crusoe** | 50 | **17.4 months** | 48/50 | Best dataset: severity labels, components, regions |
| Anthropic | 50 | 3.4 mo | 50/50 | 50-cap → short window; many tiny incidents |
| OpenAI | 101 | 3.0 mo | 0 | No end times, no severity |
| Lambda | 13 | 2.6 mo | 0 | Atom feed has no end times |
| RunPod | 11 (+13 maint) | 2.2 mo | 12 | **Plus 90 days of measured per-component daily downtime** |
| CoreWeave | 5 (+5 maint) | 1.0 mo | 4 | RSS feed only holds ~1 month |
| Together AI | 0 | n/a | n/a | No reports; 90 days of measured per-component downtime |

## Frequency (1.2)
- Crusoe: 2.9 incidents/month; var/mean 1.6 → mild clustering. OpenAI 9.4, Anthropic 4.5 → clear overdispersion. Gamma-Poisson justified.

## Severity (1.3)
- Crusoe log-duration skew 0.58 → lognormal OK. Median 4.0h, p90 88h, max 291h.
- Anthropic skew −1.9: many minute-long blips. Lognormal fits poorly there.
- Longest: Crusoe eu-iceland1 storage (291h), **CoreWeave US-EAST-15A GPU nodes, cooling failure (174h)**, Crusoe Iceland VM degradation (139h).

## Scope (1.4)
- Crusoe: 32/50 incidents name a region (eu-iceland1 is the most frequent with 16). **Region-level modelling works for Crusoe.**
- Physical events are rare but present: CoreWeave power + cooling, Crusoe/Lambda/RunPod power once each. RunPod is network-heavy (16 titles).

## Crowd signal (1.5)
- HN after filtering false positives: CoreWeave 10, RunPod 2, Lambda 1, Together 1, Crusoe 0. **m = 0 for every provider.**
- → **Capture-recapture is not viable. Plan B is dropped.** HN becomes a qualitative "crowd noticed it" panel at most.

## Plan A experiment: the key result
1. **Treating every incident as fleet-wide saturates the model:** P(≥1 month < 99% in 12 months) = 100% for every provider. The backtest agrees (Crusoe fleet: 65% of months < 99%). The number is correct but useless to a lender.
2. **Region-level fixes it.** Crusoe, region incidents plus untagged (assumed global) incidents:

| Region | Model P(month < 99%) | **Actual** months < 99% | P(≥1 breach in 12m) | Exp. SLA credit |
|---|---|---|---|---|
| eu-iceland1 | 39% | 44% of 16 | 100% | 9.3% |
| us-east1 | 29% | 25% of 16 | 98% | 6.6% |
| us-southcentral1 | 26% | 19% of 16 | 97% | 5.8% |
| eu-norway1 | 24% | 19% of 16 | 95% | 5.2% |
| us-east2 | 22% | 19% of 16 | 94% | 4.9% |

   Lower bound (region-tagged incidents only): 12-month breach probability is 35–93% (us-northcentral1 → eu-iceland1).
3. **Independent check from measured uptime:** 7.1% of RunPod component-months fall below 99% → ~59% chance a given component breaches in 12 months. This is the same order as the Crusoe region lower bounds.

## Decision: Plan A, region-level, on Crusoe
- **User:** lender financing a GPU cluster in a specific Crusoe region.
- **Headline number:** P(monthly uptime < covenant) per month, with an upper/lower band from the global-incident assumption. Also the 12-month breach probability and expected SLA credit. **Show the backtest column** (model vs actual months): it is the strongest credibility point.
- **Secondary panel:** RunPod/Together measured component uptime (real telemetry, not self-reported incidents).
- **Open assumptions to show on screen:** impact weights (minor 0.2 / major 0.5 / critical 0.8 / none 0); untagged incidents hit every region (upper) or none (lower); 720h month.
- **Suggestion:** the 99% covenant is breached constantly, so the slider should go lower (97% / 95%) to show where covenants become safe.
