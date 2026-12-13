"""Pull GPU-cloud outage data into one table.

Run:  pip install -r requirements.txt
      python pipeline/get_data.py
Output: data/raw/*                   (raw responses, keep as fallback)
        data/raw_csv/*.csv           (same raw data flattened to CSV, nested fields as JSON strings)
        data/processed/incidents.csv (normalised: one row per incident)
        data/processed/daily_status.csv (Better Stack per-component daily downtime)
        data/processed/hn.csv        (crowd signal for capture-recapture)
"""
import json, os, re, time
from datetime import datetime, timezone
from pathlib import Path

import feedparser
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW, RAW_CSV, PROC = ROOT / "data" / "raw", ROOT / "data" / "raw_csv", ROOT / "data" / "processed"
for _d in (RAW, RAW_CSV, PROC):
    os.makedirs(_d, exist_ok=True)
NOW = datetime.now(timezone.utc).isoformat(timespec="seconds")
H = {"User-Agent": "outage-actuary-hackathon"}

# Atlassian Statuspage: /api/v2/incidents.json (last 50 incidents)
STATUSPAGE = {
    "Crusoe": "https://status.crusoecloud.com",
    "Anthropic": "https://status.claude.com",
}
# incident.io: Atom feed
INCIDENTIO = {
    "Lambda": "https://status.lambda.ai/feed.atom",
    "OpenAI": "https://status.openai.com/feed.atom",
}
# Better Stack: /index.json (format varies, so we save raw and parse what we can)
BETTERSTACK = {
    "RunPod": "https://uptime.runpod.io/index.json",
    "Together AI": "https://status.together.ai/index.json",
}

# Status.io: RSS feed (CoreWeave moved off Statuspage; /api/v2 now 404s)
STATUSIO = {
    "CoreWeave": "https://status.coreweave.com/pages/5e126e998f2f032e1f8f0f4b/rss",
}

rows = []


def save(name, text):
    with open(RAW / name, "w", encoding="utf-8") as f:
        f.write(text)


def save_csv(name, records):
    """Flatten raw records to data/raw_csv/<name>.csv; nested lists/dicts become JSON strings."""
    df = pd.json_normalize(records)
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].map(lambda v: json.dumps(v, ensure_ascii=False)
                              if isinstance(v, (list, dict)) else v)
    df.to_csv(RAW_CSV / f"{name}.csv", index=False, encoding="utf-8")


def get(url):
    r = requests.get(url, headers=H, timeout=15)
    r.raise_for_status()
    return r


# 1. Statuspage
for prov, base in STATUSPAGE.items():
    url = f"{base}/api/v2/incidents.json"
    try:
        r = get(url)
        save(f"{prov}_incidents.json", r.text)
        incs = r.json()["incidents"]
        save_csv(f"{prov}_incidents", [{k: v for k, v in i.items() if k != "incident_updates"}
                                       for i in incs])
        save_csv(f"{prov}_incident_updates",
                 [dict(u, incident_name=i["name"]) for i in incs
                  for u in i.get("incident_updates", [])])
        for i in incs:
            rows.append(dict(
                provider=prov, title=i["name"], impact=i.get("impact"),
                start=i.get("started_at") or i["created_at"], end=i.get("resolved_at"),
                components="; ".join(c["name"] for c in i.get("components", [])),
                source=url, fetched_at=NOW))
        print(f"OK   {prov}: {len(r.json()['incidents'])} incidents")
    except Exception as e:
        print(f"FAIL {prov}: {e}  -> try {base}/history.rss or Tavily on {base}/history")

# 2. incident.io Atom feeds (no end time in feed; duration must come from the incident page)
for prov, url in INCIDENTIO.items():
    try:
        r = get(url)
        save(f"{prov}_feed.atom", r.text)
        feed = feedparser.parse(r.text)
        save_csv(f"{prov}_feed", [dict(title=e.get("title"), link=e.get("link"),
                                       published=e.get("published"), updated=e.get("updated"),
                                       id=e.get("id"), summary=e.get("summary"))
                                  for e in feed.entries])
        for e in feed.entries:
            summary = e.get("summary", "")
            sev = next((s for s in ["Critical", "High", "Medium", "Low"]
                        if f"Severity Level: {s}" in summary), None)
            rows.append(dict(
                provider=prov, title=e.title, impact=sev,
                start=e.get("published") or e.get("updated"), end=None,
                components=None, source=e.get("link", url), fetched_at=NOW))
        print(f"OK   {prov}: {len(feed.entries)} entries")
    except Exception as e:
        print(f"FAIL {prov}: {e}  -> try {url.replace('.atom', '.rss')}")

# 2b. Status.io RSS: each item's description is a list of
#     "<small>DATE</small><br /><b>STATUS</b> - message" updates
UPD = re.compile(r"<small>(.*?)</small><br\s*/?><b>(.*?)</b>\s*-\s*(.*?)(?=<small>|$)", re.S)
for prov, url in STATUSIO.items():
    try:
        r = get(url)
        save(f"{prov}_feed.rss", r.text)
        feed = feedparser.parse(r.text)
        raw_items, raw_updates = [], []
        for e in feed.entries:
            desc = e.get("summary", "")
            ups = [(pd.to_datetime(d.replace(" UTC", ""), utc=True, errors="coerce"), s.strip(),
                    re.sub(r"<[^>]+>", " ", m).strip()) for d, s, m in UPD.findall(desc)]
            kind = "maintenance" if "/maintenance/" in e.get("link", "") else "incident"
            done = ups and ups[-1][1].lower() in ("resolved", "completed")
            raw_items.append(dict(title=e.get("title"), link=e.get("link"), id=e.get("id"),
                                  published=e.get("published"), kind=kind, n_updates=len(ups)))
            raw_updates += [dict(title=e.get("title"), link=e.get("link"), at=t, status=s,
                                 message=m) for t, s, m in ups]
            rows.append(dict(
                provider=prov, title=e.get("title"), impact=kind,
                start=ups[0][0] if ups else e.get("published"),
                end=ups[-1][0] if done else None,
                components=None, source=e.get("link", url), fetched_at=NOW))
        save_csv(f"{prov}_feed", raw_items)
        save_csv(f"{prov}_feed_updates", raw_updates)
        print(f"OK   {prov}: {len(feed.entries)} entries (RSS, recent only)")
    except Exception as e:
        print(f"FAIL {prov}: {e}")

# 3. Better Stack: JSON:API doc; incidents are `status_report`, components are
#    `status_page_resource` (with ~90 days of per-day downtime in status_history)
daily = []
for prov, url in BETTERSTACK.items():
    try:
        r = get(url)
        save(f"{prov}_index.json", r.text)
        inc = r.json().get("included", [])
        by_type = {}
        for x in inc:
            by_type.setdefault(x["type"], []).append(dict(id=x["id"], **x.get("attributes", {})))
        res_name = {x["id"]: x.get("public_name") for x in by_type.get("status_page_resource", [])}
        for t, recs in by_type.items():
            if t == "status_page_resource":
                recs = [{k: v for k, v in rr.items() if k != "status_history"} for rr in recs]
            save_csv(f"{prov}_{t}", recs)
        for x in by_type.get("status_page_resource", []):
            for d in x.get("status_history", []):
                daily.append(dict(provider=prov, component=x.get("public_name"),
                                  resource_id=x["id"], **d, fetched_at=NOW))
        reports = by_type.get("status_report", [])
        for a in reports:
            rows.append(dict(
                provider=prov, title=a.get("title"),
                impact=a.get("report_type"),
                start=a.get("starts_at"), end=a.get("ends_at"),
                components="; ".join(filter(None, (res_name.get(str(c.get("status_page_resource_id")))
                                                   for c in a.get("affected_resources", [])))),
                source=url, fetched_at=NOW))
        print(f"OK   {prov}: {len(reports)} status reports, "
              f"{len(by_type.get('status_page_resource', []))} components with daily history")
    except Exception as e:
        print(f"FAIL {prov}: {e}")
if daily:
    pd.DataFrame(daily).to_csv(PROC / "daily_status.csv", index=False)
    save_csv("betterstack_daily_status", daily)

df = pd.DataFrame(rows)
if not df.empty:
    df["start"] = pd.to_datetime(df["start"], utc=True, errors="coerce")
    df["end"] = pd.to_datetime(df["end"], utc=True, errors="coerce")
    df["duration_h"] = (df["end"] - df["start"]).dt.total_seconds() / 3600
    df["is_maintenance"] = (df["title"].str.contains("maint", case=False, na=False)
                            | df["impact"].astype(str).str.lower().eq("maintenance"))
    df.to_csv(PROC / "incidents.csv", index=False)
    print("\n", df.groupby("provider").agg(n=("title", "size"),
          first=("start", "min"), median_h=("duration_h", "median")))

# 4. Hacker News crowd signal (Algolia, free, no key)
hn = []
for prov, q in {"CoreWeave": "coreweave", "Lambda": "lambda labs",
                "RunPod": "runpod", "Crusoe": "crusoe cloud",
                "Together AI": "together ai"}.items():
    for word in ["down", "outage"]:
        url = ("https://hn.algolia.com/api/v1/search_by_date"
               f"?query={q} {word}&tags=(story,comment)"
               "&numericFilters=created_at_i>1735689600&hitsPerPage=200")
        try:
            for h in get(url).json()["hits"]:
                hn.append(dict(provider=prov, created_at=h["created_at"],
                               text=(h.get("title") or h.get("comment_text") or "")[:200],
                               url=f"https://news.ycombinator.com/item?id={h['objectID']}",
                               fetched_at=NOW))
        except Exception as e:
            print(f"FAIL HN {prov}: {e}")
        time.sleep(0.3)
if hn:  # don't clobber a previous good pull when offline
    pd.DataFrame(hn).drop_duplicates("url").to_csv(PROC / "hn.csv", index=False)
    save_csv("hn", hn)
print(f"HN: {len(hn)} hits saved")

# 5. Backup track: Ornn daily H100 index (no key) for the hedge pricer
try:
    r = get("https://data.ornn.com/api/public-index/daily-index/all")
    save("ornn_daily.json", r.text)
    save_csv("ornn_daily", r.json().get("data", []))
    print("OK   Ornn index saved (backup plan)")
except Exception as e:
    print(f"FAIL Ornn: {e}")