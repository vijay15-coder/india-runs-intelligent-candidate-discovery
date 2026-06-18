"""Audit the top-100 submission: honeypot rate, title mix, location, behavior.

Usage:
    python audit_top100.py [submission.csv] [data/candidates.jsonl]
"""
import sys, json, collections
import pandas as pd

from src import features, config

SUB = sys.argv[1] if len(sys.argv) > 1 else "submission.csv"
CANDS = sys.argv[2] if len(sys.argv) > 2 else config.DEFAULT_CANDIDATES

sub = pd.read_csv(SUB)
top_ids = set(sub["candidate_id"])

found = {}
with open(CANDS, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        c = json.loads(line)
        if c["candidate_id"] in top_ids:
            found[c["candidate_id"]] = c
        if len(found) == len(top_ids):
            break

titles = collections.Counter()
classes = collections.Counter()
countries = collections.Counter()
honeypots = 0
resp_rates = []
ml_years = []
for cid in sub["candidate_id"]:
    c = found[cid]
    f = features.extract(c)
    titles[c["profile"]["current_title"]] += 1
    classes[f["current_class"]] += 1
    countries[c["profile"]["country"]] += 1
    if f["honeypot"] >= 0.5:
        honeypots += 1
    resp_rates.append(f["recruiter_response_rate"])
    ml_years.append(f["ml_years"])

print("=== TOP 100 AUDIT ===")
print("honeypots in top 100:", honeypots, "(DQ if >10)")
print("current-title class mix:", dict(classes))
print("avg recruiter_response_rate: %.2f" % (sum(resp_rates)/len(resp_rates)))
print("avg ml_years: %.1f" % (sum(ml_years)/len(ml_years)))
print("\ntop-100 title counts:")
for t, ct in titles.most_common(20):
    print(f"  {ct:3d}  {t}")
print("\ncountries:", dict(countries))
print("\nscore range: %.4f .. %.4f" % (sub["score"].max(), sub["score"].min()))
