"""shadow_compare.py -- send the same 200 single-row requests to prod (:5101) and candidate (:5102) (B3).
Run from the project root:  python partB/shadow_compare.py | tee partB/shadow_output.txt"""
import time, sys
import numpy as np, pandas as pd, requests

FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
URLS = {"prod": "http://localhost:5101/invocations", "candidate": "http://localhost:5102/invocations"}
N = 200

rows = pd.read_csv("data/eta_fresh.csv")[FEATURES].head(N).to_dict("records")
preds = {k: [] for k in URLS}; lat = {k: [] for k in URLS}; ver = {k: set() for k in URLS}
sess = {k: requests.Session() for k in URLS}
for k in URLS:                                            # warm-up (not counted)
    sess[k].post(URLS[k], json={"dataframe_records": rows[:1]}, timeout=30).raise_for_status()
for row in rows:                                          # identical request to both servers, one row each
    for k, u in URLS.items():
        t0 = time.perf_counter()
        r = sess[k].post(u, json={"dataframe_records": [row]}, timeout=30)
        lat[k].append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()
        p = r.json()["predictions"][0]
        preds[k].append(p["eta_minutes"]); ver[k].add(p["model_version"])

d = np.abs(np.array(preds["prod"]) - np.array(preds["candidate"]))
print(f"requests sent to each server : {N} (identical payloads, single row)")
print(f"model_version seen           : prod={sorted(ver['prod'])}  candidate={sorted(ver['candidate'])}")
print(f"(i)   mean |prod - cand|     : {d.mean():.2f} min   (median {np.median(d):.2f}, max {d.max():.2f})")
print(f"(ii)  differ by > 10 minutes : {100 * (d > 10).mean():.1f} %  ({int((d > 10).sum())}/{N})")
for k in URLS:
    print(f"(iii) {k:9s} p95 latency  : {np.percentile(lat[k], 95):.1f} ms   (p50 {np.percentile(lat[k], 50):.1f} ms)")
truth = pd.read_csv("data/eta_fresh.csv").eta_minutes.head(N).to_numpy()
print(f"(extra) MAE vs truth on these {N}: prod {np.abs(truth - preds['prod']).mean():.2f}, candidate {np.abs(truth - preds['candidate']).mean():.2f}")
