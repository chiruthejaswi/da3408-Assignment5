#!/usr/bin/env python
"""smoke_eta.py -- release gate for an ETA service (Part D).  Exit 0 = all checks passed, 1 = anything failed.

  python partD/smoke_eta.py --url http://localhost:8000 --expect-version v1 [--max-p95-ms 80]
  python partD/smoke_eta.py --url http://localhost:8100 --expect-version v2 --format ray
  python partD/smoke_eta.py --url http://localhost:5102/invocations --expect-version v2          # MLflow (auto-detected)

--url may be a base URL (/v1/models/eta:predict is appended) or the full prediction URL.
--format  rest (Part A) | ray (Part C: adds customer_id) | mlflow (Part B: dataframe_records); default auto-detect.
"""
import argparse
import sys
import time

import numpy as np
import requests

BASE = dict(distance_km=20.0, n_stops=5, hour=14, weekday=2, traffic_index=0.4, rain=0, weight_kg=8.0)


class Target:
    def __init__(self, url, fmt, timeout):
        self.fmt = fmt if fmt != "auto" else ("mlflow" if url.rstrip("/").endswith("/invocations") else "rest")
        self.url = url if (":predict" in url or url.rstrip("/").endswith("/invocations")) else url.rstrip("/") + "/v1/models/eta:predict"
        self.timeout, self.sess = timeout, requests.Session()

    def post(self, rows, **kw):
        if self.fmt == "mlflow":
            body = {"dataframe_records": rows}
        else:
            body = {"instances": rows}
            if self.fmt == "ray":
                body["customer_id"] = "smoke-test"
        return self.sess.post(self.url, json=body, timeout=self.timeout, **kw)

    @staticmethod
    def parse(resp):
        j = resp.json()
        preds = j["predictions"]
        if preds and isinstance(preds[0], dict):                       # MLflow pyfunc DataFrame output
            return [p["eta_minutes"] for p in preds], preds[0].get("model_version")
        return preds, j.get("model_version")

    def eta(self, **over):
        r = self.post([{**BASE, **over}])
        r.raise_for_status()
        return self.parse(r)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", "--max-p95", dest="max_p95", type=float, default=80.0)
    ap.add_argument("--format", default="auto", choices=["auto", "rest", "ray", "mlflow"])
    ap.add_argument("--n-latency", type=int, default=50)
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    t = Target(a.url, a.format, a.timeout)
    results = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:                                       # connection errors, bad JSON, ... = failure
            ok, detail = False, f"{type(e).__name__}: {e}"
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    def c_contract():
        r = t.post([BASE, {**BASE, "distance_km": 60.0}, {**BASE, "hour": 8}])
        preds, _ = t.parse(r)
        ok = r.status_code == 200 and len(preds) == 3 and all(isinstance(p, (int, float)) for p in preds)
        return ok, f"HTTP {r.status_code}, predictions={preds}"

    def c_version():
        r = t.post([BASE]); _, v = t.parse(r)
        return str(v) == a.expect_version, f"model_version={v!r}, expected {a.expect_version!r}"

    def c_range():
        e = t.eta()
        return 0 < e < 1000, f"ETA for a 20 km, 5-stop delivery = {e} min (must be in (0, 1000))"

    def c_distance():
        etas = [t.eta(distance_km=d) for d in (5, 25, 50, 100)]
        return all(b >= a_ for a_, b in zip(etas, etas[1:])), f"ETA at 5/25/50/100 km = {etas} (must be non-decreasing)"

    def c_traffic():
        lo, hi = t.eta(traffic_index=0.1, distance_km=40), t.eta(traffic_index=0.9, distance_km=40)
        return hi >= lo, f"ETA at traffic 0.1 = {lo}, at 0.9 = {hi} (heavier traffic must not be faster)"

    def c_stops():
        lo, hi = t.eta(n_stops=2), t.eta(n_stops=18)
        return hi >= lo, f"ETA with 2 stops = {lo}, with 18 stops = {hi} (more stops must not be faster)"

    def c_batch():
        rows = [{**BASE, "distance_km": d} for d in (5, 40, 90)]
        batch, _ = t.parse(t.post(rows))
        singles = [t.eta(distance_km=d) for d in (5, 40, 90)]
        return all(abs(x - y) < 0.11 for x, y in zip(batch, singles)), f"batch={batch} singles={singles} (order + consistency)"

    def c_invalid():
        bad = {**BASE, "hour": 99} if t.fmt != "mlflow" else {**BASE, "distance_km": "far"}
        r = t.post([bad])
        want = (422,) if t.fmt != "mlflow" else (400, 422)           # MLflow does not know our ranges, only types
        return r.status_code in want, f"invalid input -> HTTP {r.status_code} (expected {' or '.join(map(str, want))})"

    def c_latency():
        t.eta()                                                      # warm-up
        lat = []
        for _ in range(a.n_latency):
            t0 = time.perf_counter(); t.post([BASE]).raise_for_status(); lat.append((time.perf_counter() - t0) * 1000)
        p95 = float(np.percentile(lat, 95))
        return p95 <= a.max_p95, f"p95 of {a.n_latency} sequential single-row requests = {p95:.1f} ms (limit {a.max_p95} ms)"

    for name, fn in [("contract (200 + 3 numeric predictions)", c_contract), ("model version", c_version),
                     ("plausible range", c_range), ("sanity: longer distance never shorter", c_distance),
                     ("sanity: heavier traffic never shorter", c_traffic), ("sanity: more stops never shorter", c_stops),
                     ("batch order/consistency", c_batch), ("invalid input rejected", c_invalid),
                     ("latency SLO", c_latency)]:
        check(name, fn)
    ok = all(results)
    print(f"\n{sum(results)}/{len(results)} checks passed -> {'RELEASE ALLOWED' if ok else 'RELEASE BLOCKED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
