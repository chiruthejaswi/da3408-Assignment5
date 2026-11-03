# SwiftParcel ETA service — Module 4 report

**Machine:** Ubuntu VM in VirtualBox, **4 vCPU, 5.8 GB RAM**, Python 3.14, FastAPI, MLflow 3, Ray 2.
The load generator ran on the *same* CPUs as the server, so every latency/throughput number is conservative and noisy; they are graded on method, not value.
**Sources / reuse:** `load_test.py` and `eta_data.py` from the starter, unchanged. Little's Law and the pipeline idea (registry → gate → canary → smoke test) come from the lecture; no lecture cells were copied.
**How to run everything:** see `RUN.md`.

---
## Part A — REST service

### A3.1 Load test (model v1, 1 uvicorn worker, batch 1, 4 s per level)

| concurrency | requests | req/s | p50 ms | p95 ms | p99 ms | errors |
|---|---|---|---|---|---|---|
| 1 | 297 | 74.2 | 10.5 | 30.7 | 47.2 | 0 |
| 2 | 339 | 84.8 | 22.9 | 42.2 | 57.8 | 0 |
| 4 | 311 | 77.8 | 46.4 | 102.9 | 128.5 | 0 |
| 8 | 299 | 74.8 | 102.7 | 200.1 | 266.1 | 0 |
| 16 | 309 | 77.2 | 200.1 | 388.4 | 447.9 | 0 |

(The run was `--concurrency 1 1 2 4 8 16`; the first `1` is a warm-up repeat (67.2 req/s) and is stored as the first row of `loadtest_results.json`. An earlier cold run showed only 32.8 req/s at c = 1 for the same warm-up reason, so it was repeated.)

### A3.2 Saturation point and capacity under SLO (p95 <= 80 ms)
Throughput is already flat from concurrency 1 on (74 -> 85 -> 78 -> 75 -> 77 req/s): one uvicorn process runs one Python interpreter, so the service **saturates at about 1-2 concurrent clients, at about 75-85 req/s**. Mean service time is S = 1/74 = 13.5 ms, so the knee is at c* = lambda_max * S = 85 * 0.0135 = 1.1.
**Little's Law check** (closed loop, no think time, L = lambda * W, so W = c / lambda): c = 2: 2/84.8 = 23.6 ms (measured p50 22.9); c = 4: 4/77.8 = 51 ms (p50 46.4); c = 8: 8/74.8 = 107 ms (p50 102.7); c = 16: 16/77.2 = 207 ms (p50 200.1). Past the knee extra clients only add queueing: latency is about c * S while throughput stays constant.
**Capacity under the SLO:** p95 is 42.2 ms at c = 2 (passes) and 102.9 ms at c = 4 (fails); interpolating, p95 = 80 ms at about c = 3. Because throughput is flat, SLO capacity in req/s equals the saturation throughput: **about 85 req/s (measured at c = 2, about 2-3 concurrent clients)**.

### A3.3 Cost per row: batch 1 vs batch 100 (concurrency 1, 4 s)

| batch | requests | req/s | latency p50 / p95 | ms per row = 1000 / (req/s x batch) |
|---|---|---|---|---|
| 1 | 274 | 68.5 | 12.1 / 32.7 ms | **14.6 ms/row** |
| 100 | 229 | 57.2 | 15.0 / 30.1 ms | **0.175 ms/row** (about 83x cheaper) |

Almost all of a request's cost is fixed: HTTP parsing, JSON decoding, pydantic setup, DataFrame construction and scikit-learn's input validation inside `predict` are paid once per request no matter how many rows it carries. The marginal cost of an extra row is small, about (17.5 - 14.6) / 99 = 0.03 ms (per-row validation plus the vectorised model maths), so a 100-row batch spreads the fixed cost over 100 rows.

### A3.4 Change to roughly double capacity: `--workers 2`
Reasoning: the service is CPU-bound in a single GIL-bound process, and the VM has 4 vCPUs, so a second worker process should raise throughput by up to about 2x (the load generator itself needs about one core).

| concurrency | 1 worker: req/s (p95 ms) | 2 workers: req/s (p95 ms) |
|---|---|---|
| 1 | 74.2 (30.7) | 69.0 (30.1) |
| 2 | 84.8 (42.2) | 115.8 (36.8) |
| 4 | 77.8 (102.9) | 130.0 (62.0) |
| 8 | 74.8 (200.1) | 123.0 (125.4) |
| 16 | 77.2 (388.4) | not captured |

**Result: it helped but did not double.** Saturated throughput went from about 75-85 to about 123-130 req/s (**about 1.5-1.7x**; 1.67x at c = 4, 1.37x at c = 2). Capacity under the 80 ms SLO went from about 85 req/s (c = 2) to **about 130 req/s** (c = 4, p95 62 ms; c = 8 fails at 125 ms), i.e. **about 1.5x**. It falls short of 2x because the load generator (a Python process with threads) competes with the two server workers for the same CPUs, each level lasts only 4 s, and virtualised CPUs add noise (c = 1 is even slightly lower with 2 workers). The 2-worker run at c = 16 was not captured; it does not change the conclusion because c = 8 already violates the SLO. Side effect: `/metrics` is per process, so with several workers a scrape sees one worker's counters; production would use Prometheus multiprocess mode or scrape each worker.

### A3.5 Why p95/p99 and not the mean?
The mean hides the slow tail that real users (and SLOs) actually feel — a few 100 ms requests barely move a 4 ms mean. Percentiles also do not average away under aggregation of skewed latency distributions, and they directly express a promise such as "95 % of requests are faster than 80 ms".

### Tests (A2)
`partA/test_eta_app.py`: 29 pytest cases (valid, order, missing/out-of-range/wrong-type/malformed input, cross-field rule with boundaries 150/20, batch limits 0/500/501, request-id echo/generate/in errors/404, metrics counters and exclusion of `/metrics`, healthz, generic 500 via monkeypatch incl. no leakage and recovery, crash outside the handler). All pass.

---
## Part B — MLflow

### B1 Registry (SQLite store, custom pyfunc, signature + input example, pinned pip requirements)

| model | version | alias | bundle |
|---|---|---|---|
| eta-model | 1 | prod | v1 (Ridge) |
| eta-model | 2 | candidate | v2 (GBR) |

### B2 Gate (`gate_output.txt`)
Fresh data `make_data(2000, seed=99)`; p95 over 200 single-row predictions (in-process pyfunc).

| metric | prod (v1) | candidate (v2) |
|---|---|---|
| MAE | 11.955 | 6.105 (−48.9 %) |
| MAE rush hours | 19.680 | 8.580 |
| MAE rain == 1 | 11.623 | 6.285 |
| p95 single-row ms | 6.2 | 5.3 |

* **Default thresholds** → all four criteria true → **PROMOTE = True**.
* **`min_rel_gain=0.60`** → `overall_gain` false (48.9 % < 60 %) → **PROMOTE = False**.
Criteria semantics: gain ≥ min_rel_gain, p95 ≤ max, slice MAE ≤ prod × (1 + max_slice_regression); all inclusive, with a 1e-12 float tolerance. `test_gate.py`: 9 tests incl. just-inside/just-outside for gain (2.9/3.0/3.1 %), latency (10.0/10.01 ms) and both slices (5.0 %/5.01 %), custom thresholds, zero-MAE edge case.

### B3 Shadow comparison (`shadow_output.txt`; 200 identical single-row requests to `mlflow models serve` on :5101 (prod) and :5102 (candidate))

| metric | value |
|---|---|
| (i) mean \|prod − cand\| | 9.48 min (median 7.1, max 51.7) |
| (ii) differ by > 10 min | 35.0 % (70/200) |
| (iii) p95 latency | prod 18.9 ms, candidate 17.8 ms |
| (extra) MAE vs truth on these 200 | prod 11.42, candidate 6.11 |

**Decision:** promote, but through the staged canary, not a flip. The disagreement is large (35 % of requests > 10 min apart), but it is not a regression: the labelled fresh data show v2 is ≈ 2× more accurate overall and on both slices, and latency is about equal through the same serving stack (HTTP overhead dominates, 19 vs 18 ms p95). Shadow disagreement alone cannot say *which* model is right; here the offline labels do. Caveat: 200 rows and one data snapshot, so confirm with real outcomes during the canary (D1).
**Why does moving an alias not change a running server?** An alias is just a mutable pointer in the registry database; `models:/eta-model@prod` is resolved to a concrete version/artifact **once**, when the server starts, and the model is then held in memory. (Demonstrated by moving `prod` → v2 while the :5101 server was running: it kept answering `model_version: v1`; this demo was run once during development and is not part of the submitted scripts.)
**Two ways to pick up the new version without dropping requests:** (1) *Rolling / blue-green restart*: start a new server (or Ray replica) that resolves the alias, wait for its health check, shift the load balancer over, drain and stop the old one (Ray Serve `serve.run` of the updated app does this rolling update). (2) *In-process hot reload*: a background thread polls the registry for the alias → version, loads the new model off the request path, and atomically swaps the reference (or exposes a reload hook), so in-flight requests finish on the old object.

---
## Part C — Ray Serve sticky canary

Design: `Router` (FastAPI ingress, 0.25 CPU) → `EtaProd` (2 replicas × 0.3 CPU) and `EtaCandidate` (autoscaling 1–3 × 0.3 CPU). Worst case 0.25 + 0.6 + 0.9 = **1.75 CPU ≤ 2**. Arm = `sha256("eta-canary|"+customer_id)` → [0,1) `< weight` → v2. `X-Beta: 1` forces v2. Bundle loaded once per replica in `__init__`. The module registers itself for pickling by value so replicas never need `eta_ray` on their `sys.path`.

### C2 Verification (`verify_output.txt`, 2-CPU Ray, 1000 customers, weight 0.2) — all PASS

| check | evidence |
|---|---|
| (a) share within 0.2 ± 4 pp | 195/1000 = 0.195 |
| (b) 200 customers same arm on 2nd call | 200/200 |
| (c) same after delete + redeploy | 1000/1000 unchanged |
| (d) 0.2 → 0.5 | 0 customers moved v2 → v1; 309 moved v1 → v2; share 0.504 |
| (e) `X-Beta: 1` ×50 | 50/50 on v2 (50/50 on v1 without header, sticky assignment untouched) |

Extra (not required; observed once in a separate demo run during development, not repeated in `verify_ray.py` or on this VM): with `extra_work_ms=150` and 12 concurrent clients forced onto the candidate, the candidate scaled 1 → 3 replicas within ≈ 15 s.

### C3 Short answers
1. **`hash()`:** for `str`, Python randomises hashing per process (`PYTHONHASHSEED`), so the same id gets different values in different replicas/processes and after every restart — assignment would flip between calls and on redeploy. A stable digest (SHA-256, or md5/xxhash) gives the same bucket everywhere and forever.
2. **Why stickiness matters.** *Product:* a customer who refreshes the app must not see the ETA flip between two models' estimates (trust, support tickets). *Analysis:* the experimental unit is the customer; if requests are randomised, one customer is exposed to both arms (contamination, correlated repeated measures, effect diluted), so per-customer outcomes (complaints, repeat orders, realised delay) cannot be attributed to an arm. Stickiness plus monotone bucketing also lets the ramp 0.1 → 0.5 only add customers to the candidate.
3. **Autoscaling:** `target_ongoing_requests = 2` — the handler takes ≈ 5–20 ms on 0.3 CPU, so ~2 in-flight per replica keeps queueing short without idling replicas; `upscale_delay_s = 5` reacts to a real burst within seconds but ignores one-second blips (observed 1 → 3 in ≈ 15 s); `downscale_delay_s = 60` avoids flapping because a cold replica costs a model load, while an idle one costs only 0.3 CPU; `max_replicas = 3` because it is the most that fits the 2-CPU budget (1.75 reserved, leaving ≈ 0.25 for proxy/controller) and the candidate only gets a minority of traffic. `look_back_period_s = 30` (must exceed the 10 s metrics interval).

---
## Part D — Release gate
`smoke_eta.py --url … --expect-version … [--max-p95-ms 80] [--format auto|rest|ray|mlflow]` runs 9 checks and exits 0/1: response contract; model version; plausible range; **sanity** (longer distance, heavier traffic and more stops never shorten the ETA); batch order/consistency; invalid input → 422 (400/422 on MLflow, which only checks types); p95 of 50 requests ≤ limit. Run on this VM against the Part A server: `--expect-version v1` → 9/9 checks, exit 0 (p95 19.3 ms); `--expect-version v2` → 8/9 (model-version check fails), exit 1; unreachable URL → blocked, exit 1. The `--format ray` and MLflow modes were exercised during development but not re-run on this VM.

### D1 Abort criteria for a 10 % canary of v2 (any one → automatic rollback to 0 %)
1. **Errors:** canary 5xx + 422 rate > 1 % **or** > 2× prod's rate, over a rolling 5-minute window with ≥ 200 canary requests.
2. **Latency:** canary p95 > 80 ms (the SLO) **or** > 1.5× prod's p95 on the same window, over 5 minutes (3 consecutive 1-minute evaluations to ignore blips).
3. **Prediction drift / disagreement:** mean predicted ETA of canary customers shifts > 15 % vs the same-hour prod mean, or the share of shadow-compared requests differing by > 10 min exceeds 50 % (baseline measured in B3: 35 %), over 30 minutes.
4. **Realised accuracy (labels arrive when deliveries complete):** rolling MAE of v2 over the last 500 completed canary deliveries > 1.0 × prod's MAE on the same period, or v2 MAE on rush-hour or rain slices > 1.05 × prod's (same 5 % rule as the offline gate), evaluated hourly.

---
## Not tested / limitations
* Load numbers come from a VirtualBox VM with the client on the same CPUs, 4 s per level, a single run (no confidence intervals); the 2-worker c = 16 level was not captured.
* `mlflow models serve` was run with `--env-manager local`; the pinned `pip_requirements` were not rebuilt into a fresh virtualenv/container.
* Ray autoscaling was observed upward only (1 → 3); scale-down after 60 s idle and behaviour under a sustained mixed prod/candidate load were not tested.
* The `/metrics` multi-worker aggregation, TLS/auth, and graceful shutdown were not tested.
* The smoke test's sanity checks use coarse grids (5/25/50/100 km); a non-monotone tree-model wiggle between grid points would not be detected.
