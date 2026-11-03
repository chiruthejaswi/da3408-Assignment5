"""verify_ray.py -- deploys eta_ray on a 2-CPU Ray and demonstrates the canary guarantees (C2).
Run from the project root:   python partC/verify_ray.py | tee partC/verify_output.txt
"""
import concurrent.futures as cf
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import ray
import requests
from ray import serve

from eta_ray import build, arm_for

PORT = 8100
URL = f"http://127.0.0.1:{PORT}/v1/models/eta:predict"
ROW = pd.read_csv("data/eta_sample.csv").iloc[0].to_dict()
ROW = {k: (int(v) if k in ("n_stops", "hour", "weekday", "rain") else float(v)) for k, v in ROW.items()}
N = 1000
IDS = [f"cust-{i:04d}" for i in range(N)]
_local = __import__("threading").local()


def call(cid, headers=None):
    s = getattr(_local, "s", None) or requests.Session()
    _local.s = s
    r = s.post(URL, json={"customer_id": cid, "instances": [ROW]}, headers=headers or {}, timeout=30)
    r.raise_for_status()
    return r.json()


def arms(ids, headers=None):
    with cf.ThreadPoolExecutor(8) as ex:
        out = list(ex.map(lambda c: call(c, headers), ids))
    for o in out:                                              # arm label must match the model that really answered
        assert o["model_version"] == o["arm"], o
    return {c: o["arm"] for c, o in zip(ids, out)}


def share(a):
    return sum(v == "v2" for v in a.values()) / len(a)


def check(name, cond, evidence):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}\n       {evidence}")
    assert cond, name


def wait_ready():
    for _ in range(60):
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/healthz", timeout=2).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("service did not become ready")


def deploy(weight):
    serve.run(build(weight=weight), name="eta", route_prefix="/")      # blocks until the app is RUNNING
    wait_ready()


if __name__ == "__main__":
    ray.init(num_cpus=2, include_dashboard=False, logging_level="ERROR", log_to_driver=False, ignore_reinit_error=True)
    serve.start(http_options={"host": "127.0.0.1", "port": PORT}, logging_config={"log_level": "ERROR"})
    print(f"Ray cluster resources: {ray.cluster_resources().get('CPU')} CPU")

    deploy(0.2)
    avail = ray.available_resources().get("CPU", 0.0)
    print(f"CPU left after deploying everything at min scale: {avail:.2f}  (prod 2x0.3 + cand 1x0.3 + router 0.25 = 1.15 reserved)")
    check("app fits on 2 CPUs", avail >= 0.5, f"available CPU = {avail:.2f} of 2.0; worst case (cand at 3 replicas) = 1.75 reserved")
    assert abs(ray.cluster_resources()["CPU"] - 2.0) < 1e-9

    # (a) share of customers on the candidate -----------------------------------------------------
    first = arms(IDS)
    sh = share(first)
    check("(a) candidate share within 0.2 +/- 4 pp", abs(sh - 0.2) <= 0.04,
          f"{sum(v == 'v2' for v in first.values())}/{N} customers on v2 = {sh:.3f}  (offline hash expectation: "
          f"{sum(arm_for(c, 0.2) == 'v2' for c in IDS) / N:.3f})")

    # (b) stickiness on a second call -----------------------------------------------------------------
    sample = IDS[:200]
    second = arms(sample)
    same = sum(second[c] == first[c] for c in sample)
    check("(b) 200 customers get the same arm on a second call", same == 200,
          f"{same}/200 identical; arms in sample: v2={sum(v == 'v2' for v in second.values())}, v1={sum(v == 'v1' for v in second.values())}")

    # (c) stickiness across a redeploy of the identical app -------------------------------------------
    serve.delete("eta"); time.sleep(1)
    deploy(0.2)
    third = arms(IDS)
    same = sum(third[c] == first[c] for c in IDS)
    check("(c) same arms after tearing down and redeploying the identical app", same == N,
          f"{same}/{N} customers unchanged after serve.delete + serve.run")

    # (d) monotone ramp 0.2 -> 0.5 ----------------------------------------------------------------------
    deploy(0.5)
    fourth = arms(IDS)
    back = [c for c in IDS if first[c] == "v2" and fourth[c] == "v1"]
    moved_in = [c for c in IDS if first[c] == "v1" and fourth[c] == "v2"]
    check("(d) weight 0.2 -> 0.5: nobody moves from candidate back to prod", not back and abs(share(fourth) - 0.5) <= 0.04,
          f"candidate->prod moves: {len(back)}; prod->candidate moves: {len(moved_in)}; new share = {share(fourth):.3f}")

    # (e) X-Beta header override -----------------------------------------------------------------------
    prod_customers = [c for c in IDS if fourth[c] == "v1"][:50]
    plain = arms(prod_customers)
    forced = arms(prod_customers, headers={"X-Beta": "1"})
    check("(e) X-Beta: 1 forces the candidate for 50 requests (and only with the header)",
          all(v == "v1" for v in plain.values()) and all(v == "v2" for v in forced.values()),
          f"without header: {sum(v == 'v1' for v in plain.values())}/50 on v1; with header: {sum(v == 'v2' for v in forced.values())}/50 on v2")
    again = arms(prod_customers)
    assert all(v == "v1" for v in again.values()), "header override must not change the sticky assignment"
    print("       sticky assignment unaffected by the override (same 50 customers back on v1 without the header)")

    print("\nALL CHECKS PASSED")
    serve.shutdown(); ray.shutdown()
