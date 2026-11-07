# AI Use Disclosure — AIOps Module 4 Assignment (SwiftParcel ETA service)
**Roll no.:** DA24B036
**Repository:** https://github.com/chiruthejaswi/da3408-Assignment5

## 1. Tool used
Claude (Anthropic)

## 2. What were done by AI
| Area | AI contribution |
|---|---|
| Part A | drafted `eta_app.py` (FastAPI service, validation, request-ID middleware, Prometheus metrics, generic 500) and `test_eta_app.py` (29 tests). Suggested `--workers 2` as the capacity change. |
| Part B | Wrote `eta_mlflow.py` (pyfunc, registration, `decide()`, `promotion_gate()`), `test_gate.py` (9 tests), `serve_shadow.sh` and `shadow_compare.py`. |
| Part C | Wrote `eta_ray.py` (router, deployments, SHA-256 sticky bucketing, autoscaling config, fractional CPUs) and `verify_ray.py`. |
| Part D | gave a draft `smoke_eta.py` (9 checks) and proposed the four abort criteria. |
| Report | Drafted `REPORT.md` based on the results produced after running|
| Guidance | Gave me commands for  running, packaging and codes |


In short: **the AI helped in code, the tests and the of the report text(mainly i gave my results and it formalised the report using them).** I did not write these from scratch but I had gone through each file and I can explain the code submitted.

## 4. What I did myself
- Set up the environment on my own machine (Ubuntu VM in VirtualBox, 4 vCPU, 5.8 GB RAM) and ran every part there: pytest suites, the load tests, MLflow registration, the promotion gate (default and `--min-rel-gain 0.60`), the shadow comparison, the Ray verification script and the smoke test.
- Collected the results from my own runs and put my numbers in the report (load-test tables, saturation and capacity under the 80 ms SLO, batch cost per row, the 2-worker result of about 1.5×, gate and shadow outputs, machine description).


## 5. What I verified, and what I did not
**Verified by running it on my machine:** all 29 + 9 tests pass; the gate promotes with default thresholds and rejects at 0.60; the shadow comparison gave a mean difference of 9.48 min with 35 % of requests more than 10 min apart; `verify_ray.py` passed all five checks (195/1000 customers on the candidate, 0 customers moved back to prod when the weight rose from 0.2 to 0.5, 50/50 header overrides); the smoke test allowed v1 and blocked a wrong expected version and an unreachable server.


## 7. Sources and reuse
`load_test.py` and `eta_data.py` are from the starter, unchanged.No code was shared with or copied from other students.

## 8. Declaration
I disclose that generative AI was used as described above. 


