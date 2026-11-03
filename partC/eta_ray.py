"""eta_ray.py -- sticky canary on Ray Serve (Part C).

    from eta_ray import build
    serve.run(build(weight=0.1, extra_work_ms=0.0), route_prefix="/")      # POST /v1/models/eta:predict

Topology            Router (FastAPI ingress, 0.25 CPU)
                      |-- EtaProd       2 replicas              x 0.3 CPU = 0.6
                      |-- EtaCandidate  autoscaling 1..3        x 0.3 CPU = 0.3 .. 0.9
                    worst case 0.25 + 0.6 + 0.9 = 1.75 CPU  ->  fits on a 2-CPU Ray with headroom for the proxy/controller.

Routing: bucket(customer_id) = first 8 hex digits of SHA-256("eta-canary|" + id) / 2**32  in [0, 1).
         arm = "v2" if bucket < weight else "v1".
  * deterministic across processes, restarts and redeploys (unlike built-in hash(), which is salted per process);
  * assignment is by CUSTOMER, not request, and monotone in weight: raising weight only ever moves customers v1 -> v2.
"""
import asyncio
import hashlib
import os
import sys

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
import ray.cloudpickle as _cloudpickle
from ray import serve

# Ship this module's code to the replicas by value, so they never need `eta_ray` on their own sys.path
# (otherwise: ModuleNotFoundError in the replica whenever the importer's directory differs from Ray's search path).
_cloudpickle.register_pickle_by_value(sys.modules[__name__])

FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
SALT = "eta-canary|"
PROD_CPU, CAND_CPU, ROUTER_CPU = 0.3, 0.3, 0.25


# ------------------------------------------------------------------------------------------ routing
def bucket(customer_id: str) -> float:
    """Stable value in [0, 1) for a customer id."""
    h = hashlib.sha256((SALT + customer_id).encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 2 ** 32


def arm_for(customer_id: str, weight: float) -> str:
    return "v2" if bucket(customer_id) < weight else "v1"


# ------------------------------------------------------------------------------------------ schemas
class Row(BaseModel):
    model_config = ConfigDict(extra="forbid")
    distance_km: float = Field(ge=0.1, le=500, allow_inf_nan=False)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1, allow_inf_nan=False)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000, allow_inf_nan=False)


class Req(BaseModel):
    customer_id: str = Field(min_length=1, max_length=256)
    instances: list[Row] = Field(min_length=1, max_length=500)


# ------------------------------------------------------------------------------------------ deployments
@serve.deployment
class EtaModel:
    """Loads a bundle ONCE per replica (in __init__) and predicts a batch of rows."""

    def __init__(self, path: str, extra_work_ms: float = 0.0):
        b = joblib.load(path)
        self.model, self.cols, self.version = b["model"], list(b["feature_columns"]), str(b["version"])
        self.extra = float(extra_work_ms) / 1000.0
        ctx = serve.get_replica_context()
        rid = getattr(ctx, "replica_id", None)
        self.replica = getattr(rid, "unique_id", None) or getattr(ctx, "replica_tag", "replica")

    async def predict(self, rows: list[dict]) -> dict:
        if self.extra:
            await asyncio.sleep(self.extra)                  # simulated heavier model (used for autoscaling demos)
        X = pd.DataFrame(rows, columns=self.cols)
        preds = [round(float(p), 1) for p in self.model.predict(X)]
        return {"predictions": preds, "model_version": self.version, "served_by": self.replica}


api = FastAPI(title="SwiftParcel ETA canary router")


@serve.deployment(ray_actor_options={"num_cpus": ROUTER_CPU})
@serve.ingress(api)
class Router:
    def __init__(self, prod, cand, weight: float):
        self.prod, self.cand, self.weight = prod, cand, float(weight)

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: Req, request: Request):
        forced = request.headers.get("x-beta") == "1"
        arm = "v2" if forced else arm_for(req.customer_id, self.weight)
        handle = self.cand if arm == "v2" else self.prod
        out = await handle.predict.remote([r.model_dump() for r in req.instances])
        return {**out, "arm": arm, "customer_id": req.customer_id, "forced": forced}

    @api.get("/healthz")
    async def healthz(self):
        return {"status": "ok", "weight": self.weight}


# ------------------------------------------------------------------------------------------ build()
def _model_path(env, default):
    p = os.environ.get(env, default)
    if not os.path.isabs(p):
        for base in (os.getcwd(), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")):
            if os.path.exists(os.path.join(base, p)):
                return os.path.abspath(os.path.join(base, p))      # absolute: replicas may run in another cwd
    return os.path.abspath(p)


def build(weight: float = 0.1, extra_work_ms: float = 0.0):
    """Return a Serve application.  `weight` = fraction of CUSTOMERS routed to the candidate."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    prod = EtaModel.options(
        name="EtaProd", num_replicas=2, ray_actor_options={"num_cpus": PROD_CPU},
    ).bind(_model_path("ETA_V1", "data/eta_v1.joblib"), extra_work_ms)
    cand = EtaModel.options(
        name="EtaCandidate", ray_actor_options={"num_cpus": CAND_CPU},
        autoscaling_config=dict(
            min_replicas=1, max_replicas=3,
            target_ongoing_requests=2,      # ~2 in-flight per replica keeps queueing small for a ~5-20 ms handler
            upscale_delay_s=5,              # react within seconds to a real burst, but ignore 1-2 s blips
            downscale_delay_s=60,           # scale down slowly: a replica costs 0.3 CPU, a cold start costs latency
            look_back_period_s=30),   # must exceed metrics_interval_s (10 s)
    ).bind(_model_path("ETA_V2", "data/eta_v2.joblib"), extra_work_ms)
    return Router.bind(prod, cand, weight)
