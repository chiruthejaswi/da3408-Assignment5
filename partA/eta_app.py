"""eta_app.py -- SwiftParcel ETA REST service (Part A).

Run:   uvicorn eta_app:app --port 8000                  (serves data/eta_v1.joblib)
       ETA_MODEL=data/eta_v2.joblib uvicorn eta_app:app --port 8000
       uvicorn eta_app:app --port 8000 --workers 2       (A3.4: more processes)

Design notes
  * The model bundle is loaded ONCE at import time (module-level `model`), never per request.
  * Request validation is declarative (pydantic); every error path returns the same JSON envelope.
  * A small pure-ASGI middleware owns the cross-cutting concerns: X-Request-ID, metrics, and the
    "generic 500" fallback.  It is pure ASGI (not BaseHTTPMiddleware) to keep per-request overhead low.
  * Metrics are hand-rolled Prometheus text (no extra dependency).  They are per-process: with
    --workers N each worker keeps its own counters (see REPORT.md for what this implies).
"""
import logging
import os
import threading
import time
import uuid

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

log = logging.getLogger("eta_app")

# --------------------------------------------------------------------------- model (loaded once)
MODEL_PATH = os.environ.get("ETA_MODEL", "data/eta_v1.joblib")
if not os.path.exists(MODEL_PATH):                  # convenience: also work when started from partA/
    _alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", MODEL_PATH)
    MODEL_PATH = _alt if os.path.exists(_alt) else MODEL_PATH
_bundle = joblib.load(MODEL_PATH)
model = _bundle["model"]                      # module-level, looked up at call time (tests monkeypatch it)
FEATURE_COLUMNS = list(_bundle["feature_columns"])
MODEL_VERSION = str(_bundle["version"])

# --------------------------------------------------------------------------- schemas
Num = dict(allow_inf_nan=False)


class Instance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    distance_km: float = Field(ge=0.1, le=500, **Num)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1, **Num)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000, **Num)

    @model_validator(mode="after")
    def _feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 together with n_stops > 20")
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: list[Instance] = Field(min_length=1, max_length=500)


# --------------------------------------------------------------------------- metrics
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
_KNOWN_PATHS = {"/v1/models/eta:predict", "/healthz", "/metrics"}
_lock = threading.Lock()
_counts: dict[tuple[str, int], int] = {}
_bucket_counts = [0] * (len(BUCKETS) + 1)      # last slot = +Inf (non-cumulative; made cumulative on render)
_sum = 0.0
_n = 0


def _observe(path: str, status: int, seconds: float):
    global _sum, _n
    with _lock:
        _counts[(path, status)] = _counts.get((path, status), 0) + 1
        _sum += seconds
        _n += 1
        for i, b in enumerate(BUCKETS):
            if seconds <= b:
                _bucket_counts[i] += 1
                break
        else:
            _bucket_counts[-1] += 1


def render_metrics() -> str:
    with _lock:
        counts, buckets, s, n = dict(_counts), list(_bucket_counts), _sum, _n
    out = ["# HELP eta_requests_total Requests handled, by path and HTTP status.",
           "# TYPE eta_requests_total counter"]
    for (path, status), c in sorted(counts.items()):
        out.append(f'eta_requests_total{{path="{path}",status="{status}"}} {c}')
    out += ["# HELP eta_request_latency_seconds Request latency.", "# TYPE eta_request_latency_seconds histogram"]
    cum = 0
    for b, c in zip(BUCKETS, buckets):
        cum += c
        out.append(f'eta_request_latency_seconds_bucket{{le="{b}"}} {cum}')
    out.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {cum + buckets[-1]}')
    out.append(f"eta_request_latency_seconds_sum {s:.6f}")
    out.append(f"eta_request_latency_seconds_count {n}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- middleware
class RequestContextMiddleware:
    """Adds X-Request-ID to every response, records metrics, and turns crashes into a generic 500."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        rid = headers.get(b"x-request-id", b"").decode("latin-1").strip()[:128] or str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = rid
        path = scope["path"] if scope["path"] in _KNOWN_PATHS else "unmatched"
        status = {"code": 500}
        started = {"v": False}
        t0 = time.perf_counter()

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                started["v"] = True
                status["code"] = message["status"]
                message.setdefault("headers", []).append((b"x-request-id", rid.encode("latin-1")))
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:                                   # last line of defence: never leak internals
            log.exception("unhandled error rid=%s", rid)
            if not started["v"]:
                status["code"] = 500
                resp = JSONResponse({"error": "internal_error", "request_id": rid}, status_code=500,
                                    headers={"X-Request-ID": rid})
                await resp(scope, receive, send)
        finally:
            if path != "/metrics":                           # scrapes must not count themselves
                _observe(path, status["code"], time.perf_counter() - t0)


# --------------------------------------------------------------------------- app
app = FastAPI(title="SwiftParcel ETA", version=MODEL_VERSION)
app.add_middleware(RequestContextMiddleware)


def _rid(request: Request) -> str:
    return request.state.request_id


@app.exception_handler(RequestValidationError)
async def _validation_handler(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        field = ".".join(str(p) for p in e["loc"] if p != "body")
        msg = e["msg"].removeprefix("Value error, ")
        details.append({"field": field, "msg": msg})
    return JSONResponse({"error": "validation_failed", "details": details, "request_id": _rid(request)},
                        status_code=422)


@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):         # sync def -> runs in the threadpool
    rows = [i.model_dump() for i in req.instances]
    try:
        X = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        preds = model.predict(X)
        out = [round(float(p), 1) for p in preds]
    except Exception:
        log.exception("inference failed rid=%s", _rid(request))
        return JSONResponse({"error": "internal_error", "request_id": _rid(request)}, status_code=500)
    return {"predictions": out, "model_version": MODEL_VERSION, "request_id": _rid(request)}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return PlainTextResponse(render_metrics(), media_type="text/plain; version=0.0.4")
