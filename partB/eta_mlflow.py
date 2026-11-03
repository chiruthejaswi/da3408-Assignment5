"""eta_mlflow.py -- MLflow registry, multi-criteria promotion gate (Part B).

Run from the project root (the folder that contains data/):
    python partB/eta_mlflow.py register                    # B1: log + register v1/v2, set aliases, print table
    python partB/eta_mlflow.py gate                        # B2: gate with default thresholds
    python partB/eta_mlflow.py gate --min-rel-gain 0.60    # B2: stricter gate

Tracking store: SQLite.  URI comes from MLFLOW_TRACKING_URI (default sqlite:///mlflow.db in the cwd).
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

MODEL_NAME = "eta-model"
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]
EPS = 1e-12            # tolerance so that "exactly on the threshold" is not lost to float rounding


def _mlflow():
    """Import mlflow lazily so that decide() (pure) can be unit-tested without touching MLflow."""
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return mlflow


# =============================================================================================
# B1  custom pyfunc + registration
# =============================================================================================
try:                                    # the class must exist at import time because MLflow pickles it by reference
    from mlflow.pyfunc import PythonModel as _Base
except Exception:                       # pragma: no cover
    _Base = object


class EtaPyfunc(_Base):
    """Wraps a joblib bundle {model, feature_columns, version}.  Returns eta_minutes (1 decimal) + model_version."""

    def load_context(self, context):
        b = joblib.load(context.artifacts["bundle"])
        self.model, self.cols, self.version = b["model"], list(b["feature_columns"]), str(b["version"])

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.cols]              # enforce column order
        preds = np.round(np.asarray(self.model.predict(X), dtype=float), 1)
        return pd.DataFrame({"eta_minutes": preds, "model_version": [self.version] * len(preds)})


def _pins():
    import sklearn
    return [f"scikit-learn=={sklearn.__version__}", f"pandas=={pd.__version__}", f"numpy=={np.__version__}",
            f"joblib=={joblib.__version__}", f"cloudpickle=={__import__('cloudpickle').__version__}"]


def register(data_dir="data", reset=True):
    """Log v1 (Ridge) and v2 (GBR) as pyfunc models with signature + input example, register both under
    `eta-model`, and set aliases prod -> v1, candidate -> v2.  `reset=True` makes the call idempotent."""
    mlflow = _mlflow()
    from mlflow.tracking import MlflowClient
    from mlflow.models import infer_signature
    sys.path.insert(0, os.getcwd())
    import eta_data

    client = MlflowClient()
    if reset:
        try:
            client.delete_registered_model(MODEL_NAME)
        except Exception:
            pass
    mlflow.set_experiment("eta-models")
    fresh = eta_data.make_data(2000, seed=99)
    example = fresh[eta_data.FEATURES].head(3).copy()
    example["n_stops"] = example["n_stops"].astype("int64")
    versions = {}
    for tag in ("v1", "v2"):
        path = os.path.join(data_dir, f"eta_{tag}.joblib")
        bundle = joblib.load(path)
        probe = EtaPyfunc()
        probe.model, probe.cols, probe.version = bundle["model"], bundle["feature_columns"], bundle["version"]
        signature = infer_signature(example, probe.predict(None, example))
        with mlflow.start_run(run_name=f"eta-{tag}"):
            mae = float(np.abs(fresh.eta_minutes - bundle["model"].predict(fresh[eta_data.FEATURES])).mean())
            mlflow.log_param("bundle_version", tag)
            mlflow.log_param("estimator", type(bundle["model"]).__name__)
            mlflow.log_metric("fresh_mae", mae)
            info = mlflow.pyfunc.log_model(
                name="model", python_model=EtaPyfunc(), artifacts={"bundle": path},
                signature=signature, input_example=example, pip_requirements=_pins(),
                code_paths=[os.path.abspath(__file__)], registered_model_name=MODEL_NAME)
        versions[tag] = info.registered_model_version
    client.set_registered_model_alias(MODEL_NAME, "prod", versions["v1"])
    client.set_registered_model_alias(MODEL_NAME, "candidate", versions["v2"])
    table = registry_table()
    print(table.to_string(index=False))
    return table


def registry_table():
    mlflow = _mlflow()
    from mlflow.tracking import MlflowClient
    c = MlflowClient()
    rm = c.get_registered_model(MODEL_NAME)
    alias_of = {}
    for a, v in rm.aliases.items():
        alias_of.setdefault(str(v), []).append(a)
    rows = []
    for mv in sorted(c.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: int(m.version)):
        rows.append({"model": MODEL_NAME, "version": int(mv.version), "alias": ",".join(sorted(alias_of.get(str(mv.version), []))) or "-",
                     "bundle": c.get_run(mv.run_id).data.params.get("bundle_version")})
    return pd.DataFrame(rows)


# =============================================================================================
# B2  promotion gate
# =============================================================================================
def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure function.  prod / cand: dicts with mae, mae_rush, mae_rain, p95_ms.
    Promote only if ALL of:
      overall_gain : (prod.mae - cand.mae) / prod.mae            >= min_rel_gain
      latency      : cand.p95_ms                                 <= max_p95_ms
      slice_rush   : cand.mae_rush <= prod.mae_rush * (1 + max_slice_regression)
      slice_rain   : cand.mae_rain <= prod.mae_rain * (1 + max_slice_regression)
    All comparisons are inclusive (exactly on the threshold passes), with a 1e-12 float tolerance."""
    if prod["mae"] > 0:
        gain = (prod["mae"] - cand["mae"]) / prod["mae"]
    else:
        gain = 0.0 if cand["mae"] <= 0 else float("-inf")
    criteria = {
        "overall_gain": bool(gain >= min_rel_gain - EPS),
        "latency": bool(cand["p95_ms"] <= max_p95_ms + EPS),
        "slice_rush": bool(cand["mae_rush"] <= prod["mae_rush"] * (1 + max_slice_regression) + EPS),
        "slice_rain": bool(cand["mae_rain"] <= prod["mae_rain"] * (1 + max_slice_regression) + EPS),
    }
    return {"criteria": criteria, "promote": all(criteria.values())}


def _metrics(alias, fresh, n_latency=200):
    mlflow = _mlflow()
    import eta_data
    m = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{alias}")
    X, y = fresh[eta_data.FEATURES], fresh.eta_minutes.to_numpy()
    pred = m.predict(X)["eta_minutes"].to_numpy()
    err = np.abs(y - pred)
    rush, rain = fresh.hour.isin(RUSH_HOURS).to_numpy(), (fresh.rain == 1).to_numpy()
    m.predict(X.iloc[[0]])                                   # warm-up
    lat = []
    for i in range(n_latency):                               # single-row requests
        row = X.iloc[[i]]
        t0 = time.perf_counter(); m.predict(row); lat.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()), "mae_rain": float(err[rain].mean()),
            "p95_ms": float(np.percentile(lat, 95))}


def promotion_gate(**thresholds):
    """Load prod + candidate aliases, evaluate on fresh data (make_data(2000, seed=99)), decide()."""
    sys.path.insert(0, os.getcwd())
    import eta_data
    fresh = eta_data.make_data(2000, seed=99)
    prod, cand = _metrics("prod", fresh), _metrics("candidate", fresh)
    result = decide(prod, cand, **thresholds)
    print("thresholds :", thresholds or "defaults")
    print(pd.DataFrame({"prod": prod, "candidate": cand}).round(3).to_string())
    print("criteria   :", json.dumps(result["criteria"]))
    print("PROMOTE    :", result["promote"])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "table", "gate"])
    ap.add_argument("--min-rel-gain", type=float); ap.add_argument("--max-p95-ms", type=float)
    ap.add_argument("--max-slice-regression", type=float)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    elif a.cmd == "table":
        print(registry_table().to_string(index=False))
    else:
        th = {k: v for k, v in dict(min_rel_gain=a.min_rel_gain, max_p95_ms=a.max_p95_ms,
                                    max_slice_regression=a.max_slice_regression).items() if v is not None}
        sys.exit(0 if promotion_gate(**th)["promote"] else 1)
