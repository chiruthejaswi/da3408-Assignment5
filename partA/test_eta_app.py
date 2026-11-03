"""Pytest suite for eta_app (Part A).  Run:  pytest -q partA/test_eta_app.py   (from the project root or partA/)"""
import copy
import re
import uuid

import pytest
from fastapi.testclient import TestClient

import eta_app

URL = "/v1/models/eta:predict"
GOOD = dict(distance_km=12.5, n_stops=5, hour=14, weekday=2, traffic_index=0.4, rain=0, weight_kg=8.0)


@pytest.fixture(scope="module")
def client():
    return TestClient(eta_app.app, raise_server_exceptions=False)


def post(client, instances, **kw):
    return client.post(URL, json={"instances": instances}, **kw)


def with_(**over):
    d = copy.deepcopy(GOOD); d.update(over); return d


# 1. happy path ------------------------------------------------------------------------------
def test_valid_request(client):
    r = post(client, [GOOD])
    assert r.status_code == 200
    b = r.json()
    assert len(b["predictions"]) == 1 and isinstance(b["predictions"][0], float)
    assert round(b["predictions"][0], 1) == b["predictions"][0]          # one decimal
    assert b["model_version"] == eta_app.MODEL_VERSION
    assert b["request_id"] == r.headers["X-Request-ID"]


# 2. order preserved --------------------------------------------------------------------------
def test_batch_order_preserved(client):
    rows = [with_(distance_km=d) for d in (5, 50, 100, 20, 80)]
    batch = post(client, rows).json()["predictions"]
    singles = [post(client, [r]).json()["predictions"][0] for r in rows]
    assert batch == singles
    assert len(set(batch)) == 5                                         # different inputs -> different outputs


# 3-5. three kinds of invalid input --------------------------------------------------------------
def test_missing_field_is_422(client):
    bad = dict(GOOD); del bad["rain"]
    r = post(client, [bad])
    assert r.status_code == 422
    b = r.json()
    assert b["error"] == "validation_failed" and b["request_id"] == r.headers["X-Request-ID"]
    assert any("rain" in d["field"] for d in b["details"]) and all({"field", "msg"} <= d.keys() for d in b["details"])


@pytest.mark.parametrize("field,value", [("distance_km", 0.05), ("distance_km", 501), ("n_stops", 0), ("n_stops", 61),
                                         ("hour", 24), ("hour", -1), ("weekday", 7), ("traffic_index", 1.2),
                                         ("rain", 2), ("weight_kg", 0), ("weight_kg", 1000.5)])
def test_out_of_range_is_422(client, field, value):
    r = post(client, [with_(**{field: value})])
    assert r.status_code == 422
    assert any(field in d["field"] for d in r.json()["details"])


@pytest.mark.parametrize("field,value", [("distance_km", "far"), ("hour", 1.5), ("rain", None), ("n_stops", [3])])
def test_wrong_type_is_422(client, field, value):
    assert post(client, [with_(**{field: value})]).status_code == 422


def test_malformed_body_is_422(client):
    r = client.post(URL, content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.json()["error"] == "validation_failed"
    assert client.post(URL, json={"nope": 1}).status_code == 422


# 6. cross-field rule ---------------------------------------------------------------------------
def test_cross_field_infeasible(client):
    r = post(client, [with_(distance_km=151, n_stops=21)])
    assert r.status_code == 422 and "infeasible" in r.text
    # boundaries: each condition alone is fine, and exactly 150 / 20 is still feasible
    assert post(client, [with_(distance_km=151, n_stops=20)]).status_code == 200
    assert post(client, [with_(distance_km=150, n_stops=21)]).status_code == 200
    assert post(client, [with_(distance_km=150, n_stops=20)]).status_code == 200


# 7. batch limits -------------------------------------------------------------------------------
def test_batch_size_limits(client):
    assert post(client, []).status_code == 422                       # lower limit (min 1)
    assert post(client, [GOOD] * 500).status_code == 200             # exactly the upper limit
    assert post(client, [GOOD] * 501).status_code == 422             # one over


# 8. request ids --------------------------------------------------------------------------------
def test_request_id_echoed(client):
    r = post(client, [GOOD], headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123" and r.json()["request_id"] == "abc-123"


def test_request_id_generated(client):
    r = post(client, [GOOD])
    rid = r.headers["X-Request-ID"]
    uuid.UUID(rid)                                                    # valid UUID
    assert r.json()["request_id"] == rid
    assert post(client, [GOOD]).headers["X-Request-ID"] != rid        # fresh each time


def test_request_id_in_error_responses(client):
    r = post(client, [with_(hour=99)], headers={"X-Request-ID": "err-1"})
    assert r.status_code == 422 and r.headers["X-Request-ID"] == "err-1" and r.json()["request_id"] == "err-1"
    r = post(client, [with_(hour=99)])
    assert r.headers["X-Request-ID"] == r.json()["request_id"]
    assert client.get("/no-such-path").headers.get("X-Request-ID")    # even a 404 carries one


# 9. metrics ------------------------------------------------------------------------------------
def _metric(text, name, **labels):
    sel = ",".join(f'{k}="{v}"' for k, v in labels.items())
    m = re.search(rf"^{re.escape(name)}{{{re.escape(sel)}}} (\S+)$", text, re.M)
    return float(m.group(1)) if m else 0.0


def test_metrics_output(client):
    before = _metric(client.get("/metrics").text, "eta_requests_total", path=URL, status="200")
    for _ in range(3):
        assert post(client, [GOOD]).status_code == 200
    text = client.get("/metrics").text
    assert _metric(text, "eta_requests_total", path=URL, status="200") == before + 3
    assert text.count("eta_request_latency_seconds_bucket{le=") >= 5
    assert 'eta_request_latency_seconds_bucket{le="+Inf"}' in text
    assert "eta_request_latency_seconds_sum" in text and "eta_request_latency_seconds_count" in text


def test_metrics_endpoint_not_counted_and_errors_counted(client):
    client.get("/metrics")
    t1 = client.get("/metrics").text
    assert 'path="/metrics"' not in t1
    e0 = _metric(t1, "eta_requests_total", path=URL, status="422")
    post(client, [with_(hour=99)])
    assert _metric(client.get("/metrics").text, "eta_requests_total", path=URL, status="422") == e0 + 1


# 10. health + generic 500 ----------------------------------------------------------------------
def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}


def test_inference_failure_is_generic_500(client, monkeypatch):
    class Boom:
        def predict(self, X):
            raise RuntimeError("secret internals /srv/model.pkl")
    monkeypatch.setattr(eta_app, "model", Boom())
    r = post(client, [GOOD], headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    assert "secret" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text
    assert r.headers["X-Request-ID"] == "boom-1" and r.json()["request_id"] == "boom-1"
    monkeypatch.undo()
    assert post(client, [GOOD]).status_code == 200                    # service recovers


def test_unexpected_crash_outside_handler_is_generic_500(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("internal detail")
    monkeypatch.setattr(eta_app, "render_metrics", boom)
    r = client.get("/metrics")
    assert r.status_code == 500 and "internal detail" not in r.text and r.headers.get("X-Request-ID")
