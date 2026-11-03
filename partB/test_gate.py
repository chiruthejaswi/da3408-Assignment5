"""Unit tests for the pure decide() function.  Run:  pytest -q partB/test_gate.py"""
import copy

import pytest

from eta_mlflow import decide

PROD = dict(mae=10.0, mae_rush=12.0, mae_rain=11.0, p95_ms=4.0)


def cand(**over):
    c = dict(mae=8.0, mae_rush=9.0, mae_rain=8.5, p95_ms=5.0)      # clearly better everywhere
    c.update(over)
    return c


def test_clear_win_promotes():
    r = decide(PROD, cand())
    assert r["promote"] is True and all(r["criteria"].values())
    assert set(r) == {"criteria", "promote"}


def test_gain_boundary_inside_and_outside():
    assert decide(PROD, cand(mae=9.69))["promote"] is True           # 3.1 % gain  (just inside)
    assert decide(PROD, cand(mae=9.7))["promote"] is True            # exactly 3 % (inclusive)
    r = decide(PROD, cand(mae=9.71))                                 # 2.9 % gain  (just outside)
    assert r["promote"] is False and r["criteria"]["overall_gain"] is False


def test_worse_overall_model_rejected():
    assert decide(PROD, cand(mae=10.5))["criteria"]["overall_gain"] is False


def test_latency_boundary():
    assert decide(PROD, cand(p95_ms=10.0))["promote"] is True        # exactly on the limit
    r = decide(PROD, cand(p95_ms=10.01))
    assert r["promote"] is False and r["criteria"]["latency"] is False
    assert all(v for k, v in r["criteria"].items() if k != "latency")


def test_rush_slice_regression_blocks_even_if_overall_great():
    r = decide(PROD, cand(mae=5.0, mae_rush=12.0 * 1.0501))          # 5.01 % worse on rush hour
    assert r["promote"] is False and r["criteria"]["slice_rush"] is False and r["criteria"]["overall_gain"] is True
    assert decide(PROD, cand(mae=5.0, mae_rush=12.0 * 1.05))["promote"] is True    # exactly 5 %: allowed


def test_rain_slice_regression_blocks():
    r = decide(PROD, cand(mae=5.0, mae_rain=11.0 * 1.06))
    assert r["promote"] is False and r["criteria"]["slice_rain"] is False and r["criteria"]["slice_rush"] is True


def test_custom_thresholds_change_outcome():
    assert decide(PROD, cand(mae=8.0), min_rel_gain=0.20)["promote"] is True        # 20 % gain, needs 20 %
    assert decide(PROD, cand(mae=8.0), min_rel_gain=0.60)["promote"] is False
    assert decide(PROD, cand(p95_ms=20.0), max_p95_ms=25.0)["promote"] is True
    assert decide(PROD, cand(mae_rush=13.0), max_slice_regression=0.10)["promote"] is True   # 8.3 % < 10 %


def test_inputs_not_mutated_and_deterministic():
    p, c = copy.deepcopy(PROD), cand()
    c0 = copy.deepcopy(c)
    r1, r2 = decide(p, c), decide(p, c)
    assert p == PROD and c == c0 and r1 == r2


def test_zero_prod_mae_does_not_crash():
    z = dict(mae=0.0, mae_rush=0.0, mae_rain=0.0, p95_ms=1.0)
    assert decide(z, dict(z))["promote"] is False                    # no improvement possible -> no promotion
    assert decide(z, dict(z, mae=1.0))["promote"] is False
