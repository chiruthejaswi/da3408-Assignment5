#!/usr/bin/env bash
# Starts prod (alias @prod) on :5101 and candidate (alias @candidate) on :5102.  Run from the project root.
# Stop with:  kill $(cat /tmp/eta_shadow.pids)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-sqlite:///$PWD/mlflow.db}
export PYTHONPATH=$PWD/partB:$PYTHONPATH
mlflow models serve -m "models:/eta-model@prod"      -p 5101 --env-manager local > shadow_prod.log 2>&1 & echo $! > /tmp/eta_shadow.pids
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local > shadow_cand.log 2>&1 & echo $! >> /tmp/eta_shadow.pids
echo "started; wait ~15 s, then: python partB/shadow_compare.py"
