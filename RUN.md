# Running everything (from the project root, i.e. the folder that contains data/)
```
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python eta_data.py
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"

# Part A
pytest -q partA/test_eta_app.py
(cd partA && uvicorn eta_app:app --port 8000) &                  # add --workers 2 for A3.4; ETA_MODEL=../data/eta_v2.joblib for v2
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4 --out partA/loadtest_results.json
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 100

# Part B
export MLFLOW_TRACKING_URI=sqlite:///$PWD/mlflow.db
pytest -q partB/test_gate.py
python partB/eta_mlflow.py register
python partB/eta_mlflow.py gate | tee partB/gate_output.txt
python partB/eta_mlflow.py gate --min-rel-gain 0.60 | tee -a partB/gate_output.txt
./partB/serve_shadow.sh          # wait ~15 s
python partB/shadow_compare.py | tee partB/shadow_output.txt
kill $(cat /tmp/eta_shadow.pids)

# Part C  (starts its own 2-CPU Ray, ~1 min)
python partC/verify_ray.py | tee partC/verify_output.txt

# Part D  (against any running server)
python partD/smoke_eta.py --url http://localhost:8000 --expect-version v1 --max-p95-ms 80
python partD/smoke_eta.py --url http://localhost:5102/invocations --expect-version v2       # MLflow
python partD/smoke_eta.py --url http://localhost:8100 --expect-version v1 --format ray    # Ray app
```
