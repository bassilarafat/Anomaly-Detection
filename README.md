# Real-Time Anomaly Detection & Alerting System (IoT time series)

DEPI graduation project. Predictive-maintenance anomaly detection on 3 machines x 600 one-minute readings
(vibration, acoustic, temperature, current, IMF_1..3, label).

## Headline results
- Mahalanobis distance + CUSUM / stuck-sensor monitor: recall 1.00, test F1 0.98 (1 false alarm in 270 readings), about 0.01 ms per reading, the only configuration that detected all five injected anomaly types.
- The dataset is easy (faults shift all sensors by 6 to 8 SD), so most models reach F1 near 1.0; the useful findings come from label-free thresholds, time-based CV, stress tests and latency.
- Whole-window autoencoder and rolling features fail (echo effect after a spike).

## Notebooks (start here)
Run in order from the `notebooks/` folder (outputs are already saved inside them):
`00_Project_Overview` · `01_EDA` · `02_Modeling_and_Evaluation` · `03_Stress_Tests_and_Thresholds` · `04_Streaming_Alerting_Pipeline` · `05_LSTM_Autoencoder_PyTorch` (written, NOT executed: needs PyTorch).
Notebooks 2 to 4 reuse files written by earlier ones (`outputs/eda_facts.json`, results CSVs).

## Layout
- `src/anomaly/` package: data, features, models, metrics, monitors, streaming scorer + alert manager, SQLite store, service, FastAPI app
- `scripts/01..06_*.py` run the pipeline; `tests/test_core.py` has 6 unit tests
- `outputs/` figures, result CSVs, model bundle, logs

## Run as plain scripts (same pipeline)
```
pip install -r requirements.txt
python scripts/01_eda.py
python scripts/02_experiments.py
python scripts/03_stress_tests.py
python scripts/04_threshold_analysis.py
python scripts/05_stream_demo.py
python scripts/06_figures.py
python tests/test_core.py
```
`DATA_PATH` overrides the dataset location. Seeds are fixed; reruns match (timings vary).

## Not run in the build environment
No network, so these were written but not executed: FastAPI app (`src/anomaly/api.py`), Dockerfile, webhook notifier,
`scripts/train_lstm_ae_torch.py` (the real LSTM autoencoder; the reported "window AE" is a dense scikit-learn stand-in).
Azure (Event Hubs, Functions, Monitor), MLflow, PostgreSQL and Power BI/Grafana were not built.
