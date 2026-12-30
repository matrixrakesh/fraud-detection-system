# Experiment Log

> Aligned with `docs/Project_Problem_Statement.pdf` (`scikit-learn` only, stratified 75/25 holdout, 5-fold `StratifiedKFold`, `COST_FN = $200`, `COST_FP = $5`). Raw `Accuracy` is omitted as a primary metric and stored inside `reports/training_results.json` for PDF dictionary parity.

| Run ID | Date | Model | Mode / Split | Calibrated | PR-AUC | ROC-AUC | Precision (0.5 / thr) | Recall (0.5 / thr) | Threshold | Test Cost (0.5 -> thr) | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `run_20261227_165038_lr_plain` | 2026-12-27 | lr_plain | pinned / 75-25 stratified | No | 0.277 | 0.886 | 0.667 / — | 0.120 / — | 0.50 | — | Logistic Regression (plain) |
| `run_20261227_165038_lr_balanced` | 2026-12-27 | lr_balanced | pinned / 75-25 stratified | No | 0.184 | 0.888 | 0.081 / — | 0.795 / — | 0.50 | — | Logistic Regression (balanced) |
| `run_20261227_165038_lr_oversampled` | 2026-12-27 | lr_oversampled | pinned / 75-25 stratified | No | 0.186 | 0.887 | 0.080 / — | 0.783 / — | 0.50 | — | Logistic Regression (train oversampled) |
| `run_20261227_165038_rf_baseline` | 2026-12-27 | rf_baseline | pinned / 75-25 stratified | No | 0.465 | 0.899 | 0.168 / — | 0.578 / — | 0.50 | — | Random Forest (pinned baseline) |
| `run_20261227_165038_gb_baseline` | 2026-12-27 | gb_baseline | pinned / 75-25 stratified | No | 0.433 | 0.885 | 0.714 / — | 0.422 / — | 0.50 | — | Gradient Boosting (pinned baseline) |
| `run_20261227_165038_rf_tuned` | 2026-12-27 | rf_tuned | pinned / 75-25 stratified | No | 0.496 | 0.901 | 0.244 / 0.110 | 0.578 / 0.735 | 0.28 | $7,745 -> $6,875 | CV AP=0.502, params={'max_depth': 14, 'min_samples_leaf': 20} |
| `run_20261227_165038_iso_forest` | 2026-12-27 | isolation_forest | pinned / 75-25 stratified | No | 0.066 | 0.784 | — | — | — | — | Unsupervised (contamination=0.0165) |
