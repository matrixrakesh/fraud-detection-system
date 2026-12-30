# AGENTS.md — Antigravity IDE Instructions

## Operating Mode
- Start in **Planning & Review Mode**: propose exact file edits, function signatures, and validation checks before writing implementation code.
- Make minimal, modular, OOP-friendly edits inside `src/` and keep configuration externalized in `configs/config.yaml`.

## Engineering Standards
- Use **Python 3.11+** with full type hints and **Pydantic v2** schemas in `src/schemas.py` for input/output validation.
- Keep modeling **scikit-learn only** (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`, `IsolationForest`; no `imbalanced-learn`, LightGBM, XGBoost, or CatBoost) to match `docs/Project_Problem_Statement.pdf`.
- Set `SEED = 42` and `n_jobs = 2` for forests and grid search.
- Keep preprocessing and resampling strictly **leakage-safe**:
  - Always split **before** oversampling/resampling; never share a fitted preprocessor across models.
  - Tune decision thresholds only on **training-set out-of-fold probabilities** (`cross_val_predict`), never on the test set.
  - Never use `txn_id` or `fraud` as input features.
  - *Pinned benchmark note*: `mode: pinned` in `configs/config.yaml` (`impute_before_split: true`) reproduces Task 1–5 reference numbers from `docs/Project_Problem_Statement.pdf`; set `impute_before_split: false` for strict in-pipeline median imputation.
- Use **stratified 75/25 holdout** (`test_size=0.25, random_state=42, stratify=y`) and **5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** scored with `average_precision` on the training set (no timestamp column exists in `transactions_project.csv`).
- Exclude `__MACOSX/`, `._*` files, raw data files, processed data files, `.venv/`, and trained artifacts from Git commits.

## Evaluation Rules
- Do **not** optimize or report raw accuracy as a primary metric (include `Accuracy` only where required by the PDF `results_1`–`results_5` dictionaries).
- Always report:
  1. PR-AUC (`average_precision_score`)
  2. ROC-AUC
  3. Precision & Recall (at `0.5` and cost-optimal threshold)
  4. Total Business Cost (`COST_FN * FN + COST_FP * FP`, with `COST_FN = $200`, `COST_FP = $5`) and action tier counts (`APPROVE`, `REVIEW`, `BLOCK`)

## Verification Gate
- After editing code, run `pytest -q` (including `tests/test_schemas.py` and `tests/test_no_leakage.py`) and log any new run in `EXPERIMENT_LOG.md`.
