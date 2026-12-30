# Implementation Plan — Fraud Detection System

Reconciled against `docs/Project_Problem_Statement.pdf` and `docs/Project_Structure_Guide.pdf`, using modular OOP Python in `src/` plus the single graded Colab notebook deliverable in `notebooks/fraud_detection_project.ipynb`.

## Phase 0: Spec Reconciliation & Setup
- [x] Extract exact column names, target definition, pinned settings, and evaluation criteria from `docs/Project_Problem_Statement.pdf`.
- [x] Reconcile folder structure against `docs/Project_Structure_Guide.pdf`.
- [x] Profile `data/raw/transactions_project.csv` (shape, dtypes, nulls, duplicates, label noise, impossible rows, class balance, leakage check).
- [x] Update `AGENTS.md`, `PLAN.md`, `DATA_CONTRACT.md`, `configs/config.yaml`, and `.gitignore`.

## Phase 1: Data Audit & Contracts (`src/schemas.py`, `src/ingest.py`)
- [x] Define Pydantic v2 models (`RawTransactionRecord`, `TransactionFeatures`, `CleanTransactionRecord` / `TransactionRecord`, `DataAuditReport`, `FraudPrediction`, `AppConfig`).
- [x] Implement OOP `TransactionIngestor` with pinned cleaning order, `__MACOSX`/`._*` exclusion, and UTC hook.
- [x] Persist `data/processed/transactions_cleaned.csv` and `reports/data_audit.json`, matching PDF Task 1 reference numbers exactly.
- [x] Add unit tests in `tests/test_schemas.py` and `tests/test_pipeline.py`.

## Phase 2: Preprocessing, Split & Imbalance (`src/features.py`)
- [x] Build fresh `ColumnTransformer` factory (`17 → 28` cols) with optional strict in-pipeline median imputation.
- [x] Stratified 75/25 split (`14,989` train / `248` fraud; `4,997` test / `83` fraud).
- [x] Training-only oversampling (`sklearn.utils.resample`, `29,482` rows).
- [x] Add reusable `CausalVelocityTransformer` (`closed="left"`) guarded for future timestamped datasets.
- [x] Add leakage tests in `tests/test_no_leakage.py` (all passing).

## Phase 3: Modeling & Cross-Validation (`src/train.py`)
- [x] `scikit-learn` only (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`, `IsolationForest`).
- [x] Isolated Task 2.4 intentional leakage demo (never saved).
- [x] 5-fold `StratifiedKFold` CV (`average_precision`) and `GridSearchCV` on Random Forest (`max_depth=14, min_samples_leaf=20`, CV AP `0.502`).
- [x] Optional `CalibratedClassifierCV` flag (`calibration.enabled: false` in pinned mode).
- [x] Persist `models/tuned_rf.joblib`, `models/isolation_forest.joblib`, `models/metadata.json`, `reports/training_results.json`, and log to `EXPERIMENT_LOG.md`.

## Phase 4: Cost Thresholding & Evaluation (`src/evaluate.py`)
- [x] Implement `ModelEvaluator` with PR-AUC, ROC-AUC, `Recall@1%/5% FPR`, `Precision@K`, cost-curve sweep (`reports/cost_curve.csv`), slice diagnostics, 3-tier `net_savings`, full 28-feature importance table, and `reports/evaluation_report.json`.
- [x] Export and visually inspect all 3 PNG charts (`reports/fraud_overview.png`, `reports/cost_curve.png`, `reports/feature_importance.png`) with `matplotlib 3.11.2` and `seaborn 0.13.2`.

## Phase 5: Scoring System & Deliverable Notebook (`src/predict.py`, `notebooks/fraud_detection_project.ipynb`)
- [x] Implement `TransactionScorer` / `score_transaction(txn)` returning `(risk, action)`, `PolicyTier` (`AUTO_APPROVE`/`MANUAL_REVIEW`/`AUTO_BLOCK`), and Pydantic `FraudPrediction` with ranked top-3 reason codes.
- [x] Verify Task 5 sample transactions (`Txn A`, `Txn B`, `Txn C`) and test-set action counts.
- [x] Generate self-contained `notebooks/fraud_detection_project.ipynb` matching PDF headings, `results_1`–`results_5`, and draft `Answer 1.5`–`5.6`.
- [x] Update `README.md` and `.gitignore` with final reproducible commands, results, risks, and exclusions.
- [x] Verify full test suite (`18 passed`) and commit code to Git.
