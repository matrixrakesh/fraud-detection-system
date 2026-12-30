# Fraud Detection System

Modular OOP fraud detection pipeline (`scikit-learn` only) plus a self-contained Google Colab deliverable notebook aligned with `docs/Project_Problem_Statement.pdf` and `docs/Project_Structure_Guide.pdf`.

## Directory Layout
- `docs/`: Problem statement and structure guide PDFs
- `data/raw/`: Raw `transactions_project.csv` (Git-ignored)
- `data/processed/`: Cleaned `transactions_cleaned.csv` (Git-ignored)
- `configs/config.yaml`: Externalized schema, split, model, cost, and threshold settings
- `src/`:
  - `schemas.py`: Pydantic v2 validation models (`TransactionRecord`, `TransactionFeatures`, `FraudPrediction`, `PolicyTier`, `AppConfig`, `ModelArtifactMetadata`)
  - `ingest.py`: Deterministic cleaning, `__MACOSX`/`._*` exclusion, UTC timestamp normalization hook, audit reporting
  - `features.py`: Fresh `ColumnTransformer` factory, stratified split, train-only oversampling, reusable `CausalVelocityTransformer`
  - `train.py`: Tasks 2–5 training, 5-fold CV, `GridSearchCV`, optional calibration, OOF cost thresholding, `IsolationForest`, artifact saving, `EXPERIMENT_LOG.md` updates
  - `evaluate.py`: PR-AUC, ROC-AUC, `Recall@1%/5% FPR`, `Precision@K`, slice diagnostics, 3-tier `net_savings`, cost curve CSV, full feature importance, and PNG charts
  - `predict.py`: `TransactionScorer` / `score_transaction()` returning `APPROVE`/`REVIEW`/`BLOCK` plus `AUTO_APPROVE`/`MANUAL_REVIEW`/`AUTO_BLOCK` policy tiers and ranked top-3 reason codes
- `models/`: Saved `tuned_rf.joblib`, `isolation_forest.joblib`, `metadata.json` (Git-ignored)
- `reports/`: `data_audit.json`, `training_results.json`, `evaluation_report.json`, `cost_curve.csv`, and PNG charts (Git-ignored)
- `notebooks/fraud_detection_project.ipynb`: Self-contained graded Colab deliverable
- `tests/`: Schema, leakage, and end-to-end pipeline unit tests (`18 passed`)

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn pydantic pyyaml joblib pytest matplotlib seaborn
```

Run the pipeline end-to-end:
```bash
python -m src.ingest
python -m src.train
python -m src.evaluate
python -m src.predict
pytest -q
```

## Key Verified Results (`mode: pinned`, `SEED=42`)
- **Dataset**: `20,060` raw → `19,986` cleaned (`331` fraud, `1.66%`; `17` input → `28` transformed cols)
- **Split**: stratified 75/25 (`14,989` train / `248` fraud; `4,997` test / `83` fraud)
- **Tuned Random Forest** (`max_depth=14, min_samples_leaf=20`): CV PR-AUC `0.502`, Test PR-AUC **`0.496`**, ROC-AUC **`0.901`**
- **Ranking Metrics**: `Recall @ 1% FPR = 0.482`, `Recall @ 5% FPR = 0.627`; `Precision@50 = 0.700` (`35` frauds), `Precision@100 = 0.410` (`41` frauds)
- **Cost Threshold** (`$200` FN / `$5` FP, train OOF): **`0.28`** (test cost **`$7,745 → $6,875`**, Recall `0.578 → 0.735`)
- **3-Tier Net Savings** (`AUTO_BLOCK ≥ 0.60`, `MANUAL_REVIEW ≥ 0.28`, `$25` assumed false-block loss): **`$24,225.01`** (actual `amount_usd`) / **`$8,375.00`** (flat `$200` FN cost)
- **Top 3 features**: `amount_ratio` (`0.260`), `amount_usd` (`0.162`), `hour` (`0.091`)
- **Task 5 Scoring**: Txn A `2.4` (`APPROVE` / `AUTO_APPROVE`), Txn B `88.6` (`BLOCK` / `AUTO_BLOCK`), Txn C `76.0` (`BLOCK` / `AUTO_BLOCK`)
- **Exported Charts** (local, Git-ignored): `reports/fraud_overview.png`, `reports/cost_curve.png`, `reports/feature_importance.png`

## Remaining Risks & Assumptions
- Simulated data with no real timestamps or entity IDs — chronological drift and multi-account rings are not captured.
- `mode: pinned` imputes medians before splitting to match PDF reference numbers; use `impute_before_split: false` (`mode: strict`) in production.
- Random Forest probabilities are uncalibrated by default (`calibration.enabled: false`).
- `$25` genuine `AUTO_BLOCK` penalty is an assumed placeholder pending stakeholder sign-off (`63` genuine blocks on the test set).
- `1` row has `distance_from_home_km = 29,217.3` km (flagged, kept per pinned contract).

## Colab Deliverable
Upload `data/raw/transactions_project.csv` and [notebooks/fraud_detection_project.ipynb](notebooks/fraud_detection_project.ipynb) to Google Colab, personalize the draft **Answer 1.5–5.6** markdown cells in your own words, then run **Runtime → Restart and run all** before submitting.
