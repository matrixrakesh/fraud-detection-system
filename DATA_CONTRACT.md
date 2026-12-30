# Data Contract & Leakage Policy

> **Status:** Verified against `data/raw/transactions_project.csv` and `docs/Project_Problem_Statement.pdf`.

## Source File
- **File:** `data/raw/transactions_project.csv`
- **Raw shape:** `20,060` rows × `18` columns (`0` malformed rows)
- **Cleaned shape:** `19,986` rows × `19` columns (includes engineered `amount_ratio`)
- **Target column:** `fraud` (binary integer: `1` = fraud, `0` = legitimate)
- **Timestamp column:** `null` — no full datetime/UTC column exists (only cyclic `hour` `0..23` and `day_of_week` `0..6`, plus pre-aggregated `txns_last_24h` and `avg_amount_30d`)
- **Temporal split cutoffs:** `N/A` — cannot define timestamp cutoffs without a datetime column; PDF pins stratified 75/25 holdout
- **Entity keys:** `[]` — no `user_id`, `card_id`, or `merchant_id` columns exist in the CSV
- **Identifier column:** `txn_id` (format `T31000000`–`T31019999`, length 9; **never a model feature**)
- **Excluded ingestion artifacts:** `__MACOSX/` directories and `._*` AppleDouble files

## Column Schema
| Column | Raw Dtype | Allowed Domain | Raw Nulls | Role | Notes |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `txn_id` | `str` | Non-empty `T31XXXXXX` | 0 | `id` | Excluded from `X`; shuffled order, flat fraud rate across quartiles (`1.56%–1.72%`) |
| `hour` | `int64` | `0..23` | 0 | `numeric_feature` | Hour of day |
| `day_of_week` | `int64` | `0..6` | 0 | `numeric_feature` | `0` = Monday, `6` = Sunday |
| `amount_usd` | `float64` | `> 0` (cleaned) | 0 | `numeric_feature` | 8 negative rows dropped (`-2790.83` to `-19.53`); max `5000.00` |
| `merchant_category` | `str` | 8 canonical values | 0 | `categorical_feature` | 32 noisy raw variants → 8 after `.strip().title()` |
| `payment_method` | `str` | `Bank Transfer`, `Card`, `Wallet Balance` | 0 | `categorical_feature` | Clean in raw data |
| `device_type` | `str` | `Desktop`, `Mobile`, `Tablet` | 0 | `categorical_feature` | Clean in raw data |
| `is_new_device` | `int64` | `{0, 1}` | 0 | `numeric_feature` | Binary indicator |
| `account_age_days` | `float64` | `>= 0` (cleaned) | 615 | `numeric_feature` | 6 rows with `-5.0` dropped; 614 nulls remain before fill (median `538.0`) |
| `txns_last_24h` | `int64` | `>= 0` | 0 | `numeric_feature` | Observed range `0..8` |
| `avg_amount_30d` | `float64` | `> 0` | 0 | `numeric_feature` | Observed range `8.00..591.82` |
| `failed_logins_24h` | `int64` | `>= 0` | 0 | `numeric_feature` | Observed range `0..3` |
| `distance_from_home_km` | `float64` | `>= 0` | 770 | `numeric_feature` | 765 nulls remain before fill (median `21.1`); 1 simulation outlier `29,217.3 km` flagged (kept) |
| `is_international` | `int64` | `{0, 1}` | 0 | `numeric_feature` | Binary indicator |
| `country_mismatch` | `int64` | `{0, 1}` | 0 | `numeric_feature` | Subset of `is_international=1` (`0` mismatches when domestic) |
| `ip_risk_score` | `float64` | `0..100` | 610 | `numeric_feature` | 609 nulls remain before fill (median `22.0`); observed range `0..78` |
| `is_first_time_merchant` | `int64` | `{0, 1}` | 0 | `numeric_feature` | Binary indicator |
| `fraud` | `int64` | `{0, 1}` | 0 | `target` | 331 fraud (`1.66%` cleaned), 19,655 legitimate (`98.34%`) |
| `amount_ratio` | `float64` | `> 0` | 0 | `engineered_feature` | Computed after cleaning: `amount_usd / avg_amount_30d` |

## Canonical Categories (`merchant_category`, 8)
`Digital Goods`, `Electronics`, `Gaming`, `Groceries`, `Luxury`, `Restaurants`, `Travel`, `Utilities`.

## Pinned Cleaning Order (`mode: pinned`)
1. **Deduplicate:** Drop exact full-row duplicates (`keep="first"`), reset index (`-60` rows, all `fraud=0` → `20,000` rows).
2. **Standardize categories:** Apply `.strip().title()` on `merchant_category`, `payment_method`, and `device_type` (`merchant_category`: `32 → 8`).
3. **Remove impossible rows:** Drop `amount_usd <= 0` (`8` rows) or `account_age_days < 0` (`6` rows; `0` overlap, all `fraud=0`), reset index (`-14` rows → `19,986` rows kept).
4. **Count remaining nulls:** `account_age_days`: `614`, `distance_from_home_km`: `765`, `ip_risk_score`: `609`.
5. **Impute medians:** Fill with `538.0`, `21.1`, `22.0` respectively and verify `0` nulls remain.
6. **Engineer feature:** Add `amount_ratio = amount_usd / avg_amount_30d`.
7. **Audit warning (non-dropping):** Flag `distance_from_home_km > 20015.0` (1 row: `29,217.3 km`, kept to match pinned `rows_kept = 19,986`).

## Split & Validation Strategy
Because the dataset has no timestamp column or entity IDs, a temporal split is not feasible. Per `docs/Project_Problem_Statement.pdf`:

| Split | Size | Fraud Count | Purpose |
| :--- | :---: | :---: | :--- |
| Train (75% stratified) | `14,989` | `248` | Model fitting, 5-fold `StratifiedKFold` CV (`average_precision`), `GridSearchCV`, training-only oversampling (`29,482` rows), OOF cost threshold search |
| Test (25% stratified) | `4,997` | `83` | Final unbiased evaluation only (touched once per model/comparison) |

- Split command: `train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)`
- CV splitter: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on training set only

## Leakage Exclusions & Caveats
- **Excluded features:** `txn_id` (identifier) and `fraud` (target). No post-event columns exist.
- **Resampling:** Never oversample before splitting (Task 2.4 intentionally demonstrates the leakage inflation).
- **Preprocessors:** Always return a fresh `ColumnTransformer` per model pipeline; never share fitted transformers across models.
- **Thresholding:** Always choose the cost-optimal threshold from **training-set out-of-fold probabilities** (`cross_val_predict`), never from the test set.
- **Pre-split median imputation caveat:** Task 1 explicitly pins filling `account_age_days`, `distance_from_home_km`, and `ip_risk_score` with global medians before splitting (`impute_before_split: true` in `configs/config.yaml`). For strict production hygiene, set `impute_before_split: false` so `SimpleImputer(strategy="median")` runs inside each CV/train `Pipeline` fold.

## Cost & Decision Policy
- `COST_FN = $200` (missed fraud), `COST_FP = $5` (manual review of legitimate transaction)
- `risk_score = round(probability * 100, 1)`
- Actions (evaluated on probability `p`):
  - `p >= 0.60` → `BLOCK`
  - `p >= review_threshold` (Task 4 OOF cost-optimal, ref `0.28`) → `REVIEW`
  - otherwise → `APPROVE`
