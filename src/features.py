"""Leakage-safe preprocessing, stratified splitting, oversampling, and optional causal velocity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

from src.schemas import AppConfig


@dataclass(frozen=True)
class DatasetSplit:
    """Immutable holdout split container."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


class FeaturePipelineBuilder:
    """Factory that always creates a fresh, unfitted ColumnTransformer/Pipeline per model."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    @property
    def num_columns(self) -> list[str]:
        return list(self.config.schema_cfg.num_cols)

    @property
    def cat_columns(self) -> list[str]:
        return list(self.config.schema_cfg.cat_cols)

    @property
    def feature_columns(self) -> list[str]:
        """Exact ordered input feature list: NUM_COLS (14) + CAT_COLS (3) = 17."""
        return [*self.num_columns, *self.cat_columns]

    def extract_xy(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Extract X (17 ordered features) and y (target), guarding against ID/target leakage."""
        target = self.config.schema_cfg.target_col
        forbidden = set(self.config.schema_cfg.id_cols) | set(self.config.schema_cfg.entity_keys) | {target}
        leaked = forbidden & set(self.feature_columns)
        if leaked:
            raise ValueError(f"Forbidden columns present in feature_columns: {sorted(leaked)}")

        missing = [c for c in [*self.feature_columns, target] if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame missing required columns: {missing}")

        X = df[self.feature_columns].copy()
        y = df[target].astype(int).copy()
        return X, y

    def build_preprocessor(self) -> ColumnTransformer:
        """Return a fresh, unfitted ColumnTransformer matching pinned or strict imputation mode."""
        if self.config.cleaning.impute_before_split:
            num_transformer: Any = StandardScaler()
        else:
            num_transformer = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy=self.config.cleaning.impute_strategy)),
                    ("scaler", StandardScaler()),
                ]
            )
        cat_transformer = OneHotEncoder(handle_unknown="ignore")
        return ColumnTransformer(
            [
                ("num", num_transformer, self.num_columns),
                ("cat", cat_transformer, self.cat_columns),
            ]
        )

    def build_model_pipeline(self, estimator: Any) -> Pipeline:
        """Wrap an estimator with a fresh, unshared preprocessor."""
        return Pipeline([("pre", self.build_preprocessor()), ("model", estimator)])


class DataSplitter:
    """Deterministic stratified holdout and cross-validation splitter."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def train_test_split(self, X: pd.DataFrame, y: pd.Series) -> DatasetSplit:
        """Run pinned stratified train/test split (75/25, seed=42)."""
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.split.test_size,
            random_state=self.config.split.random_state,
            stratify=y,
        )
        return DatasetSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

    def make_cv(self) -> StratifiedKFold:
        """Return pinned 5-fold StratifiedKFold splitter."""
        return StratifiedKFold(
            n_splits=self.config.split.cv_n_splits,
            shuffle=self.config.split.cv_shuffle,
            random_state=self.config.split.random_state,
        )


class TrainingOversampler:
    """Training-set-only random oversampling using scikit-learn (no imbalanced-learn)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def resample_train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Upsample minority fraud rows with replacement to match genuine count, then shuffle."""
        target_name = y_train.name or "__target__"
        combined = X_train.copy()
        combined[target_name] = y_train.values

        genuine = combined.loc[combined[target_name] == 0]
        fraud = combined.loc[combined[target_name] == 1]
        if len(genuine) == 0 or len(fraud) == 0:
            raise ValueError("Both classes must be present before oversampling.")

        fraud_upsampled = resample(
            fraud,
            replace=True,
            n_samples=len(genuine),
            random_state=self.random_state,
        )
        balanced = (
            pd.concat([genuine, fraud_upsampled], axis=0)
            .sample(frac=1.0, random_state=self.random_state)
            .reset_index(drop=True)
        )
        y_os = balanced.pop(target_name).astype(int)
        return balanced, y_os


class CausalVelocityTransformer:
    """Reusable strictly-prior (< t) rolling velocity features for future timestamped datasets.

    NOTE: NOT activated on transactions_project.csv because that CSV has no timestamp column
    and no entity key (only pre-aggregated txns_last_24h and avg_amount_30d).
    """

    def __init__(
        self,
        timestamp_col: str,
        entity_key: str,
        amount_col: str = "amount_usd",
        windows: tuple[str, ...] = ("1h", "24h", "7d", "30d"),
    ) -> None:
        self.timestamp_col = timestamp_col
        self.entity_key = entity_key
        self.amount_col = amount_col
        self.windows = windows

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute per-entity rolling count, spend sum, and gap seconds using strictly prior (< t) rows."""
        required = {self.timestamp_col, self.entity_key, self.amount_col}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"CausalVelocityTransformer missing required columns: {missing}")

        out = df.copy()
        out["_orig_pos"] = range(len(out))
        out[self.timestamp_col] = pd.to_datetime(out[self.timestamp_col], utc=True, errors="raise")
        sorted_df = out.sort_values([self.entity_key, self.timestamp_col, "_orig_pos"], kind="mergesort")

        parts: list[pd.DataFrame] = []
        for _, grp in sorted_df.groupby(self.entity_key, sort=False):
            g = grp.copy()
            ts = g[self.timestamp_col]
            amt_indexed = pd.Series(g[self.amount_col].to_numpy(dtype=float), index=ts)

            for win in self.windows:
                pd_win = win.replace("d", "D")
                rolled = amt_indexed.rolling(pd_win, closed="left")
                g[f"txn_count_{win}"] = rolled.count().fillna(0.0).to_numpy(dtype=float)
                g[f"spend_sum_{win}"] = rolled.sum().fillna(0.0).to_numpy(dtype=float)

            # Time since strictly prior transaction (< t): identical timestamps do not borrow from ties.
            prev_ts = ts.where(ts != ts.shift(1)).ffill().shift(1)
            g["time_since_last_txn_sec"] = (ts - prev_ts).dt.total_seconds()
            parts.append(g)

        result = pd.concat(parts, axis=0).sort_values("_orig_pos").drop(columns=["_orig_pos"])
        result.index = df.index
        return result
