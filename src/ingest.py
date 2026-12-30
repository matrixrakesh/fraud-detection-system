"""Deterministic CSV ingestion, cleaning, schema validation, and audit reporting."""

from __future__ import annotations

import fnmatch
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from src.schemas import (
    AppConfig,
    CleanTransactionRecord,
    DataAuditReport,
    PreImputeTransactionRecord,
    RawTransactionRecord,
)

logger = logging.getLogger(__name__)


def load_config(config_path: Path = Path("configs/config.yaml")) -> AppConfig:
    """Load and validate YAML configuration via Pydantic v2."""
    return AppConfig.from_yaml(config_path)


class TransactionIngestor:
    """OOP ingestion pipeline implementing the pinned Task 1 cleaning sequence."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.imputation_medians: dict[str, float] = {}

    @property
    def raw_required_columns(self) -> list[str]:
        """Expected columns in the raw input CSV (excludes engineered amount_ratio)."""
        engineered = set(self.config.features.engineered.keys())
        base_num = [c for c in self.config.schema_cfg.num_cols if c not in engineered]
        return [
            *self.config.schema_cfg.id_cols,
            *base_num,
            *self.config.schema_cfg.cat_cols,
            self.config.schema_cfg.target_col,
        ]

    def is_excluded_artifact(self, path: Path) -> bool:
        """Return True for macOS metadata artifacts (e.g. __MACOSX/ entries or ._* files)."""
        patterns = self.config.cleaning.exclude_patterns
        return any(
            fnmatch.fnmatch(part, pattern)
            for part in path.parts
            for pattern in patterns
        )

    def discover_raw_files(self, directory: Path, pattern: str = "*.csv") -> list[Path]:
        """List candidate raw files sorted deterministically, excluding __MACOSX and ._* entries."""
        if not directory.exists():
            raise FileNotFoundError(f"Raw directory not found: {directory}")
        return sorted(
            p for p in directory.rglob(pattern)
            if p.is_file() and not self.is_excluded_artifact(p)
        )

    def load_raw(self, path: Path | None = None) -> pd.DataFrame:
        """Read raw CSV (rejecting excluded artifacts) and verify required columns exist."""
        csv_path = path or self.config.paths.raw_data
        if self.is_excluded_artifact(csv_path):
            raise ValueError(f"Refusing to load excluded artifact path: {csv_path}")
        if not csv_path.exists():
            raise FileNotFoundError(f"Raw dataset not found: {csv_path}")

        df = pd.read_csv(csv_path)
        missing_cols = sorted(set(self.raw_required_columns) - set(df.columns))
        if missing_cols:
            raise ValueError(f"Raw CSV missing required columns: {missing_cols}")
        return df

    def normalize_utc_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize configured timestamp_col to UTC if present; no-op when timestamp_col is null."""
        ts_col = self.config.schema_cfg.timestamp_col
        if ts_col is None:
            return df
        if ts_col not in df.columns:
            raise ValueError(f"Configured timestamp_col '{ts_col}' not found in DataFrame.")
        out = df.copy()
        out[ts_col] = pd.to_datetime(out[ts_col], utc=True, errors="raise")
        return out

    def validate_raw_schema(self, df: pd.DataFrame, sample_size: int | None = None) -> None:
        """Validate raw rows against RawTransactionRecord; raise ValueError with row index on drift."""
        target_df = df.head(sample_size) if sample_size is not None else df
        for idx, record in enumerate(target_df.to_dict(orient="records")):
            try:
                RawTransactionRecord.model_validate(record)
            except ValidationError as exc:
                raise ValueError(f"Raw schema validation failed at row {idx}: {exc}") from exc

    def deduplicate(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Step 1: Remove exact full-row duplicates (keep configured) and reset index."""
        rows_before = len(df)
        dedup_df = df.drop_duplicates(keep=self.config.cleaning.deduplicate_keep).reset_index(drop=True)
        return dedup_df, rows_before - len(dedup_df)

    def standardize_categories(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
        """Step 2: Strip whitespace and title-case categorical columns; track merchant_category counts."""
        out = df.copy()
        labels_before = int(out["merchant_category"].nunique(dropna=True))
        for col in self.config.schema_cfg.cat_cols:
            out[col] = out[col].astype(str).str.strip().str.title()
            allowed = set(self.config.schema_cfg.allowed_categories.get(col, []))
            if allowed:
                unexpected = sorted(set(out[col].unique()) - allowed)
                if unexpected:
                    raise ValueError(f"Unexpected values in '{col}' after normalization: {unexpected}")
        labels_after = int(out["merchant_category"].nunique(dropna=True))
        return out, labels_before, labels_after

    def remove_impossible_rows(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, int]:
        """Step 3: Drop rows with amount_usd <= 0 or account_age_days < 0 and reset index."""
        bad_amt_mask = (
            df["amount_usd"] <= 0
            if self.config.cleaning.drop_non_positive_amount
            else pd.Series(False, index=df.index)
        )
        bad_age_mask = (
            df["account_age_days"] < 0
            if self.config.cleaning.drop_negative_account_age
            else pd.Series(False, index=df.index)
        )
        bad_any_mask = bad_amt_mask | bad_age_mask
        cleaned = df.loc[~bad_any_mask].reset_index(drop=True)
        return cleaned, int(bad_any_mask.sum()), int(bad_amt_mask.sum()), int(bad_age_mask.sum())

    def count_missing(self, df: pd.DataFrame, cols: list[str]) -> dict[str, int]:
        """Step 4: Count missing values per column after Steps 1–3."""
        return {col: int(df[col].isna().sum()) for col in cols}

    def impute_medians(self, df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
        """Step 5: Fill specified columns with median and assert zero remaining nulls."""
        out = df.copy()
        medians: dict[str, float] = {}
        for col in cols:
            median_val = float(out[col].median())
            medians[col] = median_val
            out[col] = out[col].fillna(median_val)
        remaining = int(out[cols].isna().sum().sum())
        if remaining != 0:
            raise ValueError(f"Expected 0 missing values after imputation, found {remaining}.")
        self.imputation_medians = medians
        return out, medians

    def add_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add amount_ratio = amount_usd / avg_amount_30d (guarding against zero/negative denominator)."""
        out = df.copy()
        if (out["avg_amount_30d"] <= 0).any():
            raise ValueError("Cannot compute amount_ratio: avg_amount_30d contains non-positive values.")
        out["amount_ratio"] = out["amount_usd"] / out["avg_amount_30d"]
        return out

    def validate_clean_schema(self, df: pd.DataFrame, allow_nulls: bool = False) -> None:
        """Validate cleaned rows against CleanTransactionRecord (or PreImputeTransactionRecord)."""
        model_cls = PreImputeTransactionRecord if allow_nulls else CleanTransactionRecord
        records = df.to_dict(orient="records")
        for idx, record in enumerate(records):
            if not allow_nulls:
                # amount_ratio is a computed_field on CleanTransactionRecord (extra="forbid")
                record = {k: v for k, v in record.items() if k != "amount_ratio"}
            try:
                model_cls.model_validate(record)
            except ValidationError as exc:
                raise ValueError(f"Clean schema validation failed at row {idx}: {exc}") from exc

    def build_audit_report(self, df_clean: pd.DataFrame, stats: dict[str, Any]) -> DataAuditReport:
        """Compute Task 1 summary statistics and validate via DataAuditReport."""
        target = self.config.schema_cfg.target_col
        fraud_count = int(df_clean[target].sum())
        fraud_rate = float(df_clean[target].mean())
        mismatch_rates = df_clean.groupby("country_mismatch")[target].mean()
        cat_rates = df_clean.groupby("merchant_category")[target].mean().sort_values(ascending=False)
        dist_thresh = self.config.cleaning.warn_distance_km_gt
        distance_outliers = int((df_clean["distance_from_home_km"] > dist_thresh).sum())
        if distance_outliers:
            logger.warning(
                "Detected %d row(s) with distance_from_home_km > %.1f km (kept per pinned contract).",
                distance_outliers,
                dist_thresh,
            )

        return DataAuditReport(
            rows_start=stats["rows_start"],
            duplicates_removed=stats["duplicates_removed"],
            category_labels_before=stats["category_labels_before"],
            category_labels_after=stats["category_labels_after"],
            impossible_removed=stats["impossible_removed"],
            impossible_amount_usd=stats["impossible_amount_usd"],
            impossible_account_age_days=stats["impossible_account_age_days"],
            rows_kept=len(df_clean),
            missing_before_fill=stats["missing_before_fill"],
            imputation_medians=stats["imputation_medians"],
            missing_after_fill=int(df_clean.isna().sum().sum()),
            fraud_count=fraud_count,
            fraud_rate=fraud_rate,
            always_genuine_accuracy=1.0 - fraud_rate,
            fraud_rate_mismatch_1=float(mismatch_rates.loc[1]),
            fraud_rate_mismatch_0=float(mismatch_rates.loc[0]),
            top_fraud_category=str(cat_rates.index[0]),
            top_fraud_category_rate=float(cat_rates.iloc[0]),
            distance_outliers_gt_20015km=distance_outliers,
            impute_before_split=self.config.cleaning.impute_before_split,
        )

    def run(self, save: bool = True) -> tuple[pd.DataFrame, DataAuditReport]:
        """Execute the configured cleaning pipeline and validate output contracts."""
        df_raw = self.load_raw()
        self.validate_raw_schema(df_raw)
        rows_start = len(df_raw)

        df_step1, duplicates_removed = self.deduplicate(df_raw)
        df_step1 = self.normalize_utc_timestamps(df_step1)
        df_step2, labels_before, labels_after = self.standardize_categories(df_step1)
        df_step3, impossible_removed, bad_amt, bad_age = self.remove_impossible_rows(df_step2)

        impute_cols = self.config.schema_cfg.impute_cols
        missing_before = self.count_missing(df_step3, impute_cols)

        if self.config.cleaning.impute_before_split:
            df_step5, medians = self.impute_medians(df_step3, impute_cols)
            allow_nulls = False
        else:
            df_step5 = df_step3
            medians = {}
            self.imputation_medians = {}
            allow_nulls = True

        df_clean = self.add_engineered_features(df_step5)
        self.validate_clean_schema(df_clean, allow_nulls=allow_nulls)

        report = self.build_audit_report(
            df_clean,
            {
                "rows_start": rows_start,
                "duplicates_removed": duplicates_removed,
                "category_labels_before": labels_before,
                "category_labels_after": labels_after,
                "impossible_removed": impossible_removed,
                "impossible_amount_usd": bad_amt,
                "impossible_account_age_days": bad_age,
                "missing_before_fill": missing_before,
                "imputation_medians": medians,
            },
        )
        if save:
            self.save_outputs(df_clean, report)
        return df_clean, report

    def save_outputs(self, df_clean: pd.DataFrame, report: DataAuditReport) -> None:
        """Persist cleaned transactions CSV and Task 1 audit JSON."""
        cleaned_path = self.config.paths.cleaned_data
        audit_path = self.config.paths.audit_report
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(cleaned_path, index=False)
        audit_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


def main(config_path: Path = Path("configs/config.yaml")) -> None:
    """CLI entry point for `python -m src.ingest`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(config_path)
    ingestor = TransactionIngestor(cfg)
    _, report = ingestor.run(save=True)
    logger.info("Ingestion complete: %s", report.to_results_1())


if __name__ == "__main__":
    main()
