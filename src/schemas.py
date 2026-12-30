"""Pydantic v2 schemas for raw ingestion, cleaned data, config, audits, and scoring."""

from __future__ import annotations

import math
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator


def _nan_to_none(value: object) -> object:
    """Convert float NaN values (e.g. from pandas) to None for optional fields."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _normalize_label(value: object) -> object:
    """Strip surrounding whitespace and title-case category labels."""
    if isinstance(value, str):
        return value.strip().title()
    return value


class MerchantCategory(StrEnum):
    DIGITAL_GOODS = "Digital Goods"
    ELECTRONICS = "Electronics"
    GAMING = "Gaming"
    GROCERIES = "Groceries"
    LUXURY = "Luxury"
    RESTAURANTS = "Restaurants"
    TRAVEL = "Travel"
    UTILITIES = "Utilities"


class PaymentMethod(StrEnum):
    BANK_TRANSFER = "Bank Transfer"
    CARD = "Card"
    WALLET_BALANCE = "Wallet Balance"


class DeviceType(StrEnum):
    DESKTOP = "Desktop"
    MOBILE = "Mobile"
    TABLET = "Tablet"


class DecisionAction(StrEnum):
    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class PolicyTier(StrEnum):
    AUTO_APPROVE = "AUTO_APPROVE"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    AUTO_BLOCK = "AUTO_BLOCK"


ACTION_TO_POLICY_TIER: dict[DecisionAction, PolicyTier] = {
    DecisionAction.APPROVE: PolicyTier.AUTO_APPROVE,
    DecisionAction.REVIEW: PolicyTier.MANUAL_REVIEW,
    DecisionAction.BLOCK: PolicyTier.AUTO_BLOCK,
}


class RawTransactionRecord(BaseModel):
    """Pre-cleaning CSV row schema (permits messy labels, nulls, and bad values for auditing)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    txn_id: str = Field(..., min_length=1)
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    amount_usd: float
    merchant_category: str = Field(..., min_length=1)
    payment_method: str = Field(..., min_length=1)
    device_type: str = Field(..., min_length=1)
    is_new_device: Literal[0, 1]
    account_age_days: float | None = None
    txns_last_24h: int = Field(..., ge=0)
    avg_amount_30d: float = Field(..., gt=0)
    failed_logins_24h: int = Field(..., ge=0)
    distance_from_home_km: float | None = Field(default=None, ge=0)
    is_international: Literal[0, 1]
    country_mismatch: Literal[0, 1]
    ip_risk_score: float | None = Field(default=None, ge=0, le=100)
    is_first_time_merchant: Literal[0, 1]
    fraud: Literal[0, 1]

    @field_validator("account_age_days", "distance_from_home_km", "ip_risk_score", mode="before")
    @classmethod
    def coerce_nan_to_none(cls, value: object) -> object:
        return _nan_to_none(value)

    @field_validator("amount_usd", "avg_amount_30d")
    @classmethod
    def ensure_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numeric amount must be finite.")
        return value


class PreImputeTransactionRecord(BaseModel):
    """Post-cleaning record before median imputation (used when impute_before_split=False)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    txn_id: str = Field(..., min_length=1)
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    amount_usd: float = Field(..., gt=0)
    merchant_category: MerchantCategory
    payment_method: PaymentMethod
    device_type: DeviceType
    is_new_device: Literal[0, 1]
    account_age_days: float | None = Field(default=None, ge=0)
    txns_last_24h: int = Field(..., ge=0)
    avg_amount_30d: float = Field(..., gt=0)
    failed_logins_24h: int = Field(..., ge=0)
    distance_from_home_km: float | None = Field(default=None, ge=0)
    is_international: Literal[0, 1]
    country_mismatch: Literal[0, 1]
    ip_risk_score: float | None = Field(default=None, ge=0, le=100)
    is_first_time_merchant: Literal[0, 1]
    amount_ratio: float = Field(..., gt=0)
    fraud: Literal[0, 1]

    @field_validator("account_age_days", "distance_from_home_km", "ip_risk_score", mode="before")
    @classmethod
    def coerce_nan_to_none(cls, value: object) -> object:
        return _nan_to_none(value)

    @field_validator("merchant_category", "payment_method", "device_type", mode="before")
    @classmethod
    def normalize_category(cls, value: object) -> object:
        return _normalize_label(value)

    @field_validator("amount_usd", "avg_amount_30d", "amount_ratio")
    @classmethod
    def ensure_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numeric value must be finite.")
        return value


class TransactionFeatures(BaseModel):
    """Inference-time schema matching Task 5 score_transaction(txn) (16 raw inputs)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    amount_usd: float = Field(..., gt=0)
    merchant_category: MerchantCategory
    payment_method: PaymentMethod
    device_type: DeviceType
    is_new_device: Literal[0, 1]
    account_age_days: float = Field(..., ge=0)
    txns_last_24h: int = Field(..., ge=0)
    avg_amount_30d: float = Field(..., gt=0)
    failed_logins_24h: int = Field(..., ge=0)
    distance_from_home_km: float = Field(..., ge=0)
    is_international: Literal[0, 1]
    country_mismatch: Literal[0, 1]
    ip_risk_score: float = Field(..., ge=0, le=100)
    is_first_time_merchant: Literal[0, 1]

    @field_validator("merchant_category", "payment_method", "device_type", mode="before")
    @classmethod
    def normalize_category(cls, value: object) -> object:
        return _normalize_label(value)

    @field_validator("amount_usd", "avg_amount_30d", "account_age_days", "distance_from_home_km", "ip_risk_score")
    @classmethod
    def ensure_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numeric feature must be finite.")
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def amount_ratio(self) -> float:
        return self.amount_usd / self.avg_amount_30d

    def to_feature_dict(self, feature_order: list[str]) -> dict[str, int | float | str]:
        """Return a single-row dictionary ordered identically to the training feature matrix X."""
        data = self.model_dump(mode="json")
        missing = [col for col in feature_order if col not in data]
        if missing:
            raise KeyError(f"Requested unknown feature columns: {missing}")
        return {col: data[col] for col in feature_order}


class CleanTransactionRecord(TransactionFeatures):
    """Fully cleaned, imputed record including identifier and target label."""

    txn_id: str = Field(..., min_length=1)
    fraud: Literal[0, 1]


class DataAuditReport(BaseModel):
    """Structured Task 1 cleaning and class-balance audit report."""

    model_config = ConfigDict(extra="forbid")

    rows_start: int = Field(..., ge=0)
    duplicates_removed: int = Field(..., ge=0)
    category_labels_before: int = Field(..., ge=0)
    category_labels_after: int = Field(..., ge=0)
    impossible_removed: int = Field(..., ge=0)
    impossible_amount_usd: int = Field(..., ge=0)
    impossible_account_age_days: int = Field(..., ge=0)
    rows_kept: int = Field(..., ge=0)
    missing_before_fill: dict[str, int]
    imputation_medians: dict[str, float]
    missing_after_fill: int = Field(..., ge=0)
    fraud_count: int = Field(..., ge=0)
    fraud_rate: float = Field(..., ge=0.0, le=1.0)
    always_genuine_accuracy: float = Field(..., ge=0.0, le=1.0)
    fraud_rate_mismatch_1: float = Field(..., ge=0.0, le=1.0)
    fraud_rate_mismatch_0: float = Field(..., ge=0.0, le=1.0)
    top_fraud_category: str
    top_fraud_category_rate: float = Field(..., ge=0.0, le=1.0)
    distance_outliers_gt_20015km: int = Field(..., ge=0)
    impute_before_split: bool

    def to_results_1(self) -> dict[str, Any]:
        """Format audit values matching the PDF Task 1 results_1 rounding conventions."""
        return {
            "rows_start": self.rows_start,
            "duplicates_removed": self.duplicates_removed,
            "category_labels_before": self.category_labels_before,
            "category_labels_after": self.category_labels_after,
            "impossible_removed": self.impossible_removed,
            "rows_kept": self.rows_kept,
            "missing_age": self.missing_before_fill.get("account_age_days", 0),
            "missing_distance": self.missing_before_fill.get("distance_from_home_km", 0),
            "missing_ip_risk": self.missing_before_fill.get("ip_risk_score", 0),
            "median_age": round(self.imputation_medians["account_age_days"], 1)
            if "account_age_days" in self.imputation_medians
            else None,
            "median_distance": round(self.imputation_medians["distance_from_home_km"], 1)
            if "distance_from_home_km" in self.imputation_medians
            else None,
            "median_ip_risk": round(self.imputation_medians["ip_risk_score"], 1)
            if "ip_risk_score" in self.imputation_medians
            else None,
            "fraud_count": self.fraud_count,
            "fraud_rate": round(self.fraud_rate, 4),
            "always_genuine_accuracy": round(self.always_genuine_accuracy, 4),
            "fraud_rate_mismatch_1": round(self.fraud_rate_mismatch_1, 3),
            "fraud_rate_mismatch_0": round(self.fraud_rate_mismatch_0, 3),
            "top_fraud_category": self.top_fraud_category,
            "top_fraud_category_rate": round(self.top_fraud_category_rate, 3),
        }


class FraudPrediction(BaseModel):
    """Structured output for single-transaction and batch scoring."""

    model_config = ConfigDict(extra="forbid")

    txn_id: str | None = None
    probability: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=100.0)
    action: DecisionAction
    policy_tier: PolicyTier | None = None
    review_threshold: float = Field(..., gt=0.0, lt=1.0)
    block_threshold: float = Field(..., gt=0.0, lt=1.0)
    model_version: str = Field(..., min_length=1)
    reason_codes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_thresholds_and_tier(self) -> FraudPrediction:
        if self.review_threshold >= self.block_threshold:
            raise ValueError("review_threshold must be strictly less than block_threshold.")
        if self.policy_tier is None:
            self.policy_tier = ACTION_TO_POLICY_TIER[self.action]
        return self


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    seed: int
    mode: Literal["pinned", "strict"]


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    raw_data: Path
    processed_dir: Path
    cleaned_data: Path
    audit_report: Path
    models_dir: Path
    reports_dir: Path


class SchemaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_col: str
    timestamp_col: str | None = None
    id_cols: list[str]
    entity_keys: list[str] = Field(default_factory=list)
    cat_cols: list[str]
    impute_cols: list[str]
    num_cols: list[str]
    allowed_categories: dict[str, list[str]]

    @model_validator(mode="after")
    def check_disjoint_roles(self) -> SchemaConfig:
        feature_cols = set(self.num_cols) | set(self.cat_cols)
        if self.target_col in feature_cols:
            raise ValueError(f"Target column '{self.target_col}' must not appear in feature columns.")
        leaked_ids = (set(self.id_cols) | set(self.entity_keys)) & feature_cols
        if leaked_ids:
            raise ValueError(f"ID/entity columns must not appear in feature columns: {sorted(leaked_ids)}")
        overlap = set(self.num_cols) & set(self.cat_cols)
        if overlap:
            raise ValueError(f"Columns cannot be both numeric and categorical: {sorted(overlap)}")
        return self


class CleaningConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    deduplicate_keep: Literal["first", "last"]
    drop_non_positive_amount: bool
    drop_negative_account_age: bool
    impute_strategy: Literal["median"]
    impute_before_split: bool
    warn_distance_km_gt: float = Field(..., gt=0)
    exclude_patterns: list[str] = Field(default_factory=lambda: ["__MACOSX", "._*"])


class FeaturesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engineered: dict[str, str]


class SplitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["stratified"]
    test_size: float = Field(..., gt=0.0, lt=1.0)
    random_state: int
    cv_n_splits: int = Field(..., ge=2)
    cv_shuffle: bool
    cv_scoring: str


class LogisticRegressionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_iter: int = Field(..., gt=0)
    random_state: int


class RandomForestConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_estimators: int = Field(..., gt=0)
    max_depth: int = Field(..., gt=0)
    min_samples_leaf: int = Field(..., gt=0)
    class_weight: str
    random_state: int
    n_jobs: int = Field(..., ge=1)


class GradientBoostingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    random_state: int


class IsolationForestConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_estimators: int = Field(..., gt=0)
    random_state: int


class RFGridSearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_depth: list[int] = Field(..., min_length=1)
    min_samples_leaf: list[int] = Field(..., min_length=1)


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_jobs: int = Field(..., ge=1)
    logistic_regression: LogisticRegressionConfig
    random_forest: RandomForestConfig
    gradient_boosting: GradientBoostingConfig
    isolation_forest: IsolationForestConfig
    rf_grid_search: RFGridSearchConfig


class CostsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fn_cost_usd: float = Field(..., gt=0)
    fp_cost_usd: float = Field(..., gt=0)


class ThresholdsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grid_start: float = Field(..., gt=0.0, lt=1.0)
    grid_stop: float = Field(..., gt=0.0, lt=1.0)
    grid_step: float = Field(..., gt=0.0, lt=1.0)
    auto_block_risk: float = Field(..., gt=0.0, lt=1.0)
    default_review_risk: float = Field(..., gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_ranges(self) -> ThresholdsConfig:
        if self.grid_start >= self.grid_stop:
            raise ValueError("grid_start must be strictly less than grid_stop.")
        if self.default_review_risk >= self.auto_block_risk:
            raise ValueError("default_review_risk must be strictly less than auto_block_risk.")
        return self


class CalibrationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    method: Literal["sigmoid", "isotonic"] = "sigmoid"


class ArtifactsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tuned_model_file: str = "tuned_rf.joblib"
    isolation_forest_file: str = "isolation_forest.joblib"
    metadata_file: str = "metadata.json"
    training_results_file: str = "training_results.json"
    experiment_log: Path = Path("EXPERIMENT_LOG.md")


class ClassificationMetrics(BaseModel):
    """Metric dictionary matching PDF results_2..results_4 conventions."""

    model_config = ConfigDict(extra="forbid")
    Accuracy: float = Field(..., ge=0.0, le=1.0)
    Precision: float = Field(..., ge=0.0, le=1.0)
    Recall: float = Field(..., ge=0.0, le=1.0)
    PR_AUC: float = Field(..., ge=0.0, le=1.0)
    ROC_AUC: float = Field(..., ge=0.0, le=1.0)


class CostMetrics(BaseModel):
    """Confusion matrix counts and business cost at a chosen probability threshold."""

    model_config = ConfigDict(extra="forbid")
    threshold: float = Field(..., ge=0.0, le=1.0)
    tn: int = Field(..., ge=0)
    fp: int = Field(..., ge=0)
    fn: int = Field(..., ge=0)
    tp: int = Field(..., ge=0)
    total_cost: float = Field(..., ge=0.0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)


class CVSummary(BaseModel):
    """Cross-validation PR-AUC summary on the training split."""

    model_config = ConfigDict(extra="forbid")
    mean_pr_auc: float = Field(..., ge=0.0, le=1.0)
    std_pr_auc: float = Field(..., ge=0.0, le=1.0)
    fold_scores: list[float]


class ModelArtifactMetadata(BaseModel):
    """Persisted metadata JSON accompanying trained artifacts in models/."""

    model_config = ConfigDict(extra="forbid")
    model_version: str = Field(..., min_length=1)
    run_id: str = Field(..., min_length=1)
    mode: Literal["pinned", "strict"]
    calibrated: bool
    calibration_method: Literal["sigmoid", "isotonic"] | None = None
    feature_columns: list[str]
    transformed_feature_names: list[str]
    best_params: dict[str, int]
    best_cv_pr_auc: float = Field(..., ge=0.0, le=1.0)
    review_threshold: float = Field(..., gt=0.0, lt=1.0)
    block_threshold: float = Field(..., gt=0.0, lt=1.0)
    cost_fn_usd: float = Field(..., gt=0.0)
    cost_fp_usd: float = Field(..., gt=0.0)
    train_rows: int = Field(..., gt=0)
    test_rows: int = Field(..., gt=0)
    train_fraud: int = Field(..., ge=0)
    test_fraud: int = Field(..., ge=0)
    contamination: float = Field(..., gt=0.0, lt=1.0)
    metrics_at_0_5: ClassificationMetrics
    cost_at_threshold: CostMetrics
    top_features: list[tuple[str, float]]


class AppConfig(BaseModel):
    """Validated runtime representation of configs/config.yaml."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    project: ProjectConfig
    paths: PathsConfig
    schema_cfg: SchemaConfig = Field(..., alias="schema")
    cleaning: CleaningConfig
    features: FeaturesConfig
    split: SplitConfig
    models: ModelsConfig
    costs: CostsConfig
    thresholds: ThresholdsConfig
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    artifacts: ArtifactsConfig = Field(default_factory=ArtifactsConfig)

    @classmethod
    def from_yaml(cls, config_path: Path = Path("configs/config.yaml")) -> AppConfig:
        """Load and validate a YAML configuration file."""
        import yaml

        with config_path.open("r", encoding="utf-8") as handle:
            raw_cfg = yaml.safe_load(handle)
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Expected YAML mapping in {config_path}, got {type(raw_cfg).__name__}.")
        return cls.model_validate(raw_cfg)


# Alias matching repository terminology for validated transaction records.
TransactionRecord = CleanTransactionRecord

__all__ = [
    "ACTION_TO_POLICY_TIER",
    "AppConfig",
    "ArtifactsConfig",
    "CVSummary",
    "CalibrationConfig",
    "ClassificationMetrics",
    "CleanTransactionRecord",
    "CleaningConfig",
    "CostMetrics",
    "CostsConfig",
    "DataAuditReport",
    "DecisionAction",
    "DeviceType",
    "FeaturesConfig",
    "FraudPrediction",
    "GradientBoostingConfig",
    "IsolationForestConfig",
    "LogisticRegressionConfig",
    "MerchantCategory",
    "ModelArtifactMetadata",
    "ModelsConfig",
    "PathsConfig",
    "PaymentMethod",
    "PolicyTier",
    "PreImputeTransactionRecord",
    "ProjectConfig",
    "RFGridSearchConfig",
    "RandomForestConfig",
    "RawTransactionRecord",
    "SchemaConfig",
    "SplitConfig",
    "ThresholdsConfig",
    "TransactionFeatures",
    "TransactionRecord",
]
