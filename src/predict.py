"""Single-transaction and batch fraud scoring using persisted model artifacts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ingest import load_config
from src.schemas import (
    ACTION_TO_POLICY_TIER,
    AppConfig,
    DecisionAction,
    FraudPrediction,
    MerchantCategory,
    ModelArtifactMetadata,
    PolicyTier,
    TransactionFeatures,
)

logger = logging.getLogger(__name__)

# Exact Task 5 reference transactions from docs/Project_Problem_Statement.pdf.
TASK5_SAMPLE_TRANSACTIONS: dict[str, dict[str, Any]] = {
    "Txn A": {
        "hour": 12,
        "day_of_week": 2,
        "amount_usd": 38.0,
        "merchant_category": "Restaurants",
        "payment_method": "Card",
        "device_type": "Mobile",
        "is_new_device": 0,
        "account_age_days": 1100,
        "txns_last_24h": 1,
        "avg_amount_30d": 44.0,
        "failed_logins_24h": 0,
        "distance_from_home_km": 5.0,
        "is_international": 0,
        "country_mismatch": 0,
        "ip_risk_score": 12,
        "is_first_time_merchant": 0,
    },
    "Txn B": {
        "hour": 15,
        "day_of_week": 5,
        "amount_usd": 850.0,
        "merchant_category": "Electronics",
        "payment_method": "Card",
        "device_type": "Desktop",
        "is_new_device": 1,
        "account_age_days": 300,
        "txns_last_24h": 2,
        "avg_amount_30d": 110.0,
        "failed_logins_24h": 1,
        "distance_from_home_km": 3800.0,
        "is_international": 1,
        "country_mismatch": 1,
        "ip_risk_score": 55,
        "is_first_time_merchant": 1,
    },
    "Txn C": {
        "hour": 2,
        "day_of_week": 6,
        "amount_usd": 520.0,
        "merchant_category": "Digital Goods",
        "payment_method": "Wallet Balance",
        "device_type": "Mobile",
        "is_new_device": 1,
        "account_age_days": 9,
        "txns_last_24h": 8,
        "avg_amount_30d": 30.0,
        "failed_logins_24h": 3,
        "distance_from_home_km": 12.0,
        "is_international": 0,
        "country_mismatch": 0,
        "ip_risk_score": 48,
        "is_first_time_merchant": 1,
    },
}


class TransactionScorer:
    """Loads the tuned model once and scores transactions without refitting."""

    def __init__(self, model: Any, metadata: ModelArtifactMetadata) -> None:
        self.model = model
        self.metadata = metadata

    @classmethod
    def from_artifacts(cls, config: AppConfig) -> TransactionScorer:
        """Instantiate scorer from persisted model and metadata artifacts."""
        models_dir = config.paths.models_dir
        model_path = models_dir / config.artifacts.tuned_model_file
        meta_path = models_dir / config.artifacts.metadata_file
        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Missing model artifacts under {models_dir}. Run `python -m src.train` first."
            )
        model = joblib.load(model_path)
        metadata = ModelArtifactMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        return cls(model=model, metadata=metadata)

    def decide_action(self, probability: float) -> DecisionAction:
        """Map probability to APPROVE / REVIEW / BLOCK using pinned thresholds."""
        if probability >= self.metadata.block_threshold:
            return DecisionAction.BLOCK
        if probability >= self.metadata.review_threshold:
            return DecisionAction.REVIEW
        return DecisionAction.APPROVE

    def decide_policy_tier(self, probability: float) -> PolicyTier:
        """Map probability to AUTO_APPROVE / MANUAL_REVIEW / AUTO_BLOCK policy tier."""
        return ACTION_TO_POLICY_TIER[self.decide_action(probability)]

    def derive_reason_codes(self, features: TransactionFeatures, top_k: int | None = None) -> list[str]:
        """Generate ranked plain-language risk drivers aligned with top model features."""
        reasons: list[str] = []
        if features.amount_ratio >= 3.0:
            reasons.append(f"high_amount_ratio ({features.amount_ratio:.1f}x 30d avg)")
        if features.amount_usd >= 500.0:
            reasons.append(f"high_amount (${features.amount_usd:,.2f})")
        if 0 <= features.hour <= 5:
            reasons.append(f"unusual_hour ({features.hour:02d}:00)")
        if features.merchant_category in {MerchantCategory.LUXURY, MerchantCategory.ELECTRONICS}:
            reasons.append(f"high_risk_category ({features.merchant_category.value})")
        if features.country_mismatch == 1:
            reasons.append("country_mismatch")
        if features.is_international == 1:
            reasons.append("international_payment")
        if features.distance_from_home_km >= 500.0:
            reasons.append(f"far_from_home ({features.distance_from_home_km:,.1f} km)")
        if features.is_new_device == 1:
            reasons.append("new_device")
        if features.account_age_days <= 30:
            reasons.append(f"young_account ({int(features.account_age_days)} days)")
        if features.failed_logins_24h >= 1:
            reasons.append(f"failed_logins_24h ({features.failed_logins_24h})")
        if features.txns_last_24h >= 5:
            reasons.append(f"high_velocity_24h ({features.txns_last_24h} txns)")
        if features.ip_risk_score >= 45:
            reasons.append(f"elevated_ip_risk ({features.ip_risk_score:.0f})")
        if features.is_first_time_merchant == 1:
            reasons.append("first_time_merchant")
        selected = reasons or ["normal_transaction_profile"]
        return selected[:top_k] if top_k is not None else selected

    def score_one(self, txn: dict[str, Any], txn_id: str | None = None, top_k_reasons: int = 3) -> FraudPrediction:
        """Validate one transaction, compute risk_score, action, policy_tier, and top reason codes."""
        features = TransactionFeatures.model_validate(txn)
        ordered = features.to_feature_dict(self.metadata.feature_columns)
        row_df = pd.DataFrame([ordered], columns=self.metadata.feature_columns)
        prob = float(self.model.predict_proba(row_df)[0, 1])
        action = self.decide_action(prob)
        return FraudPrediction(
            txn_id=txn_id,
            probability=prob,
            risk_score=round(prob * 100.0, 1),
            action=action,
            policy_tier=ACTION_TO_POLICY_TIER[action],
            review_threshold=self.metadata.review_threshold,
            block_threshold=self.metadata.block_threshold,
            model_version=self.metadata.model_version,
            reason_codes=self.derive_reason_codes(features, top_k=top_k_reasons),
        )

    def score_transaction(self, txn: dict[str, Any]) -> tuple[float, str]:
        """PDF Task 5 scoring function returning (risk_score, action_label)."""
        pred = self.score_one(txn)
        return pred.risk_score, pred.action.value

    def score_batch(self, df: pd.DataFrame) -> list[FraudPrediction]:
        """Validate and score a batch DataFrame in vectorized fashion."""
        id_col = "txn_id" if "txn_id" in df.columns else None
        validated: list[TransactionFeatures] = []
        ids: list[str | None] = []

        for row in df.to_dict(orient="records"):
            tid = str(row.pop(id_col)) if id_col else None
            row.pop("fraud", None)
            row.pop("amount_ratio", None)
            validated.append(TransactionFeatures.model_validate(row))
            ids.append(tid)

        feat_df = pd.DataFrame(
            [f.to_feature_dict(self.metadata.feature_columns) for f in validated],
            columns=self.metadata.feature_columns,
        )
        probs = self.model.predict_proba(feat_df)[:, 1].astype(float)
        return [
            FraudPrediction(
                txn_id=tid,
                probability=float(p),
                risk_score=round(float(np.clip(p, 0.0, 1.0)) * 100.0, 1),
                action=self.decide_action(float(p)),
                review_threshold=self.metadata.review_threshold,
                block_threshold=self.metadata.block_threshold,
                model_version=self.metadata.model_version,
                reason_codes=self.derive_reason_codes(feat),
            )
            for tid, feat, p in zip(ids, validated, probs)
        ]


def main(config_path: Path = Path("configs/config.yaml")) -> None:
    """CLI entry point for `python -m src.predict` scoring Task 5 sample transactions."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(config_path)
    scorer = TransactionScorer.from_artifacts(cfg)
    for label, payload in TASK5_SAMPLE_TRANSACTIONS.items():
        pred = scorer.score_one(payload, txn_id=label)
        logger.info(
            "%s -> risk=%.1f action=%s tier=%s drivers=%s",
            label,
            pred.risk_score,
            pred.action.value,
            pred.policy_tier.value if pred.policy_tier else "",
            ", ".join(pred.reason_codes),
        )


if __name__ == "__main__":
    main()
