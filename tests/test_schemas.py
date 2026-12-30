"""Unit tests for Pydantic v2 schemas in src/schemas.py."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schemas import (
    AppConfig,
    CleanTransactionRecord,
    DecisionAction,
    FraudPrediction,
    MerchantCategory,
    RawTransactionRecord,
    TransactionFeatures,
    TransactionRecord,
)


def _sample_txn_features() -> dict[str, object]:
    """Task 5 Txn A reference payload."""
    return {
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
    }


def test_raw_record_accepts_nan_and_negative_for_audit() -> None:
    payload = _sample_txn_features()
    payload.update(
        {
            "txn_id": "T31000001",
            "amount_usd": -19.53,
            "merchant_category": " groceries ",
            "account_age_days": float("nan"),
            "distance_from_home_km": math.nan,
            "ip_risk_score": None,
            "fraud": 0,
        }
    )
    record = RawTransactionRecord.model_validate(payload)
    assert record.account_age_days is None
    assert record.distance_from_home_km is None
    assert record.ip_risk_score is None
    assert record.amount_usd == pytest.approx(-19.53)


def test_transaction_features_normalizes_and_computes_ratio() -> None:
    payload = _sample_txn_features()
    payload["merchant_category"] = "  luxury "
    features = TransactionFeatures.model_validate(payload)

    assert features.merchant_category is MerchantCategory.LUXURY
    assert features.amount_ratio == pytest.approx(38.0 / 44.0)

    ordered_cols = ["amount_ratio", "merchant_category", "amount_usd", "hour"]
    row = features.to_feature_dict(ordered_cols)
    assert list(row.keys()) == ordered_cols
    assert row["merchant_category"] == "Luxury"


def test_transaction_features_rejects_invalid_domains_and_extras() -> None:
    bad_amount = _sample_txn_features()
    bad_amount["amount_usd"] = 0.0
    with pytest.raises(ValidationError):
        TransactionFeatures.model_validate(bad_amount)

    bad_age = _sample_txn_features()
    bad_age["account_age_days"] = -5.0
    with pytest.raises(ValidationError):
        TransactionFeatures.model_validate(bad_age)

    bad_category = _sample_txn_features()
    bad_category["merchant_category"] = "Crypto"
    with pytest.raises(ValidationError):
        TransactionFeatures.model_validate(bad_category)

    extra_field = _sample_txn_features()
    extra_field["txn_id"] = "T31000001"
    with pytest.raises(ValidationError):
        TransactionFeatures.model_validate(extra_field)


def test_transaction_record_alias_requires_id_and_target() -> None:
    assert TransactionRecord is CleanTransactionRecord
    payload = _sample_txn_features()
    payload.update({"txn_id": "T31000009", "fraud": 1})
    rec = TransactionRecord.model_validate(payload)
    assert rec.txn_id == "T31000009"
    assert rec.fraud == 1


def test_fraud_prediction_validates_threshold_order() -> None:
    pred = FraudPrediction(
        txn_id="T31000001",
        probability=0.886,
        risk_score=88.6,
        action=DecisionAction.BLOCK,
        review_threshold=0.28,
        block_threshold=0.60,
        model_version="rf_tuned_v1",
        reason_codes=["high_amount_ratio"],
    )
    assert pred.action is DecisionAction.BLOCK

    with pytest.raises(ValidationError):
        FraudPrediction(
            probability=0.5,
            risk_score=50.0,
            action=DecisionAction.REVIEW,
            review_threshold=0.60,
            block_threshold=0.60,
            model_version="rf_tuned_v1",
        )


def test_config_yaml_validates_with_pydantic() -> None:
    cfg = AppConfig.from_yaml(Path("configs/config.yaml"))
    assert cfg.project.seed == 42
    assert cfg.schema_cfg.target_col == "fraud"
    assert cfg.schema_cfg.timestamp_col is None
    assert cfg.schema_cfg.entity_keys == []
    assert cfg.cleaning.exclude_patterns == ["__MACOSX", "._*"]
    assert len(cfg.schema_cfg.num_cols) == 14
    assert len(cfg.schema_cfg.cat_cols) == 3
    assert cfg.cleaning.impute_before_split is True
    assert cfg.costs.fn_cost_usd == pytest.approx(200.0)
    assert cfg.costs.fp_cost_usd == pytest.approx(5.0)


def test_raw_csv_passes_raw_schema_validation() -> None:
    int_cols = {
        "hour",
        "day_of_week",
        "is_new_device",
        "txns_last_24h",
        "failed_logins_24h",
        "is_international",
        "country_mismatch",
        "is_first_time_merchant",
        "fraud",
    }
    flt_cols = {
        "amount_usd",
        "account_age_days",
        "avg_amount_30d",
        "distance_from_home_km",
        "ip_risk_score",
    }
    csv_path = Path("data/raw/transactions_project.csv")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 20_060
    for row in rows:
        typed = {
            k: (None if v == "" else int(v) if k in int_cols else float(v) if k in flt_cols else v)
            for k, v in row.items()
        }
        RawTransactionRecord.model_validate(typed)
