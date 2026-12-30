"""Leakage prevention unit tests for config, splitting, preprocessing, oversampling, and velocity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.schemas import AppConfig, SchemaConfig


def test_config_excludes_id_entity_and_target_from_features() -> None:
    cfg = AppConfig.from_yaml(Path("configs/config.yaml"))
    feature_cols = set(cfg.schema_cfg.num_cols) | set(cfg.schema_cfg.cat_cols)
    assert cfg.schema_cfg.target_col not in feature_cols
    for key in [*cfg.schema_cfg.id_cols, *cfg.schema_cfg.entity_keys]:
        assert key not in feature_cols


def test_schema_config_rejects_target_id_or_entity_leakage() -> None:
    cfg = AppConfig.from_yaml(Path("configs/config.yaml"))
    base = cfg.schema_cfg.model_dump()

    bad_target = {**base, "num_cols": [*base["num_cols"], "fraud"]}
    with pytest.raises(ValidationError):
        SchemaConfig.model_validate(bad_target)

    bad_id = {**base, "num_cols": [*base["num_cols"], "txn_id"]}
    with pytest.raises(ValidationError):
        SchemaConfig.model_validate(bad_id)

    bad_entity = {**base, "entity_keys": ["user_id"], "num_cols": [*base["num_cols"], "user_id"]}
    with pytest.raises(ValidationError):
        SchemaConfig.model_validate(bad_entity)


def test_causal_velocity_future_rows_cannot_mutate_past() -> None:
    sklearn = pytest.importorskip("sklearn", reason="scikit-learn not yet installed in .venv")
    assert sklearn is not None
    from src.features import CausalVelocityTransformer

    transformer = CausalVelocityTransformer(
        timestamp_col="event_ts",
        entity_key="user_id",
        amount_col="amount_usd",
        windows=("1h", "24h", "7d", "30d"),
    )
    base_df = pd.DataFrame(
        {
            "event_ts": [
                "2026-01-01T10:00:00Z",
                "2026-01-01T10:30:00Z",
                "2026-01-02T10:00:00Z",
                "2026-01-05T12:00:00Z",
                "2026-01-01T10:15:00Z",
            ],
            "user_id": ["u1", "u1", "u1", "u1", "u2"],
            "amount_usd": [10.0, 20.0, 30.0, 40.0, 999.0],
        }
    )
    future_rows = pd.DataFrame(
        {
            "event_ts": [
                "2026-01-05T12:00:01Z",
                "2026-01-10T00:00:00Z",
            ],
            "user_id": ["u1", "u1"],
            "amount_usd": [5000.0, 9999.0],
        }
    )
    out_base = transformer.transform(base_df)
    out_with_future = transformer.transform(pd.concat([base_df, future_rows], ignore_index=True))

    velocity_cols = [
        *[f"txn_count_{w}" for w in ("1h", "24h", "7d", "30d")],
        *[f"spend_sum_{w}" for w in ("1h", "24h", "7d", "30d")],
        "time_since_last_txn_sec",
    ]
    pd.testing.assert_frame_equal(
        out_base[velocity_cols],
        out_with_future.iloc[: len(base_df)][velocity_cols],
        check_exact=True,
    )
    # Exact tie at row 2 (2026-01-02T10:00:00Z) must NOT leak into row 2.
    tie_row = pd.DataFrame(
        {
            "event_ts": ["2026-01-02T10:00:00Z"],
            "user_id": ["u1"],
            "amount_usd": [8888.0],
        }
    )
    out_with_tie = transformer.transform(pd.concat([base_df, tie_row], ignore_index=True))
    pd.testing.assert_series_equal(
        out_base.loc[2, velocity_cols],
        out_with_tie.loc[2, velocity_cols],
        check_exact=True,
    )
    # Row 0 (first txn for u1) must have strictly zero prior history.
    assert out_base.loc[0, "txn_count_1h"] == 0.0
    assert out_base.loc[0, "spend_sum_30d"] == 0.0
    assert pd.isna(out_base.loc[0, "time_since_last_txn_sec"])
    # Row 1 (u1 at 10:30) sees only row 0 (10.0), never itself (20.0) or u2 (999.0).
    assert out_base.loc[1, "txn_count_1h"] == 1.0
    assert out_base.loc[1, "spend_sum_1h"] == 10.0
    assert out_base.loc[1, "time_since_last_txn_sec"] == 1800.0


def test_fresh_preprocessors_and_split_isolation() -> None:
    pytest.importorskip("sklearn", reason="scikit-learn not yet installed in .venv")
    from sklearn.linear_model import LogisticRegression
    from src.features import DataSplitter, FeaturePipelineBuilder, TrainingOversampler

    cfg = AppConfig.from_yaml(Path("configs/config.yaml"))
    df_clean = pd.read_csv(cfg.paths.cleaned_data)
    builder = FeaturePipelineBuilder(cfg)
    splitter = DataSplitter(cfg)
    oversampler = TrainingOversampler(random_state=cfg.project.seed)

    X, y = builder.extract_xy(df_clean)
    assert len(builder.feature_columns) == 17
    assert "txn_id" not in X.columns
    assert "fraud" not in X.columns

    split = splitter.train_test_split(X, y)
    assert len(split.X_train) == 14_989
    assert len(split.X_test) == 4_997
    assert int(split.y_train.sum()) == 248
    assert int(split.y_test.sum()) == 83
    assert set(split.X_train.index).isdisjoint(set(split.X_test.index))

    p1 = builder.build_model_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    p2 = builder.build_model_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    assert p1.named_steps["pre"] is not p2.named_steps["pre"]

    # Mutating test features must not alter fitted scaler statistics.
    p1.fit(split.X_train, split.y_train)
    mean_orig = p1.named_steps["pre"].named_transformers_["num"].mean_.copy()
    X_test_mut = split.X_test.copy()
    X_test_mut["amount_usd"] = X_test_mut["amount_usd"] * 1000.0
    _ = p1.predict_proba(X_test_mut)
    np.testing.assert_array_equal(mean_orig, p1.named_steps["pre"].named_transformers_["num"].mean_)

    # Post-split oversampling matches pinned count and never mixes test labels.
    X_os, y_os = oversampler.resample_train(split.X_train, split.y_train)
    assert len(X_os) == 29_482
    assert int((y_os == 1).sum()) == int((y_os == 0).sum()) == 14_741


def test_oof_threshold_selection_ignores_test_set() -> None:
    pytest.importorskip("sklearn", reason="scikit-learn not yet installed in .venv")
    from sklearn.linear_model import LogisticRegression
    from src.features import DataSplitter, FeaturePipelineBuilder, TrainingOversampler
    from src.train import MetricCalculator, ModelTrainer

    cfg = AppConfig.from_yaml(Path("configs/config.yaml"))
    df_clean = pd.read_csv(cfg.paths.cleaned_data)
    builder = FeaturePipelineBuilder(cfg)
    splitter = DataSplitter(cfg)
    metrics = MetricCalculator(fn_cost=cfg.costs.fn_cost_usd, fp_cost=cfg.costs.fp_cost_usd)
    trainer = ModelTrainer(cfg, builder, splitter, TrainingOversampler(cfg.project.seed), metrics)

    X, y = builder.extract_xy(df_clean)
    split = splitter.train_test_split(X, y)
    pipe = builder.build_model_pipeline(LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"))
    pipe.fit(split.X_train, split.y_train)

    res_a = trainer.compute_oof_threshold(pipe, split)
    flipped_split = split.__class__(
        X_train=split.X_train,
        X_test=split.X_test,
        y_train=split.y_train,
        y_test=1 - split.y_test,
    )
    res_b = trainer.compute_oof_threshold(pipe, flipped_split)
    assert res_a["threshold"] == res_b["threshold"]
    assert res_a["train_cost_at_threshold"] == res_b["train_cost_at_threshold"]
