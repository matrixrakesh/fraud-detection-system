"""Integration tests for ingestion, evaluation, scoring, and deliverable notebook structure."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pandas", reason="pandas not yet installed in .venv")

from src.ingest import TransactionIngestor, load_config  # noqa: E402


def test_excluded_artifact_detection(tmp_path: Path) -> None:
    cfg = load_config(Path("configs/config.yaml"))
    ingestor = TransactionIngestor(cfg)

    clean = tmp_path / "transactions.csv"
    dot_under = tmp_path / "._transactions.csv"
    macosx_dir = tmp_path / "__MACOSX"
    macosx_file = macosx_dir / "transactions.csv"
    macosx_dir.mkdir()
    clean.write_text("", encoding="utf-8")
    dot_under.write_text("", encoding="utf-8")
    macosx_file.write_text("", encoding="utf-8")

    assert ingestor.is_excluded_artifact(dot_under) is True
    assert ingestor.is_excluded_artifact(macosx_file) is True
    assert ingestor.is_excluded_artifact(clean) is False
    assert ingestor.discover_raw_files(tmp_path) == [clean]


def test_ingestion_matches_pdf_task1_reference_numbers() -> None:
    cfg = load_config(Path("configs/config.yaml"))
    ingestor = TransactionIngestor(cfg)
    df_clean, report = ingestor.run(save=False)

    assert df_clean.shape == (19_986, 19)
    assert int(df_clean.isna().sum().sum()) == 0
    assert "amount_ratio" in df_clean.columns

    r1 = report.to_results_1()
    assert r1["rows_start"] == 20_060
    assert r1["duplicates_removed"] == 60
    assert r1["category_labels_before"] == 32
    assert r1["category_labels_after"] == 8
    assert r1["impossible_removed"] == 14
    assert r1["rows_kept"] == 19_986
    assert r1["missing_age"] == 614
    assert r1["missing_distance"] == 765
    assert r1["missing_ip_risk"] == 609
    assert r1["median_age"] == 538.0
    assert r1["median_distance"] == 21.1
    assert r1["median_ip_risk"] == 22.0
    assert r1["fraud_count"] == 331
    assert r1["fraud_rate"] == pytest.approx(0.0166, abs=0.0002)
    assert r1["always_genuine_accuracy"] == pytest.approx(0.9834, abs=0.0002)
    assert r1["fraud_rate_mismatch_1"] == pytest.approx(0.054, abs=0.002)
    assert r1["fraud_rate_mismatch_0"] == pytest.approx(0.015, abs=0.002)
    assert r1["top_fraud_category"] == "Luxury"
    assert r1["top_fraud_category_rate"] == pytest.approx(0.119, abs=0.003)
    assert report.distance_outliers_gt_20015km == 1


def test_ingestion_strict_mode_defers_imputation() -> None:
    cfg = load_config(Path("configs/config.yaml"))
    strict_cfg = cfg.model_copy(
        update={
            "project": cfg.project.model_copy(update={"mode": "strict"}),
            "cleaning": cfg.cleaning.model_copy(update={"impute_before_split": False}),
        }
    )
    ingestor = TransactionIngestor(strict_cfg)
    df_clean, report = ingestor.run(save=False)

    assert len(df_clean) == 19_986
    assert report.impute_before_split is False
    assert report.imputation_medians == {}
    assert report.missing_after_fill == 614 + 765 + 609


def test_evaluator_outputs_cost_curve_and_slices() -> None:
    pytest.importorskip("sklearn", reason="scikit-learn not installed")
    from src.evaluate import ModelEvaluator
    from src.train import MetricCalculator

    cfg = load_config(Path("configs/config.yaml"))
    if not (cfg.paths.models_dir / cfg.artifacts.tuned_model_file).exists():
        pytest.skip("Run `python -m src.train` before evaluation test.")

    evaluator = ModelEvaluator(cfg, MetricCalculator(cfg.costs.fn_cost_usd, cfg.costs.fp_cost_usd))
    report = evaluator.run(save_plots=False)

    assert report["review_threshold"] == pytest.approx(0.28, abs=0.04)
    assert report["cost_at_review_threshold"]["total_cost"] == pytest.approx(6875.0, rel=0.03)
    assert len(report["top_10_features"]) == 10
    assert report["top_10_features"][0]["feature"] == "amount_ratio"
    assert "merchant_category" in report["slices"]
    assert "amount_bucket" in report["slices"]

    rk = report["ranking_metrics"]
    assert rk["pr_auc"] == pytest.approx(0.496, abs=0.01)
    assert rk["roc_auc"] == pytest.approx(0.901, abs=0.005)
    assert 0.0 <= rk["recall_at_fpr"]["1pct"] <= rk["recall_at_fpr"]["5pct"] <= 1.0
    assert set(rk["precision_at_k"].keys()) == {"50", "100", "250", "500"}
    for entry in rk["precision_at_k"].values():
        assert 0.0 <= entry["precision"] <= 1.0

    econ = report["tier_economics"]
    assert set(econ["tiers"].keys()) == {"AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_BLOCK"}
    assert econ["net_savings_usd_actual_amount"] == pytest.approx(
        econ["saved_fraud_usd_actual_amount"] - econ["review_cost_usd"] - econ["false_block_loss_usd"]
    )
    assert econ["net_savings_usd_flat"] == pytest.approx(
        econ["saved_fraud_usd_flat"] - econ["review_cost_usd"] - econ["false_block_loss_usd"]
    )
    assert (cfg.paths.reports_dir / "cost_curve.csv").exists()
    assert (cfg.paths.reports_dir / "evaluation_report.json").exists()


def test_scorer_matches_pdf_task5_samples() -> None:
    pytest.importorskip("sklearn", reason="scikit-learn not installed")
    from pydantic import ValidationError
    from src.predict import TASK5_SAMPLE_TRANSACTIONS, TransactionScorer

    cfg = load_config(Path("configs/config.yaml"))
    if not (cfg.paths.models_dir / cfg.artifacts.tuned_model_file).exists():
        pytest.skip("Run `python -m src.train` before scorer test.")

    scorer = TransactionScorer.from_artifacts(cfg)
    risk_a, act_a = scorer.score_transaction(TASK5_SAMPLE_TRANSACTIONS["Txn A"])
    risk_b, act_b = scorer.score_transaction(TASK5_SAMPLE_TRANSACTIONS["Txn B"])
    risk_c, act_c = scorer.score_transaction(TASK5_SAMPLE_TRANSACTIONS["Txn C"])

    assert risk_a == pytest.approx(2.4, abs=1.0)
    assert act_a == "APPROVE"
    assert risk_b == pytest.approx(88.6, abs=2.0)
    assert act_b == "BLOCK"
    assert risk_c == pytest.approx(76.0, abs=2.0)
    assert act_c == "BLOCK"

    pred_a = scorer.score_one(TASK5_SAMPLE_TRANSACTIONS["Txn A"], txn_id="Txn A")
    pred_b = scorer.score_one(TASK5_SAMPLE_TRANSACTIONS["Txn B"], txn_id="Txn B")
    pred_c = scorer.score_one(TASK5_SAMPLE_TRANSACTIONS["Txn C"], txn_id="Txn C")
    assert pred_a.policy_tier.value == "AUTO_APPROVE"
    assert pred_b.policy_tier.value == "AUTO_BLOCK"
    assert pred_c.policy_tier.value == "AUTO_BLOCK"
    assert 1 <= len(pred_b.reason_codes) <= 3
    assert 1 <= len(pred_c.reason_codes) <= 3
    assert "high_amount_ratio" in pred_b.reason_codes[0]
    assert "high_amount_ratio" in pred_c.reason_codes[0]

    bad = dict(TASK5_SAMPLE_TRANSACTIONS["Txn A"])
    bad["amount_usd"] = -10.0
    with pytest.raises(ValidationError):
        scorer.score_one(bad)


def test_deliverable_notebook_structure_and_allowed_libraries() -> None:
    nb_path = Path("notebooks/fraud_detection_project.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 25

    full_source = "\n".join("".join(c["source"]) for c in nb["cells"])
    for key in ["results_1", "results_2", "results_3", "results_4", "results_5"]:
        assert f"{key} =" in full_source
    for ans in ["Answer 1.5", "Answer 1.6", "Answer 2.5", "Answer 2.6", "Answer 3.5", "Answer 3.6", "Answer 4.5", "Answer 4.6", "Answer 5.5", "Answer 5.6"]:
        assert ans in full_source

    code_source = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for banned in ["imblearn", "lightgbm", "xgboost", "catboost"]:
        assert banned not in code_source.lower()

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell_{idx}", "exec")
