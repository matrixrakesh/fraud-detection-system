"""Training, cross-validation, tuning, optional calibration, and artifact persistence."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline

from src.features import DataSplitter, DatasetSplit, FeaturePipelineBuilder, TrainingOversampler
from src.ingest import load_config
from src.schemas import (
    AppConfig,
    ClassificationMetrics,
    CostMetrics,
    CVSummary,
    DecisionAction,
    ModelArtifactMetadata,
)

logger = logging.getLogger(__name__)


class MetricCalculator:
    """Computes PDF-aligned metrics, confusion matrices, and business cost."""

    def __init__(self, fn_cost: float = 200.0, fp_cost: float = 5.0) -> None:
        self.fn_cost = fn_cost
        self.fp_cost = fp_cost

    def evaluate_probs(
        self,
        y_true: pd.Series | np.ndarray,
        probs: np.ndarray,
        threshold: float = 0.5,
    ) -> ClassificationMetrics:
        """Evaluate binary probabilities at a fixed threshold using PDF rounding rules."""
        preds = (probs >= threshold).astype(int)
        return ClassificationMetrics(
            Accuracy=round(float(accuracy_score(y_true, preds)), 4),
            Precision=round(float(precision_score(y_true, preds, zero_division=0)), 3),
            Recall=round(float(recall_score(y_true, preds, zero_division=0)), 3),
            PR_AUC=round(float(average_precision_score(y_true, probs)), 3),
            ROC_AUC=round(float(roc_auc_score(y_true, probs)), 3),
        )

    def evaluate_cost(
        self,
        y_true: pd.Series | np.ndarray,
        probs: np.ndarray,
        threshold: float,
    ) -> CostMetrics:
        """Compute confusion matrix counts and total business cost at threshold."""
        preds = (probs >= threshold).astype(int)
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel())
        total_cost = self.fn_cost * fn + self.fp_cost * fp
        return CostMetrics(
            threshold=round(float(threshold), 2),
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp,
            total_cost=round(float(total_cost), 2),
            precision=round(float(precision_score(y_true, preds, zero_division=0)), 3),
            recall=round(float(recall_score(y_true, preds, zero_division=0)), 3),
        )

    def find_cost_optimal_threshold(
        self,
        y_true: pd.Series | np.ndarray,
        oof_probs: np.ndarray,
        grid: np.ndarray,
    ) -> tuple[float, float, pd.DataFrame]:
        """Search threshold grid on training OOF probabilities; first minimum wins on ties."""
        records: list[dict[str, float]] = []
        for thr in grid:
            cm = self.evaluate_cost(y_true, oof_probs, float(thr))
            records.append(
                {
                    "threshold": float(thr),
                    "total_cost": cm.total_cost,
                    "fn": float(cm.fn),
                    "fp": float(cm.fp),
                    "precision": cm.precision,
                    "recall": cm.recall,
                }
            )
        curve = pd.DataFrame(records)
        best_idx = int(curve["total_cost"].to_numpy().argmin())
        best_thr = float(curve.loc[best_idx, "threshold"])
        best_cost = float(curve.loc[best_idx, "total_cost"])
        return best_thr, best_cost, curve


class ExperimentLogger:
    """Appends structured run records to EXPERIMENT_LOG.md."""

    HEADER = (
        "| Run ID | Date | Model | Mode / Split | Calibrated | PR-AUC | ROC-AUC | "
        "Precision (0.5 / thr) | Recall (0.5 / thr) | Threshold | Test Cost (0.5 -> thr) | Notes |"
    )
    SEP = "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"

    def __init__(self, log_path: Path = Path("EXPERIMENT_LOG.md")) -> None:
        self.log_path = log_path

    def append_rows(self, rows: list[str]) -> None:
        if not self.log_path.exists():
            self.log_path.write_text(f"# Experiment Log\n\n{self.HEADER}\n{self.SEP}\n", encoding="utf-8")
        content = self.log_path.read_text(encoding="utf-8")
        if not content.endswith("\n"):
            content += "\n"
        content += "\n".join(rows) + "\n"
        self.log_path.write_text(content, encoding="utf-8")

    def log_training_run(self, metadata: ModelArtifactMetadata, results: dict[str, Any]) -> None:
        """Append rows for all evaluated models from a training run."""
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        split_label = f"{metadata.mode} / 75-25 stratified"
        rows: list[str] = []

        model_entries = [
            ("lr_plain", results["task2"]["lr_plain"], "Logistic Regression (plain)"),
            ("lr_balanced", results["task2"]["lr_balanced"], "Logistic Regression (balanced)"),
            ("lr_oversampled", results["task2"]["lr_oversampled"], "Logistic Regression (train oversampled)"),
            ("rf_baseline", results["task3"]["rf"], "Random Forest (pinned baseline)"),
            ("gb_baseline", results["task3"]["gb"], "Gradient Boosting (pinned baseline)"),
        ]
        for model_name, metrics, note in model_entries:
            rows.append(
                f"| `{metadata.run_id}_{model_name}` | {date_str} | {model_name} | {split_label} | No | "
                f"{metrics['PR_AUC']:.3f} | {metrics['ROC_AUC']:.3f} | {metrics['Precision']:.3f} / — | "
                f"{metrics['Recall']:.3f} / — | 0.50 | — | {note} |"
            )

        tuned = results["task4"]["tuned_test"]
        c05 = results["task4"]["test_at_0_5"]
        cthr = results["task4"]["test_at_threshold"]
        cal_flag = f"Yes ({metadata.calibration_method})" if metadata.calibrated else "No"
        rows.append(
            f"| `{metadata.run_id}_rf_tuned` | {date_str} | rf_tuned | {split_label} | {cal_flag} | "
            f"{tuned['PR_AUC']:.3f} | {tuned['ROC_AUC']:.3f} | {tuned['Precision']:.3f} / {cthr['precision']:.3f} | "
            f"{tuned['Recall']:.3f} / {cthr['recall']:.3f} | {metadata.review_threshold:.2f} | "
            f"${c05['total_cost']:,.0f} -> ${cthr['total_cost']:,.0f} | "
            f"CV AP={metadata.best_cv_pr_auc:.3f}, params={metadata.best_params} |"
        )

        iso = results["task5"]["iso"]
        rows.append(
            f"| `{metadata.run_id}_iso_forest` | {date_str} | isolation_forest | {split_label} | No | "
            f"{iso['PR_AUC']:.3f} | {iso['ROC_AUC']:.3f} | — | — | — | — | "
            f"Unsupervised (contamination={metadata.contamination:.4f}) |"
        )
        self.append_rows(rows)


class ModelTrainer:
    """Orchestrates Tasks 2–5 scikit-learn training, CV, tuning, calibration, and saving."""

    def __init__(
        self,
        config: AppConfig,
        builder: FeaturePipelineBuilder,
        splitter: DataSplitter,
        oversampler: TrainingOversampler,
        metrics: MetricCalculator,
    ) -> None:
        self.config = config
        self.builder = builder
        self.splitter = splitter
        self.oversampler = oversampler
        self.metrics = metrics

    def _make_lr(self, class_weight: str | None = None) -> LogisticRegression:
        lr_cfg = self.config.models.logistic_regression
        return LogisticRegression(
            max_iter=lr_cfg.max_iter,
            random_state=lr_cfg.random_state,
            class_weight=class_weight,
        )

    def _make_rf(self, *, class_weight: str | None = "balanced_subsample") -> RandomForestClassifier:
        rf_cfg = self.config.models.random_forest
        return RandomForestClassifier(
            n_estimators=rf_cfg.n_estimators,
            max_depth=rf_cfg.max_depth,
            min_samples_leaf=rf_cfg.min_samples_leaf,
            class_weight=class_weight,
            random_state=rf_cfg.random_state,
            n_jobs=rf_cfg.n_jobs,
        )

    def _make_gb(self) -> GradientBoostingClassifier:
        gb_cfg = self.config.models.gradient_boosting
        return GradientBoostingClassifier(random_state=gb_cfg.random_state)

    def fit_lr_baselines(
        self,
        split: DatasetSplit,
    ) -> tuple[dict[str, tuple[Pipeline, ClassificationMetrics]], int]:
        """Task 2.3: Fit plain, balanced, and train-oversampled Logistic Regression."""
        fitted: dict[str, tuple[Pipeline, ClassificationMetrics]] = {}

        for name, weight in [("lr_plain", None), ("lr_balanced", "balanced")]:
            pipe = self.builder.build_model_pipeline(self._make_lr(class_weight=weight))
            pipe.fit(split.X_train, split.y_train)
            probs = pipe.predict_proba(split.X_test)[:, 1]
            fitted[name] = (pipe, self.metrics.evaluate_probs(split.y_test, probs))

        X_os, y_os = self.oversampler.resample_train(split.X_train, split.y_train)
        pipe_os = self.builder.build_model_pipeline(self._make_lr(class_weight=None))
        pipe_os.fit(X_os, y_os)
        probs_os = pipe_os.predict_proba(split.X_test)[:, 1]
        fitted["lr_oversampled"] = (pipe_os, self.metrics.evaluate_probs(split.y_test, probs_os))
        return fitted, len(X_os)

    def run_intentional_leakage_demo(self, X: pd.DataFrame, y: pd.Series) -> ClassificationMetrics:
        """Task 2.4 demo: oversample whole table BEFORE split. Never saved or used downstream."""
        X_all_os, y_all_os = self.oversampler.resample_train(X, y)
        leaked_split = self.splitter.train_test_split(X_all_os, y_all_os)
        pipe = self.builder.build_model_pipeline(self._make_rf(class_weight=None))
        pipe.fit(leaked_split.X_train, leaked_split.y_train)
        probs = pipe.predict_proba(leaked_split.X_test)[:, 1]
        return self.metrics.evaluate_probs(leaked_split.y_test, probs)

    def fit_ensembles_and_cv(self, split: DatasetSplit) -> dict[str, Any]:
        """Task 3: Fit RF & GB baselines and run 5-fold StratifiedKFold AP CV on training set."""
        rf_pipe = self.builder.build_model_pipeline(self._make_rf())
        rf_pipe.fit(split.X_train, split.y_train)
        rf_metrics = self.metrics.evaluate_probs(split.y_test, rf_pipe.predict_proba(split.X_test)[:, 1])

        gb_pipe = self.builder.build_model_pipeline(self._make_gb())
        gb_pipe.fit(split.X_train, split.y_train)
        gb_metrics = self.metrics.evaluate_probs(split.y_test, gb_pipe.predict_proba(split.X_test)[:, 1])

        cv = self.splitter.make_cv()
        cv_models = {
            "LR balanced": self.builder.build_model_pipeline(self._make_lr(class_weight="balanced")),
            "Random Forest": self.builder.build_model_pipeline(self._make_rf()),
            "Gradient Boosting": self.builder.build_model_pipeline(self._make_gb()),
        }
        cv_summaries: dict[str, CVSummary] = {}
        for label, pipe in cv_models.items():
            scores = cross_val_score(
                pipe,
                split.X_train,
                split.y_train,
                cv=cv,
                scoring=self.config.split.cv_scoring,
                n_jobs=self.config.models.n_jobs,
            )
            cv_summaries[label] = CVSummary(
                mean_pr_auc=round(float(scores.mean()), 3),
                std_pr_auc=round(float(scores.std()), 3),
                fold_scores=[round(float(s), 4) for s in scores],
            )
        best_by_cv = max(cv_summaries, key=lambda k: cv_summaries[k].mean_pr_auc)
        return {
            "rf": rf_metrics.model_dump(),
            "gb": gb_metrics.model_dump(),
            "cv_mean": {k: v.mean_pr_auc for k, v in cv_summaries.items()},
            "cv_std": {k: v.std_pr_auc for k, v in cv_summaries.items()},
            "cv_details": {k: v.model_dump() for k, v in cv_summaries.items()},
            "best_by_cv": best_by_cv,
        }

    def tune_random_forest(self, split: DatasetSplit) -> tuple[Pipeline, dict[str, int], float]:
        """Task 4.1: GridSearchCV over pinned RF hyperparameter grid on training set."""
        gs_cfg = self.config.models.rf_grid_search
        param_grid = {
            "model__max_depth": list(gs_cfg.max_depth),
            "model__min_samples_leaf": list(gs_cfg.min_samples_leaf),
        }
        base_pipe = self.builder.build_model_pipeline(self._make_rf())
        grid = GridSearchCV(
            estimator=base_pipe,
            param_grid=param_grid,
            cv=self.splitter.make_cv(),
            scoring=self.config.split.cv_scoring,
            n_jobs=self.config.models.n_jobs,
            refit=True,
        )
        grid.fit(split.X_train, split.y_train)
        best_params = {k.replace("model__", ""): int(v) for k, v in grid.best_params_.items()}
        return grid.best_estimator_, best_params, float(grid.best_score_)

    def maybe_calibrate(
        self,
        tuned_pipeline: Pipeline,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> tuple[Pipeline | CalibratedClassifierCV, bool, str | None]:
        """Optionally wrap tuned pipeline with CalibratedClassifierCV inside train folds only."""
        if not self.config.calibration.enabled:
            return tuned_pipeline, False, None
        calibrated = CalibratedClassifierCV(
            estimator=tuned_pipeline,
            method=self.config.calibration.method,
            cv=self.splitter.make_cv(),
        )
        calibrated.fit(X_train, y_train)
        return calibrated, True, self.config.calibration.method

    def compute_oof_threshold(
        self,
        estimator: Pipeline | CalibratedClassifierCV,
        split: DatasetSplit,
    ) -> dict[str, Any]:
        """Task 4.3–4.4: Tune threshold on training-set OOF probabilities only."""
        cv = self.splitter.make_cv()
        oof_probs = cross_val_predict(
            estimator,
            split.X_train,
            split.y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=self.config.models.n_jobs,
        )[:, 1]

        t_cfg = self.config.thresholds
        grid = np.round(np.arange(t_cfg.grid_start, t_cfg.grid_stop, t_cfg.grid_step), 2)
        best_thr, train_cost_thr, _ = self.metrics.find_cost_optimal_threshold(split.y_train, oof_probs, grid)
        train_cost_05 = self.metrics.evaluate_cost(split.y_train, oof_probs, 0.5).total_cost

        test_probs = estimator.predict_proba(split.X_test)[:, 1]
        test_metrics = self.metrics.evaluate_probs(split.y_test, test_probs, threshold=0.5)
        test_at_05 = self.metrics.evaluate_cost(split.y_test, test_probs, 0.5)
        test_at_thr = self.metrics.evaluate_cost(split.y_test, test_probs, best_thr)
        return {
            "tuned_test": test_metrics.model_dump(),
            "threshold": best_thr,
            "train_cost_at_threshold": train_cost_thr,
            "train_cost_at_0_5": train_cost_05,
            "test_at_0_5": test_at_05.model_dump(),
            "test_at_threshold": test_at_thr.model_dump(),
            "test_probs": test_probs,
        }

    def fit_isolation_forest(self, split: DatasetSplit) -> tuple[Pipeline, dict[str, float]]:
        """Task 5.1: Unsupervised IsolationForest scored with -score_samples(...)."""
        contamination = float(split.y_train.mean())
        iso_cfg = self.config.models.isolation_forest
        iso_model = IsolationForest(
            n_estimators=iso_cfg.n_estimators,
            contamination=contamination,
            random_state=iso_cfg.random_state,
        )
        iso_pipe = self.builder.build_model_pipeline(iso_model)
        iso_pipe.fit(split.X_train)
        X_test_pre = iso_pipe.named_steps["pre"].transform(split.X_test)
        anomaly_scores = -iso_pipe.named_steps["model"].score_samples(X_test_pre)
        scores = {
            "PR_AUC": round(float(average_precision_score(split.y_test, anomaly_scores)), 3),
            "ROC_AUC": round(float(roc_auc_score(split.y_test, anomaly_scores)), 3),
        }
        return iso_pipe, scores

    def extract_feature_importances(
        self,
        tuned_pipeline: Pipeline,
        top_k: int = 3,
    ) -> tuple[list[str], list[tuple[str, float]]]:
        """Task 5.2: Map RandomForest feature_importances_ to cleaned preprocessor feature names."""
        pre = tuned_pipeline.named_steps["pre"]
        raw_names = [str(n) for n in pre.get_feature_names_out()]
        clean_names = [n.split("__", 1)[-1] for n in raw_names]
        importances = tuned_pipeline.named_steps["model"].feature_importances_
        ranked = sorted(
            ((name, round(float(imp), 3)) for name, imp in zip(clean_names, importances)),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return clean_names, ranked[:top_k]

    def summarize_test_actions(
        self,
        y_test: pd.Series,
        probs: np.ndarray,
        review_threshold: float,
    ) -> dict[str, dict[str, int]]:
        """Task 5.4: Count test transactions and frauds per APPROVE / REVIEW / BLOCK tier."""
        block_thr = self.config.thresholds.auto_block_risk
        actions = np.where(
            probs >= block_thr,
            DecisionAction.BLOCK.value,
            np.where(probs >= review_threshold, DecisionAction.REVIEW.value, DecisionAction.APPROVE.value),
        )
        df_act = pd.DataFrame({"action": actions, "fraud": y_test.to_numpy(dtype=int)})
        tiers = [DecisionAction.APPROVE.value, DecisionAction.REVIEW.value, DecisionAction.BLOCK.value]
        return {
            "transactions": {t: int((df_act["action"] == t).sum()) for t in tiers},
            "frauds": {t: int(df_act.loc[df_act["action"] == t, "fraud"].sum()) for t in tiers},
        }

    def save_artifacts(
        self,
        model_artifact: Pipeline | CalibratedClassifierCV,
        iso_pipeline: Pipeline,
        metadata: ModelArtifactMetadata,
        results: dict[str, Any],
    ) -> None:
        """Persist trained model bundle, isolation forest, metadata JSON, and results JSON."""
        models_dir = self.config.paths.models_dir
        reports_dir = self.config.paths.reports_dir
        models_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        art_cfg = self.config.artifacts
        joblib.dump(model_artifact, models_dir / art_cfg.tuned_model_file)
        joblib.dump(iso_pipeline, models_dir / art_cfg.isolation_forest_file)
        (models_dir / art_cfg.metadata_file).write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        (reports_dir / art_cfg.training_results_file).write_text(json.dumps(results, indent=2), encoding="utf-8")

    def run(self, df_clean: pd.DataFrame | None = None, save: bool = True) -> tuple[ModelArtifactMetadata, dict[str, Any]]:
        """Execute full Tasks 2–5 training pipeline and return metadata + results."""
        if df_clean is None:
            df_clean = pd.read_csv(self.config.paths.cleaned_data)

        X, y = self.builder.extract_xy(df_clean)
        split = self.splitter.train_test_split(X, y)

        # Verify transformed column count using a disposable preprocessor fit on train only.
        probe_pre = self.builder.build_preprocessor()
        transformed_cols = int(probe_pre.fit_transform(split.X_train).shape[1])

        lr_fitted, oversampled_rows = self.fit_lr_baselines(split)
        leak_rf = self.run_intentional_leakage_demo(X, y)
        task2 = {
            "input_columns": len(self.builder.feature_columns),
            "transformed_columns": transformed_cols,
            "train_n": len(split.X_train),
            "test_n": len(split.X_test),
            "train_fraud": int(split.y_train.sum()),
            "test_fraud": int(split.y_test.sum()),
            "oversampled_rows": oversampled_rows,
            "lr_plain": lr_fitted["lr_plain"][1].model_dump(),
            "lr_balanced": lr_fitted["lr_balanced"][1].model_dump(),
            "lr_oversampled": lr_fitted["lr_oversampled"][1].model_dump(),
            "leak_rf": leak_rf.model_dump(),
        }

        task3 = self.fit_ensembles_and_cv(split)
        tuned_rf, best_params, best_cv_pr_auc = self.tune_random_forest(split)
        transformed_names, top_features = self.extract_feature_importances(tuned_rf, top_k=3)

        final_estimator, calibrated, cal_method = self.maybe_calibrate(tuned_rf, split.X_train, split.y_train)
        task4_full = self.compute_oof_threshold(final_estimator, split)
        test_probs = task4_full.pop("test_probs")
        task4 = {
            "best_params": best_params,
            "best_cv_pr_auc": round(best_cv_pr_auc, 3),
            **task4_full,
        }

        iso_pipe, iso_scores = self.fit_isolation_forest(split)
        action_summary = self.summarize_test_actions(split.y_test, test_probs, task4["threshold"])
        task5 = {
            "iso": iso_scores,
            "top3_features": top_features,
            "actions": action_summary,
        }

        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        metadata = ModelArtifactMetadata(
            model_version="rf_tuned_v1" if not calibrated else f"rf_tuned_{cal_method}_v1",
            run_id=run_id,
            mode=self.config.project.mode,
            calibrated=calibrated,
            calibration_method=cal_method,  # type: ignore[arg-type]
            feature_columns=self.builder.feature_columns,
            transformed_feature_names=transformed_names,
            best_params=best_params,
            best_cv_pr_auc=round(best_cv_pr_auc, 3),
            review_threshold=task4["threshold"],
            block_threshold=self.config.thresholds.auto_block_risk,
            cost_fn_usd=self.config.costs.fn_cost_usd,
            cost_fp_usd=self.config.costs.fp_cost_usd,
            train_rows=len(split.X_train),
            test_rows=len(split.X_test),
            train_fraud=int(split.y_train.sum()),
            test_fraud=int(split.y_test.sum()),
            contamination=float(split.y_train.mean()),
            metrics_at_0_5=ClassificationMetrics.model_validate(task4["tuned_test"]),
            cost_at_threshold=CostMetrics.model_validate(task4["test_at_threshold"]),
            top_features=top_features,
        )
        results = {"task2": task2, "task3": task3, "task4": task4, "task5": task5}

        if save:
            self.save_artifacts(final_estimator, iso_pipe, metadata, results)
            ExperimentLogger(self.config.artifacts.experiment_log).log_training_run(metadata, results)
        return metadata, results


def main(config_path: Path = Path("configs/config.yaml")) -> None:
    """CLI entry point for `python -m src.train`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(config_path)
    trainer = ModelTrainer(
        config=cfg,
        builder=FeaturePipelineBuilder(cfg),
        splitter=DataSplitter(cfg),
        oversampler=TrainingOversampler(random_state=cfg.project.seed),
        metrics=MetricCalculator(fn_cost=cfg.costs.fn_cost_usd, fp_cost=cfg.costs.fp_cost_usd),
    )
    metadata, results = trainer.run(save=True)
    logger.info("Training complete: run_id=%s threshold=%.2f", metadata.run_id, metadata.review_threshold)
    logger.info("Task 4 summary: %s", results["task4"])
    logger.info("Task 5 summary: %s", results["task5"])


if __name__ == "__main__":
    main()
