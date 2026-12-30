"""Evaluation diagnostics, cost-curve sweep, slice analysis, feature importance, and optional plots."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from src.features import DataSplitter, FeaturePipelineBuilder
from src.ingest import load_config
from src.schemas import AppConfig, ModelArtifactMetadata, PolicyTier
from src.train import MetricCalculator

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluates persisted model artifacts without refitting."""

    def __init__(self, config: AppConfig, metrics: MetricCalculator) -> None:
        self.config = config
        self.metrics = metrics
        self.builder = FeaturePipelineBuilder(config)
        self.splitter = DataSplitter(config)

    def load_bundle(self) -> tuple[Any, ModelArtifactMetadata]:
        """Load persisted tuned model and validate metadata.json."""
        models_dir = self.config.paths.models_dir
        model_path = models_dir / self.config.artifacts.tuned_model_file
        meta_path = models_dir / self.config.artifacts.metadata_file
        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Missing model bundle artifacts under {models_dir}. Run `python -m src.train` first."
            )
        model = joblib.load(model_path)
        metadata = ModelArtifactMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        return model, metadata

    def compute_cost_curve(self, y_true: pd.Series, probs: np.ndarray) -> pd.DataFrame:
        """Sweep configured threshold grid and compute business cost at each point."""
        t_cfg = self.config.thresholds
        grid = np.round(np.arange(t_cfg.grid_start, t_cfg.grid_stop, t_cfg.grid_step), 2)
        _, _, curve = self.metrics.find_cost_optimal_threshold(y_true, probs, grid)
        return curve

    def compute_ranking_metrics(
        self,
        y_true: pd.Series,
        probs: np.ndarray,
        fpr_targets: tuple[float, ...] = (0.01, 0.05),
        k_values: tuple[int, ...] = (50, 100, 250, 500),
    ) -> dict[str, Any]:
        """Compute PR-AUC, ROC-AUC, Recall @ fixed FPR, and Precision@K / alert volume."""
        y_arr = y_true.to_numpy(dtype=int)
        fpr, tpr, _ = roc_curve(y_arr, probs)
        recall_at_fpr = {
            f"{int(target * 100)}pct": round(float(tpr[fpr <= target].max()) if np.any(fpr <= target) else 0.0, 3)
            for target in fpr_targets
        }

        order = np.argsort(probs)[::-1]
        y_sorted = y_arr[order]
        precision_at_k: dict[str, dict[str, float | int]] = {}
        n_total = len(y_arr)
        for k in k_values:
            k_eff = min(k, n_total)
            tp_k = int(y_sorted[:k_eff].sum())
            precision_at_k[str(k)] = {
                "precision": round(float(tp_k / k_eff), 3),
                "frauds_caught": tp_k,
                "alert_volume_pct": round(float(100.0 * k_eff / n_total), 2),
            }

        return {
            "pr_auc": round(float(average_precision_score(y_arr, probs)), 3),
            "roc_auc": round(float(roc_auc_score(y_arr, probs)), 3),
            "recall_at_fpr": recall_at_fpr,
            "precision_at_k": precision_at_k,
        }

    def compute_tier_economics(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        probs: np.ndarray,
        review_threshold: float,
        block_threshold: float,
        false_block_cost_usd: float = 25.0,
    ) -> dict[str, Any]:
        """Compute 3-tier policy counts and net savings (saved_fraud - review_cost - false_block_loss)."""
        y_arr = y_test.to_numpy(dtype=int)
        amounts = X_test["amount_usd"].to_numpy(dtype=float)
        tiers = np.where(
            probs >= block_threshold,
            PolicyTier.AUTO_BLOCK.value,
            np.where(probs >= review_threshold, PolicyTier.MANUAL_REVIEW.value, PolicyTier.AUTO_APPROVE.value),
        )

        tier_counts = {
            t.value: {
                "transactions": int((tiers == t.value).sum()),
                "frauds": int(y_arr[tiers == t.value].sum()),
                "genuine": int(((tiers == t.value) & (y_arr == 0)).sum()),
            }
            for t in PolicyTier
        }
        caught_mask = (tiers != PolicyTier.AUTO_APPROVE.value) & (y_arr == 1)
        review_count = tier_counts[PolicyTier.MANUAL_REVIEW.value]["transactions"]
        false_block_count = tier_counts[PolicyTier.AUTO_BLOCK.value]["genuine"]

        saved_fraud_amount = float(amounts[caught_mask].sum())
        saved_fraud_flat = float(self.metrics.fn_cost * caught_mask.sum())
        review_cost = float(self.metrics.fp_cost * review_count)
        false_block_loss = float(false_block_cost_usd * false_block_count)
        net_savings_amount = saved_fraud_amount - review_cost - false_block_loss
        net_savings_flat = saved_fraud_flat - review_cost - false_block_loss

        return {
            "tiers": tier_counts,
            "assumptions": {
                "review_cost_per_manual_review_usd": float(self.metrics.fp_cost),
                "flat_fn_cost_usd": float(self.metrics.fn_cost),
                "false_block_loss_per_genuine_block_usd": float(false_block_cost_usd),
            },
            "saved_fraud_usd_actual_amount": round(saved_fraud_amount, 2),
            "saved_fraud_usd_flat": round(saved_fraud_flat, 2),
            "review_cost_usd": round(review_cost, 2),
            "false_block_loss_usd": round(false_block_loss, 2),
            "net_savings_usd_actual_amount": round(net_savings_amount, 2),
            "net_savings_usd_flat": round(net_savings_flat, 2),
        }

    def compute_slice_analysis(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        probs: np.ndarray,
        threshold: float,
    ) -> dict[str, list[dict[str, Any]]]:
        """Summarize fraud rate, PR-AUC, recall, FP count, and cost across key slices."""
        df = X_test.copy()
        df["y_true"] = y_test.to_numpy(dtype=int)
        df["prob"] = probs
        df["pred"] = (probs >= threshold).astype(int)
        df["amount_bucket"] = pd.cut(
            df["amount_usd"],
            bins=[0.0, 25.0, 100.0, 500.0, float("inf")],
            labels=["<$25", "$25-$100", "$100-$500", ">$500"],
            right=True,
        ).astype(str)

        slice_cols = ["merchant_category", "amount_bucket", "is_new_device", "country_mismatch"]
        report: dict[str, list[dict[str, Any]]] = {}

        for col in slice_cols:
            rows: list[dict[str, Any]] = []
            for key, grp in df.groupby(col, sort=True):
                n = len(grp)
                n_fraud = int(grp["y_true"].sum())
                fp = int(((grp["pred"] == 1) & (grp["y_true"] == 0)).sum())
                fn = int(((grp["pred"] == 0) & (grp["y_true"] == 1)).sum())
                tp = int(((grp["pred"] == 1) & (grp["y_true"] == 1)).sum())
                pr_auc = (
                    round(float(average_precision_score(grp["y_true"], grp["prob"])), 3)
                    if 0 < n_fraud < n
                    else None
                )
                recall = round(float(tp / n_fraud), 3) if n_fraud > 0 else None
                cost = float(self.metrics.fn_cost * fn + self.metrics.fp_cost * fp)
                rows.append(
                    {
                        "slice": str(key),
                        "count": n,
                        "fraud_count": n_fraud,
                        "fraud_rate": round(float(n_fraud / n), 4),
                        "pr_auc": pr_auc,
                        "recall": recall,
                        "fp": fp,
                        "fn": fn,
                        "total_cost": round(cost, 2),
                    }
                )
            report[col] = rows
        return report

    def compute_full_feature_importance(
        self,
        model: Any,
        metadata: ModelArtifactMetadata,
    ) -> pd.DataFrame:
        """Return sorted importance table for all preprocessed features."""
        if isinstance(model, CalibratedClassifierCV):
            imp_list = [
                cc.estimator.named_steps["model"].feature_importances_
                for cc in model.calibrated_classifiers_
            ]
            importances = np.mean(imp_list, axis=0)
        else:
            importances = model.named_steps["model"].feature_importances_

        names = metadata.transformed_feature_names
        if len(names) != len(importances):
            raise ValueError(f"Feature name count ({len(names)}) != importance count ({len(importances)}).")

        return (
            pd.DataFrame({"feature": names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def export_plots(
        self,
        df_clean: pd.DataFrame,
        cost_curve: pd.DataFrame,
        importance_df: pd.DataFrame,
        threshold: float,
    ) -> list[Path]:
        """Export matplotlib/seaborn charts if installed; skip cleanly otherwise."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            logger.warning("matplotlib/seaborn not installed; skipping PNG chart exports.")
            return []

        sns.set_theme(style="whitegrid")
        reports_dir = self.config.paths.reports_dir
        reports_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []

        # 1. Fraud overview
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        sns.countplot(data=df_clean, x="fraud", ax=axes[0])
        axes[0].set_title("Transaction Class Count")
        axes[0].set_xlabel("Fraud (0=Genuine, 1=Fraud)")
        axes[0].set_ylabel("Count")

        cat_rates = df_clean.groupby("merchant_category")["fraud"].mean().sort_values(ascending=False)
        sns.barplot(x=cat_rates.values, y=cat_rates.index, ax=axes[1])
        axes[1].set_title("Fraud Rate by Merchant Category")
        axes[1].set_xlabel("Fraud Rate")
        axes[1].set_ylabel("")

        sns.histplot(data=df_clean, x="amount_ratio", hue="fraud", bins=40, stat="density", common_norm=False, ax=axes[2])
        axes[2].set_xlim(0, 15)
        axes[2].set_title("Amount Ratio Distribution")
        axes[2].set_xlabel("amount_usd / avg_amount_30d")
        fig.tight_layout()
        p1 = reports_dir / "fraud_overview.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved.append(p1)

        # 2. Business cost curve
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(cost_curve["threshold"], cost_curve["total_cost"], marker="o", markersize=3)
        ax.axvline(threshold, color="green", linestyle="--", label=f"Optimal threshold ({threshold:.2f})")
        ax.axvline(0.50, color="red", linestyle=":", label="Default threshold (0.50)")
        ax.set_title("Test Total Business Cost vs. Decision Threshold")
        ax.set_xlabel("Probability Threshold")
        ax.set_ylabel("Total Cost (USD)")
        ax.legend()
        fig.tight_layout()
        p2 = reports_dir / "cost_curve.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved.append(p2)

        # 3. Top-10 feature importance
        top10 = importance_df.head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.barh(top10["feature"], top10["importance"])
        ax.set_title("Top 10 Preprocessed Features (Tuned Random Forest)")
        ax.set_xlabel("Mean Decrease in Impurity")
        fig.tight_layout()
        p3 = reports_dir / "feature_importance.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3)
        return saved

    def run(self, save_plots: bool = True) -> dict[str, Any]:
        """Generate evaluation_report.json, cost_curve.csv, and optional PNG charts."""
        model, metadata = self.load_bundle()
        df_clean = pd.read_csv(self.config.paths.cleaned_data)
        X, y = self.builder.extract_xy(df_clean)
        split = self.splitter.train_test_split(X, y)

        test_probs = model.predict_proba(split.X_test)[:, 1]
        ranking_metrics = self.compute_ranking_metrics(split.y_test, test_probs)
        tier_economics = self.compute_tier_economics(
            split.X_test,
            split.y_test,
            test_probs,
            metadata.review_threshold,
            metadata.block_threshold,
        )
        cost_curve = self.compute_cost_curve(split.y_test, test_probs)
        slices = self.compute_slice_analysis(split.X_test, split.y_test, test_probs, metadata.review_threshold)
        importance_df = self.compute_full_feature_importance(model, metadata)

        reports_dir = self.config.paths.reports_dir
        reports_dir.mkdir(parents=True, exist_ok=True)
        cost_curve.to_csv(reports_dir / "cost_curve.csv", index=False)

        exported_plots = (
            [str(p) for p in self.export_plots(df_clean, cost_curve, importance_df, metadata.review_threshold)]
            if save_plots
            else []
        )

        best_row = cost_curve.loc[cost_curve["total_cost"].idxmin()]
        eval_report: dict[str, Any] = {
            "model_version": metadata.model_version,
            "run_id": metadata.run_id,
            "mode": metadata.mode,
            "calibrated": metadata.calibrated,
            "review_threshold": metadata.review_threshold,
            "block_threshold": metadata.block_threshold,
            "ranking_metrics": ranking_metrics,
            "metrics_at_0_5": metadata.metrics_at_0_5.model_dump(),
            "cost_at_review_threshold": metadata.cost_at_threshold.model_dump(),
            "tier_economics": tier_economics,
            "test_cost_curve_min": {
                "threshold": float(best_row["threshold"]),
                "total_cost": float(best_row["total_cost"]),
            },
            "top_10_features": [
                {"feature": str(r["feature"]), "importance": round(float(r["importance"]), 4)}
                for _, r in importance_df.head(10).iterrows()
            ],
            "slices": slices,
            "exported_plots": exported_plots,
        }
        (reports_dir / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
        return eval_report


def main(config_path: Path = Path("configs/config.yaml")) -> None:
    """CLI entry point for `python -m src.evaluate`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(config_path)
    evaluator = ModelEvaluator(
        config=cfg,
        metrics=MetricCalculator(fn_cost=cfg.costs.fn_cost_usd, fp_cost=cfg.costs.fp_cost_usd),
    )
    report = evaluator.run(save_plots=True)
    logger.info(
        "Evaluation complete: model=%s thr=%.2f test_cost=$%.0f plots=%d",
        report["model_version"],
        report["review_threshold"],
        report["cost_at_review_threshold"]["total_cost"],
        len(report["exported_plots"]),
    )


if __name__ == "__main__":
    main()
