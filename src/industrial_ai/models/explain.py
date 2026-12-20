"""SHAP explanations for the LightGBM RUL model."""

from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from industrial_ai.data.features import PROCESSED_DIR
from industrial_ai.models.train_lgbm import MODEL_DIR, ROOT, feature_cols, last_cycle

DOCS_DIR = ROOT / "docs"


def load_explainer(dataset: str = "FD001") -> shap.TreeExplainer:
    return shap.TreeExplainer(lgb.Booster(model_file=str(MODEL_DIR / f"lgbm_{dataset}.txt")))


def explain_engine(explainer: shap.TreeExplainer, row: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """Top-k features driving one engine's prediction, by |SHAP|.

    `row` is a single-row frame containing the model's feature columns. Columns:
    feature, value, shap (cycles added to the expected RUL; negative = closer to failure).
    """
    if len(row) != 1:
        raise ValueError(f"expected one row, got {len(row)}")
    cols = list(explainer.model.original_model.feature_name())
    contrib = pd.DataFrame(
        {"feature": cols, "value": row[cols].iloc[0].to_numpy(), "shap": explainer.shap_values(row[cols])[0]}
    )
    return contrib.reindex(contrib["shap"].abs().sort_values(ascending=False).index).head(top_k).reset_index(drop=True)


def plot_global_importance(explainer: shap.TreeExplainer, X: pd.DataFrame, path: Path) -> None:
    """Beeswarm of SHAP values over X, saved to `path`."""
    shap.summary_plot(explainer.shap_values(X), X, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    test = last_cycle(pd.read_parquet(PROCESSED_DIR / "FD001_test.parquet"))
    X = test[feature_cols(test)]
    explainer = load_explainer()
    plot_global_importance(explainer, X, DOCS_DIR / "shap_global.png")
    print(explain_engine(explainer, X.iloc[[0]]))
