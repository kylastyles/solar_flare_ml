import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    PrecisionRecallDisplay,
    auc,
    average_precision_score,
    classification_report,
    precision_recall_curve,
    recall_score,
)
from sklearn.model_selection import cross_val_predict

try:
    from utils import get_logger, read_model, split_data
except ModuleNotFoundError:
    from src.utils import get_logger, read_model, split_data


logger = get_logger(__name__)


def format_label(row):
    """
    Create a clean, readable label for each model configuration
    """
    model_name = str(row["param_model"]).split("(")[0]
    rank = int(row["rank_test_score"])
    return f"Rank {rank}: {model_name}\n(Prep: {row['param_prep__num']})"


def plot_search_space(search_path, X, y):

    search = read_model(search_path)
    results_df = pd.DataFrame(search.cv_results_)

    score_col = "mean_test_pr_auc"

    metric_suffix = score_col.replace("mean_test_", "")
    std_col = f"std_test_{metric_suffix}"
    split_cols = sorted([
        c for c in results_df.columns
        if c.startswith("split") and c.endswith(f"_test_{metric_suffix}")
    ])

    top_df = (
        results_df.sort_values(by=score_col, ascending=False)
        .head(5)
        .reset_index(drop=True)
    )

    # format labels
    full_labels = []
    for i, row in top_df.iterrows():
        params = row["params"]
        model_objs = [v.__class__.__name__ for v in params.values() if hasattr(v, "fit")]
        model_name = model_objs[0] if model_objs else search.estimator.__class__.__name__
        short_model = model_name.replace("Classifier", "")

        clean_params = {
            k.split("__")[-1]: v
            for k, v in params.items()
            if not hasattr(v, "fit") and str(v) != "passthrough"
        }
        param_str = ", ".join(f"{k}={v}" for k, v in clean_params.items())
        full_labels.append(f"#{i+1} {short_model} ({param_str})" if param_str else f"#{i+1} {short_model}")

    top_df["Full_Label"] = full_labels

    # set the panel layout
    fig = plt.figure(figsize=(15, 11.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 1.0], hspace=0.32, wspace=0.22)

    ax_pr = fig.add_subplot(gs[0, :])
    ax_folds = fig.add_subplot(gs[1, 0])
    ax_time = fig.add_subplot(gs[1, 1])

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    legend_handles = []
    legend_labels = []

    # first panel (top)
    for idx, row in top_df.iterrows():
        color = colors[idx % len(colors)]
        estimator = clone(search.estimator).set_params(**row["params"])

        oof_probs = cross_val_predict(
            estimator, X, y, cv=5, method="predict_proba", n_jobs=-1
        )[:, 1]

        disp = PrecisionRecallDisplay.from_predictions(
            y,
            oof_probs,
            name=row["Full_Label"],
            ax=ax_pr,
            curve_kwargs={"color": color, "lw": 2.4}
        )

        legend_handles.append(disp.line_)
        legend_labels.append(disp.line_.get_label())

    ax_pr.set_aspect("auto")
    if ax_pr.get_legend():
        ax_pr.get_legend().remove()

    baseline_rate = np.mean(y)
    base_line = ax_pr.axhline(
        baseline_rate,
        color="gray",
        linestyle="--",
        lw=1.5
    )
    legend_handles.append(base_line)
    legend_labels.append(f"No-Skill Baseline ({baseline_rate:.2f})")

    ax_pr.set_title(
        "Top Five Models: Out-of-Fold Precision-Recall Curves (CME Detection)",
        fontsize=14,
        fontweight="bold",
        pad=12
    )
    ax_pr.set_xlim([0.0, 1.0])
    ax_pr.set_ylim([0.0, 1.03])
    ax_pr.grid(alpha=0.3)

    # second panel (left)
    y_pos = np.arange(len(top_df))
    rank_labels = [f"#{i+1}" for i in range(len(top_df))]

    for idx, row in top_df.iterrows():
        color = colors[idx % len(colors)]
        fold_scores = [row[c] for c in split_cols]

        jitter = np.linspace(-0.12, 0.12, len(fold_scores))
        ax_folds.scatter(
            fold_scores,
            np.repeat(idx, len(fold_scores)) + jitter,
            color=color,
            alpha=0.65,
            s=50,
            zorder=3,
            label="Individual Fold" if idx == 0 else ""
        )

        ax_folds.errorbar(
            row[score_col],
            idx,
            xerr=row[std_col],
            fmt="D",
            color="black",
            ecolor=color,
            elinewidth=2.5,
            capsize=5,
            markersize=7,
            zorder=4,
            label="Mean ± 1 Std" if idx == 0 else ""
        )

    ax_folds.set_yticks(y_pos)
    ax_folds.set_yticklabels(rank_labels, fontsize=11, fontweight="bold")
    ax_folds.invert_yaxis()
    ax_folds.set_xlabel("Fold PR-AUC Score (Zoomed)", fontsize=10.5)
    ax_folds.set_title("Per-Fold PR-AUC Distribution & Variance", fontsize=12, fontweight="bold")
    ax_folds.legend(loc="lower left", fontsize=9, frameon=True)
    ax_folds.grid(axis="x", alpha=0.3)

    # third panel (right)
    fit_times = top_df["mean_fit_time"].values
    score_times = top_df["mean_score_time"].values
    total_times = fit_times + score_times

    ax_time.barh(
        y_pos,
        fit_times,
        xerr=top_df["std_fit_time"],
        color=[colors[i % len(colors)] for i in range(len(top_df))],
        alpha=0.88,
        capsize=4,
        label="Fit Time (Model Color)"
    )
    ax_time.barh(
        y_pos,
        score_times,
        left=fit_times,
        color="#333333",
        alpha=0.75,
        label="Score Time (Dark Tip)"
    )

    max_time = np.max(total_times)
    ax_time.set_xlim([0, max_time * 1.16])
    for idx, total in enumerate(total_times):
        ax_time.text(
            total + (max_time * 0.02),
            idx,
            f"{total:.2f}s",
            va="center",
            fontsize=9.5,
            fontweight="bold"
        )

    ax_time.set_yticks(y_pos)
    ax_time.set_yticklabels(rank_labels, fontsize=11, fontweight="bold")
    ax_time.invert_yaxis()
    ax_time.set_xlabel("Time per Fold (seconds)", fontsize=10.5)
    ax_time.set_title("Computational Cost (Training + Scoring Time)", fontsize=12, fontweight="bold")
    ax_time.legend(loc="lower right", fontsize=9, frameon=True)
    ax_time.grid(axis="x", alpha=0.3)

    # make the legend, shared by all panels
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        fontsize=10,
        frameon=True,
        title="Top Five Models",
        title_fontsize=10.5
    )

    plt.subplots_adjust(bottom=0.17)
    plt.savefig("./reports/model_comparisons.png", dpi=300, bbox_inches="tight")

    # pass best model name to next plot
    return full_labels[0]



def plot_classification_metrics(pr_auc, precision, recall, thresholds, baseline, best_model_name):

    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # first panel (left)
    disp = PrecisionRecallDisplay(
        precision=precision,
        recall=recall,
        average_precision=pr_auc,
        name=best_model_name
    )
    disp.plot(ax=ax1, curve_kwargs={"color":"#1f77b4", "lw":2})

    # horizontal baseline
    ax1.axhline(
        baseline,
        color="gray",
        linestyle="--",
        label=f"Baseline (No-Skill = {baseline:.2f})"
    )

    # 0.5 probability threshold line
    default_idx = np.argmin(np.abs(thresholds - 0.5))
    ax1.scatter(
        recall[default_idx],
        precision[default_idx],
        color="red",
        zorder=5,
        label=f"0.5 Threshold (Recall={recall[default_idx]:.2f})"
    )

    ax1.set_title(f"CME Precision-Recall Curve (PR-AUC = {pr_auc:.3f})")
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.legend(loc="best")
    ax1.grid(alpha=0.3)

    # second panel (right)
    ax2.plot(thresholds, recall[:-1], label="Recall (CME Detection Rate)", color="#2ca02c", lw=2)
    ax2.plot(thresholds, precision[:-1], label="Precision", color="#ff7f0e", lw=2)
    ax2.axvline(0.5, color="red", linestyle=":", label="Default Threshold (0.5)")

    ax2.set_title("Recall & Precision vs. Probability Threshold")
    ax2.set_xlabel("Classification Threshold")
    ax2.set_ylabel("Score")
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.legend(loc="best")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("./reports/metrics.png")


def evaluate_model(data_path, model_path, search_path):

    df = pd.read_csv(data_path)
    model = read_model(model_path)

    _, X_test, _, y_test = split_data(df)
    logger.info(f"X_test is a DataFrame of {X_test.shape} shape and containing: {X_test.columns}")
    logger.info(f"y_test is a Series of length {y_test.shape[0]}")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    recall = recall_score(y_test, y_pred)

    pr_auc_ap = average_precision_score(y_test, y_proba)

    precision_vals, recall_vals, thresholds = precision_recall_curve(y_test, y_proba)
    baseline_rate = y_test.mean()
    pr_auc_trapz = auc(recall_vals, precision_vals)

    logger.info(f"Recall (at 0.5 threshold): {recall:.4f}")
    logger.info(f"PR-AUC (Average Precision): {pr_auc_ap:.4f}")
    logger.info(f"PR-AUC (Trapezoidal):       {pr_auc_trapz:.4f}")
    logger.info(classification_report(y_test, y_pred, target_names=["No CME", "CME"]))    

    best_model_name = plot_search_space(search_path, X_test, y_test)
    plot_classification_metrics(pr_auc_ap, precision_vals, recall_vals, thresholds, baseline_rate, best_model_name)


if __name__ == "__main__":
    logger.info("Starting model evaluation...")

    evaluate_model("./data/clean.csv", "./model/model.joblib", "./model/searchSpace.joblib")

    logger.info("Finished model evaluation.")