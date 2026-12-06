import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, mean_absolute_error, roc_auc_score

try:
    from utils import get_logger, read_model, split_data
except ModuleNotFoundError:
    from src.utils import get_logger, read_model, split_data


logger = get_logger(__name__)


def plot_feature_importance(pipe, feat_names, r2, mae):

    feat_imp = pipe["model"].feature_importances_[: len(feat_names)-1]

    nlp_importance = sum(pipe["model"].feature_importances_[len(feat_names) - 1:])
    feat_imp = np.append(feat_imp, nlp_importance)

    fig1, ax1 = plt.subplots(figsize=(10, 8))
    plt.title(f"R2: {r2} | MAE: {mae}")

    ax1.bar(range(feat_imp.shape[0]), feat_imp, color="r", align="center")
    ax1.set_xticks(range(feat_imp.shape[0]))
    ax1.set_xticklabels(np.array(feat_names), rotation=90)

    fig1.savefig("./reports/feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)


def format_label(row):
    """
    Create a clean, readable label for each model configuration
    """
    model_name = str(row["param_model"]).split("(")[0]
    rank = int(row["rank_test_score"])
    return f"Rank {rank}: {model_name}\n(Prep: {row['param_prep__num']})"


def plot_search_space(search_path):
    # make a dataframe from results
    search = read_model(search_path)
    df = pd.DataFrame(search.cv_results_)

    # filter and sort the top 5 models
    top5 = df.sort_values(by="rank_test_score").head(5).copy()

    top5["label"] = top5.apply(format_label, axis=1)
    # log the hyperparameters
    display_cols = [
        "rank_test_score",
        "param_model",
        "param_prep__num",
        "param_model__max_depth",
        "param_model__n_estimators",
        "mean_test_score",
        "std_test_score",
        "mean_fit_time",
    ]
    logger.info(top5[display_cols].to_string(index=False))

    # set up comparison subplots
    sns.set_theme(style="whitegrid")
    _, axes = plt.subplots(1, 3, figsize=(18, 6))

    # test scores and std subplot
    axes[0].barh(
        top5["label"],
        top5["mean_test_score"],
        xerr=top5["std_test_score"],
        color=sns.color_palette("viridis", 5),
        capsize=5,
        alpha=0.9,
    )
    axes[0].invert_yaxis()  # Put Rank 1 at the top
    axes[0].set_xlabel("Mean Test Score (±1 Std Dev)")
    axes[0].set_title("1. Overall Performance & Stability", fontweight="bold")
    # Zoom in on the x-axis to make small score differences visible
    min_score = (top5["mean_test_score"] - top5["std_test_score"]).min()
    axes[0].set_xlim(max(0, min_score - 0.02), 1.0)

    # cross validation split subplot
    split_cols = [f"split{i}_test_score" for i in range(5)]
    melted_splits = top5.melt(
        id_vars=["label", "rank_test_score"],
        value_vars=split_cols,
        var_name="Split",
        value_name="Score",
    )

    sns.boxplot(
        data=melted_splits,
        x="Score",
        y="label",
        ax=axes[1],
        palette="viridis",
        width=0.4,
        fliersize=0,
    )
    sns.stripplot(
        data=melted_splits,
        x="Score",
        y="label",
        ax=axes[1],
        color="black",
        size=7,
        jitter=True,
    )
    axes[1].set_ylabel("")
    axes[1].set_yticks([])
    axes[1].set_xlabel("Individual Fold Test Scores")
    axes[1].set_title("2. Score Consistency Across 5 Folds", fontweight="bold")

    # time sink subplot
    x = np.arange(len(top5))
    width = 0.35

    axes[2].barh(
        x - width / 2,
        top5["mean_fit_time"],
        width,
        label="Mean Fit Time",
        color="#2b5c8f",
    )
    axes[2].barh(
        x + width / 2,
        top5["mean_score_time"],
        width,
        label="Mean Score Time",
        color="#f28e2b",
    )
    axes[2].invert_yaxis()
    axes[2].set_yticks(x)
    axes[2].set_yticklabels([])
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_title("3. Computational Cost (Speed)", fontweight="bold")
    axes[2].legend(loc="lower right")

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

    logger.info(f"Test ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    logger.info(classification_report(y_test, y_pred))

    r_squared = model.score(X_test, y_test)

    mae = mean_absolute_error(y_test, y_pred)

    logger.info(f"Score: {r_squared}")
    logger.info(f"MAE: {mae}")

    plot_feature_importance(model, list(X_test.columns), r_squared, mae)
    plot_search_space(search_path)


if __name__ == "__main__":
    logger.info("Starting model evaluation...")

    evaluate_model("./data/clean.csv", "./model/model.joblib", "./model/searchSpace.joblib")

    logger.info("Finished model evaluation.")