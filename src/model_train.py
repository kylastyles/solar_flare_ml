import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from utils import get_logger, split_data, write_model
except ModuleNotFoundError:
    from src.utils import get_logger, split_data, write_model

logger = get_logger(__name__)


def train_model(data_path, model_path, search_path):
    df = pd.read_csv(data_path)

    # split data
    X_train, _, y_train, _ = split_data(df)
    logger.info(f"X_train is a DataFrame of {X_train.shape} shape and containing: {X_train.columns}")
    logger.info(f"y_train is a Series of length {y_train.shape[0]}")

    # make preprocessors for numeric and categorical data
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, make_column_selector(dtype_include="number")),
            ("cat", categorical_transformer, make_column_selector(dtype_exclude="number")),
        ]
    )

    # try a pipeline of different models and hyperparameters
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier())
    ])

    param_grid = [
        {
            "model": [LogisticRegression(max_iter=1000, random_state=12)],
            "model__C": [0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"]
        },
        {
            "model": [RandomForestClassifier(random_state=12)],
            "prep__num": ["passthrough"],
            "model__n_estimators": [10, 25, 50],
            "model__max_depth": [None, 10, 20],
            "model__class_weight": [None, "balanced"]
        },
        {
            "model": [GradientBoostingClassifier(random_state=12)],
            "prep__num": ["passthrough"],
            "model__n_estimators": [10, 25, 50],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5]
        }
    ]

    # make the search space and fit the data
    search = GridSearchCV(
        estimator = pipe,
        param_grid = param_grid,
        cv = 5,
        # scoring = ["average_precision", "recall"], #"roc_auc", #accuracy
        scoring={"pr_auc": "average_precision", "recall": "recall"},
        refit="pr_auc", 
        n_jobs = -1,
        verbose = 1,
        return_train_score = True
    )

    search.fit(X_train, y_train)

    # save the best model and the search space 
    best_model = search.best_estimator_

    write_model(best_model, model_path)
    write_model(search, search_path)


if __name__ == "__main__":
    logger.info("Starting model training...")

    train_model("./data/clean.csv", "./model/model.joblib", "./model/searchSpace.joblib")

    logger.info("Finished model training.")