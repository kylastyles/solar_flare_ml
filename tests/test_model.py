import os

from src.data_clean import clean_df
from src.data_ingest import get_donki_batch
from src.utils import read_model


def test_model():
    """
    Given a model and fresh, previously unseen data, asset that the model
    predicts with above 80% accuracy.
    """
    test_data_path = "./data/test_raw.csv"
    model = read_model("./model/model.joblib")

    # get test data (if needed)
    if not os.path.exists(test_data_path):
        # data from 2026 is new. Model was trained on 2023-2025 data.
        get_donki_batch(2026, 2026, test_data_path, "FLR")

    # clean the test data and shape into X and y
    clean_data = clean_df(test_data_path)
    y = clean_data["cme_occurred"]
    X = clean_data.drop(columns=["cme_occurred"])

    # predict on X
    preds = model.predict(X)
    # find percent of accurate predictions
    percent_correct = sum(preds == y) / len(y) * 100
    print(f"Model got {percent_correct:.2f}% correct on 2026 data")
    assert percent_correct > 80.0





