import joblib
import logging
import sys

from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(filename)s: %(lineno)d [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout
)


def get_logger(name, filepath="./logs/log.log"):
    logger = logging.getLogger(name)
    file_handler = logging.FileHandler(filepath, mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.root.handlers[0].formatter)
    logger.addHandler(file_handler)
    return logger


def split_data(df):
    y = df["cme_occurred"]
    X = df.drop(columns=["cme_occurred"])

    # split data
    return train_test_split(X, y, test_size=0.2, random_state=12, shuffle=False)


def read_model(model_path):
    return joblib.load(model_path)


def write_model(model, model_path):
    joblib.dump(model, model_path)
    return True