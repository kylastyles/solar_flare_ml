import os

import pandas as pd

try:
    from utils import get_logger
except ModuleNotFoundError:
    from src.utils import get_logger

logger = get_logger(__name__)


def clean_df(input, affix_label=True):
    flr = None
    if isinstance(input, str) and os.path.exists(input):
        flr = pd.read_csv(input)
    elif isinstance(input, dict):
        flr = pd.DataFrame(input)
    elif isinstance(input, pd.DataFrame):
        flr = input
    else:
        raise ValueError(f"Cannot interpret input: {input}")

    logger.info(f"Read in {input} to DataFrame of shape {flr.shape}")

    # confirm all necessary columns exist
    required_cols = ["classType", "beginTime", "peakTime", "endTime", "instruments", "sourceLocation", "linkedEvents"]
    if not set(required_cols).issubset(list(flr.columns)):
        raise KeyError(f"Some of {required_cols} are missing from {list(flr.columns)}")

    # split classType to a type and float num
    flr["class_type"] = flr["classType"].str[:1]
    flr["class_num"] = flr["classType"].str[1:].astype(float)

    # datetime transforms
    flr["beginTime"] = pd.to_datetime(flr["beginTime"], format="%Y-%m-%dT%H:%MZ", utc=True, errors="coerce")
    flr["peakTime"] = pd.to_datetime(flr["peakTime"], format="%Y-%m-%dT%H:%MZ", utc=True, errors="coerce")
    flr["endTime"] = pd.to_datetime(flr["endTime"], format="%Y-%m-%dT%H:%MZ", utc=True, errors="coerce")
    # from which to create elapsed time fields
    flr["begin_to_peak_secs"] = (flr["peakTime"] - flr["beginTime"]).dt.total_seconds()
    flr["peak_to_end_secs"] = (flr["endTime"] - flr["peakTime"]).dt.total_seconds()
    flr["total_elapsed_secs"] = flr["begin_to_peak_secs"] + flr["peak_to_end_secs"]

    # strip instruments down to meaningful vals
    flr["instruments"] = flr["instruments"].map(lambda x: x.replace("[{'displayName': '", "").replace(": EXIS 1.0-8.0'}]", ""))

    # derive digits from sourceLocation
    flr["sourceLocation_0"] = flr["sourceLocation"].str[:1]
    flr["sourceLocation_0"] = flr["sourceLocation_0"].map(lambda x: 1 if x == "S" else 0)

    flr["sourceLocation_1_2"] = flr["sourceLocation"].str[1:3]
    flr["sourceLocation_1_2"] = flr["sourceLocation_1_2"].map(lambda x: int(x) if x.isdigit() else 0) 

    flr["sourceLocation_3"] = flr["sourceLocation"].str[3]
    flr["sourceLocation_3"] = flr["sourceLocation_3"].map(lambda x: 1 if x == "W" else 0)

    flr["sourceLocation_4_5"] = flr["sourceLocation"].str[4:]
    flr["sourceLocation_4_5"] = flr["sourceLocation_4_5"].map(lambda x: int(x) if x.isdigit() else 0) 

    if affix_label:
        # make label column
        flr["cme_occurred"] = flr["linkedEvents"].str.contains('CME', case=True, na=False).astype(int)

    # drop extraneous columns
    flr = flr.drop(columns=[
        "beginTime", "catalog", "classType", "endTime", "flrID", "link", "linkedEvents", "note", 
        "peakTime", "sentNotifications", "sourceLocation", "submissionTime", "versionId"
        ], 
        errors="ignore"
    )

    flr = flr.fillna(0)

    return flr


if __name__ == "__main__":
    logger.info("Starting data cleaning...")

    clean_flr = clean_df("./data/raw.csv")

    logger.info(f"Writing DataFrame of shape {clean_flr.shape} to ./data/clean.csv")
    clean_flr.to_csv("./data/clean.csv", index=False)

    logger.info("Finished data cleaning.")