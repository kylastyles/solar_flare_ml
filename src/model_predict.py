import argparse
import io

import pandas as pd

try:
    from data_clean import clean_df
    from utils import get_logger, read_model
except ModuleNotFoundError:
    from src.data_clean import clean_df
    from src.utils import get_logger, read_model

logger = get_logger(__name__)


"""
Example data
-------------
False example: '[{"classType":"M1.1", "beginTime":"2026-11-19T13:56Z", "peakTime":"2026-11-19T13:59Z", "endTime":"2026-11-19T14:03Z", "instruments":"GOES-P", "sourceLocation":"N13W58", "activeRegionNum": 14572.0, "linkedEvents":""}]'
True example: '[{"classType":"C2.0", "beginTime":"2026-11-17T04:47Z", "peakTime":"2026-11-17T04:54Z", "endTime":"2026-11-17T04:57Z", "instruments":"GOES-P", "sourceLocation":"S12W61", "activeRegionNum": 14578.0, "linkedEvents":""}]'
"""

def interpret_result_label(x):
    return x == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", help="FLR data to predict CME occurance")
    args, _ = parser.parse_known_args()

    logger.info(f"Performing prediction on {args.data}...")
    df = pd.read_json(io.StringIO(args.data))
    clean = clean_df(df, affix_label=False)

    model = read_model("./model/model.joblib")

    preds = model.predict(clean)

    logger.info(f"Prediction on {args.data} returned {interpret_result_label(preds)}")    

