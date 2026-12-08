import argparse
import os
from datetime import date, timedelta

import pandas as pd
import requests
from pandas import json_normalize

try:
    from utils import get_logger
except ModuleNotFoundError:
    from src.utils import get_logger

logger = get_logger(__name__)

"""
Go to https://api.nasa.gov/ and select the "Generate API Key" tab.
Fill out form to request key.
Save api key in a .env file in project root as "NASA_key".
Do not wrap the key value in quotes.
"""
api_key = os.getenv("NASA_key")


def date_batch_gen(start_year, end_year):
    """
    Yields tuples containing a stringified start date and end date 
    that occur in 30 day increments between a start and end year.

    parameters:
        start_year = int, example 2023
        end_year = int, example 2025
    yields:
        ("2023-01-01", "2023-01-30")
        ("2023-01-31", "2023-03-01")
        ...
        ("2025-12-16", "2025-12-31")
    """
    start = date(start_year, 1, 1)
    end = date(end_year, 12, 31)

    while start <= end:
        this_end = min(start + timedelta(days=29), end)
        yield (start.strftime("%Y-%m-%d"), this_end.strftime("%Y-%m-%d"))
        start = this_end + timedelta(days=1)


def get_donki_batch(start_year, end_year, filename, notif_type="notifications"):
    """
    Writes a csv of all data pulled from the CCMC DONKI API 
    per the requested notification type and date range. 

    parameters:
        start_year = int, example 2023
        end_year = int, example 2025
        notif_type = str, example "CME", default "notifications"
    returns:
        None (csv file written to /data/raw)
    """
    allowed_paths = [
        "notifications", "WSAEnlilSimulations", "SEP", "RBE", "MPC", 
        "IPS", "HSS", "GST", "FLR", "CME", "CMEAnalysis"
    ]
    if notif_type not in allowed_paths:
        raise ValueError(f"notif_type argument must be one of {allowed_paths}. Received: {notif_type}")
    base_url=f"https://ccmc.gsfc.nasa.gov/DONKI-API/get/{notif_type}"

    df = pd.DataFrame()
    for date_tuple in date_batch_gen(start_year, end_year):
        logger.info(f"Pulling {date_tuple[0]} through {date_tuple[1]} from donki api...")
        resp = requests.get(url=f"{base_url}?startDate={date_tuple[0]}&endDate={date_tuple[1]}&api_key={api_key}")
        resp.raise_for_status()
        new_df = json_normalize(resp.json())
        logger.info(f"Pulled DataFrame of shape {new_df.shape}")
        df = pd.concat([df, new_df])

    logger.info(f"Writing {df.shape} dataframe to {filename}...")
    df.to_csv(filename, index=False)


def get_donki_singleton(start_date, notif_type="FLR"):
    base_url=f"https://ccmc.gsfc.nasa.gov/DONKI-API/get/{notif_type}"
    resp = requests.get(url=f"{base_url}?startDate={start_date}&api_key={api_key}")
    return json_normalize(resp.json())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("notif_type", help="The route to call for DONKI API")
    args, _ = parser.parse_known_args()

    logger.info(f"Beginning DONKI data ingest of {args.notif_type}...")
    get_donki_batch(2023, 2025, "./data/raw.csv", args.notif_type)

    logger.info(f"Completed DONKI {args.notif_type} data ingest.")
