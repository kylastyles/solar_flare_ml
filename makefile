# variables
PYTHON := python3.13 -u
VENV := .venv
BIN := $(VENV)/bin

-include .env
export

# artifact outputs
RAW_DATA := data/raw.csv
CLEAN_DATA := data/clean.csv
MODEL_FILE := model/model.joblib
METRICS_FILE := reports/metrics.png

# see help list when you just type `make`
.DEFAULT_GOAL := help

.PHONY: all setup raw data model evaluate predict test lint tidy help

all: setup evaluate ## Run the complete Machine Learning pipeline

setup: ## Create virtual environment and install dependencies
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

# file-based targets (Make only re-runs these if input files change)
#     output_filenames : input_filenames
#     	actions


$(RAW_DATA): src/data_ingest.py
	$(BIN)/python src/data_ingest.py FLR --output $(RAW_DATA)

$(CLEAN_DATA): $(RAW_DATA) src/data_clean.py
	$(BIN)/python src/data_clean.py --output $(CLEAN_DATA)

$(MODEL_FILE): $(CLEAN_DATA) src/model_train.py
	$(BIN)/python src/model_train.py --output $(MODEL_FILE)

$(METRICS_FILE): $(MODEL_FILE) src/model_evaluate.py
	$(BIN)/python src/model_evaluate.py --model $(MODEL_FILE) --data $(CLEAN_DATA) --metrics $(METRICS_FILE)

# phony aliases here
raw: $(RAW_DATA) ## Ingest raw data

data: $(CLEAN_DATA) ## Perform feature engineering

model: $(MODEL_FILE) ## Train the model on processed features

evaluate: $(METRICS_FILE) ## Output model evaluation metrics

predict: ## Predict CME occurances on data given as a json string
	# False example
	#$(BIN)/python src/model_predict.py '[{"classType":"M1.1", "beginTime":"2026-11-19T13:56Z", "peakTime":"2026-11-19T13:59Z", "endTime":"2026-11-19T14:03Z", "instruments":"GOES-P", "sourceLocation":"N13W58", "activeRegionNum": 14572.0, "linkedEvents":""}]'
	# True example
	$(BIN)/python src/model_predict.py '[{"classType":"C2.0", "beginTime":"2026-11-17T04:47Z", "peakTime":"2026-11-17T04:54Z", "endTime":"2026-11-17T04:57Z", "instruments":"GOES-P", "sourceLocation":"S12W61", "activeRegionNum": 14578.0, "linkedEvents":""}]'

test: ## Run unit tests
	$(BIN)/python -m pytest -vvs

lint: ## Format and lint code
	$(BIN)/ruff check src/ tests/ --fix

tidy: ## Remove generated artifacts and caches
	rm -rf data/* model/* reports/* logs/*
	find . -type d -name "__pycache__" -exec rm -rf {} +

help: ## Display available commands
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z0-9_-]+:.*?## / {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
