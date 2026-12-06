# Space Weather Electrity ML

## Environment
1. Go to https://api.nasa.gov/ and select the "Generate API Key" tab. Fill out the form to request a key. Save the key value as "NASA_key" in a .env file in the root directory of this project.
```
# .env
NASA_key=<key value without surrounding quotation marks>
```
2. Use the makefile's `make setup` command to start a virtual environment for this project that is already loaded with necessary packages. 

## Run
Use the makefile to run the pipeline steps. 

- `make all`             ***~best~*** Run the complete Machine Learning pipeline
- `make setup`           Create virtual environment and install dependencies
- `make raw`             Ingest raw data
- `make data`            Perform feature engineering
- `make model`           Train the model on processed features
- `make evaluate`        Output model evaluation metrics
- `make lint`            Format and lint code
- `make tidy`            Remove generated artifacts and caches
- `make help`            Display available commands
