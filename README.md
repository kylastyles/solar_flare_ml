# Solar Flare ML
This project attempts to answer the research question of whether or not machine learning can be used to predict whether or not a Coronal Mass Ejection (CME) may occur, given Solar Flare (FLR) notification data from the NASA CCMC DONKI-API. 

Satellites, power grids, oil and gas pipelines, radio signals, Global Positioning System (GPS) navigation, aviation, and space exploration are all systems that can be disrupted by CMEs. Implications of this analysis include the ability for those systems' owners and operators to be given advance notice of imminent incoming CME events, so they may adjust their plans accordingly. 

Please see the reports directory for the exact metrics accomplished in this analysis. 

## Environment
1. Go to https://api.nasa.gov/ and select the "Generate API Key" tab. Fill out the form to request a key. Save the key value as "NASA_key" in a .env file in the root directory of this project.
```
# .env
NASA_key=<key value without surrounding quotation marks>
```
2. (Optional) Use the makefile's `make setup` command to start a virtual environment for this project that is already loaded with necessary packages. If not done as a separate step, `make all` will do it, too.  

## Run
Use the makefile to run the pipeline steps or do other tasks. 

*Pipeline steps:*
- `make all`             ***best*** Run the complete Machine Learning pipeline
- `make setup`           Create virtual environment and install dependencies
- `make raw`             Ingest raw data
- `make data`            Perform feature engineering
- `make model`           Train the model on processed features
- `make evaluate`        Output model evaluation metrics

*Other tasks:*
- `make test`            Run unit tests 
- `make predict`         Predict CME occurances on data given as a json string
- `make lint`            Format and lint code
- `make tidy`            Remove generated artifacts and caches
- `make help`            Display available commands

## Ad hoc Predictions

The makefile has two examples of predictions that may be uncommented and run with `make predict`. For ad hoc predictions, feel free to feed a new string of json data to the python file itself:
```
python src/model_predict.py '[{}, {}, {}, ...]'
``` 
Extra data that the model was not trained on may be obtained from the data/test_raw.csv file that is generated after
running `make test`, or from separate DONKI-API data pulls. 
