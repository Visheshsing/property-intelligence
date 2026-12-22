# Property Intelligence

_By Vishesh Singh._

Estimate what a flat or independent house should cost, then see real listings that fit your budget.
Built on 99acres listings (flats + independent houses). The data currently supplied is for Gurgaon (~3,650 usable rows after cleaning); the code is city-neutral: add another city's files to `data/external/`, list them under `data.sources` in `params.yaml`, and rerun the pipeline.

## What's in the app (`streamlit run streamlit_app/Home.py`)
- **Prediction** – enter sector, property type, BHK, area and budget: get an estimated price with a likely range, how your budget compares, and real listings to consider.
- **Recommendation** – browse listings filtered/ranked by budget, BHK, sector and area.
- **Analytics** – price per sq ft by sector, price by BHK and age, best-value sectors for a 3 BHK, flats vs houses.

The budget never feeds the price model; it only filters and ranks listings.

## Data
Put the 99acres CSVs in `data/external/` and list them in `params.yaml` under `data.sources` (currently `flats - flats.csv` and
`independent-house - independent-house.csv`; land and project files are not used). Override the folder with `HOUSE_DATA_DIR`. The city is read from each listing's address.

## Run the pipeline
```bash
pip install -r requirements.txt
python src/data/dataingetion.py      # merge raw files        -> data/raw
python src/data/datacleaning.py      # parse + split 80/20    -> data/cleaned, data/interim
python src/features/featureeng.py    # model columns only     -> data/processed
python src/models/train.py           # fit models in params.yaml -> models/
python src/models/evaluation.py      # metrics.json, models/best_model.joblib
streamlit run streamlit_app/Home.py
pytest                               # unit tests
```
Or run all stages with `dvc repro`.

## Honest accuracy
Test-set results are in `metrics.json` (best model chosen by cross-validation on the training split, not the test set).
`price_per_sqft` and the price itself are never model inputs; the saved model is one scikit-learn pipeline
(imputation + encoding + regressor), so training and the app transform data identically.
Typical error is roughly ±₹0.5 Cr; listing prices are asking prices, not sale prices.

## Optional experiment tracking
Set `DAGSHUB_REPO_OWNER` and `DAGSHUB_REPO_NAME` (see `.env.example`) to log runs to your own DagsHub/MLflow.

## Layout
`src/data` cleaning · `src/features/schema.py` feature list · `src/models` train/evaluate · `src/recommend.py` ·
`src/predict.py` app helpers · `streamlit_app/` pages · `tests/` · `helpercode/` legacy exploration helpers (not used by the pipeline).
