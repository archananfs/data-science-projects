# Heart Disease Prediction

Train a model on **data/train.csv** and optionally generate predictions for **data/test.csv**. Both train and test files live in the `data` folder. The app shows statistics, visualizations, and interactive prediction.

## Setup

```bash
cd HeartDiseasePrediction
pip install -r requirements.txt
```

## Train the model

Uses **data/train.csv** (target: Heart Disease). Saves the model and figures under `figures/`. If **data/test.csv** exists, predictions are saved to **data/test_submission.csv** (same format as sample_submission.csv: 0 = no heart disease, 1 = heart disease).

```bash
python train_model.py
```

For a quicker run (e.g. 30k rows), use: `python train_model.py --sample 30000`

## Run the app

Start the Streamlit app (stats, visualizations, and prediction):

```bash
streamlit run app.py
```

- **Statistics**: Overview, target distribution, numeric stats, missing values.
- **Visualizations**: Target distribution, age by outcome, correlation heatmap, ROC curve, confusion matrix.
- **Predict**: Enter patient features and get a Heart Disease (Presence/Absence) prediction.

Ensure **data/train.csv** (and optionally **data/test.csv**) are in the data folder. Run `python train_model.py` at least once before using the Predict tab.
