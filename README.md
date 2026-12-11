# Freight Rate Prediction

Predicts the `posted_rate` for truckload freight loads.

## Approach

- **Target:** log rate per mile (`log(posted_rate / distance)`). Predictions are converted back to dollars by multiplying by distance.
- **Model:** LightGBM gradient boosting.
- **Features:** distance, great-circle distance from coordinates, pickup/delivery coordinates, equipment type, weight (absolute value, with a missing-value flag), and date parts (month, day of week, day of year).
- **Validation:** time-based holdout. Train on Jan–Aug 2025, validate on Sep–Oct 2025.
- **Final model:** refit on all labelled data (Jan–Oct 2025).

Holdout results (Sep–Oct 2025): MAE about $120 vs $229 for a distance × equipment-median baseline.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

Place the input files in `data/`:

- `data/train_test.csv`
- `data/validation.csv`
- `data/validation_predictions_template.csv`
- `data/december_chart_inputs.csv`

Then run:

```bash
cd src
python train.py
cd ..
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv
```

Outputs:

- `outputs/validation_predictions.csv`: `load_id,predicted_rate` for all 12,000 validation loads
- `outputs/december_chart_inputs.csv`: completed December predictions
- `scorer_results/candidate_december.png`: the December chart

## Data notes

- 292 training rows and 145 validation rows have negative `weight` values, which look like sign-entry errors. The code uses the absolute value. Missing weights are kept as NaN with a flag.
- `market_index` and `quote_signal` were tested and added almost no accuracy. They are excluded so that the same model can score the December file, which does not include them.
- Eight validation cities do not appear in training. Using coordinates instead of city names lets the model handle them.
