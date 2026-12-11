"""Train the freight-rate model and write the final prediction files.

Target: log(posted_rate / distance), i.e. log rate per mile. Predictions are
converted back to dollars by multiplying by distance.

Validation: time-based holdout (train Jan-Aug, validate Sep-Oct) to choose the
model. The final model is then refit on all labelled data (Jan-Oct).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from features import load_clean, add_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, reg_lambda=1.0,
              min_child_samples=80, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, random_state=0, verbose=-1)


def fit_model(train_df):
    X = add_features(train_df, use_market=False)
    y = np.log(train_df.posted_rate / train_df.distance)
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(X, y)
    return model


def predict_rate(model, df):
    X = add_features(df, use_market=False)
    return np.exp(model.predict(X)) * df["distance"].values


def main():
    OUT.mkdir(exist_ok=True)
    train = load_clean(DATA / "train_test.csv")

    # 1) Time-based holdout to report performance
    fit_part = train[train.date < "2025-09-01"]
    hold = train[train.date >= "2025-09-01"]
    hold_model = fit_model(fit_part)
    p = predict_rate(hold_model, hold)
    mae = np.mean(np.abs(p - hold.posted_rate))
    mape = np.mean(np.abs(p - hold.posted_rate) / hold.posted_rate) * 100
    print(f"Holdout (Sep-Oct) MAE ${mae:.2f}  MAPE {mape:.2f}%")

    # 2) Final model on all labelled data
    model = fit_model(train)

    # 3) Validation predictions, in template order
    val = load_clean(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    preds = pd.DataFrame({"load_id": val["load_id"], "predicted_rate": np.round(predict_rate(model, val), 2)})
    final = template[["load_id"]].merge(preds, on="load_id", how="left")
    assert final.predicted_rate.notna().all(), "missing predictions"
    final.to_csv(OUT / "validation_predictions.csv", index=False)
    print(f"Wrote {len(final):,} validation predictions")

    # 4) December chart inputs (fixed route, only the date varies)
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")
    dec_feat = dec.copy()
    # Coordinates for the fixed route come from the labelled data for the same cities
    coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
        train[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
    ]).drop_duplicates("city").set_index("city")
    dec_feat["pickup_lat"] = dec_feat.pickup.map(coords.lat)
    dec_feat["pickup_lon"] = dec_feat.pickup.map(coords.lon)
    dec_feat["delivery_lat"] = dec_feat.delivery.map(coords.lat)
    dec_feat["delivery_lon"] = dec_feat.delivery.map(coords.lon)
    dec_feat = load_clean_from_frame(dec_feat)
    dec["predicted_rate"] = np.round(predict_rate(model, dec_feat), 2)
    dec.to_csv(OUT / "december_chart_inputs.csv", index=False)
    print(f"Wrote {len(dec)} December predictions")


def load_clean_from_frame(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].abs()
    return df


if __name__ == "__main__":
    main()
