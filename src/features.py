import numpy as np
import pandas as pd

EQUIP = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
R_MILES = 3958.8


def load_clean(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    # Negative weights look like sign-entry errors; magnitudes sit in the valid 5k-47.5k range.
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].abs()
    df["market_missing"] = df["market_index"].isna().astype(int)
    return df


def add_features(df, use_market=True):
    out = pd.DataFrame(index=df.index)
    out["distance"] = df["distance"]
    la1, lo1 = np.radians(df.pickup_lat), np.radians(df.pickup_lon)
    la2, lo2 = np.radians(df.delivery_lat), np.radians(df.delivery_lon)
    hav = 2 * R_MILES * np.arcsin(np.sqrt(
        np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
    out["haversine"] = hav
    out["pickup_lat"], out["pickup_lon"] = df.pickup_lat, df.pickup_lon
    out["delivery_lat"], out["delivery_lon"] = df.delivery_lat, df.delivery_lon
    out["equipment"] = df["equipment"].map(EQUIP)
    out["weight"] = df["weight"]
    out["weight_missing"] = df["weight_missing"]
    out["month"] = df.date.dt.month
    out["dayofweek"] = df.date.dt.dayofweek
    out["dayofyear"] = df.date.dt.dayofyear
    if use_market:
        out["market_index"] = df["market_index"]
        out["quote_signal"] = df["quote_signal"]
        out["market_missing"] = df["market_missing"]
    return out
