"""Step 0: create the demo data.

Story: a food-delivery app wants to predict whether an order will arrive LATE.

- data/train.csv   = "summer" data, used to train the model (little rain)
- data/current.csv = "monsoon" data, what production sees now (lots of rain,
                     longer trips). The drift check compares the two.
"""
import os

import numpy as np
import pandas as pd


def make_orders(n: int, rain_share: float, avg_distance_km: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    distance_km = rng.gamma(shape=2.0, scale=avg_distance_km / 2, size=n).round(2)
    is_raining = (rng.random(n) < rain_share).astype(int)
    orders_in_queue = rng.poisson(5, n)
    hour = rng.integers(10, 23, n)
    is_peak = (((hour >= 12) & (hour <= 14)) | ((hour >= 19) & (hour <= 21))).astype(int)

    # The "true" delivery time (the model never sees this formula, it must learn it)
    minutes = 10 + 3.0 * distance_km + 8 * is_raining + 1.5 * orders_in_queue + 6 * is_peak
    minutes = minutes + rng.normal(0, 3, n)

    return pd.DataFrame({
        "distance_km": distance_km,
        "is_raining": is_raining,
        "orders_in_queue": orders_in_queue,
        "hour": hour,
        "late": (minutes > 35).astype(int),  # label: 1 = late, 0 = on time
    })


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    make_orders(5000, rain_share=0.05, avg_distance_km=4.0, seed=42).to_csv("data/train.csv", index=False)
    make_orders(2000, rain_share=0.60, avg_distance_km=5.5, seed=7).to_csv("data/current.csv", index=False)
    print("Created data/train.csv (summer, 5000 rows) and data/current.csv (monsoon, 2000 rows)")
