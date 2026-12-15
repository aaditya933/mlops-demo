"""Step 1b: data validation, run as ordinary tests.

If the data is broken, these fail and the pipeline stops before training,
just like a failing unit test stops a build.
"""
import pandas as pd
import pytest

EXPECTED_COLUMNS = ["distance_km", "is_raining", "orders_in_queue", "hour", "late"]


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_csv("data/train.csv")


def test_expected_columns(df):
    assert list(df.columns) == EXPECTED_COLUMNS


def test_no_missing_values(df):
    assert df.isna().sum().sum() == 0


def test_value_ranges(df):
    assert (df["distance_km"] >= 0).all()
    assert df["is_raining"].isin([0, 1]).all()
    assert df["hour"].between(0, 23).all()
    assert df["late"].isin([0, 1]).all()


def test_enough_rows(df):
    assert len(df) >= 1000
