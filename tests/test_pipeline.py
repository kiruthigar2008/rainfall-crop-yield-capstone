"""Automated pipeline tests (Task 1 checks + capstone checks).

Task 1 checks : required columns, missing values, invalid values, duplicates, input preservation.
Capstone checks: a KNOWN rainfall effect is recovered, no train/test leakage, determinism.
"""
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from src.make_synthetic import TRUE_RAIN_COEF, make_synthetic
from src.pipeline import REQUIRED, TEST_FROM_YEAR, clean


def small(n=2000, seed=1):
    return make_synthetic(n_rows=n, seed=seed)


def test_required_columns_are_checked():
    raw = small().drop(columns=["Annual_Rainfall"])
    with pytest.raises(ValueError):
        clean(raw)


def test_missing_values_are_dropped():
    raw = small()
    raw.loc[:9, "Yield"] = np.nan
    df, log = clean(raw)
    assert df[REQUIRED].notna().all().all()
    assert log["rows_final"] < len(raw)


def test_invalid_values_are_dropped():
    raw = small()
    raw.loc[0, "Area"] = -5
    raw.loc[1, "Yield"] = 0
    raw.loc[2, "Annual_Rainfall"] = -10
    df, _ = clean(raw)
    assert (df.Area > 0).all() and (df.Yield > 0).all() and (df.Annual_Rainfall > 0).all()


def test_duplicates_are_removed():
    raw = small()
    dup = pd.concat([raw, raw.iloc[:50]], ignore_index=True)
    a, _ = clean(raw)
    b, log = clean(dup)
    assert log["after_dedup"] == len(raw)
    assert len(a) == len(b)


def test_input_data_is_not_modified():
    raw = small()
    before = raw.copy(deep=True)
    clean(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_known_rainfall_effect_is_recovered():
    df, _ = clean(make_synthetic(n_rows=12000, seed=7))
    m = smf.ols("log_yield ~ rain_z + Crop_Year + C(Crop) + C(State) + C(Season)", df).fit()
    truth = TRUE_RAIN_COEF * df.Annual_Rainfall.std()      # effect of +1 SD of rainfall
    assert abs(m.params["rain_z"] - truth) < 0.15 * truth


def test_rainfall_is_standardised_and_clusters_supported():
    from src.pipeline import cluster_groups
    df, _ = clean(make_synthetic(n_rows=6000, seed=2))
    assert abs(df.rain_z.mean()) < 1e-9 and abs(df.rain_z.std() - 1) < 1e-9
    _, kind = cluster_groups(df)
    assert kind == "State-Year"


def test_temporal_split_has_no_leakage():
    df, _ = clean(small(3000, 3))
    train, test = df[df.Crop_Year < TEST_FROM_YEAR], df[df.Crop_Year >= TEST_FROM_YEAR]
    assert train.Crop_Year.max() < test.Crop_Year.min()
    assert len(train) > 0 and len(test) > 0


def test_generator_is_deterministic():
    pd.testing.assert_frame_equal(small(500, 5), small(500, 5))
