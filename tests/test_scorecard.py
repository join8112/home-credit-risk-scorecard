"""The published points table and the scoring code must agree (synthetic data)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("optbinning")
pytest.importorskip("statsmodels")
import statsmodels.api as sm  # noqa: E402

from hcrisk import scorecard as sc  # noqa: E402
from hcrisk.eda import make_bins  # noqa: E402

FEATS = ["num", "cat"]


@pytest.fixture(scope="module")
def card():
    rng = np.random.default_rng(0)
    n = 20_000
    num = rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], size=n).astype(object)
    risk = -2 - num + np.select([cat == "a", cat == "b"], [0.8, 0.0], -0.8)
    no_num, no_cat = rng.random(n) < 0.2, rng.random(n) < 0.2
    risk = np.where(no_num, -3.5, risk) + np.where(no_cat, 1.5, 0)   # missing is informative
    y = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
    X = pd.DataFrame({"num": np.where(no_num, np.nan, num), "cat": np.where(no_cat, None, cat)})
    bp = sc.fit_binning(X, y, FEATS)
    model = sm.Logit(y, sm.add_constant(sc.to_woe(bp, X, FEATS))).fit(disp=0)
    return X, sc.build_scorecard(bp, model, FEATS), sc.score_frame(bp, model, FEATS, X)


@pytest.mark.parametrize("feature", FEATS)
def test_missing_values_score_the_published_missing_points(card, feature):
    X, table, points = card
    published = table[(table.feature == feature) & (table.bin == "Missing")].points.item()
    assert set(points.loc[X[feature].isna(), feature]) == {published}
    # the missing bin carries information here, so it must not sit at WOE 0
    assert abs(table[(table.feature == feature) & (table.bin == "Missing")].woe.item()) > 0.3


@pytest.mark.parametrize("feature", FEATS)
def test_scored_points_match_the_table_bin_by_bin(card, feature):
    _, table, points = card
    want = table[table.feature == feature].groupby("points")["count"].sum()
    got = points[feature].astype(int).value_counts()
    assert got.sort_index().to_dict() == want.sort_index().to_dict()


def test_make_bins_splits_a_variable_that_is_almost_always_zero():
    s = pd.Series([0.0] * 195 + list(range(1, 16)) + [np.nan] * 5)
    counts = make_bins(s).value_counts()
    assert counts.to_dict() == {"= 0": 195, "other than 0": 15, "Missing": 5}
