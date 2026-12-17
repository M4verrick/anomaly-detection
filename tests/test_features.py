"""Feature maths checked against numbers worked out by hand."""

import math

import numpy as np
import pytest

from anomaly import features
from conftest import frame


def test_base_features_hand_worked():
    # One user: dislike, neutral, watched, like, like.
    f = features.base_features(frame([(7, 0, -10), (7, 1, 0), (7, 2, 1), (7, 3, 10), (7, 4, 10)])).loc[7]
    assert (f.count_dislike, f.count_neutral, f.count_watched, f.count_like, f.rating_count) == (1, 1, 1, 2, 5)
    assert f.mean_rating == pytest.approx(11 / 5)  # (-10 + 0 + 1 + 10 + 10) / 5
    # squared deviations from 2.2: 148.84 + 4.84 + 1.44 + 60.84 + 60.84 = 276.8, sample variance 276.8 / 4
    assert f.std_rating == pytest.approx(math.sqrt(69.2))
    assert f.prop_like == pytest.approx(0.4)
    assert f.prop_dislike + f.prop_neutral + f.prop_watched + f.prop_like == pytest.approx(1)


def test_single_rating_has_zero_std():
    assert features.base_features(frame([(1, 0, 10)])).loc[1, "std_rating"] == 0


def test_entropy_hand_worked():
    inter = frame([(7, 0, -10), (7, 1, 0), (7, 2, 1), (7, 3, 10), (7, 4, 10), (8, 0, 10)])
    f = features.FeatureBuilder().fit(inter).transform(inter)
    # probabilities 0.2, 0.2, 0.2, 0.4 -> -(3 * 0.2 * log2 0.2 + 0.4 * log2 0.4)
    assert f.loc[7, "rating_entropy"] == pytest.approx(-(3 * 0.2 * math.log2(0.2) + 0.4 * math.log2(0.4)))
    assert f.loc[8, "rating_entropy"] == 0  # one value only


def test_item_deviation_and_likelihood_hand_worked():
    # Item 0: user 1 likes it, user 2 dislikes it -> item mean 0. User 3 only 'watched' it.
    inter = frame([(1, 0, 10), (2, 0, -10), (3, 0, 1)])
    f = features.FeatureBuilder().fit(inter).transform(inter)
    assert f.loc[1, "mean_abs_dev"] == 10 and f.loc[1, "mean_signed_dev"] == 10
    assert f.loc[2, "mean_signed_dev"] == -10
    assert f.loc[3, "mean_abs_dev"] == 0  # no explicit rating, nothing to compare
    # Item 0 rating counts: one each of -10, 1, 10 and zero 0 -> add-one smoothing: (1 + 1) / (3 + 4)
    assert f.loc[1, "mean_loglik"] == pytest.approx(math.log(2 / 7))
    assert f.loc[1, "mean_log_pop"] == pytest.approx(math.log1p(3))


def test_unseen_item_uses_global_values():
    train = frame([(1, 0, 10), (2, 0, 10), (2, 1, -10)])
    f = features.FeatureBuilder().fit(train).transform(frame([(9, 5, 10)]))
    assert f.loc[9, "mean_log_pop"] == 0  # popularity 0 in training
    # Overall counts: two 10s, one -10 -> (2 + 1) / (3 + 4)
    assert f.loc[9, "mean_loglik"] == pytest.approx(math.log(3 / 7))
    assert f.loc[9, "fit_error_items"] == 1.0  # nothing known about the item -> worst fit
    assert f.loc[9, "mean_signed_dev"] == pytest.approx(10 - (10 + 10 - 10) / 3)


def test_features_ignore_row_order(dev):
    """Row order in the course files leaks the label (see docs); features must not depend on it."""
    inter, _ = dev
    builder = features.FeatureBuilder().fit(inter)
    shuffled = inter.sample(frac=1, random_state=1)
    a = builder.transform(inter)
    b = builder.transform(shuffled)
    assert np.allclose(a.to_numpy(), b.loc[a.index].to_numpy())


def test_no_missing_values(dev):
    inter, _ = dev
    f = features.FeatureBuilder().fit(inter).transform(inter)
    assert list(f.columns) == features.ALL and not f.isna().any().any()


def test_user_with_only_unseen_films_gets_the_worst_fit():
    builder = features.FeatureBuilder().fit(frame([(1, 0, 10), (1, 1, 0), (2, 0, -10), (2, 2, 10)]))
    out = builder.transform(frame([(9, 500, 10), (9, 501, 1)])).loc[9]
    assert out.fit_error_items == 1 and out.fit_error_ratings == 1
