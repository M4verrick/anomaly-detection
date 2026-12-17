import numpy as np
import pandas as pd
import pytest

from anomaly import features, profiles

from conftest import frame


@pytest.fixture(scope="module")
def split(dev):
    """Synthetic users split in two, with their labels."""
    interactions, labels = dev
    users = labels.index.to_numpy()
    new = np.random.default_rng(0).choice(users, len(users) // 3, replace=False)
    is_new = interactions["user"].isin(new)
    return interactions[~is_new], interactions[is_new], labels


@pytest.fixture(scope="module")
def built(split):
    return profiles.build(split[0], split[1])


def test_match_features_hand_worked():
    # Users 1 and 2 rated the same three films and disagree on one; user 3 shares one film with them.
    rows = frame([(1, 0, 10), (1, 1, 10), (1, 2, -10), (2, 0, 10), (2, 1, 10), (2, 2, 10), (3, 2, 10), (3, 3, 0)])
    table = pd.DataFrame(0.0, index=[1, 2, 3], columns=profiles.PROFILE)
    table.loc[1, "pick_surprise"] = 2.0
    out = profiles.match_features(rows, table)
    assert out.loc[1, "match_overlap"] == 1 and out.loc[1, "match_agreement"] == pytest.approx(2 / 3)
    assert out.loc[1, "match_gap"] == pytest.approx(1 - 1 / 4)  # the second closest shares 1 of 4 films
    assert out.loc[1, "copy_overlap"] == 1 and out.loc[1, "copy_d_pick_surprise"] == 2
    assert out.loc[2, "copy_d_pick_surprise"] == -2
    assert out.loc[3, "match_size_diff"] == 1 and out.loc[3, "copy_overlap"] == 0  # nobody has the same size


def test_taste_model_never_uses_a_film_to_predict_itself():
    X = np.random.default_rng(0).integers(0, 2, (40, 12)).astype(float)
    assert np.allclose(np.diag(profiles._taste(X, 10)), 0)


def test_training_users_get_the_same_treatment_as_new_users(split, built):
    # If a training user's own ratings reached the models that score them, real users in the training set
    # would look systematically less surprising than real users who are new.
    labels = split[2]
    inside, outside = (t[labels.loc[t.index] == 0] for t in built)
    for name in profiles.PROFILE:
        gap = abs(inside[name].mean() - outside[name].mean()) / inside[name].std()
        assert gap < 0.35, name


def test_new_users_do_not_shape_the_taste_models(split, built):
    train, new, _ = split
    some = new["user"].unique()[:5]
    _, alone = profiles.profile_features(train, new[new["user"].isin(some)])
    pd.testing.assert_frame_equal(alone, built[1].loc[alone.index, profiles.PROFILE])


def test_frozen_training_features_do_not_depend_on_the_scored_batch(split, built):
    train, new, _ = split
    inside, outside = profiles.build(train, new, frozen=True)
    half, _ = profiles.build(train, new[new["user"].isin(new["user"].unique()[::2])], frozen=True)
    pd.testing.assert_frame_equal(inside, half)
    pd.testing.assert_frame_equal(outside, built[1])  # new users are matched the same way either way
    assert not inside[profiles.MATCH].equals(built[0][profiles.MATCH])


def test_profile_features_ignore_row_order_and_have_no_gaps(split, built):
    train, new, _ = split
    again = profiles.build(train.sample(frac=1, random_state=1), new.sample(frac=1, random_state=2))
    for a, b in zip(built, again):
        assert np.isfinite(a.to_numpy()).all()
        pd.testing.assert_frame_equal(a, b)


def test_build_split_reuses_features_only_for_identical_data(split, monkeypatch):
    calls = []
    monkeypatch.setattr(features, "_profile_cache", {})
    monkeypatch.setattr(profiles, "build", lambda t, n, frozen: calls.append(1) or (
        pd.DataFrame(0.0, index=np.unique(t.user), columns=profiles.ALL), pd.DataFrame(0.0, index=np.unique(n.user), columns=profiles.ALL)))
    train, new, _ = split
    columns = features.ALL + profiles.PROFILE
    tables = features.build_split(train, new, columns)
    features.build_split(train, new, columns)
    assert len(calls) == 1 and [list(t.columns) for t in tables] == [columns, columns]
    changed = new.copy()
    changed.iloc[0, 2] = 0 if changed.iloc[0, 2] != 0 else 10
    features.build_split(train, changed, columns)
    assert len(calls) == 2


def test_films_unseen_in_training_do_not_change_training_features(split, built):
    train, new, _ = split
    user = new["user"].iloc[0]
    extra = pd.DataFrame({"user": [user, user, 999_999], "item": [5000, 5001, 5002], "rating": [10, -10, 10]})
    inside, outside = profiles.build(train, pd.concat([new, extra], ignore_index=True), frozen=True)
    pd.testing.assert_frame_equal(inside[profiles.PROFILE], built[0][profiles.PROFILE])
    assert np.isfinite(outside.loc[999_999].to_numpy()).all()  # a user with nothing but unseen films
