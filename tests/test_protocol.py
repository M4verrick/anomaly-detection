"""Leakage and reproducibility checks."""

import numpy as np
import pandas as pd
import pytest

from anomaly import data, evaluate, features


def test_cv_folds_never_share_users(dev, monkeypatch):
    inter, labels = dev
    seen = []
    real = evaluate.fit_predict

    def spy(name, train_inter, train_labels, eval_inter, **kw):
        train_users, eval_users = set(train_inter.user), set(eval_inter.user)
        assert not train_users & eval_users
        assert set(train_labels.index) == train_users  # labels only for training users
        seen.append(eval_users)
        return real(name, train_inter, train_labels, eval_inter, **kw)

    monkeypatch.setattr(evaluate, "fit_predict", spy)
    evaluate.cross_validate(inter, labels, "logreg", folds=5, repeats=1)
    assert set().union(*seen) == set(labels.index) and sum(map(len, seen)) == len(labels)


def test_item_statistics_come_from_training_users_only(dev):
    inter, labels = dev
    train = inter[inter.user.isin(labels.index[:300])]
    other = inter[~inter.user.isin(labels.index[:300])]
    a = features.FeatureBuilder().fit(train).transform(other)
    flipped = other.assign(rating=other.rating.map({-10: 10, 10: -10, 0: 0, 1: 1}))
    b = features.FeatureBuilder().fit(train).transform(train)
    c = features.FeatureBuilder().fit(train).transform(pd.concat([train, flipped]))
    assert np.allclose(b.to_numpy(), c.loc[b.index].to_numpy())  # other users' rows change nothing for train users
    assert not a.empty


def test_threshold_never_sees_test_labels(synth_dir):
    dev = data.load_batches(synth_dir, data.DEV_BATCHES)
    test_inter, test_labels = data.load_batches(synth_dir, [data.TEST_BATCH])
    shuffled = pd.Series(np.random.default_rng(0).permutation(test_labels.to_numpy()), index=test_labels.index)
    a, _ = evaluate.test_once(dev, (test_inter, test_labels), "logreg", seeds=(0,))
    b, _ = evaluate.test_once(dev, (test_inter, shuffled), "logreg", seeds=(0,))
    assert a.threshold.iloc[0] == b.threshold.iloc[0]
    assert a.course_score.iloc[0] != b.course_score.iloc[0]


def test_same_seed_same_result_different_seed_different_split(dev):
    inter, labels = dev
    first, _ = evaluate.cross_validate(inter, labels, "team_rf", folds=3, repeats=1, seed=5)
    again, _ = evaluate.cross_validate(inter, labels, "team_rf", folds=3, repeats=1, seed=5)
    other, _ = evaluate.cross_validate(inter, labels, "team_rf", folds=3, repeats=1, seed=6)
    pd.testing.assert_frame_equal(first[0], again[0])
    assert not np.allclose(first[0].to_numpy(), other[0].to_numpy())


def test_leaky_holdout_reuses_training_users(dev):
    inter, labels = dev
    seen, _ = evaluate.leaky_holdout(features.base_features(inter), labels)
    assert len(seen) == 0.2 * (labels != 0).sum() and seen.mean() > 0.5  # most 'hold-out' anomalies were training examples


def test_test_batch_must_not_share_users_with_development(dev):
    inter, labels = dev
    first = labels.index[:300]
    with pytest.raises(ValueError, match="shares users"):
        evaluate.test_once(dev, (inter[inter.user.isin(first)], labels.loc[first]), "logreg", seeds=(0,))


def test_a_batch_without_every_class_is_refused(synth_dir, dev):
    inter, labels = data.load_batches(synth_dir, [data.TEST_BATCH])
    labels = labels[labels != 4]
    with pytest.raises(ValueError, match=r"test batches have no users of class \[4\]"):
        evaluate.test_once(dev, (inter[inter.user.isin(labels.index)], labels), "logreg", seeds=(0,))
