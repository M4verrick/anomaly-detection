import numpy as np
import pytest

from anomaly import evaluate, model


def test_course_score_formula():
    assert evaluate.course_score([0.8, 1, 1, 1, 1, 0.5]) == pytest.approx(0.4 + 0.1 * 4.5)


def test_decide_flags_then_picks_type():
    P = np.array([[0.9, 0.02, 0.02, 0.02, 0.02, 0.02],
                  [0.3, 0.1, 0.4, 0.1, 0.05, 0.05]])
    assert list(evaluate.decide(P, 0.5)) == [0, 2]
    assert list(evaluate.decide(P, 0.8)) == [0, 0]


def test_team_threshold_rule_maximises_precision():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    P = np.column_stack([1 - score, score[:, None] * np.full((5, 5), 0.2)])
    t = evaluate.choose_threshold(y, P, "team")
    assert 0.6 < t <= 0.7  # first grid step where only true anomalies are flagged
    assert evaluate.choose_threshold(y, P, "f1") == pytest.approx(0.7)


def test_smote_balances_and_interpolates():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (50, 2)), rng.normal(5, 0.1, (5, 2))])
    y = np.array([0] * 50 + [1] * 5)
    X2, y2 = model.smote(X, y, k=3, seed=0)
    assert (y2 == 1).sum() == 50
    new = X2[len(X):]
    assert (new.min(0) >= X[y == 1].min(0) - 1e-9).all() and (new.max(0) <= X[y == 1].max(0) + 1e-9).all()


@pytest.mark.parametrize("name", list(model.EXPERIMENTS))
def test_every_model_returns_six_probabilities(name, dev):
    inter, labels = dev
    new = inter[inter.user.isin(labels.index[:30])]
    P = evaluate.fit_predict(name, inter, labels, new.assign(user=new.user + 1_000_000))  # ids never repeat
    assert P.shape == (30, 6) and np.allclose(P.sum(axis=1), 1) and (P.to_numpy() >= 0).all()


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown model"):
        model.make("nope")


def test_bootstrap_interval_brackets_the_score():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2, 3, 4, 5], [100, 10, 10, 10, 10, 10])
    P = rng.dirichlet(np.ones(6), len(y))
    P[np.arange(len(y)), y] += 0.5
    P /= P.sum(axis=1, keepdims=True)
    low, high = evaluate.bootstrap_interval(y, [P], n=200)
    onehot = np.equal.outer(y, range(6))
    from sklearn.metrics import roc_auc_score
    score = evaluate.course_score([roc_auc_score(onehot[:, k], P[:, k]) for k in range(6)])
    assert low < score < high


def test_smote_with_calibration_is_refused():
    with pytest.raises(ValueError, match="SMOTE"):
        model.make("team_rf_smote", calibrate=True)
