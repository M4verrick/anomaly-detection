"""Metrics, cross-validation over users, threshold choice and the single test run."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import features, model
from .data import CLASSES


def course_score(per_class_auc):
    """The course's ranking metric: 0.5 * AUC(normal) + (0.5 / 5) * sum of AUC(type 1..5)."""
    return 0.5 * per_class_auc[0] + 0.1 * sum(per_class_auc[1:])


def decide(P, threshold):
    """Hard labels: a user is flagged when P(anomaly) = 1 - P(normal) >= threshold,
    and then gets the most likely anomaly type."""
    flagged = 1 - P[:, 0] >= threshold
    return np.where(flagged, P[:, 1:].argmax(axis=1) + 1, 0)


def review_list(P, threshold):
    """Users ordered from most to least suspicious, for a person to work through."""
    types = P.drop(columns=0)
    table = pd.DataFrame({"user": P.index, "anomaly_score": (1 - P[0].to_numpy()).round(4), "likely_type": types.idxmax(axis=1).to_numpy()})
    table["threshold"] = threshold
    table["review"] = table["anomaly_score"] >= threshold
    table = table.sort_values(["anomaly_score", "user"], ascending=[False, True], ignore_index=True)
    table.insert(0, "rank", table.index + 1)
    return table


def choose_threshold(y, P, rule="f1"):
    """Pick the alert threshold from VALIDATION predictions only.
    'team': the 2025 rule, the 0.05-step threshold with the highest anomaly precision (first one on ties).
    'f1': the threshold with the best anomaly-vs-normal F1."""
    is_anomaly, score = np.asarray(y) != 0, 1 - P[:, 0]
    if rule == "team":
        grid = np.linspace(0, 1, 21)
        precision = [precision_score(is_anomaly, score >= t, zero_division=0) for t in grid]
        return float(grid[int(np.argmax(precision))])
    if rule == "f1":
        grid = np.unique(score)
        f1 = [f1_score(is_anomaly, score >= t, zero_division=0) for t in grid]
        return float(grid[int(np.argmax(f1))])
    raise ValueError(f"Unknown threshold rule {rule!r}")


def metrics(y, P, threshold=None):
    """Ranking metrics (no threshold needed) plus hard-label metrics.
    Hard labels use `threshold` when given, otherwise the most probable class."""
    y = np.asarray(y)
    onehot = np.equal.outer(y, CLASSES)
    auc = [roc_auc_score(onehot[:, k], P[:, k]) for k in range(len(CLASSES))]
    ap = [average_precision_score(onehot[:, k], P[:, k]) for k in range(len(CLASSES))]
    pred = P.argmax(axis=1) if threshold is None else decide(P, threshold)
    normal = y == 0
    return {
        "course_score": course_score(auc),
        "macro_auc": float(np.mean(auc)),
        "anomaly_auc": roc_auc_score(~normal, 1 - P[:, 0]),
        "anomaly_brier": brier_score_loss(~normal, np.clip(1 - P[:, 0], 0, 1)),
        **{f"auc_{k}": a for k, a in zip(CLASSES, auc)},
        **{f"ap_{k}": a for k, a in zip(CLASSES, ap)},
        "macro_f1": f1_score(y, pred, labels=list(CLASSES), average="macro", zero_division=0),
        "anomaly_recall": float(np.mean(pred[~normal] != 0)),
        "false_alerts_per_1000_normal": 1000 * float(np.mean(pred[normal] != 0)),
    }


def fit_predict(name, train_inter, train_labels, eval_inter, seed=0, calibrate=False, frozen=False):
    """Fit item statistics and the model on training users; return P for every user in eval_inter."""
    clf, columns = model.make(name, seed=seed, calibrate=calibrate)
    X_train, X_eval = features.build_split(train_inter, eval_inter, columns, frozen)
    clf.fit(X_train.to_numpy(), train_labels.reindex(X_train.index).to_numpy())
    return pd.DataFrame(clf.predict_proba(X_eval.to_numpy()), index=X_eval.index, columns=list(CLASSES))


def cross_validate(interactions, labels, name, folds=5, repeats=3, seed=0, calibrate=False, frozen=False):
    """Repeated stratified k-fold over USERS: a user's rows are all in train or all in validation,
    and item statistics are refitted on the training users of each fold.
    Returns (one out-of-fold probability frame per repeat, a metrics frame with one row per repeat)."""
    users = labels.index.to_numpy()
    oof_runs, rows = [], []
    for r in range(repeats):
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
        parts = []
        for train_idx, val_idx in splitter.split(users, labels.to_numpy()):
            train_users = users[train_idx]
            in_train = interactions["user"].isin(train_users)
            parts.append(fit_predict(name, interactions[in_train], labels.loc[train_users],
                                     interactions[~in_train], seed=seed + r, calibrate=calibrate, frozen=frozen))
        oof = pd.concat(parts).sort_index()
        oof_runs.append(oof)
        rows.append(metrics(labels.loc[oof.index], oof.to_numpy()))
    return oof_runs, pd.DataFrame(rows)


def test_once(dev, test, name, rule="f1", seeds=(0, 1, 2), calibrate=False, folds=5, frozen=False):
    """Fit on all development users and score the held-out batch, once per seed.
    The alert threshold comes from the development out-of-fold predictions, never from the test batch.
    Returns (a metrics frame with one row per seed, the probability frame of each seed)."""
    (dev_inter, dev_labels), (test_inter, test_labels) = dev, test
    if dev_labels.index.intersection(test_labels.index).size:
        raise ValueError("The test batch shares users with the development batches, so its score would be meaningless")
    for which, labels in (("development", dev_labels), ("test", test_labels)):
        missing = sorted(set(CLASSES) - set(labels))
        if missing:
            raise ValueError(f"The {which} batches have no users of class {missing}, so the score cannot be computed")
    rows, frames = [], []
    for seed in seeds:
        oof, _ = cross_validate(dev_inter, dev_labels, name, folds=folds, repeats=1, seed=seed, calibrate=calibrate,
                                frozen=frozen)
        threshold = choose_threshold(dev_labels.loc[oof[0].index], oof[0].to_numpy(), rule)
        P = fit_predict(name, dev_inter, dev_labels, test_inter, seed=seed, calibrate=calibrate, frozen=frozen)
        rows.append({"seed": seed, "threshold": threshold,
                     **metrics(test_labels.loc[P.index], P.to_numpy(), threshold)})
        frames.append(P)
    return pd.DataFrame(rows), frames


def bootstrap_interval(y, runs, n=1000, seed=0):
    """95% interval of the course score, averaged over `runs` (one probability array per seed), when users are
    resampled with replacement: how far the score could move with a different draw of users of the same kind."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        onehot = np.equal.outer(y[idx], CLASSES)
        if onehot.all(axis=0).any() or not onehot.any(axis=0).all():
            continue  # a class went missing (or was everything) in this resample
        scores.append(np.mean([course_score([roc_auc_score(onehot[:, k], P[idx, k]) for k in range(len(CLASSES))])
                               for P in runs]))
    return tuple(np.percentile(scores, [2.5, 97.5]))


def summarise(frame):
    """Mean and standard deviation of each metric column across runs (the sd of a single run is NaN)."""
    return frame.drop(columns=["seed"], errors="ignore").agg(["mean", "std"]).T


def permutation_importance(clf, X, y, n_repeats=5, seed=0):
    """Drop in the course score when one feature's column is shuffled (bigger drop = more relied on)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    onehot = np.equal.outer(y, CLASSES)

    def score(M):
        P = clf.predict_proba(M)
        return course_score([roc_auc_score(onehot[:, k], P[:, k]) for k in range(len(CLASSES))])

    X = np.asarray(X, float)
    base = score(X)
    drops = []
    for j in range(X.shape[1]):
        losses = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            losses.append(base - score(shuffled))
        drops.append((np.mean(losses), np.std(losses)))
    return np.array(drops)


def leaky_holdout(base_table, labels, seed=42):
    """Re-run the 2025 notebook's evaluation steps (without its hyperparameter search) to show the leak:
    stage 1 and stage 2 are trained on their own random splits, then the 'hold-out' is a THIRD
    random split of all users. Its normal users happen to match stage 1's validation split, but most of
    its anomalous users were training examples for stage 1 or stage 2.
    Returns (for each hold-out anomaly, was it a training example?, macro one-vs-rest AUC on that hold-out)."""
    X, y = base_table[features.BASE], labels.loc[base_table.index]
    clf, _ = model.make("team_rf", seed=seed)
    X1_train, _, y1_train, _ = train_test_split(X, y != 0, test_size=0.2, stratify=y != 0, random_state=seed)
    clf.stage1.fit(X1_train.to_numpy(), y1_train.to_numpy())
    anomalies = y[y != 0]
    X2_train, _, y2_train, _ = train_test_split(X.loc[anomalies.index], anomalies, test_size=0.2,
                                                stratify=anomalies, random_state=seed)
    clf.stage2 = model.OneVsRestClassifier(clf.stage2).fit(X2_train.to_numpy(), y2_train.to_numpy())
    _, X_hold, _, y_hold = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    hold_anomalies = X_hold.index[y_hold.to_numpy() != 0]
    seen = hold_anomalies.isin(X1_train.index) | hold_anomalies.isin(X2_train.index)
    auc = roc_auc_score(y_hold, clf.predict_proba(X_hold.to_numpy()), multi_class="ovr")
    return seen, auc
