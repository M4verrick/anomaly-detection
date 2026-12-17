"""Models. Every model's predict_proba returns 6 columns: P(normal), P(type 1) ... P(type 5)."""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ALL, BASE
from .profiles import ALL as PROFILES
from .profiles import PROFILE


def smote(X, y, k=5, seed=0):
    """Oversample every class up to the size of the largest by interpolating between a sample
    and one of its k nearest same-class neighbours (Chawla et al., 2002). Training data only."""
    rng = np.random.default_rng(seed)
    X, y = np.asarray(X, float), np.asarray(y)
    classes, sizes = np.unique(y, return_counts=True)
    new_X, new_y = [X], [y]
    for cls, size in zip(classes, sizes):
        need = sizes.max() - size
        if need == 0 or size < 2:
            continue
        members = X[y == cls]
        nn = NearestNeighbors(n_neighbors=min(k, size - 1) + 1).fit(members)
        neighbours = nn.kneighbors(members, return_distance=False)[:, 1:]  # column 0 is the point itself
        base = rng.integers(0, size, need)
        other = neighbours[base, rng.integers(0, neighbours.shape[1], need)]
        gap = rng.random((need, 1))
        new_X.append(members[base] + gap * (members[other] - members[base]))
        new_y.append(np.full(need, cls))
    return np.vstack(new_X), np.concatenate(new_y)


class TwoStage:
    """Stage 1: normal vs anomaly. Stage 2: one-vs-rest over the 5 anomaly types, trained on anomalies only.
    Scores: P(normal) = 1 - p, P(type k) = p * P(type k | anomaly)."""

    def __init__(self, stage1, stage2, use_smote=False, seed=0):
        self.stage1, self.stage2, self.use_smote, self.seed = stage1, stage2, use_smote, seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        X1, y1 = (X, y != 0)
        if self.use_smote:
            X1, y1 = smote(X1, y1, seed=self.seed)
        self.stage1.fit(X1, y1)
        X2, y2 = X[y != 0], y[y != 0]
        if self.use_smote:
            X2, y2 = smote(X2, y2, seed=self.seed)
        self.stage2 = OneVsRestClassifier(self.stage2).fit(X2, y2)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        p = self.stage1.predict_proba(X)[:, 1]
        q = self.stage2.predict_proba(X)  # rows sum to 1 over types 1-5
        return np.column_stack([1 - p, p[:, None] * q])


def _team_rf(seed, pca=False, use_smote=False):
    # Hyperparameters are the best ones printed in the team's 2025 notebook (CS_421_Project_Model.ipynb).
    s1 = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_split=5, random_state=seed, n_jobs=-1)
    s2 = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed, n_jobs=-1)
    if pca:
        s1 = make_pipeline(StandardScaler(), PCA(0.95, random_state=seed), s1)
        s2 = make_pipeline(StandardScaler(), PCA(0.95, random_state=seed), s2)
    return TwoStage(s1, s2, use_smote=use_smote, seed=seed)


def _rf(seed):
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample",
                                  random_state=seed, n_jobs=-1)


def _hgb(seed):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                          l2_regularization=1.0, class_weight="balanced",
                                          early_stopping=False, random_state=seed)


def _logreg(seed):
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))


# name -> (builder taking a seed, feature columns, one-line description)
EXPERIMENTS = {
    "team_rf": (lambda s: _team_rf(s), BASE, "2025 team: two-stage random forest, 11 features"),
    "team_rf_smote": (lambda s: _team_rf(s, use_smote=True), BASE, "team model + SMOTE (ablation)"),
    "team_rf_pca": (lambda s: _team_rf(s, pca=True), BASE, "team model + scaling and PCA (ablation)"),
    "logreg": (_logreg, ALL, "baseline: logistic regression, 19 features"),
    "team_rf_19": (lambda s: _team_rf(s), ALL, "team model, 19 features"),
    "rf": (_rf, ALL, "one random forest over 6 classes, 19 features"),
    "hgb": (_hgb, ALL, "histogram gradient boosting over 6 classes, 19 features"),
    "two_stage_hgb": (lambda s: TwoStage(_hgb(s), _hgb(s)), ALL, "two-stage gradient boosting, 19 features"),
    "hgb_profile": (_hgb, ALL + PROFILE, "gradient boosting + taste features, no profile matching"),
    "rf_profile": (_rf, ALL + PROFILE, "random forest + taste features, no profile matching"),
    "hgb_full": (_hgb, ALL + PROFILES, "gradient boosting + taste and matching features"),
    "rf_full": (_rf, ALL + PROFILES, "random forest + taste and matching features"),
}


def make(name, seed=0, calibrate=False):
    """Return (unfitted model, feature columns). calibrate=True adds Platt scaling
    (to stage 1 of a two-stage model, whose output is the anomaly alert)."""
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown model {name!r}; choose from {', '.join(EXPERIMENTS)}")
    build, columns, _ = EXPERIMENTS[name]
    model = build(seed)
    if calibrate:  # Platt scaling fitted on internal 3-fold splits of the training data
        if isinstance(model, TwoStage):
            if model.use_smote:  # synthetic copies of a user would land on both sides of the internal split
                raise ValueError("SMOTE and --calibrate cannot be combined")
            model.stage1 = CalibratedClassifierCV(model.stage1, method="sigmoid", cv=3)
        else:
            model = CalibratedClassifierCV(model, method="sigmoid", cv=3)
    return model, columns
