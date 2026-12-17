"""Taste and matching features: does a profile hang together, and is it an edited copy of another one?

Two ideas, both from looking at the training batches:
1. Fake users contain a few films a real person with that taste would not pick. A model of "which films
   go together" gives every (user, film) pair a probability, and the features measure how surprising the
   user's own picks are under it.
2. Some fake users are copies of another profile with a few films or ratings changed. The features find
   each user's closest match and compare the two.

Leakage rules: a user is always scored by taste models fitted on OTHER users (cross-fitting inside the
training set, the whole training set for new users), and labels are never used here. Only the closest-match
search looks at the unlabelled rows of the batch being scored, as a service checking a whole batch would.
By default that search covers training users too, so the fitted model depends (without labels) on the batch it
will score. `frozen=True` removes that: training users are matched among themselves only.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import RATINGS

FILMS = [
    "pick_surprise",     # how surprising the chosen films are for this user's taste (z-score)
    "random_taste_llr",  # evidence that 10% of the films were picked at random, against taste
    "random_pop_llr",    # same, against plain popularity
    "obscure_share",     # share of films outside the 700 most rated
    "obscure_excess",    # more obscure films than this user's taste explains (z-score)
]
RATED = [
    "rating_surprise",   # how surprising the ratings are, given the film and the user's other ratings
    "disliked_expected_like", "liked_expected_dislike",
]
MATCH = [
    "match_overlap",     # film overlap (Jaccard) with the closest other profile
    "match_gap",         # how far ahead the closest match is of the second closest
    "match_agreement",   # share of common films rated the same as the closest match
    "match_size_diff",   # difference in number of films
    "copy_overlap",      # overlap with the closest profile of exactly the same size
    "copy_d_pick_surprise", "copy_d_random_taste_llr", "copy_d_random_pop_llr", "copy_d_obscure_share",
    "copy_d_rating_surprise",  # this user minus that same-size match (0 when the overlap is small)
]
PROFILE = FILMS + RATED
ALL = PROFILE + MATCH

POPULAR = 700        # films ranked below this count as obscure
COPY_MIN = 0.35      # overlap from which a same-size match is worth comparing
CELLS = 700_000      # (user, film) pairs sampled per fit of the pick model
TINY = 1e-4


def _matrix(interactions, n_items):
    """(user ids, users x films matrix of rating codes 0-3, -1 where the user did not rate the film).
    Films numbered n_items and up are left out."""
    users = np.unique(interactions["user"])
    interactions = interactions[interactions["item"] < n_items]
    V = np.full((len(users), n_items), -1, dtype=np.int8)
    V[np.searchsorted(users, interactions["user"]), interactions["item"]] = np.searchsorted(RATINGS, interactions["rating"])
    return users, V


def _taste(X, ridge):
    """Film-to-film weights that predict each column from the OTHER columns (ridge regression in closed
    form, zero diagonal; "EASE", Steck 2019). X @ weights never uses a film to predict itself."""
    G = X.T @ X
    G[np.diag_indices(len(G))] += ridge
    P = np.linalg.inv(G)
    B = -P / np.diag(P)
    B[np.diag_indices(len(B))] = 0
    return B


def _cross_fit(X, new, ridge, fold):
    """Predictions for X from weights fitted without the user's own fold, and for `new` from all of X."""
    out = np.empty_like(X)
    for k in np.unique(fold):
        out[fold == k] = X[fold == k] @ _taste(X[fold != k], ridge)
    return out, new @ _taste(X, ridge)


def _outside(M, fold):
    """Column totals for each row, counted on the OTHER folds and scaled up to the full size."""
    out = np.empty(M.shape)
    for k in np.unique(fold):
        out[fold == k] = M[fold != k].mean(axis=0) * len(M)
    return out


def _cross_predict(Z, target, fold, new, cap=None):
    """Gradient boosting probabilities: out-of-fold for Z, and one array per fold model for `new`.
    The caller averages the new users' FEATURES, not the probabilities: averaged probabilities are smoother
    than the single-model ones training users get, which would make new users look less surprising."""
    inside, outside = None, []
    for k in np.unique(fold):
        rows = np.flatnonzero(fold != k)
        if cap and len(rows) > cap:
            rows = np.random.default_rng(int(k)).choice(rows, cap, replace=False)
        clf = HistGradientBoostingClassifier(max_iter=150, early_stopping=False, random_state=0).fit(Z[rows], target[rows])
        if inside is None:
            inside = np.zeros((len(Z), len(clf.classes_)))
        inside[fold == k] = clf.predict_proba(Z[fold == k])
        outside.append(clf.predict_proba(new))
    return inside, outside


def _average(tables):
    return {name: np.mean([t[name] for t in tables], axis=0) for name in tables[0]}


def _pick_inputs(X, scores, pop):
    size = np.maximum(X.sum(axis=1, keepdims=True), 1)
    columns = [*scores, np.log1p(pop), np.broadcast_to(np.log(size), X.shape)]
    return np.stack([np.asarray(c, dtype=np.float32).ravel() for c in columns], axis=1)


def _film_features(X, p, pop, obscure):
    """pop: users x films, how many training users outside the user's fold rated the film (scaled up)."""
    n_items = X.shape[1]
    size = np.maximum(X.sum(axis=1), 1)  # 0 for a new user whose films are all unknown
    p = np.clip(p, TINY, 1 - TINY)
    surprise = -np.log(p)
    centre = (p * surprise).sum(axis=1, keepdims=True) / p.sum(axis=1, keepdims=True)
    spread = (p * (1 - p) * (surprise - centre) ** 2).sum(axis=1)
    out = {"pick_surprise": ((X - p) * (surprise - centre)).sum(axis=1) / np.sqrt(spread + 1e-9)}
    popular = np.clip(size[:, None] * pop / pop.sum(axis=1, keepdims=True), TINY, 1)
    for name, weight in (("random_taste_llr", p), ("random_pop_llr", popular)):
        w = weight / weight.sum(axis=1, keepdims=True)
        out[name] = (X * np.log((0.9 * w + 0.1 / n_items) / w)).sum(axis=1) / np.sqrt(size)
    expected = p[:, obscure].sum(axis=1)
    out["obscure_share"] = (X[:, obscure].sum(axis=1) + 1) / (size + 10)
    out["obscure_excess"] = (X[:, obscure].sum(axis=1) - expected) / np.sqrt(expected + 0.5)
    return out


def _rating_inputs(V, film_probs, taste):
    """One row per rating: the user's other ratings, the taste prediction and the film's rating distribution."""
    X = V >= 0
    size = X.sum(axis=1, keepdims=True)
    cells = np.nonzero(X)
    columns = []
    for level in range(len(RATINGS)):
        D = np.where(X, (V == level) - film_probs[:, :, level], 0.0)
        others = (D.sum(axis=1, keepdims=True) - D) / (size + 4)
        columns += [others[cells], taste[level][cells]]
    columns += [film_probs[(*cells, level)] for level in range(len(RATINGS))]
    return cells, np.column_stack(columns).astype(np.float32)


def _rating_features(cells, codes, P, n_users):
    total = lambda values: np.bincount(cells[0], values, n_users)
    logs = np.log(P + 1e-9)
    actual = logs[np.arange(len(codes)), codes]
    expected = (P * logs).sum(axis=1)
    variance = (P * logs**2).sum(axis=1) - expected**2
    disliked, liked = codes == 0, codes == len(RATINGS) - 1
    return {
        "rating_surprise": -total(actual - expected) / np.sqrt(total(variance) + 1e-9),
        "disliked_expected_like": total(disliked * P[:, -1]) / (total(disliked) + 3),
        "liked_expected_dislike": total(liked * P[:, 0]) / (total(liked) + 3),
    }


def profile_features(train, new, seed=0):
    """Film and rating features for training users (cross-fitted) and for new users (never fitted on)."""
    n_items = int(train["item"].max()) + 1  # films nobody in training rated say nothing about taste
    (users, V), (new_users, W) = _matrix(train, n_items), _matrix(new, n_items)
    X, Y = (V >= 0).astype(float), (W >= 0).astype(float)
    rng = np.random.default_rng(seed)
    fold10, fold3 = rng.permutation(len(users)) % 10, rng.permutation(len(users)) % 3

    # 1. Which films: probability that a user with this taste rated each film.
    scores, new_scores = zip(*[_cross_fit(X, Y, ridge, fold10) for ridge in (100, 700)])
    count = X.sum(axis=0)
    pop, new_pop = _outside(X, fold10), np.broadcast_to(count, Y.shape)
    p, q = _cross_predict(_pick_inputs(X, scores, pop), X.ravel(), np.repeat(fold3, n_items),
                          _pick_inputs(Y, new_scores, new_pop), cap=CELLS)
    obscure = np.argsort(np.argsort(-count, kind="stable")) >= POPULAR
    out = _film_features(X, p[:, 1].reshape(X.shape), pop, obscure)
    new_out = _average([_film_features(Y, one[:, 1].reshape(Y.shape), new_pop, obscure) for one in q])

    # 2. How they were rated: probability of each rating value, given the film and the user's other ratings.
    levels = range(len(RATINGS))
    share = lambda counts: counts / counts.sum(axis=2, keepdims=True)
    film_probs = share(np.stack([_outside(V == k, fold10) for k in levels], axis=2) + 1)
    totals = share(np.stack([(V == k).sum(axis=0) for k in levels], axis=1)[None] + 1.0)
    new_film_probs = np.broadcast_to(totals, (*W.shape, len(RATINGS)))
    deviation = lambda M, probs, k: np.where(M >= 0, (M == k) - probs[:, :, k], 0.0)
    taste, new_taste = zip(*[_cross_fit(deviation(V, film_probs, k), deviation(W, new_film_probs, k), 150, fold10)
                             for k in levels])
    cells, Z = _rating_inputs(V, film_probs, taste)
    new_cells, new_Z = _rating_inputs(W, new_film_probs, new_taste)
    P, Q = _cross_predict(Z, V[cells], fold3[cells[0]], new_Z)
    out |= _rating_features(cells, V[cells], P, len(users))
    new_out |= _average([_rating_features(new_cells, W[new_cells], one, len(new_users)) for one in Q])
    return pd.DataFrame(out, index=users)[PROFILE], pd.DataFrame(new_out, index=new_users)[PROFILE]


def match_features(interactions, table):
    """Compare every user with their closest profile in `interactions`. `table` holds their PROFILE features."""
    users, V = _matrix(interactions, int(interactions["item"].max()) + 1)
    X = (V >= 0).astype(float)
    size, everyone = X.sum(axis=1), np.arange(len(users))
    common = X @ X.T
    overlap = common / (size[:, None] + size - common)
    np.fill_diagonal(overlap, 0)
    same = sum((V == k).astype(float) @ (V == k).T.astype(float) for k in range(len(RATINGS)))
    best = overlap.argmax(axis=1)
    top = overlap[everyone, best]
    second = np.partition(overlap, -2, axis=1)[:, -2]
    out = pd.DataFrame(index=users)
    out["match_overlap"], out["match_gap"] = top, top - second
    out["match_agreement"] = same[everyone, best] / np.maximum(common[everyone, best], 1)
    out["match_size_diff"] = np.abs(size - size[best])
    twins = np.where(size[:, None] == size, overlap, 0)
    twin, out["copy_overlap"] = twins.argmax(axis=1), twins.max(axis=1)
    close = out["copy_overlap"].to_numpy() >= COPY_MIN
    for name in ("pick_surprise", "random_taste_llr", "random_pop_llr", "obscure_share", "rating_surprise"):
        values = table.loc[users, name].to_numpy()
        out[f"copy_d_{name}"] = np.where(close, values - values[twin], 0.0)
    return out[MATCH]


def build(train, new, frozen=False):
    """Return (features for training users, features for new users)."""
    inside, outside = profile_features(train, new)
    matches = match_features(pd.concat([train, new], ignore_index=True), pd.concat([inside, outside]))
    return inside.join(match_features(train, inside) if frozen else matches), outside.join(matches)
