"""Turn interaction rows into one row of numbers per user.

BASE: the 11 features from the 2025 team report.
EXTRA: 8 features that compare a user with everyone else's view of the same items.
Every feature is an aggregate over a user's rows, so the row order in the file cannot leak in.
"""

import hashlib

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from . import profiles
from .data import RATINGS

BASE = [
    "count_dislike", "count_neutral", "count_watched", "count_like",
    "rating_count", "mean_rating", "std_rating",
    "prop_dislike", "prop_neutral", "prop_watched", "prop_like",
]
EXTRA = [
    "rating_entropy",     # how evenly the user spreads over the 4 rating values (bits, 0 to 2)
    "mean_log_pop",       # how mainstream the user's items are
    "std_log_pop",        # mixes very popular and very obscure items?
    "mean_abs_dev",       # mean |rating - item's average explicit rating|
    "mean_signed_dev",    # same, keeping the sign: rates items lower or higher than others do
    "mean_loglik",        # mean log P(this rating | item), from other users' ratings of the item
    "fit_error_items",    # how badly 20 common "taste patterns" explain WHICH items the user rated
    "fit_error_ratings",  # same for HOW the user rated them
]
ALL = BASE + EXTRA
EXPLICIT = (-10, 0, 10)  # "watched" (1) is not a rating value, so it is left out of deviations


def base_features(interactions):
    """The team's 11 features. mean/std treat 'watched' as the number 1, as the team did."""
    counts = pd.crosstab(interactions["user"], interactions["rating"]).reindex(columns=RATINGS, fill_value=0)
    total = counts.sum(axis=1)
    ratings = interactions.groupby("user")["rating"]
    out = pd.DataFrame(index=counts.index)
    for value, name in zip(RATINGS, ["dislike", "neutral", "watched", "like"]):
        out[f"count_{name}"] = counts[value]
    out["rating_count"] = total
    out["mean_rating"] = ratings.mean()
    out["std_rating"] = ratings.std().fillna(0.0)  # sample std; one rating gives NaN -> 0
    for name in ["dislike", "neutral", "watched", "like"]:
        out[f"prop_{name}"] = out[f"count_{name}"] / total
    return out.astype(float)


SVD_COMPONENTS = 20


def user_item_matrix(interactions, kind, n_items):
    """Sparse users x items matrix. kind='items': 1 if rated. kind='ratings': rating / 10, with 'watched' as 0."""
    users = np.unique(interactions["user"])
    rows = np.searchsorted(users, interactions["user"])
    cols = interactions["item"].to_numpy()
    if kind == "items":
        values = np.ones(len(interactions))
    else:
        values = np.where(interactions["rating"] == 1, 0, interactions["rating"] / 10)
    return users, sparse.csr_matrix((values, (rows, cols)), shape=(len(users), n_items))


class FeatureBuilder:
    """Learns item statistics from training interactions only, then builds features for any users."""

    def fit(self, interactions):
        # At least SVD_COMPONENTS + 1 columns (extra columns stay empty) so tiny inputs still work.
        self.n_items = max(int(interactions["item"].max()) + 1, SVD_COMPONENTS + 1)
        self.svd = {}
        for kind in ("items", "ratings"):
            _, M = user_item_matrix(interactions, kind, self.n_items)
            k = max(1, min(SVD_COMPONENTS, M.shape[0] - 1, M.shape[1] - 1))  # fewer patterns only for tiny inputs
            self.svd[kind] = TruncatedSVD(k, random_state=0).fit(M)
        by_item = interactions.groupby("item")
        self.popularity = by_item.size()
        # Rating distribution per item, add-one smoothed so unseen combinations get a small probability.
        counts = pd.crosstab(interactions["item"], interactions["rating"]).reindex(columns=RATINGS, fill_value=0)
        self.item_probs = (counts + 1).div(counts.sum(axis=1) + len(RATINGS), axis=0)
        overall = interactions["rating"].value_counts().reindex(RATINGS, fill_value=0) + 1
        self.global_probs = overall / overall.sum()
        explicit = interactions[interactions["rating"].isin(EXPLICIT)]
        self.global_mean = explicit["rating"].mean() if len(explicit) else 0.0
        self.item_mean = explicit.groupby("item")["rating"].mean()
        return self

    def transform(self, interactions, columns=ALL):
        out = base_features(interactions)
        p = out[["prop_dislike", "prop_neutral", "prop_watched", "prop_like"]].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            out["rating_entropy"] = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)

        df = interactions[["user", "item", "rating"]].copy()
        df["log_pop"] = np.log1p(df["item"].map(self.popularity).fillna(0.0))
        df["prob"] = self._rating_prob(df)
        df["log_prob"] = np.log(df["prob"])
        explicit = df["rating"].isin(EXPLICIT)
        df["dev"] = np.where(explicit, df["rating"] - df["item"].map(self.item_mean).fillna(self.global_mean), np.nan)

        g = df.groupby("user")
        out["mean_log_pop"] = g["log_pop"].mean()
        out["std_log_pop"] = g["log_pop"].std(ddof=0)
        out["mean_abs_dev"] = df.assign(dev=df["dev"].abs()).groupby("user")["dev"].mean().fillna(0.0)
        out["mean_signed_dev"] = g["dev"].mean().fillna(0.0)  # users with only 'watched' rows get 0
        out["mean_loglik"] = g["log_prob"].mean()
        for kind in ("items", "ratings"):
            out[f"fit_error_{kind}"] = self._fit_error(df, kind).reindex(out.index).fillna(1.0)
        return out[list(columns)]

    def _fit_error(self, df, kind):
        """Relative error ||row - low-rank reconstruction|| / ||row|| per user (0 = fits the patterns perfectly).
        Items never seen in training are dropped, because the patterns know nothing about them."""
        known = df[df["item"] < self.n_items]
        if known.empty:  # nothing but unseen items: the caller fills in the worst error, 1
            return pd.Series(dtype=float)
        users, M = user_item_matrix(known, kind, self.n_items)
        M = M.toarray()
        svd = self.svd[kind]
        rebuilt = svd.transform(M) @ svd.components_
        norm = np.linalg.norm(M, axis=1)
        error = np.divide(np.linalg.norm(M - rebuilt, axis=1), norm, out=np.ones_like(norm), where=norm > 0)
        return pd.Series(error, index=users)

    def _rating_prob(self, df):
        """P(rating | item) for each row; items not seen in training use the overall distribution."""
        table = self.item_probs.stack()
        keys = pd.MultiIndex.from_arrays([df["item"], df["rating"]])
        prob = pd.Series(table.reindex(keys).to_numpy(), index=df.index)
        return prob.fillna(df["rating"].map(self.global_probs))


def build(train_interactions, frames, columns=ALL):
    """Fit item statistics on train_interactions and transform each interaction frame in `frames`."""
    builder = FeatureBuilder().fit(train_interactions)
    return [builder.transform(f, columns) for f in frames]


_profile_cache = {}  # comparing models reuses the same folds, and these features take about 20 s per fold


def _profiles_once(train, new, frozen):
    key = (frozen, *(hashlib.sha256(pd.util.hash_pandas_object(t, index=False).to_numpy().tobytes()).digest() for t in (train, new)))
    if key not in _profile_cache:
        _profile_cache[key] = profiles.build(train, new, frozen)
    return _profile_cache[key]


def build_split(train_interactions, new_interactions, columns=ALL, frozen=False):
    """Features for (training users, new users), including the ones in profiles.py if asked for.
    frozen: see profiles.py."""
    tables = build(train_interactions, [train_interactions, new_interactions])
    if set(columns) - set(ALL):
        tables = [t.join(e) for t, e in zip(tables, _profiles_once(train_interactions, new_interactions, frozen))]
    return [t[list(columns)] for t in tables]
