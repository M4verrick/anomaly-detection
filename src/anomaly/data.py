"""Load rating batches from .npz files, and make synthetic batches of the same shape.

A batch file holds "X": an (n, 3) integer array of (user, item, rating) rows, and,
when labelled, "y": an (m, 2) integer array of (user, label) rows.
Ratings: -10 dislike, 0 neutral, 1 watched (rating unknown), 10 like.
Labels: 0 normal user, 1-5 anomaly type.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

RATINGS = (-10, 0, 1, 10)
CLASSES = (0, 1, 2, 3, 4, 5)
DEV_BATCHES = ("first", "second", "third")
TEST_BATCH = "fourth"


def data_dir(cli_value=None):
    """The data folder: the --data-dir option, else ANOMALY_DATA_DIR from the environment or ./.env."""
    if cli_value:
        return Path(cli_value).expanduser()
    if not os.environ.get("ANOMALY_DATA_DIR") and Path(".env").is_file():
        for line in Path(".env").read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "ANOMALY_DATA_DIR":
                os.environ["ANOMALY_DATA_DIR"] = value.strip().strip('"')
    value = os.environ.get("ANOMALY_DATA_DIR")
    if not value:
        raise SystemExit("No data folder: pass --data-dir or set ANOMALY_DATA_DIR (see .env.example).")
    return Path(value).expanduser()


def batch_path(folder, name):
    return Path(folder) / f"{name}_batch_multi_labels.npz"


def load_batch(path, labelled=True):
    """Return (interactions DataFrame, labels Series indexed by user or None). Raises ValueError on bad input."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Batch file not found: {path}")
    # allow_pickle=False: a crafted .npz cannot run code when loaded.
    with np.load(path, allow_pickle=False) as data:
        if "X" not in data.files:
            raise ValueError(f"{path.name}: missing array 'X'")
        X = data["X"]
        y = data["y"] if "y" in data.files else None
    if labelled and y is None:
        raise ValueError(f"{path.name}: missing labels 'y'")
    interactions = check_interactions(X, path.name)
    if y is None:
        return interactions, None
    if y.ndim != 2 or y.shape[1] != 2 or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"{path.name}: 'y' must be an integer array of shape (m, 2)")
    labels = pd.Series(y[:, 1], index=pd.Index(y[:, 0], name="user"), name="label")
    if labels.index.duplicated().any():
        raise ValueError(f"{path.name}: a user has more than one label")
    if not labels.isin(CLASSES).all():
        raise ValueError(f"{path.name}: labels must be in {CLASSES}")
    if set(labels.index) != set(interactions["user"]):
        raise ValueError(f"{path.name}: users in 'X' and 'y' differ")
    return interactions, labels.sort_index()


def check_interactions(X, name="X"):
    if X.ndim != 2 or X.shape[1] != 3 or len(X) == 0 or not np.issubdtype(X.dtype, np.integer):
        raise ValueError(f"{name}: 'X' must be a non-empty integer array of shape (n, 3)")
    df = pd.DataFrame(X, columns=["user", "item", "rating"])
    if not df["rating"].isin(RATINGS).all():
        raise ValueError(f"{name}: ratings must be one of {RATINGS}")
    if (df[["user", "item"]] < 0).any().any():
        raise ValueError(f"{name}: user and item ids must be non-negative")
    if df.duplicated(["user", "item"]).any():
        raise ValueError(f"{name}: a user rates the same item twice")
    return df


def load_batches(folder, names):
    """Concatenate labelled batches. User ids must not repeat across batches."""
    parts = [load_batch(batch_path(folder, n)) for n in names]
    labels = pd.concat([p[1] for p in parts])
    if labels.index.duplicated().any():
        raise ValueError("The same user id appears in more than one batch")
    return pd.concat([p[0] for p in parts], ignore_index=True), labels


def make_synthetic(n_normal=1000, n_per_class=20, n_items=1000, first_user=0, seed=0, world_seed=0):
    """A made-up batch with the course data's shape. It does NOT reproduce the course data.

    Normal users pick items with a popularity skew and rate them by item quality.
    The five anomaly types are invented here only so code and tests have signal to find:
    1 random items, 2 pushes popular items with likes, 3 flips the usual rating,
    4 very short profiles, 5 random ratings.
    """
    quality = np.random.default_rng(world_seed).normal(0, 1, n_items)  # the same items in every batch
    rng = np.random.default_rng(seed)
    popularity = 1 / np.arange(1, n_items + 1) ** 0.8
    popularity /= popularity.sum()
    labels = np.repeat(CLASSES, [n_normal] + [n_per_class] * 5)
    rng.shuffle(labels)
    rows = []
    for offset, label in enumerate(labels):
        user = first_user + offset
        size = int(np.clip(rng.lognormal(4.6, 0.8), 5, 600)) if label != 4 else int(rng.integers(5, 25))
        p = np.full(n_items, 1 / n_items) if label in (1, 5) else popularity
        items = np.sort(rng.choice(n_items, size=min(size, n_items), replace=False, p=p))
        score = quality[items] + rng.normal(0, 1, len(items))
        if label == 3:
            score = -score
        ratings = np.select([score < -1, score < 0, score < 0.8], [-10, 0, 1], 10)
        if label == 5:
            ratings = rng.choice(RATINGS, len(items))
        if label == 2:
            ratings = np.where(rng.random(len(items)) < 0.8, 10, ratings)
        rows.append(np.column_stack([np.full(len(items), user), items, ratings]))
    X = np.vstack(rows).astype(np.int64)
    y = np.column_stack([first_user + np.arange(len(labels)), labels]).astype(np.int64)
    return X, y


def write_synthetic(folder, seed=0, n_normal=1000, n_per_class=20):
    """Write four labelled synthetic batches and one unlabelled one, named like the course files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = (*DEV_BATCHES, TEST_BATCH, "fifth")
    paths = [folder / "fifth_batch_multi.npz" if n == "fifth" else batch_path(folder, n) for n in names]
    taken = [p.name for p in paths if p.exists()]
    if taken:  # the real batches have the same names
        raise FileExistsError(f"{folder} already holds {', '.join(taken)}. Choose an empty folder.")
    for i, (name, path) in enumerate(zip(names, paths)):
        X, y = make_synthetic(n_normal, n_per_class, first_user=(n_normal + 5 * n_per_class) * i, seed=seed + i)
        if name == "fifth":
            np.savez(path, X=X)
        else:
            np.savez(path, X=X, y=y)
    return folder
