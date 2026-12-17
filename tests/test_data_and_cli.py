"""Bad input is refused with a clear message; the command line works end to end on synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from anomaly import cli, data

GOOD_X = np.array([[0, 1, 10], [0, 2, -10], [1, 1, 1]])
GOOD_Y = np.array([[0, 0], [1, 3]])


def save(tmp_path, **arrays):
    path = tmp_path / "bad_batch_multi_labels.npz"
    np.savez(path, **arrays)
    return path


def test_good_file_loads(tmp_path):
    inter, labels = data.load_batch(save(tmp_path, X=GOOD_X, y=GOOD_Y))
    assert len(inter) == 3 and labels.to_dict() == {0: 0, 1: 3}


@pytest.mark.parametrize("arrays, message", [
    ({"y": GOOD_Y}, "missing array 'X'"),
    ({"X": GOOD_X}, "missing labels"),
    ({"X": GOOD_X[:, :2], "y": GOOD_Y}, "shape"),
    ({"X": GOOD_X.astype(float), "y": GOOD_Y}, "integer"),
    ({"X": np.array([[0, 1, 5], [1, 1, 1]]), "y": GOOD_Y}, "ratings must be"),
    ({"X": np.array([[0, 1, 10], [0, 1, 1], [1, 1, 1]]), "y": GOOD_Y}, "same item twice"),
    ({"X": np.array([[0, -1, 10], [1, 1, 1]]), "y": GOOD_Y}, "non-negative"),
    ({"X": GOOD_X, "y": np.array([[0, 0], [1, 9]])}, "labels must be"),
    ({"X": GOOD_X, "y": np.array([[0, 0], [2, 1]])}, "users in 'X' and 'y' differ"),
    ({"X": GOOD_X, "y": np.array([[0, 0], [0, 1], [1, 1]])}, "more than one label"),
])
def test_bad_files_are_refused(tmp_path, arrays, message):
    with pytest.raises(ValueError, match=message):
        data.load_batch(save(tmp_path, **arrays))


def test_pickled_arrays_are_refused(tmp_path):
    path = save(tmp_path, X=np.array([[object()]], dtype=object), y=GOOD_Y)
    with pytest.raises(ValueError):
        data.load_batch(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_batch(tmp_path / "nope.npz")


def test_user_ids_must_not_repeat_across_batches(tmp_path):
    for name in ("first", "second"):
        np.savez(data.batch_path(tmp_path, name), X=GOOD_X, y=GOOD_Y)
    with pytest.raises(ValueError, match="more than one batch"):
        data.load_batches(tmp_path, ["first", "second"])


def test_cli_reports_bad_input_without_traceback(tmp_path, capsys):
    assert cli.main(["compare", "--data-dir", str(tmp_path), "--models", "logreg"]) == 2
    assert "Batch file not found" in capsys.readouterr().err


def test_cli_needs_a_data_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("ANOMALY_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    with pytest.raises(SystemExit, match="No data folder"):
        cli.main(["compare"])


def test_cli_end_to_end_on_synthetic(synth_dir, tmp_path, capsys):
    d = str(synth_dir)
    assert cli.main(["compare", "--data-dir", d, "--models", "logreg,team_rf", "--folds", "3", "--repeats", "1",
                     "--json", str(tmp_path / "cv.json")]) == 0
    saved = json.loads((tmp_path / "cv.json").read_text(), parse_constant=pytest.fail)  # NaN is not valid JSON
    assert saved["results"]["logreg"]["std"]["course_score"] is None  # one repeat has no spread
    assert "nan" not in capsys.readouterr().out
    assert cli.main(["test", "--data-dir", d, "--model", "logreg", "--seeds", "0"]) == 0
    assert "course_score" in capsys.readouterr().out
    out = tmp_path / "scores.npz"
    assert cli.main(["predict", "--data-dir", d, "--model", "logreg", "--train", "first,second",
                     "--input", str(synth_dir / "fifth_batch_multi.npz"), "--out", str(out)]) == 0
    with np.load(out) as saved:
        assert saved["scores"].shape == (250, 6) and (np.diff(saved["users"]) > 0).all()


def test_review_list_is_ranked(synth_dir, tmp_path, capsys):
    out = tmp_path / "review.csv"
    assert cli.main(["predict", "--data-dir", str(synth_dir), "--model", "logreg", "--train", "first,second",
                     "--threshold", "0.5", "--input", str(synth_dir / "fifth_batch_multi.npz"), "--out", str(out)]) == 0
    table = pd.read_csv(out)
    assert table["rank"].tolist() == list(range(1, 251)) and table["anomaly_score"].is_monotonic_decreasing
    assert (table["review"] == (table["anomaly_score"] >= table["threshold"])).all() and (table["threshold"] == 0.5).all() and table["likely_type"].between(1, 5).all()


def test_leak_demo_on_synthetic(synth_dir, tmp_path, capsys):
    assert cli.main(["leak", "--data-dir", str(synth_dir), "--figure", str(tmp_path / "leak.png")]) == 0
    assert "0 of 50 fakes already seen" in capsys.readouterr().out and (tmp_path / "leak.png").stat().st_size > 5000


def test_predict_refuses_users_seen_in_training(synth_dir, tmp_path):
    with pytest.raises(SystemExit, match="also in the training"):
        cli.main(["predict", "--data-dir", str(synth_dir), "--model", "logreg", "--train", "first",
                  "--input", str(data.batch_path(synth_dir, "first")), "--out", str(tmp_path / "x.npz")])


def test_synth_never_overwrites_existing_batches(tmp_path, capsys):
    real = data.batch_path(tmp_path, "third")
    np.savez(real, X=GOOD_X, y=GOOD_Y)
    before = real.read_bytes()
    assert cli.main(["synth", "--out", str(tmp_path)]) == 2
    assert "third_batch_multi_labels.npz" in capsys.readouterr().err
    assert real.read_bytes() == before and len(list(tmp_path.iterdir())) == 1
