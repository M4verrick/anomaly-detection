"""Command line: anomaly synth | leak | compare | test | predict. Run `anomaly <command> -h` for options."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evaluate, features, model

SHOWN = ["course_score", "macro_auc", "anomaly_auc", "auc_1", "auc_2", "auc_3", "auc_4", "auc_5",
         "macro_f1", "false_alerts_per_1000_normal"]


def _names(text):
    return [n.strip() for n in text.split(",") if n.strip()]


def _write_json(path, payload):
    if path:
        payload = json.loads(json.dumps(payload), parse_constant=lambda _: None)  # NaN is not JSON: write null
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {path}")


def cmd_synth(args):
    folder = data.write_synthetic(args.out, seed=args.seed)
    print(f"Wrote synthetic batches to {folder}")


def cmd_leak(args):
    folder = data.data_dir(args.data_dir)
    dev, test = data.load_batches(folder, data.DEV_BATCHES), data.load_batches(folder, [data.TEST_BATCH])
    everyone = [pd.concat(parts) for parts in zip(dev, test)]
    seen, leaky = evaluate.leaky_holdout(features.base_features(everyone[0]), everyone[1])
    clean = np.mean([evaluate.metrics(test[1].loc[P.index], P.to_numpy())["macro_auc"] for P in
                     (evaluate.fit_predict("team_rf", *dev, test[0], seed=s) for s in range(3))])
    unseen = test[1].index[test[1] != 0].isin(dev[1].index)
    print("Same model, same 11 features, two ways to test it:")
    print(f"  hold-out drawn after training   {seen.sum():3d} of {len(seen)} fakes already seen   macro AUC {leaky:.3f}")
    print(f"  batch the model never saw       {unseen.sum():3d} of {len(unseen)} fakes already seen   macro AUC {clean:.3f}")
    print("  (0.500 is guessing)")
    if args.figure:
        from .charts import leak_chart  # matplotlib is slow to import and only needed here
        leak_chart(args.figure, seen, leaky, unseen, clean)
        print(f"Wrote {args.figure}")


def cmd_compare(args):
    folder = data.data_dir(args.data_dir)
    inter, labels = data.load_batches(folder, _names(args.dev))
    summary = {}
    for name in _names(args.models):
        _, runs = evaluate.cross_validate(inter, labels, name, folds=args.folds, repeats=args.repeats,
                                          seed=args.seed, calibrate=args.calibrate, frozen=args.frozen)
        summary[name] = evaluate.summarise(runs)
        mean, sd = summary[name].loc["course_score"]
        spread = f" +/- {sd:.3f}" if args.repeats > 1 else ""
        print(f"{name:14s} course score {mean:.3f}{spread}  ({model.EXPERIMENTS[name][2]})", flush=True)
    table = pd.DataFrame({n: s["mean"] for n, s in summary.items()}).T[SHOWN]
    print("\nMean over repeats (hard-label metrics use the most probable class):")
    print(table.round(3).to_string())
    _write_json(args.json, {"dev_batches": _names(args.dev), "folds": args.folds, "repeats": args.repeats,
                            "seed": args.seed, "calibrate": args.calibrate, "frozen": args.frozen,
                            "results": {n: s.round(4).to_dict() for n, s in summary.items()}})


def cmd_test(args):
    folder = data.data_dir(args.data_dir)
    dev = data.load_batches(folder, _names(args.dev))
    test = data.load_batches(folder, [args.test])
    seeds = [int(s) for s in _names(args.seeds)]
    runs, frames = evaluate.test_once(dev, test, args.model, rule=args.rule, seeds=seeds, calibrate=args.calibrate,
                                      frozen=args.frozen)
    summary = evaluate.summarise(runs)
    low, high = evaluate.bootstrap_interval(test[1].loc[frames[0].index], [P.to_numpy() for P in frames])
    print(f"Held-out batch '{args.test}', model {args.model}, threshold rule '{args.rule}', seeds {seeds}:")
    print(summary.dropna(axis=1).round(3).to_string())
    print(f"Course score 95% bootstrap interval over test users (mean of the seeds): {low:.3f} to {high:.3f}")
    _write_json(args.json, {"model": args.model, "rule": args.rule, "calibrate": args.calibrate, "frozen": args.frozen,
                            "test_batch": args.test, "seeds": seeds, "summary": summary.round(4).to_dict(),
                            "course_score_bootstrap_95": [round(low, 4), round(high, 4)]})


def cmd_predict(args):
    folder = data.data_dir(args.data_dir)
    train_inter, train_labels = data.load_batches(folder, _names(args.train))
    new_inter, _ = data.load_batch(args.input, labelled=False)
    if new_inter["user"].isin(train_labels.index).any():
        raise SystemExit("Some users in the input file are also in the training batches.")
    P = evaluate.fit_predict(args.model, train_inter, train_labels, new_inter, seed=args.seed, calibrate=args.calibrate)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if Path(args.out).suffix == ".npz":  # the course's submission format, ordered by user id
        np.savez(args.out, users=P.index.to_numpy(), scores=P.to_numpy())
        print(f"Wrote scores for {len(P)} users (columns: normal, type 1-5) to {args.out}")
        return
    threshold = args.threshold
    if threshold is None:
        oof, _ = evaluate.cross_validate(train_inter, train_labels, args.model, repeats=1, seed=args.seed, calibrate=args.calibrate)
        threshold = evaluate.choose_threshold(train_labels.loc[oof[0].index], oof[0].to_numpy())
    review = evaluate.review_list(P, threshold)
    review.to_csv(args.out, index=False)
    print(f"{review['review'].sum()} of {len(P)} users are at or above the review threshold {threshold:.2f}. Highest scores:")
    print(review.head(5).to_string(index=False))
    print(f"Wrote all {len(P)} users to {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="anomaly", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", help="write made-up batches with the same shape as the course data")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("leak", help="show how a hold-out that reuses training users inflates the score")
    p.add_argument("--data-dir")
    p.add_argument("--figure", help="also draw it to this image file")
    p.set_defaults(func=cmd_leak)

    def common(p):
        p.add_argument("--data-dir", help="folder with *_batch_multi_labels.npz (default: ANOMALY_DATA_DIR)")
        p.add_argument("--dev", default=",".join(data.DEV_BATCHES), help="development batches")
        p.add_argument("--calibrate", action="store_true", help="add Platt scaling")
        p.add_argument("--frozen", action="store_true", help="match training users without looking at the scored batch")
        p.add_argument("--json", help="also write the results to this JSON file")

    p = sub.add_parser("compare", help="repeated cross-validation of models on the development batches")
    common(p)
    p.add_argument("--models", default=",".join(model.EXPERIMENTS))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("test", help="fit on the development batches and score the held-out batch")
    common(p)
    p.add_argument("--model", required=True, choices=list(model.EXPERIMENTS))
    p.add_argument("--test", default=data.TEST_BATCH)
    p.add_argument("--rule", default="f1", choices=["f1", "team"], help="how to pick the alert threshold")
    p.add_argument("--seeds", default="0,1,2")
    p.set_defaults(func=cmd_test)

    p = sub.add_parser("predict", help="fit on labelled batches and write scores for an unlabelled file")
    p.add_argument("--data-dir")
    p.add_argument("--model", required=True, choices=list(model.EXPERIMENTS))
    p.add_argument("--train", default=",".join((*data.DEV_BATCHES, data.TEST_BATCH)))
    p.add_argument("--calibrate", action="store_true", help="add Platt scaling")
    p.add_argument("--input", required=True, help=".npz file with an 'X' array")
    p.add_argument("--out", required=True, help=".csv for a ranked review list, .npz for the raw scores")
    p.add_argument("--threshold", type=float, help="review threshold for the .csv (default: best F1 in cross-validation, slower)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0
