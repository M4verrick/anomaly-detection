# Fake users in movie ratings

A Python tool for finding suspicious movie ratings. It ranks profiles for human review and predicts which of five types of fake profile each flagged account most resembles.

On a course test with 1,100 profiles, the model identified 65 of 100 fakes and flagged 41 of 1,000 genuine users by mistake. That makes the list a starting point for review. An automatic ban would affect too many genuine users.

[Try the demo](#try-it-on-made-up-data) · [Walkthrough](notebooks/walkthrough.ipynb) · [Model limits](docs/MODEL_CARD.md)

## Why our 0.93 did not hold up on unseen users

The first version was a team project for a machine-learning course, and it reported a macro AUC of 0.93. The test behind that number drew its hold-out *after* training, so the model had already seen most of the fakes it was being tested on.

![Two tests of the same model. In a hold-out drawn after training, 75 of 80 fake users had been training examples and the macro AUC is 0.93. On a batch the model never saw, it is 0.57.](docs/figures/leak.png)

`uv run anomaly leak` repeats both tests on whatever data you give it.

## Getting to 0.94 fairly

With every split made by user, and everything learned refitted inside each fold, better features did most of the work. Scores are the course's ranking metric, where 0.5 is guessing and 1 is perfect:

| What the model looks at | Model | Cross-validation, batches 1–3 | Batch 4, held out |
|---|---|---|---|
| counts of likes and dislikes: the original 11 features | two-stage forest | 0.600 | 0.562 |
| that, and how others rated the same films: 19 features | calibrated gradient boosting | 0.817 | 0.847 |
| that, and whether films and ratings fit the person's own taste: 27 | calibrated random forest | 0.876 | 0.916 |
| that, and whether the profile is an edited copy of another: 37 | calibrated random forest | **0.917** | **0.939** |

On the same features, forests and boosting end up within about 0.02 of each other. The last model catches 65 of the 100 fakes while flagging 41 of 1,000 real users, so about four in ten alerts are wrong. It belongs in a review queue, not an automatic ban.

Two things to know before trusting the last number. Batch 4 had already scored the 0.847 model, so it was no longer untouched. And the final features work because many fakes in this dataset are altered copies; against fakes written from scratch, expect the third row at best. [RESULTS.md](docs/RESULTS.md) has every number with the command that produced it, and [MODEL_CARD.md](docs/MODEL_CARD.md) covers what a false alarm costs.

## Try it on made-up data

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root. The example generates its own ratings. The original course data stays private, so scores from the demo will differ from the published results. Run the generation step once. It refuses to overwrite an existing batch.

```sh
uv sync --locked
uv run anomaly synth --out data/synthetic
uv run anomaly leak --data-dir data/synthetic
uv run anomaly predict --data-dir data/synthetic --model rf_full --calibrate --threshold 0.3 \
    --input data/synthetic/fifth_batch_multi.npz --out artifacts/review.csv
```

Open `artifacts/review.csv` to see the ranked profiles, scores and predicted types. The example uses 0.3 as a demonstration threshold. `anomaly compare` cross-validates all twelve models, and `notebooks/walkthrough.ipynb` tells the whole story with charts.

`uv run pytest` takes about two minutes on synthetic data. `tests/test_protocol.py` and `tests/test_profiles.py` guard against leaks: no user on both sides of a split, thresholds that never see test labels, training users scored the same way as new ones, and features that ignore row order, because in the course files row order gives the fakes away.

[How it works](docs/HOW_IT_WORKS.md) explains the features and the decisions. The team's original notebooks and report are not included; the package here is mine.
