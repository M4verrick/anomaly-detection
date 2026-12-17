# Model card: anomalous-user scorer

## What it is

`rf_full --calibrate`: scikit-learn `RandomForestClassifier` (500 trees, 6 classes, balanced class weights, fixed hyperparameters)
wrapped in Platt scaling (`CalibratedClassifierCV`, sigmoid, 3 folds). Input: 37 per-user features: 19 from a user's ratings and
film statistics (`src/anomaly/features.py`), 8 on how well the user's films and ratings fit their own taste, and 10 comparing the user
with the closest other profile (`src/anomaly/profiles.py`). Labels are only ever used from training users. Output: six scores per user,
P(normal) and P(type 1) … P(type 5), summing to 1. A user is flagged when 1 − P(normal) is at or above a threshold chosen on
validation data; a flagged user gets the most likely anomaly type.

Trained on CS421 batches 1-3 (3,300 users, 60 per anomaly type). Tested on batch 4, which an earlier model had also been scored on.

By default the matching step compares everyone, training users included, with the unlabelled profiles in the batch being scored, so the
fitted model depends on that batch (transductive evaluation). With `--frozen`, training users are matched only among themselves and the
model is fixed before the new batch arrives: 0.915 in cross-validation and 0.940 on batch 4, against 0.917 and 0.939. Numbers: `docs/RESULTS.md`.

## Intended use

- A teaching and portfolio example of finding fake or injected profiles in rating data (the "shilling attack" problem),
  and of evaluating such a model without leakage.
- As a *ranking* tool: the scores order users for a person to review. It is not meant to act on users by itself.

## Not intended for

- Banning, suspending or penalising real people automatically.
- Other datasets without retraining and re-testing. The anomalies here were made by a course instructor's undisclosed
  procedure; real attackers behave differently and change over time.

## Performance (batch 4, held out)

- Course score 0.939 (95% bootstrap interval 0.922 to 0.952); normal-vs-anomaly AUC 0.951.
- Per type AUC: type 1 0.869, type 2 0.925, type 3 0.983, type 4 0.896, type 5 0.961.
- Average precision for types 1, 2, 4 and 5 is 0.112 to 0.296: the model finds fakes far better than it names their type.
- Without the matching features (`rf_profile --calibrate`): course score 0.916. Expect that, or less, where fakes are not copies.

## False positives and their cost

A false positive is a real user treated as fake. In a live service that could mean hidden reviews, a locked account
or a support complaint, and it falls on people who did nothing wrong. Missing a fake user costs less per user
(one profile's ratings distort recommendations a little) but adds up if attacks are large.

The threshold sets the trade-off. On batch 4:

| threshold rule (chosen on batches 1-3) | anomalies flagged | normal users flagged per 1,000 |
|---|---|---|
| best anomaly F1 (default) | 65% | 41 |
| highest precision (the 2025 team's rule) | 17% | 0 |

With 1,000 normal and 100 anomalous users, the F1 rule flags about 41 normal users to catch about 65 anomalies, so about 4 in
10 alerts are wrong. If fakes were rarer than 1 in 11, the share of wrong alerts would be higher. Use the high-precision rule, or a human review queue sorted by score, whenever an alert has consequences for a person.

## Limits

- Small: 60 training examples per anomaly type; the test has 20 per type, so per-type numbers can move a lot.
- Type labels for caught users are often wrong.
- The matching features work because about a third of the fakes in this dataset are altered copies of another profile in the same batch.
  They need the whole batch at once, and an attacker who writes profiles from scratch avoids them.
- Users with few ratings are hard to judge; most missed anomalies have short histories.
- Row order in the course files reveals many anomalies. The features deliberately ignore it, and a test enforces that.
- Hyperparameters were fixed, not tuned. No fairness analysis is possible: the data has no user attributes.
- Probabilities are calibrated on batches 1-3 only (anomaly Brier score 0.043 on batch 4); a new batch with a different share of anomalies needs recalibration.
