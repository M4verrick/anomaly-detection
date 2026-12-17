# Results

Every number here comes from a run of the commands below on the course data (December 2026, Python 3.12.13,
scikit-learn 1.10.0). The raw outputs are in `results/*.json`. Rerun them and update this page if anything changes.

```sh
uv run anomaly compare --json results/compare_dev_cv.json
uv run anomaly compare --models rf,team_rf_19,hgb --calibrate --json results/compare_dev_cv_calibrated.json
uv run anomaly test --model hgb --calibrate --json results/test_hgb_calibrated_f1.json
uv run anomaly test --model hgb --calibrate --rule team --json results/test_hgb_calibrated_teamrule.json
uv run anomaly compare --models rf_profile,rf_full,hgb_full --json results/compare_dev_cv_profiles.json
uv run anomaly compare --models rf_profile,rf_full,hgb_full --calibrate --json results/compare_dev_cv_profiles_calibrated.json
uv run anomaly test --model rf_full --calibrate --json results/test_rf_full_calibrated_f1.json
uv run anomaly compare --models rf_full --calibrate --frozen --json results/compare_dev_cv_frozen_calibrated.json
uv run anomaly test --model rf_full --calibrate --frozen --json results/test_rf_full_frozen_calibrated_f1.json
uv run anomaly test --model rf_full --calibrate --rule team --json results/test_rf_full_calibrated_teamrule.json
uv run anomaly test --model rf_profile --calibrate --json results/test_rf_profile_calibrated_f1.json
uv run anomaly test --model team_rf --json results/test_team_rf_f1.json
uv run anomaly test --model team_rf --rule team --json results/test_team_rf_teamrule.json
uv run anomaly leak --figure docs/figures/leak.png
```

**Course score** = 0.5 × AUC(normal) + 0.1 × (AUC(type 1) + … + AUC(type 5)), the course's ranking metric.
**Macro AUC** = plain mean of the six one-vs-rest AUCs, the number the 2025 report quoted. 0.5 means guessing for both.

## Data and protocol

- Labelled batches 1-4, 1,100 users each (1,000 normal, 20 per anomaly type). User ids do not repeat across batches.
- Development: batches 1-3 (3,300 users). 5-fold stratified cross-validation over users, repeated with seeds 0, 1, 2.
  Item statistics (popularity, item rating averages, SVD taste patterns) are refitted on the training users of each fold.
- Test: batch 4, scored only after a model choice was fixed on batches 1-3. It has been used **twice** to judge a new model: first for `hgb` +
  calibration (0.847), later for the taste and matching features. Those were designed and chosen on batches 1-3, but a second look is a
  slightly weaker promise than a first. A later run with `--frozen` checked the chosen model and changed no choice. Alert thresholds come from out-of-fold predictions on batches 1-3.
- Batch 5 has no labels in the files, so it cannot be scored.

## Model choice on batches 1-3 (mean of 3 repeats; sd = spread across repeats)

| model | features | course score | sd | macro AUC | AUC type 1 | type 2 | type 3 | type 4 | type 5 | anomaly Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025 two-stage forest (`team_rf`) | 11 | 0.600 | 0.009 | 0.608 | 0.578 | 0.532 | 0.974 | 0.486 | 0.493 | 0.082 |
| + SMOTE (`team_rf_smote`) | 11 | 0.594 | 0.006 | 0.606 | 0.541 | 0.568 | 0.975 | 0.472 | 0.505 | 0.138 |
| + scaling and PCA (`team_rf_pca`) | 11 | 0.581 | 0.010 | 0.588 | 0.525 | 0.535 | 0.968 | 0.486 | 0.442 | 0.083 |
| logistic regression baseline (`logreg`) | 19 | 0.804 | 0.004 | 0.773 | 0.655 | 0.787 | 0.989 | 0.549 | 0.807 | 0.382 |
| 2025 two-stage forest (`team_rf_19`) | 19 | 0.810 | 0.005 | 0.804 | 0.697 | 0.799 | 0.993 | 0.718 | 0.797 | 0.066 |
| random forest, 6 classes (`rf`) | 19 | 0.811 | 0.003 | 0.800 | 0.701 | 0.800 | 0.995 | 0.690 | 0.787 | 0.069 |
| gradient boosting (`hgb`) | 19 | 0.802 | 0.005 | 0.793 | 0.717 | 0.781 | 0.991 | 0.683 | 0.770 | 0.075 |
| two-stage gradient boosting (`two_stage_hgb`) | 19 | 0.789 | 0.005 | 0.772 | 0.682 | 0.748 | 0.987 | 0.654 | 0.750 | 0.090 |
| `rf` + calibration | 19 | 0.804 | 0.004 | 0.800 | 0.713 | 0.794 | 0.995 | 0.700 | 0.785 | 0.068 |
| `team_rf_19` + calibration | 19 | 0.807 | 0.003 | 0.798 | 0.692 | 0.790 | 0.994 | 0.702 | 0.793 | 0.066 |
| `hgb` + calibration (first choice) | 19 | 0.817 | 0.002 | 0.811 | 0.733 | 0.812 | 0.990 | 0.717 | 0.790 | 0.066 |
| random forest + taste features (`rf_profile`) | 27 | 0.875 | 0.002 | 0.867 | 0.784 | 0.841 | 0.995 | 0.815 | 0.881 | 0.061 |
| gradient boosting + taste + matching (`hgb_full`) | 37 | 0.903 | 0.002 | 0.895 | 0.822 | 0.861 | 0.993 | 0.861 | 0.915 | 0.051 |
| random forest + taste + matching (`rf_full`) | 37 | 0.914 | 0.003 | 0.906 | 0.855 | 0.875 | 0.996 | 0.871 | 0.914 | 0.052 |
| `rf_profile` + calibration | 27 | 0.876 | 0.002 | 0.872 | 0.801 | 0.846 | 0.995 | 0.825 | 0.885 | 0.062 |
| `hgb_full` + calibration | 37 | 0.911 | 0.002 | 0.906 | 0.841 | 0.878 | 0.992 | 0.879 | 0.925 | 0.048 |
| **`rf_full` + calibration (chosen)** | 37 | **0.917** | 0.001 | 0.912 | 0.858 | 0.887 | 0.996 | 0.882 | 0.923 | 0.052 |
| the same, training matches frozen (`--frozen`) | 37 | 0.915 | 0.001 | 0.910 | 0.857 | 0.892 | 0.996 | 0.877 | 0.915 | 0.053 |

**Taste and matching features** (`src/anomaly/profiles.py`). Taste (8 features) measures how surprising a user's films and ratings are
under models fitted on other users. Matching (10 features) compares a user with the closest other profile, because about a third
of the fakes in batches 1-3 are altered copies of another profile. Matching looks at the other unlabelled profiles in the batch being
scored, never at labels. It adds about 0.04 here and would add nothing against an attacker who does not copy profiles, so `rf_profile` is
the more cautious estimate.

Calibration is Platt scaling fitted on 3 internal folds of the training users. For `hgb` it also averages three
boosted models, which probably explains part of its ranking gain. Within one feature set the models are close; between feature sets
the gaps (0.60, 0.82, 0.88, 0.92) are many times the spread across repeats.

## Tests on batch 4 (seeds 0, 1, 2)

| model | course score | macro AUC | anomaly vs normal AUC | AUC type 1 / 2 / 3 / 4 / 5 | 95% bootstrap interval of course score |
|---|---|---|---|---|---|
| 2025 two-stage forest, 11 features | 0.562 (sd 0.006) | 0.569 | 0.552 | 0.496 / 0.486 / 0.975 / 0.439 / 0.464 | 0.513 to 0.614 |
| gradient boosting + calibration, 19 features | 0.847 (sd 0.000) | 0.833 | 0.867 | 0.660 / 0.861 / 0.961 / 0.779 / 0.869 | 0.813 to 0.877 |
| random forest + calibration, taste features only (27) | 0.916 (sd 0.001) | 0.907 | 0.930 | 0.819 / 0.933 / 0.973 / 0.876 / 0.910 | 0.892 to 0.937 |
| **random forest + calibration, taste + matching (37), chosen** | **0.939** (sd 0.000) | 0.931 | 0.951 | 0.869 / 0.925 / 0.983 / 0.896 / 0.961 | 0.922 to 0.952 |
| the same, training matches frozen | 0.940 (sd 0.002) | 0.931 | 0.953 | 0.875 / 0.922 / 0.975 / 0.902 / 0.962 | 0.923 to 0.954 |

Batch 4 scores above the cross-validation mean (0.939 against 0.917). Part of that is that the final model trains on all three batches instead
of four fifths of them; part may be luck with 100 anomalies.

The bootstrap interval (users resampled 1,000 times) is for the average over the three seeds and shows the uncertainty from having only 1,100 test users.

### Alert thresholds on batch 4 (mean over seeds; sd in brackets)

| model | threshold rule | threshold | anomalies flagged | normal users flagged per 1,000 | macro F1 |
|---|---|---|---|---|---|
| 2025 forest | team rule: highest precision on a 0.05 grid | 0.72 (0.14) | 2% (3.5) | 3.7 (2.9) | 0.175 |
| 2025 forest | best anomaly F1 | 0.24 (0.02) | 21% (3) | 54 (16) | 0.248 |
| gradient boosting, 19 features | team rule | 0.78 (0.08) | 12% (1) | 0.0 (0.0) | 0.287 |
| gradient boosting, 19 features | best anomaly F1 | 0.18 (0.02) | 46% (6) | 62 (18) | 0.324 |
| random forest, taste only | best anomaly F1 | 0.19 (0.01) | 74% (4) | 78 (17) | 0.343 |
| **chosen model** | team rule | 0.87 (0.03) | 17% (3) | 0.0 (0.0) | 0.294 |
| **chosen model** | best anomaly F1 | 0.26 (0.01) | 65% (2) | 41 (4) | 0.402 |

## Reproducing the 2025 report's numbers

The report quotes multi-class AUC 0.81 → 0.93 and macro F1 0.16 → 0.53. Its screenshots show 880 users in the
evaluation (800 normal, 16 per type), which is 20% of all four labelled batches. In the notebook that produced them, that set is a
fresh `train_test_split` drawn after stage 1 and stage 2 were trained on their own splits. On the real data, with the
same seed (42), 79% of those hold-out anomalies were in stage 1's training split and 82.5% in stage 2's.
Counting either stage, 94% of them had been training examples.
`evaluate.leaky_holdout` repeats those steps (with the team's printed best hyperparameters, without their random search)
and gets a macro AUC of **0.930**, the report's number (section 1 of `notebooks/walkthrough.ipynb`).
Measured without reuse, the same 11-feature model scores a macro AUC of 0.608 in cross-validation and 0.569 on batch 4.

The report's "without feature engineering" run (0.81) cannot be reproduced: the files do not say which features it used.
