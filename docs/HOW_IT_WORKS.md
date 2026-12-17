# How it works

Each row of data is (user, film, rating), where a rating is dislike (-10), neutral (0), like (10) or "watched" (1).
The output is six scores per user: P(real) and P(type 1) to P(type 5).

## From ratings to a score

1. **Counts (11 features).** How many of each rating, their shares, the mean and the spread.
2. **Against everyone else (8 features, `features.py`).** How popular the user's films are, how far their ratings sit from each
   film's average, how likely the ratings are, and how well 20 common taste patterns (truncated SVD) explain the profile.
3. **Against their own taste (8 features, `profiles.py`).** A closed-form ridge regression learns which films go together.
   Boosted trees turn that into "how likely is this person to pick this film, and to rate it like this". The features measure how
   surprising the real choices are.
4. **Against the closest other profile (10 features, `profiles.py`).** About a third of the fakes in batches 1-3 are edited
   copies of another profile in the same batch, so each user is compared with their nearest match.
5. A random forest with Platt scaling turns the 37 numbers into six probabilities. A user is put up for review when 1 − P(real)
   passes a threshold chosen on validation data.

## Decisions worth knowing

- **Splits are by user, and everything learned is refitted inside each fold**, including film popularity and averages. Otherwise
  a validation user's own ratings would shape their features.
- **Training users are scored the way new users are.** The taste models are fitted on folds that leave the user out. An early version
  used averaged models for new users only, and training users' rating-surprise scores ended up 0.3 standard deviations away from
  new users'. A test that compares the two groups caught it.
- **Matching needs the batch.** It compares unlabelled profiles with each other, as a service checking a batch of sign-ups could.
  By default training users are matched against that batch too, so the fitted model depends on it. `--frozen` removes
  that dependence; both results are in [RESULTS.md](RESULTS.md).
- **Row order is ignored.** In the course files every real user's rows are sorted by film id and most fakes' rows are not. That comes
  from how the files were made, so no feature may use it, and a test enforces that.
- **Fixed hyperparameters.** With 60 examples per type there is little to tune on and plenty of noise to fit.
- **No saved model files.** `predict` refits from the labelled batches, so nothing is ever unpickled.
