# Model card: IntentGuard

A short, honest description of what these models are for and where they fall
short, following the [model card](https://arxiv.org/abs/1810.03993) format.

## Model details

* **What it is:** two intent classifiers (TF-IDF + logistic regression in
  scikit-learn; an n-gram MLP in PyTorch) wrapped in a confidence-based policy
  that returns `handle`, `clarify` or `decline` for each message.
* **Outputs:** the top intents with calibrated probabilities, and an action.
* **Author:** Lleyton Magama, 2026. Portfolio and research project.

## Intended use

* A **pre-action gate for task-oriented chat agents**: deciding whether the
  agent should act on a message, ask the user to confirm, or hand off.
* Research and teaching on out-of-scope detection and confidence calibration.

## Not intended for

* Making final decisions on high-stakes actions (payments, account changes)
  without a confirmation step. A `handle` decision is still wrong about 4% of
  the time on the test set.
* Languages other than English, or domains far from CLINC150's (banking, travel,
  dining, utilities, small talk). Confidence thresholds do not transfer to new
  domains without re-tuning.
* Detecting abuse, harmful content or prompt injection. "Out of scope" means
  "not one of the 150 supported intents", not "unsafe".

## Training and evaluation data

* **CLINC150** (Larson et al., 2019), CC BY 3.0: crowd-sourced English queries
  for 150 intents across 10 domains, plus out-of-scope queries.
* Training: 15,000 in-scope messages (100 per intent). No out-of-scope examples.
* Validation (temperature and thresholds): 3,000 in-scope + 100 out-of-scope.
* Test (reported once): 4,500 in-scope + 1,000 out-of-scope.

## Metrics

See the [results table in the README](README.md#results) and
`results/metrics.json`. Headline numbers on the test set:

* Intent accuracy: 92.5% (scikit-learn), 92.7% ± 0.3 (PyTorch, 3 seeds).
* Out-of-scope AUROC: 0.943 / 0.940.
* With the guard (default model): 2.0% of genuine requests declined; 9.3% of
  out-of-scope requests still handled; handled messages 95.7% accurate.

## Limitations and risks

* **Distribution shift.** Thresholds were tuned on a validation set that is 3%
  out-of-scope; the test set is 18%, and the handled-accuracy target of 98% fell
  to 95.7%. Real traffic will differ again and should be monitored.
* **Crowd-sourced phrasing.** CLINC150 queries are short and fairly clean. Real
  chat messages have slang, code-switching (for example Shona-English in
  Zimbabwe), typos and multiple requests in one message. Character n-grams help
  with typos but the models have never seen code-switched text.
* **Uneven errors.** Accuracy is not equal across intents. Near-duplicate
  intents are confused most: `todo_list` vs `todo_list_update` and `calendar`
  vs `calendar_update` (8 test errors each), then `redeem_rewards` vs
  `rewards_balance` (7) and `directions` vs `distance` (6), for the default
  model. Per-intent results should be checked before deploying for a specific
  use case.
* **Unequal impact of mistakes.** Wrongly declining a request frustrates a
  customer; wrongly handling one can cause a bad action. The default policy
  favors not refusing real customers (at most 2% false declines on validation)
  and relies on the `clarify` band for safety.

## Recommendations

* Keep a human handoff path for `decline`, and a confirmation step for any
  intent that moves money or changes an account, regardless of confidence.
* Log decisions and periodically re-tune thresholds on recent, labeled traffic.
* Re-evaluate before using in a new language, region or domain.
